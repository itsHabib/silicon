"""Over-the-Air Ultrasonic / Acoustic Quadrature I/Q Transceiver (sdr/acoustic.py).

Grounded in *Practical SDR* Ch. 11:
  - Upsamples 4,000 Hz complex baseband `I[n], Q[n]` by `M = 12` to `48,000 Hz` via a
    linear-phase windowed-sinc low-pass interpolation filter (`cutoff = 1,500 Hz`).
  - Quadrature upconverts onto a real `9,600 Hz` (configurable `6,000..12,000 Hz`) audio
    passband carrier: `s[k] = I_up[k]*cos(2*pi*f_c*k/f_s) - Q_up[k]*sin(2*pi*f_c*k/f_s)`,
    peak-normalized to 16-bit signed PCM (`[-28000..+28000]`) in standard RIFF `.wav`.
  - Downconverts `48,000 Hz` (or `44,100 Hz` / arbitrary browser `AudioContext` rate)
    mono/stereo 16-bit PCM via `2*cos(...)` / `-2*sin(...)`, rejects the `2*f_c` double-
    frequency image with a `97`-tap (`>= 73` taps) windowed-sinc linear-phase FIR low-pass
    filter (`cutoff = 1,500 Hz`), removes group delay, aligns burst decimation timing,
    normalizes via coarse peak AGC to `0.72` full scale, and quantizes to `{10, 6, 4}` bits.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
from pathlib import Path
import random
import struct
from typing import Iterator, Sequence
import wave

from .dsp_ref import quantize_iq_sample
from .protocol import (
    ACOUSTIC_CARRIER_HZ,
    ACOUSTIC_DECIMATION,
    ACOUSTIC_SAMPLE_RATE,
    SUPPORTED_WIDTHS,
)

DEFAULT_CUTOFF_HZ = 1500.0
DEFAULT_FIR_TAPS = 97
DEFAULT_PEAK_PCM = 28_000
DEFAULT_TARGET_AMP = 0.72
TWO_PI = 2.0 * math.pi


@dataclass
class AcousticDemodResult:
    """Recovered baseband I/Q stream from an acoustic WAV / PCM recording.

    Supports attribute access (`res.iq_int`, `res.iq_float`, `res.clip_count`) and
    3-tuple unpacking (`iq_int, iq_float, clip_count = demodulate_wav_to_iq(...)`).
    """

    iq_int: list[tuple[int, int]]
    iq_float: list[tuple[float, float]]
    clip_count: int
    input_sample_rate: int = ACOUSTIC_SAMPLE_RATE
    decimation_offset: int = 0
    agc_gain: float = 1.0

    def __iter__(self) -> Iterator[object]:
        yield self.iq_int
        yield self.iq_float
        yield self.clip_count


def design_lowpass_fir(
    cutoff_hz: float,
    sample_rate: float,
    num_taps: int = DEFAULT_FIR_TAPS,
    gain: float = 1.0,
) -> list[float]:
    """Design a symmetric odd-length Blackman-Harris / Blackman windowed-sinc FIR filter."""
    if num_taps < 73 or num_taps % 2 == 0:
        raise ValueError(f"num_taps={num_taps} must be odd and >= 73")
    if not (0.0 < cutoff_hz < 0.5 * sample_rate):
        raise ValueError(f"cutoff_hz={cutoff_hz} must be in (0, {0.5 * sample_rate})")

    mid = (num_taps - 1) // 2
    fc_norm = float(cutoff_hz) / float(sample_rate)
    taps: list[float] = []
    for n in range(num_taps):
        k = n - mid
        if k == 0:
            sinc = 2.0 * fc_norm
        else:
            sinc = math.sin(TWO_PI * fc_norm * k) / (math.pi * k)
        # Blackman window (~-58 dB sidelobes, >74 dB stopband attenuation at 2*f_c)
        w = (
            0.42
            - 0.50 * math.cos(TWO_PI * n / (num_taps - 1))
            + 0.08 * math.cos(2.0 * TWO_PI * n / (num_taps - 1))
        )
        taps.append(sinc * w)

    dc_sum = sum(taps)
    scale = float(gain) / dc_sum
    return [h * scale for h in taps]


def _convolve_fir_same(signal: Sequence[float], taps: Sequence[float]) -> list[float]:
    """Zero-delay linear-phase convolution (`len(out) == len(signal)`, group delay removed)."""
    n_sig = len(signal)
    n_taps = len(taps)
    half = (n_taps - 1) // 2
    # Exploit FIR symmetry: taps[m] == taps[n_taps - 1 - m] cuts multiplications in half!
    center_tap = taps[half]
    pairs = [(d, taps[half - d]) for d in range(1, half + 1)]

    out = [0.0] * n_sig
    for idx in range(n_sig):
        acc = center_tap * signal[idx]
        for d, coeff in pairs:
            left = signal[idx - d] if idx >= d else 0.0
            right = signal[idx + d] if (idx + d) < n_sig else 0.0
            acc += coeff * (left + right)
        out[idx] = acc
    return out


def _upsample_and_filter_zero_delay(
    baseband: Sequence[float],
    decimation: int,
    taps: Sequence[float],
) -> list[float]:
    """Polyphase-sparse zero-delay upsampling by `decimation` (`O(N_audio * N_taps / M)`!)."""
    n_bb = len(baseband)
    n_audio = n_bb * decimation
    n_taps = len(taps)
    half = (n_taps - 1) // 2
    out = [0.0] * n_audio

    for m, val in enumerate(baseband):
        if val == 0.0:
            continue
        center_k = m * decimation
        k_lo = max(0, center_k - half)
        k_hi = min(n_audio - 1, center_k + half)
        offset = half - center_k
        for k in range(k_lo, k_hi + 1):
            out[k] += val * taps[k + offset]
    return out


def modulate_iq_to_wav_samples(
    iq_float: Sequence[tuple[float, float]],
    sample_rate: int = ACOUSTIC_SAMPLE_RATE,
    carrier_hz: float = ACOUSTIC_CARRIER_HZ,
    decimation: int = ACOUSTIC_DECIMATION,
    *,
    cutoff_hz: float = DEFAULT_CUTOFF_HZ,
    num_taps: int = DEFAULT_FIR_TAPS,
    peak_pcm: int = DEFAULT_PEAK_PCM,
) -> list[int]:
    """Upsample complex baseband `I/Q` and quadrature-upconvert to 16-bit signed PCM."""
    if decimation < 2:
        raise ValueError(f"decimation={decimation} must be >= 2")
    if not (6000.0 <= float(carrier_hz) <= 12000.0):
        raise ValueError(f"carrier_hz={carrier_hz} must be in [6000, 12000] Hz")
    if not (1000 <= peak_pcm <= 32767):
        raise ValueError(f"peak_pcm={peak_pcm} must be in [1000, 32767]")
    if not iq_float:
        return []

    taps = design_lowpass_fir(
        cutoff_hz=cutoff_hz,
        sample_rate=float(sample_rate),
        num_taps=num_taps,
        gain=float(decimation),
    )
    i_bb = [pt[0] for pt in iq_float]
    q_bb = [pt[1] for pt in iq_float]
    i_up = _upsample_and_filter_zero_delay(i_bb, decimation=decimation, taps=taps)
    q_up = _upsample_and_filter_zero_delay(q_bb, decimation=decimation, taps=taps)

    omega = TWO_PI * float(carrier_hz) / float(sample_rate)
    passband: list[float] = []
    max_abs = 0.0
    for k, (iu, qu) in enumerate(zip(i_up, q_up)):
        theta = omega * k
        s = iu * math.cos(theta) - qu * math.sin(theta)
        abs_s = abs(s)
        if abs_s > max_abs:
            max_abs = abs_s
        passband.append(s)

    if max_abs <= 1e-12:
        return [0] * len(passband)

    norm = float(peak_pcm) / max_abs
    pcm: list[int] = []
    for s in passband:
        val = int(round(s * norm))
        pcm.append(max(-32768, min(32767, val)))
    return pcm


def write_wav_bytes(
    pcm_samples: Sequence[int],
    sample_rate: int = ACOUSTIC_SAMPLE_RATE,
) -> bytes:
    """Pack 16-bit signed mono PCM samples into standard RIFF `.wav` bytes."""
    buf = io.BytesIO()
    clamped = [max(-32768, min(32767, int(s))) for s in pcm_samples]
    raw_bytes = struct.pack(f"<{len(clamped)}h", *clamped) if clamped else b""
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(raw_bytes)
    return buf.getvalue()


def save_wav(
    path: str | Path,
    pcm_samples: Sequence[int],
    sample_rate: int = ACOUSTIC_SAMPLE_RATE,
) -> Path:
    """Write 16-bit signed mono PCM samples to a `.wav` file on disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(write_wav_bytes(pcm_samples, sample_rate=sample_rate))
    return out_path


def read_wav_pcm(
    wav_bytes_or_path: bytes | bytearray | str | Path,
    *,
    max_frames: int | None = None,
) -> tuple[list[int], int]:
    """Parse 16-bit (or 8/24/32-bit) mono or stereo `.wav` into mono 16-bit PCM & sample_rate."""
    if isinstance(wav_bytes_or_path, (str, Path)):
        raw = Path(wav_bytes_or_path).read_bytes()
    else:
        raw = bytes(wav_bytes_or_path)

    with wave.open(io.BytesIO(raw), "rb") as wf:
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        if not (1 <= n_ch <= 8):
            raise ValueError(f"Invalid WAV channel count: {n_ch}")
        if framerate <= 0:
            raise ValueError(f"Invalid WAV sample rate: {framerate}")
        if sampwidth not in (1, 2, 3, 4):
            raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")
        if n_frames < 0 or (n_frames * n_ch * sampwidth) > len(raw):
            raise ValueError(
                f"Truncated or malformed WAV data chunk: claimed {n_frames} frames "
                f"({n_frames * n_ch * sampwidth} bytes) in {len(raw)}-byte file"
            )
        frames_to_read = n_frames if max_frames is None else min(n_frames, max(0, int(max_frames)))
        frames = wf.readframes(frames_to_read)

    expected_bytes = frames_to_read * n_ch * sampwidth
    if len(frames) != expected_bytes:
        raise ValueError(
            f"Truncated WAV frame payload: expected {expected_bytes} bytes, got {len(frames)}"
        )

    total_samples = frames_to_read * n_ch
    if sampwidth == 2:
        vals = list(struct.unpack(f"<{total_samples}h", frames))
    elif sampwidth == 1:
        u8 = struct.unpack(f"<{total_samples}B", frames)
        vals = [(b - 128) << 8 for b in u8]
    elif sampwidth == 3:
        vals = [
            int.from_bytes(frames[idx : idx + 3], "little", signed=True) >> 8
            for idx in range(0, expected_bytes, 3)
        ]
    else:
        i32 = struct.unpack(f"<{total_samples}i", frames)
        vals = [v >> 16 for v in i32]

    if n_ch == 1:
        mono = vals
    else:
        mono = [
            int(round(sum(vals[idx : idx + n_ch]) / float(n_ch)))
            for idx in range(0, len(vals), n_ch)
        ]
    return mono, framerate


def _interp_linear(seq: Sequence[float], pos: float) -> float:
    n = len(seq)
    if pos <= 0.0:
        return seq[0]
    if pos >= n - 1:
        return seq[n - 1]
    k = int(math.floor(pos))
    u = pos - k
    if u < 1e-12:
        return seq[k]
    return seq[k] * (1.0 - u) + seq[k + 1] * u


def demodulate_wav_to_iq(
    pcm_or_wav_bytes: bytes | bytearray | str | Path | Sequence[int | float],
    carrier_hz: float = ACOUSTIC_CARRIER_HZ,
    decimation: int = ACOUSTIC_DECIMATION,
    adc_width: int = 10,
    *,
    sample_rate: int = ACOUSTIC_SAMPLE_RATE,
    nominal_audio_rate: int = ACOUSTIC_SAMPLE_RATE,
    cutoff_hz: float = DEFAULT_CUTOFF_HZ,
    num_taps: int = DEFAULT_FIR_TAPS,
    target_amp: float = DEFAULT_TARGET_AMP,
) -> AcousticDemodResult:
    """Quadrature-downconvert `.wav` or PCM audio back to quantized baseband `I/Q`."""
    if adc_width not in SUPPORTED_WIDTHS:
        raise ValueError(f"Unsupported adc_width={adc_width}; expected {SUPPORTED_WIDTHS}")
    if decimation < 2:
        raise ValueError(f"decimation={decimation} must be >= 2")
    if not (6000.0 <= float(carrier_hz) <= 12000.0):
        raise ValueError(f"carrier_hz={carrier_hz} must be in [6000, 12000] Hz")

    if isinstance(pcm_or_wav_bytes, (bytes, bytearray, str, Path)):
        pcm, in_rate = read_wav_pcm(pcm_or_wav_bytes)
    else:
        pcm = [float(x) for x in pcm_or_wav_bytes]
        in_rate = int(sample_rate)

    if not pcm:
        return AcousticDemodResult(
            iq_int=[],
            iq_float=[],
            clip_count=0,
            input_sample_rate=in_rate,
            decimation_offset=0,
            agc_gain=1.0,
        )

    # Normalize raw 16-bit PCM to [-1.0, +1.0] float audio
    r_audio = [float(s) / 32768.0 for s in pcm]

    # Quadrature downconversion at native recording sample rate `in_rate`
    omega = TWO_PI * float(carrier_hz) / float(in_rate)
    i_mix: list[float] = []
    q_mix: list[float] = []
    for k, rk in enumerate(r_audio):
        theta = omega * k
        i_mix.append(rk * 2.0 * math.cos(theta))
        q_mix.append(-rk * 2.0 * math.sin(theta))

    # Zero-delay linear-phase >=73-tap windowed-sinc FIR low-pass rejects 2*f_c image
    rx_taps = design_lowpass_fir(
        cutoff_hz=cutoff_hz,
        sample_rate=float(in_rate),
        num_taps=num_taps,
        gain=1.0,
    )
    i_lp = _convolve_fir_same(i_mix, rx_taps)
    q_lp = _convolve_fir_same(q_mix, rx_taps)

    # Target baseband rate (48,000 / 12 = 4,000 Hz)
    target_bb_rate = float(nominal_audio_rate) / float(decimation)
    step = float(in_rate) / target_bb_rate

    # Find sustained burst onset using a 20-baseband-sample (5 ms) sliding mean envelope
    # so 1 ms speaker DAC pops ahead of a packet never hijack decimation phase or AGC gain.
    envs_audio = [math.hypot(il, ql) for il, ql in zip(i_lp, q_lp)]
    n_env = len(envs_audio)
    win_len = max(16, min(n_env, int(round(step * 20.0))))
    onset_idx = 0
    sustained_peak = 0.0
    if n_env > 0:
        win_means = [0.0] * n_env
        run_sum = sum(envs_audio[:win_len])
        for k in range(n_env):
            cnt = min(n_env, k + win_len) - k
            win_means[k] = run_sum / float(max(1, cnt))
            if win_means[k] > sustained_peak:
                sustained_peak = win_means[k]
            run_sum -= envs_audio[k]
            if k + win_len < n_env:
                run_sum += envs_audio[k + win_len]

        if sustained_peak > 1e-6:
            inst_thresh = 0.42 * sustained_peak
            mean_thresh = 0.52 * sustained_peak
            for k in range(n_env):
                if envs_audio[k] >= inst_thresh and win_means[k] >= mean_thresh:
                    onset_idx = k
                    break

    # Snap sampling grid so burst onset lands cleanly on a baseband sample boundary
    n_pre_samples = int(math.floor(onset_idx / step))
    start_pos = float(onset_idx) - n_pre_samples * step
    if start_pos < 0.0:
        start_pos += step
    decim_offset = int(round(start_pos))

    iq_raw: list[tuple[float, float]] = []
    if abs(step - round(step)) < 1e-9 and in_rate == nominal_audio_rate:
        int_step = int(round(step))
        offset_mod = onset_idx % int_step
        decim_offset = offset_mod
        for pos in range(offset_mod, len(i_lp), int_step):
            iq_raw.append((i_lp[pos], q_lp[pos]))
    else:
        pos = start_pos
        limit = float(len(i_lp) - 1) + 1e-9
        while pos <= limit:
            iq_raw.append((_interp_linear(i_lp, pos), _interp_linear(q_lp, pos)))
            pos += step

    # Coarse burst peak AGC scaling to `target_amp` (0.72 full scale) using robust 80th
    # percentile of sustained carrier-active samples (ignoring isolated <5 ms pops).
    bb_envs = [math.hypot(iv, qv) for iv, qv in iq_raw]
    n_bb = len(bb_envs)
    bb_win = min(max(1, n_bb), 16)
    sustained_bb_peak = 0.0
    if n_bb > 0:
        cur_s = sum(bb_envs[:bb_win])
        for idx in range(n_bb):
            c_n = min(n_bb, idx + bb_win) - idx
            m_v = cur_s / float(max(1, c_n))
            if m_v > sustained_bb_peak:
                sustained_bb_peak = m_v
            cur_s -= bb_envs[idx]
            if idx + bb_win < n_bb:
                cur_s += bb_envs[idx + bb_win]

    onset_bb = max(0, int(onset_idx // max(1.0, step)))
    carrier_slice = bb_envs[onset_bb:] if onset_bb < n_bb else bb_envs
    ref_gate = 0.45 * sustained_bb_peak if sustained_bb_peak > 1e-7 else 0.0
    if sustained_bb_peak > 1e-7:
        active_envs = sorted(e for e in carrier_slice if e >= ref_gate)
        ref_env = (
            active_envs[int(0.80 * (len(active_envs) - 1))]
            if active_envs
            else sustained_bb_peak
        )
        agc_gain = float(target_amp) / max(ref_env, 1e-7)
    else:
        agc_gain = 1.0

    iq_float: list[tuple[float, float]] = []
    iq_int: list[tuple[int, int]] = []
    clip_count = 0
    for iv, qv in iq_raw:
        si = max(-0.999, min(0.999, iv * agc_gain))
        sq = max(-0.999, min(0.999, qv * agc_gain))
        iq_float.append((si, sq))
        qi, ci = quantize_iq_sample(si, adc_width)
        qq, cq = quantize_iq_sample(sq, adc_width)
        if ci:
            clip_count += 1
        if cq:
            clip_count += 1
        iq_int.append((qi, qq))

    return AcousticDemodResult(
        iq_int=iq_int,
        iq_float=iq_float,
        clip_count=clip_count,
        input_sample_rate=in_rate,
        decimation_offset=decim_offset,
        agc_gain=agc_gain,
    )


def simulate_room_acoustic_channel(
    pcm_samples: Sequence[int],
    reverb_alpha: float = 0.28,
    reverb_delay_ms: float = 1.5,
    mic_snr_db: float = 22.0,
    seed: int = 7,
    *,
    sample_rate: int = ACOUSTIC_SAMPLE_RATE,
    mic_attenuation: float = 0.42,
) -> list[int]:
    """Simulate phone-speaker-to-Mac-microphone room reverberation, path loss & mic AWGN."""
    if not pcm_samples:
        return []

    rng = random.Random(seed)
    delay_samples = max(1, int(round(float(reverb_delay_ms) * 1e-3 * float(sample_rate))))
    n = len(pcm_samples)

    # Apply acoustic free-space attenuation + room reflection echo
    echoed: list[float] = []
    for k in range(n):
        direct = float(pcm_samples[k])
        refl = float(pcm_samples[k - delay_samples]) if k >= delay_samples else 0.0
        echoed.append(mic_attenuation * (direct + float(reverb_alpha) * refl))

    # Measure active passband burst power (> 1% of peak power) to add calibrated mic AWGN
    powers = [s * s for s in echoed]
    max_p = max(powers) if powers else 0.0
    active_p = [p for p in powers if p > 0.01 * max_p] if max_p > 0.0 else []
    mean_sig_p = (sum(active_p) / float(len(active_p))) if active_p else 1.0
    noise_sigma = math.sqrt(mean_sig_p * (10.0 ** (-float(mic_snr_db) / 10.0)))

    rx_pcm: list[int] = []
    for s in echoed:
        val = int(round(s + rng.gauss(0.0, noise_sigma)))
        rx_pcm.append(max(-32768, min(32767, val)))
    return rx_pcm
