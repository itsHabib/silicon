"""Physical RF Channel Impairments & Multi-Width ADC Quantizer (sdr/channel.py).

Modeled on *Practical SDR* (Ch. 8 & Ch. 11) and *Practical IoT Hacking* (Ch. 15).
Applies impairments in physical propagation order with deterministic `random.Random(seed)`:
  1. 2-tap multipath echo `y[n] = z[n] + echo_amp * exp(j * echo_phase_rad) * z[n - echo_delay]`
     plus optional diffuse multipath / AGC floor pedestal `ook_pedestal`.
  2. Carrier Frequency Offset (CFO): `y[n] * exp(j * 2*pi * (cfo_brads / 256.0) * n)`.
  3. Calibrated Complex AWGN: measures active burst mean power `P_sig` over the non-guard
     active window (`> 1e-6`), sets `P_noise = P_sig * 10**(-snr_db / 10.0)`, and adds
     i.i.d. complex Gaussian noise `(N(0, sigma^2), N(0, sigma^2))` across the full record.
  4. Impulsive burst interference (`impulse_prob` 1-to-2 sample high-amp spikes) and/or
     wideband phase-hopping jammer (`jammer_active` triggering hardware `ood_alert`).
  5. Multi-width signed two's-complement ADC quantization (`{10, 6, 4}` bits) via
     `sdr.dsp_ref.quantize_iq_sample`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import random
from typing import Iterator

from .dsp_ref import quantize_iq_sample
from .protocol import SPS, SUPPORTED_WIDTHS

ACTIVE_POWER_EPS = 1e-6
IDLE_NOISE_REF_POWER = 0.018
TWO_PI = 2.0 * math.pi


@dataclass(frozen=True)
class ChannelConfig:
    """Deterministic physical RF channel & ADC quantization configuration."""

    snr_db: float | None = 20.0
    cfo_brads: float = 0.0          # -12.0 .. +12.0 brads/sample
    echo_amp: float = 0.0
    echo_delay: int = 5
    echo_phase_rad: float = 0.6
    ook_pedestal: float = 0.0       # multipath/AGC diffuse floor lift during active burst
    impulse_prob: float = 0.0
    impulse_amp: float = 0.98
    jammer_active: bool = False
    adc_width: int = 10
    seed: int = 1337


@dataclass
class ChannelOutput:
    """Quantized & floating-point post-channel I/Q stream with ADC clip & power diagnostics.

    Supports both attribute access (`out.iq_int`, `out.iq_float`, `out.clip_count`) and
    3-tuple unpacking (`iq_int, iq_float, clip_count = apply_channel(...)`).
    """

    iq_int: list[tuple[int, int]]
    iq_float: list[tuple[float, float]]
    clip_count: int
    measured_sig_power: float = 0.0
    measured_noise_power: float = 0.0
    active_window: tuple[int, int] = (0, 0)
    impulse_indices: list[int] | None = None

    def __iter__(self) -> Iterator[object]:
        yield self.iq_int
        yield self.iq_float
        yield self.clip_count


def find_active_window(
    iq_samples: list[tuple[float, float]],
    threshold: float = ACTIVE_POWER_EPS,
) -> tuple[int, int]:
    """Locate `[start, end)` non-guard active burst window (`i^2 + q^2 > threshold`).

    Rounds the trailing boundary up to the full `SPS` symbol boundary when an OOK symbol ends
    with trailing OFF samples inside the burst (before the quiet tail guard).
    """
    n = len(iq_samples)
    first = -1
    last = -1
    for idx, (i_val, q_val) in enumerate(iq_samples):
        if (i_val * i_val + q_val * q_val) > threshold:
            if first < 0:
                first = idx
            last = idx
    if first < 0:
        return (0, 0)

    raw_len = last - first + 1
    rem = raw_len % SPS
    if rem != 0:
        padded_end = first + raw_len + (SPS - rem)
        if padded_end <= n:
            return (first, padded_end)
    return (first, last + 1)


def apply_channel(
    iq_in: list[tuple[float, float]],
    config: ChannelConfig | None = None,
    **overrides: object,
) -> ChannelOutput:
    """Apply physical RF channel impairments and multi-width ADC quantization."""
    cfg = ChannelConfig() if config is None else config
    if overrides:
        cfg = replace(cfg, **overrides)

    if cfg.adc_width not in SUPPORTED_WIDTHS:
        raise ValueError(f"Unsupported adc_width={cfg.adc_width}; expected {SUPPORTED_WIDTHS}")
    if cfg.echo_delay < 0:
        raise ValueError(f"echo_delay={cfg.echo_delay} must be >= 0")

    n = len(iq_in)
    rng = random.Random(cfg.seed)
    orig_start, orig_end = find_active_window(iq_in, threshold=ACTIVE_POWER_EPS)

    # 1. Two-tap multipath echo + diffuse OOK envelope pedestal over active burst
    echo_cos = cfg.echo_amp * math.cos(cfg.echo_phase_rad)
    echo_sin = cfg.echo_amp * math.sin(cfg.echo_phase_rad)
    mp_iq: list[tuple[float, float]] = []
    for idx in range(n):
        iz, qz = iq_in[idx]
        if orig_start < orig_end and orig_start <= idx < orig_end and cfg.ook_pedestal != 0.0:
            iz += cfg.ook_pedestal
        if cfg.echo_amp != 0.0 and cfg.echo_delay > 0 and idx >= cfg.echo_delay:
            idly, qdly = iq_in[idx - cfg.echo_delay]
            iz += echo_cos * idly - echo_sin * qdly
            qz += echo_sin * idly + echo_cos * qdly
        mp_iq.append((iz, qz))

    # 2. Carrier Frequency Offset (CFO): multiply by exp(j * 2*pi * (cfo_brads / 256.0) * n)
    if abs(cfg.cfo_brads) > 1e-12:
        omega = TWO_PI * (cfg.cfo_brads / 256.0)
        cfo_iq: list[tuple[float, float]] = []
        for idx, (im, qm) in enumerate(mp_iq):
            theta = omega * idx
            ct = math.cos(theta)
            st = math.sin(theta)
            cfo_iq.append((im * ct - qm * st, im * st + qm * ct))
    else:
        cfo_iq = mp_iq

    # 3. Calibrated Complex AWGN across the entire record (including lead/tail guards)
    act_start, act_end = find_active_window(cfo_iq, threshold=ACTIVE_POWER_EPS)
    if act_start < act_end:
        act_len = act_end - act_start
        p_sig = sum(
            cfo_iq[k][0] * cfo_iq[k][0] + cfo_iq[k][1] * cfo_iq[k][1]
            for k in range(act_start, act_end)
        ) / float(act_len)
    else:
        p_sig = 0.0

    noisy_iq: list[tuple[float, float]] = []
    p_noise_measured = 0.0
    if cfg.snr_db is not None and n > 0:
        if p_sig > ACTIVE_POWER_EPS:
            p_noise_target = p_sig * (10.0 ** (-float(cfg.snr_db) / 10.0))
        else:
            # Pure-idle thermal receiver noise floor (stays realistically below squelch gate)
            eff_snr = max(6.0, float(cfg.snr_db))
            p_noise_target = min(0.0042, IDLE_NOISE_REF_POWER * (10.0 ** (-eff_snr / 20.0)))
        sigma = math.sqrt(p_noise_target / 2.0)
        noise_power_acc = 0.0
        for ic, qc in cfo_iq:
            ni = rng.gauss(0.0, sigma)
            nq = rng.gauss(0.0, sigma)
            noise_power_acc += ni * ni + nq * nq
            noisy_iq.append((ic + ni, qc + nq))
        p_noise_measured = noise_power_acc / float(n)
    else:
        noisy_iq = list(cfo_iq)

    # 4. Impulsive burst interference & wideband phase-hopping jammer
    impulse_indices: list[int] = []
    if cfg.impulse_prob > 0.0 and n > 0:
        idx = 0
        while idx < n:
            if rng.random() < cfg.impulse_prob:
                burst_len = 1 if rng.random() < 0.65 else 2
                prev_i, prev_q = noisy_iq[idx - 1] if idx > 0 else (1.0, 0.0)
                prev_phi = math.atan2(prev_q, prev_i)
                for sub in range(burst_len):
                    pos = idx + sub
                    if pos >= n:
                        break
                    # Large random phase jump (>85 brads) + near-rail envelope triggers inst_spike
                    jump = rng.choice((-1.0, 1.0)) * rng.uniform(2.2, 3.0)
                    prev_phi += jump
                    amp = cfg.impulse_amp * rng.uniform(0.96, 1.02)
                    noisy_iq[pos] = (amp * math.cos(prev_phi), amp * math.sin(prev_phi))
                    impulse_indices.append(pos)
                idx += burst_len
            else:
                idx += 1

    if cfg.jammer_active and n > 0:
        jam_phi = rng.uniform(0.0, TWO_PI)
        for idx in range(n):
            # Rapid random-frequency phase-hopping wideband jammer -> high f0_env & f5_dphi_mad
            hop_rad = rng.choice((-1.0, 1.0)) * rng.uniform(1.85, 2.95)
            jam_phi = (jam_phi + hop_rad) % TWO_PI
            jam_amp = rng.uniform(0.76, 0.94)
            base_i, base_q = noisy_iq[idx]
            noisy_iq[idx] = (
                0.25 * base_i + jam_amp * math.cos(jam_phi),
                0.25 * base_q + jam_amp * math.sin(jam_phi),
            )

    # 5. Multi-width signed two's-complement ADC quantization
    iq_int: list[tuple[int, int]] = []
    clip_count = 0
    for iflt, qflt in noisy_iq:
        qi, clip_i = quantize_iq_sample(iflt, cfg.adc_width)
        qq, clip_q = quantize_iq_sample(qflt, cfg.adc_width)
        if clip_i:
            clip_count += 1
        if clip_q:
            clip_count += 1
        iq_int.append((qi, qq))

    return ChannelOutput(
        iq_int=iq_int,
        iq_float=noisy_iq,
        clip_count=clip_count,
        measured_sig_power=p_sig,
        measured_noise_power=p_noise_measured,
        active_window=(act_start, act_end),
        impulse_indices=impulse_indices,
    )
