"""Complex Baseband Digital Modulator for Silicon Lab M2 (sdr/modulator.py).

Grounded in *Practical SDR* (Clark & Clark), Ch. 10 & Ch. 11:
  - MOD_IDLE (0):      Silent zero-carrier baseband frame (ambient noise added by channel).
  - MOD_OOK_PWM (1):   SPS=16 pulse-width keying; bit 1 = 75% duty (12 ON, 4 OFF),
                       bit 0 = 25% duty (4 ON, 12 OFF), with optional raised falling-edge
                       smoothing that preserves exact boxcar energy and rising-edge lock.
  - MOD_OOK_MANCH (2): G.E. Thomas RF Manchester; bit 1 = first 8 ON / last 8 OFF,
                       bit 0 = first 8 OFF / last 8 ON (t=0 rising edge on preamble bit 0).
  - MOD_FSK2 (3):      Continuous-phase 2-FSK (CPFSK), +/-32 brads/sample (+/-pi/4 rad/sample).
  - MOD_BPSK (4):      Symmetric continuous-phase DBPSK; bit 0 holds phase, bit 1 ramps
                       +/-128 brads over k=0..3 (+32/-32 brads/sample) with alternating
                       polarity so net DC frequency bias is 0 and |dphi_1| avoids branch cuts.
  - MOD_QPSK (5):      Continuous-phase Gray-coded pi/4-DQPSK; each dibit ramps
                       QPSK_DIBIT_TO_BRADS[(b_hi, b_lo)] over k=0..3 and holds for k=4..15.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .protocol import (
    DEFAULT_DEVICE_ID,
    GUARD_LEAD_SAMPLES,
    GUARD_TAIL_SAMPLES,
    MOD_BPSK,
    MOD_FSK2,
    MOD_IDLE,
    MOD_NAMES,
    MOD_OOK_MANCH,
    MOD_OOK_PWM,
    MOD_QPSK,
    PREAMBLE_BITS_1B,
    PREAMBLE_DIBITS_2B,
    QPSK_DIBIT_TO_BRADS,
    SPS,
    frame_to_dibits,
    pack_frame_32,
)

BRADS_PER_TURN = 256.0
TWO_PI = 2.0 * math.pi


@dataclass
class ModulatedBurst:
    """Complete complex baseband burst with ground-truth packet & symbol metadata."""

    mod_id: int
    mod_name: str
    button_id: int
    device_id: int
    frame_word: int
    frame_bits: list[int]
    iq_float: list[tuple[float, float]]
    lead_guard: int
    tail_guard: int
    active_start: int
    active_end: int
    clock_drift_pct: float
    symbol_labels: list[tuple[int, int]]


def resample_complex_burst(
    active_iq: list[tuple[float, float]],
    clock_drift_pct: float,
) -> list[tuple[float, float]]:
    """Resample active baseband burst at step `1.0 + clock_drift_pct / 100.0`.

    Uses monotonic linear complex interpolation so OOK OFF intervals (`0.0`) never exhibit
    negative Gibbs/spline overshoot (which would invert CORDIC phase by 180 degrees).
    Positive `clock_drift_pct` means TX symbol clock runs faster than nominal RX clock
    (fewer than 16 RX samples per TX symbol); negative means TX runs slower (>16 RX samples/sym).
    """
    if not active_iq or abs(clock_drift_pct) < 1e-12:
        return list(active_iq)

    step = 1.0 + (float(clock_drift_pct) / 100.0)
    if step <= 0.25 or step >= 4.0:
        raise ValueError(f"Unphysical clock_drift_pct={clock_drift_pct}; step={step}")

    n = len(active_iq)
    out: list[tuple[float, float]] = []
    t = 0.0
    limit = float(n - 1) + 1e-9
    while t <= limit:
        k = int(math.floor(t))
        u = t - k
        if k >= n - 1 or u < 1e-12:
            i_val, q_val = active_iq[min(k, n - 1)]
        else:
            p1 = active_iq[k]
            p2 = active_iq[k + 1]
            one_minus_u = 1.0 - u
            i_val = p1[0] * one_minus_u + p2[0] * u
            q_val = p1[1] * one_minus_u + p2[1] * u
        out.append((max(-1.0, min(1.0, i_val)), max(-1.0, min(1.0, q_val))))
        t += step
    return out


def _ook_pwm_symbol_envelope(bit: int, amp: float, edge_smooth: bool) -> list[float]:
    """Generate 16-sample OOK-PWM envelope (bit 1 = 75% duty, bit 0 = 25% duty)."""
    on_count = 12 if (bit & 1) else 4
    if not edge_smooth:
        return [amp if k < on_count else 0.0 for k in range(SPS)]
    # Gentle 2-sample raised falling ramp centered at k = on_count - 0.5:
    # preserves exact sum(env) == on_count * amp, sharp k=0 rising onset, and avoids
    # mid-symbol falling-edge triggers on the dynamic symbol timing loop.
    env: list[float] = []
    for k in range(SPS):
        if k < on_count - 1:
            env.append(amp)
        elif k == on_count - 1:
            env.append(amp * (2.0 / 3.0))
        elif k == on_count:
            env.append(amp * (1.0 / 3.0))
        else:
            env.append(0.0)
    return env


def modulate_burst(
    mod_id: int,
    button_id: int = 0x01,
    *,
    device_id: int = DEFAULT_DEVICE_ID,
    amp: float = 0.72,
    clock_drift_pct: float = 0.0,
    lead_guard: int = GUARD_LEAD_SAMPLES,
    tail_guard: int = GUARD_TAIL_SAMPLES,
    extra_tail: int = 0,
    initial_phase_rad: float = 0.0,
    edge_smooth: bool = True,
    idle_symbols: int = 40,
) -> ModulatedBurst:
    """Synthesize a framed complex baseband `(I[n], Q[n])` burst in `[-1.0, +1.0]`."""
    if mod_id not in MOD_NAMES:
        raise ValueError(f"Unsupported mod_id={mod_id}; expected one of {sorted(MOD_NAMES)}")
    if not (0.0 < amp <= 1.0):
        raise ValueError(f"Carrier amplitude amp={amp} must be in (0.0, 1.0]")
    if lead_guard < 0 or tail_guard < 0 or extra_tail < 0:
        raise ValueError("Guard sample counts must be non-negative")

    total_tail = tail_guard + extra_tail
    frame_word, frame_bits = pack_frame_32(button_id=button_id, device_id=device_id)

    if mod_id == MOD_IDLE:
        n_active = max(0, int(idle_symbols) * SPS)
        iq_idle = [(0.0, 0.0)] * (lead_guard + n_active + total_tail)
        return ModulatedBurst(
            mod_id=MOD_IDLE,
            mod_name=MOD_NAMES[MOD_IDLE],
            button_id=int(button_id) & 0xFF,
            device_id=int(device_id) & 0xFF,
            frame_word=0,
            frame_bits=[0] * 32,
            iq_float=iq_idle,
            lead_guard=lead_guard,
            tail_guard=total_tail,
            active_start=lead_guard,
            active_end=lead_guard,
            clock_drift_pct=float(clock_drift_pct),
            symbol_labels=[],
        )

    cos0 = math.cos(initial_phase_rad)
    sin0 = math.sin(initial_phase_rad)
    active_iq: list[tuple[float, float]] = []
    symbol_labels: list[tuple[int, int]] = []

    if mod_id == MOD_OOK_PWM:
        bits_seq = list(PREAMBLE_BITS_1B) + frame_bits
        for b in bits_seq:
            symbol_labels.append((b & 1, 0))
            for e in _ook_pwm_symbol_envelope(b, amp, edge_smooth=edge_smooth):
                active_iq.append((e * cos0, e * sin0))

    elif mod_id == MOD_OOK_MANCH:
        bits_seq = list(PREAMBLE_BITS_1B) + frame_bits
        half = SPS // 2
        for b in bits_seq:
            bit = b & 1
            symbol_labels.append((bit, 0))
            first_env = amp if bit == 1 else 0.0
            second_env = 0.0 if bit == 1 else amp
            for k in range(SPS):
                e = first_env if k < half else second_env
                active_iq.append((e * cos0, e * sin0))

    elif mod_id == MOD_FSK2:
        bits_seq = list(PREAMBLE_BITS_1B) + frame_bits
        phase_brads = 0.0
        for b in bits_seq:
            bit = b & 1
            symbol_labels.append((bit, 0))
            step_brads = 32.0 if bit == 1 else -32.0
            for _ in range(SPS):
                phase_brads = (phase_brads + step_brads) % BRADS_PER_TURN
                rad = initial_phase_rad + (TWO_PI * phase_brads / BRADS_PER_TURN)
                active_iq.append((amp * math.cos(rad), amp * math.sin(rad)))

    elif mod_id == MOD_BPSK:
        bits_seq = list(PREAMBLE_BITS_1B) + frame_bits
        phase_brads = 0.0
        ones_polarity = 1.0
        for b in bits_seq:
            bit = b & 1
            symbol_labels.append((bit, 0))
            if bit == 1:
                ramp_step = 32.0 * ones_polarity  # 4 * 32 = +/-128 brads (180 deg)
                ones_polarity = -ones_polarity
            else:
                ramp_step = 0.0
            for k in range(SPS):
                if k < 4:
                    phase_brads = (phase_brads + ramp_step) % BRADS_PER_TURN
                rad = initial_phase_rad + (TWO_PI * phase_brads / BRADS_PER_TURN)
                active_iq.append((amp * math.cos(rad), amp * math.sin(rad)))

    elif mod_id == MOD_QPSK:
        dibits_seq = list(PREAMBLE_DIBITS_2B) + frame_to_dibits(frame_bits)
        phase_brads = 0.0
        for b_hi, b_lo in dibits_seq:
            dibit = (b_hi & 1, b_lo & 1)
            symbol_labels.append(dibit)
            delta_brads = float(QPSK_DIBIT_TO_BRADS[dibit])
            ramp_step = delta_brads / 4.0
            for k in range(SPS):
                if k < 4:
                    phase_brads = (phase_brads + ramp_step) % BRADS_PER_TURN
                rad = initial_phase_rad + (TWO_PI * phase_brads / BRADS_PER_TURN)
                active_iq.append((amp * math.cos(rad), amp * math.sin(rad)))

    if abs(clock_drift_pct) >= 1e-12:
        active_iq = resample_complex_burst(active_iq, clock_drift_pct=clock_drift_pct)

    iq_full = (
        [(0.0, 0.0)] * lead_guard
        + active_iq
        + [(0.0, 0.0)] * total_tail
    )
    return ModulatedBurst(
        mod_id=mod_id,
        mod_name=MOD_NAMES[mod_id],
        button_id=int(button_id) & 0xFF,
        device_id=int(device_id) & 0xFF,
        frame_word=frame_word,
        frame_bits=frame_bits,
        iq_float=iq_full,
        lead_guard=lead_guard,
        tail_guard=total_tail,
        active_start=lead_guard,
        active_end=lead_guard + len(active_iq),
        clock_drift_pct=float(clock_drift_pct),
        symbol_labels=symbol_labels,
    )


def generate_baseband_iq(
    mod_id: int,
    button_id: int = 0x01,
    *,
    device_id: int = DEFAULT_DEVICE_ID,
    amp: float = 0.72,
    clock_drift_pct: float = 0.0,
    lead_guard: int = GUARD_LEAD_SAMPLES,
    tail_guard: int = GUARD_TAIL_SAMPLES,
    extra_tail: int = 0,
    initial_phase_rad: float = 0.0,
    edge_smooth: bool = True,
) -> list[tuple[float, float]]:
    """Convenience wrapper returning raw complex baseband float `(I, Q)` list."""
    return modulate_burst(
        mod_id=mod_id,
        button_id=button_id,
        device_id=device_id,
        amp=amp,
        clock_drift_pct=clock_drift_pct,
        lead_guard=lead_guard,
        tail_guard=tail_guard,
        extra_tail=extra_tail,
        initial_phase_rad=initial_phase_rad,
        edge_smooth=edge_smooth,
    ).iq_float
