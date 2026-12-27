"""Single-Event Upset (SEU) & Adversarial RF Fault Injection for Silicon Lab M2.

Tests three physical failure modes against identical ground-truth packets:
  1. `seu_1cycle`: 1-clock ADC MSB bit-flip mid-payload (metastability / single-event transient).
  2. `impulse_6cycle`: 6-clock high-energy phase-flipping burst inside Button ID bit 3.
  3. `rpitx_jammer`: Sustained wideband phase-hopping jammer (*Practical IoT Hacking* Ch. 15),
     verifying `ood_alert == 1` and zero false `frame_valid && crc_ok` command decodes.
"""

from __future__ import annotations

from sdr.dsp_ref import wrap_signed


def inject_seu_1cycle(
    iq_samples: list[tuple[int, int]],
    *,
    width: int = 10,
    target_cycle: int = 410,
) -> tuple[list[tuple[int, int]], list[int]]:
    """Flip the MSB (sign bit) of I[target_cycle] for exactly 1 clock cycle."""
    out = list(iq_samples)
    injected: list[int] = []
    if 0 <= target_cycle < len(out):
        i_orig, q_orig = out[target_cycle]
        msb = 1 << (width - 1)
        i_flipped = wrap_signed(i_orig ^ msb, width)
        out[target_cycle] = (i_flipped, q_orig)
        injected.append(target_cycle)
    return out, injected


def inject_impulse_burst(
    iq_samples: list[tuple[int, int]],
    *,
    width: int = 10,
    start_cycle: int = 404,
    duration: int = 6,
) -> tuple[list[tuple[int, int]], list[int]]:
    """Inject a multi-cycle rail-to-rail phase-reversing RF transient mid-payload."""
    out = list(iq_samples)
    hi = (1 << (width - 1)) - 1
    lo = -(1 << (width - 1))
    injected: list[int] = []
    for offset in range(duration):
        c = start_cycle + offset
        if 0 <= c < len(out):
            if offset % 2 == 0:
                out[c] = (hi, lo)
            else:
                out[c] = (lo, hi)
            injected.append(c)
    return out, injected


def inject_wideband_jammer(
    iq_samples: list[tuple[int, int]],
    *,
    width: int = 10,
    start_cycle: int = 80,
    duration: int = 320,
) -> tuple[list[tuple[int, int]], list[int]]:
    """Inject sustained out-of-domain rapid frequency/phase-hopping jammer burst."""
    out = list(iq_samples)
    hi = (1 << (width - 1)) - 1
    lo = -(1 << (width - 1))
    pattern = (
        (hi, 0),
        (-hi, hi >> 1),
        (0, lo),
        (hi >> 1, hi),
        (lo, -(hi >> 1)),
        (hi, lo),
        (-(hi >> 1), hi),
        (0, -hi),
    )
    injected: list[int] = []
    for offset in range(duration):
        c = start_cycle + offset
        if 0 <= c < len(out):
            out[c] = pattern[(offset * 3 + (offset >> 1)) % len(pattern)]
            injected.append(c)
    return out, injected
