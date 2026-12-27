"""Multi-Protocol 38 kHz Consumer IR & Living-Room Optical Channel (ir/protocols.py).

Models the 62.5 kHz (16.0 us/tick = 16 MHz / 256) active-low demodulated sensor line
`ir_rx_n` (`0` = 38 kHz optical carrier mark, `1` = space/idle) across 4 standard
consumer infrared protocols plus arbitrary raw pulse cloning:
  - IR_PROTO_NONE        = 0
  - IR_PROTO_NEC         = 1 (9000/4500 us leader, 32 pulse-distance bits LSB-first)
  - IR_PROTO_SAMSUNG32   = 2 (4500/4500 us leader, 32 pulse-distance bits LSB-first)
  - IR_PROTO_SONY_SIRC12 = 3 (2400/600 us leader, 12 pulse-width bits LSB-first)
  - IR_PROTO_RC5         = 4 (Philips RC-5 bi-phase Manchester, 889 us half-bit, 14 bits MSB-first)
  - IR_PROTO_RAW_CLONE   = 5 (Unknown/proprietary 24..64-pair AC/projector waveform)
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
from typing import Any, Mapping, Sequence

TICK_HZ: int = 62_500
TICK_US: float = 16.0
CARRIER_HZ_DEFAULT: int = 38_000
MAX_CLONE_PAIRS: int = 68
SAT_TICKS: int = 1200
TIMEOUT_TICKS: int = 450  # 450 * 16.0 us = 7200 us = 7.2 ms framing gap
NOMINAL_TRAIL_SPACE_US: float = 8000.0

# 5 Hardware Protocol IDs (3-bit bus proto_vote[2:0])
IR_PROTO_NONE: int = 0
IR_PROTO_NEC: int = 1
IR_PROTO_SAMSUNG32: int = 2
IR_PROTO_SONY_SIRC12: int = 3
IR_PROTO_RC5: int = 4
IR_PROTO_RAW_CLONE: int = 5

# Aliases matching Section 3.1 doc names
PROTO_NONE: int = IR_PROTO_NONE
PROTO_NEC: int = IR_PROTO_NEC
PROTO_SAMSUNG32: int = IR_PROTO_SAMSUNG32
PROTO_SONY_SIRC12: int = IR_PROTO_SONY_SIRC12
PROTO_PHILIPS_RC5: int = IR_PROTO_RC5
PROTO_RC5: int = IR_PROTO_RC5
PROTO_RAW_CLONE: int = IR_PROTO_RAW_CLONE

IR_PROTO_NAMES: dict[int, str] = {
    IR_PROTO_NONE: "NONE",
    IR_PROTO_NEC: "NEC",
    IR_PROTO_SAMSUNG32: "SAMSUNG32",
    IR_PROTO_SONY_SIRC12: "SONY_SIRC12",
    IR_PROTO_RC5: "RC5",
    IR_PROTO_RAW_CLONE: "RAW_CLONE",
}
IR_PROTO_BY_NAME: dict[str, int] = {name: pid for pid, name in IR_PROTO_NAMES.items()}

# 8 Universal Living-Room Buttons (4-bit hardware bus rx_button[3:0])
BTN_NONE: int = 0
VOL_UP: int = 1
VOL_DOWN: int = 2
MUTE: int = 3
POWER: int = 4
INPUT: int = 5
CH_UP: int = 6
CH_DOWN: int = 7
PLAY_PAUSE: int = 8

IR_BUTTONS: dict[int, str] = {
    VOL_UP: "VOL_UP",
    VOL_DOWN: "VOL_DOWN",
    MUTE: "MUTE",
    POWER: "POWER",
    INPUT: "INPUT",
    CH_UP: "CH_UP",
    CH_DOWN: "CH_DOWN",
    PLAY_PAUSE: "PLAY_PAUSE",
}
IR_BUTTON_BY_NAME: dict[str, int] = {name: bid for bid, name in IR_BUTTONS.items()}
ALL_BUTTON_IDS: tuple[int, ...] = (
    VOL_UP,
    VOL_DOWN,
    MUTE,
    POWER,
    INPUT,
    CH_UP,
    CH_DOWN,
    PLAY_PAUSE,
)

# Authentic consumer remote profiles matching real living-room IR tables & 17-key NEC remote
REMOTE_PROFILES: dict[str, dict[str, Any]] = {
    "samsung_tv": {
        "profile_id": "samsung_tv",
        "label": "Samsung Smart TV (38 kHz Samsung32)",
        "proto": IR_PROTO_SAMSUNG32,
        "carrier_hz": 38_000,
        "addr": 0x07,
        "commands": {
            VOL_UP: 0x07,
            VOL_DOWN: 0x0B,
            MUTE: 0x0F,
            POWER: 0x02,
            INPUT: 0x01,
            CH_UP: 0x12,
            CH_DOWN: 0x10,
            PLAY_PAUSE: 0x47,
        },
    },
    "sony_bravia": {
        "profile_id": "sony_bravia",
        "label": "Sony Bravia TV (40 kHz SIRC-12)",
        "proto": IR_PROTO_SONY_SIRC12,
        "carrier_hz": 40_000,
        "addr": 0x01,
        "commands": {
            VOL_UP: 0x12,
            VOL_DOWN: 0x13,
            MUTE: 0x14,
            POWER: 0x15,
            INPUT: 0x25,
            CH_UP: 0x10,
            CH_DOWN: 0x11,
            PLAY_PAUSE: 0x32,
        },
    },
    "philips_hifi_rc5": {
        "profile_id": "philips_hifi_rc5",
        "label": "Philips / Marantz Hi-Fi Preamp (36 kHz RC-5)",
        "proto": IR_PROTO_RC5,
        "carrier_hz": 36_000,
        "addr": 0x10,
        "commands": {
            VOL_UP: 0x10,
            VOL_DOWN: 0x11,
            MUTE: 0x0D,
            POWER: 0x0C,
            INPUT: 0x38,
            CH_UP: 0x20,
            CH_DOWN: 0x21,
            PLAY_PAUSE: 0x35,
        },
    },
    "crunchlabs_nec17": {
        "profile_id": "crunchlabs_nec17",
        "label": "17-Key NEC IR Remote (38 kHz NEC)",
        "proto": IR_PROTO_NEC,
        "carrier_hz": 38_000,
        "addr": 0x00,
        "commands": {
            VOL_UP: 0x46,
            VOL_DOWN: 0x15,
            MUTE: 0x47,
            POWER: 0x45,
            INPUT: 0x44,
            CH_UP: 0x43,
            CH_DOWN: 0x07,
            PLAY_PAUSE: 0x40,
        },
    },
    "unknown_ac_raw": {
        "profile_id": "unknown_ac_raw",
        "label": "Proprietary Split-AC Remote (24-Pair Raw Clone)",
        "proto": IR_PROTO_RAW_CLONE,
        "carrier_hz": 38_000,
        "addr": 0xAC,
        "commands": {
            VOL_UP: 0x21,
            VOL_DOWN: 0x22,
            MUTE: 0x23,
            POWER: 0x24,
            INPUT: 0x25,
            CH_UP: 0x26,
            CH_DOWN: 0x27,
            PLAY_PAUSE: 0x28,
        },
    },
}

STANDARD_REMOTE_NAMES: tuple[str, ...] = (
    "samsung_tv",
    "sony_bravia",
    "philips_hifi_rc5",
    "crunchlabs_nec17",
)


def lookup_universal_button(proto: int, addr: int, cmd: int) -> int:
    """Hardware-mirrored combinational button decoder `(proto, addr, cmd) -> button_id`."""
    p = int(proto) & 0x7
    a = int(addr) & 0xFF
    c = int(cmd) & 0xFF
    for prof_name in STANDARD_REMOTE_NAMES:
        prof = REMOTE_PROFILES[prof_name]
        if int(prof["proto"]) == p and int(prof["addr"]) == a:
            for btn_id, btn_cmd in prof["commands"].items():
                if int(btn_cmd) == c:
                    return int(btn_id)
    return BTN_NONE


def encode_nec_pulses_us(
    addr: int,
    cmd: int,
    *,
    addr_inv: int | None = None,
    cmd_inv: int | None = None,
    trail_space_us: float = NOMINAL_TRAIL_SPACE_US,
) -> list[float]:
    """Encode 32-bit NEC frame `[addr, ~addr, cmd, ~cmd]` LSB-first into alternating `[mark, space, ...]` us."""
    a0 = int(addr) & 0xFF
    a1 = ((~a0) & 0xFF) if addr_inv is None else (int(addr_inv) & 0xFF)
    c0 = int(cmd) & 0xFF
    c1 = ((~c0) & 0xFF) if cmd_inv is None else (int(cmd_inv) & 0xFF)

    pulses: list[float] = [9000.0, 4500.0]
    for byte_val in (a0, a1, c0, c1):
        for bit_pos in range(8):
            bit = (byte_val >> bit_pos) & 1
            pulses.append(562.0)
            pulses.append(1687.5 if bit else 562.0)
    pulses.append(562.0)
    pulses.append(float(trail_space_us))
    return pulses


def encode_samsung32_pulses_us(
    addr: int,
    cmd: int,
    *,
    addr_repeat: int | None = None,
    cmd_inv: int | None = None,
    trail_space_us: float = NOMINAL_TRAIL_SPACE_US,
) -> list[float]:
    """Encode 32-bit Samsung32 frame `[addr, addr, cmd, ~cmd]` LSB-first into `[mark, space, ...]` us."""
    a0 = int(addr) & 0xFF
    a1 = a0 if addr_repeat is None else (int(addr_repeat) & 0xFF)
    c0 = int(cmd) & 0xFF
    c1 = ((~c0) & 0xFF) if cmd_inv is None else (int(cmd_inv) & 0xFF)

    pulses: list[float] = [4500.0, 4500.0]
    for byte_val in (a0, a1, c0, c1):
        for bit_pos in range(8):
            bit = (byte_val >> bit_pos) & 1
            pulses.append(562.0)
            pulses.append(1687.5 if bit else 562.0)
    pulses.append(562.0)
    pulses.append(float(trail_space_us))
    return pulses


def encode_sony_sirc12_pulses_us(
    addr: int,
    cmd: int,
    *,
    num_bits: int = 12,
    trail_space_us: float = NOMINAL_TRAIL_SPACE_US,
) -> list[float]:
    """Encode 12-bit Sony SIRC frame (`7-bit cmd` + `5-bit addr` LSB-first) into `[mark, space, ...]` us."""
    a5 = int(addr) & 0x1F
    c7 = int(cmd) & 0x7F
    word12 = (a5 << 7) | c7
    nb = max(1, min(12, int(num_bits)))

    pulses: list[float] = [2400.0, 600.0]
    for bit_pos in range(nb):
        bit = (word12 >> bit_pos) & 1
        pulses.append(1200.0 if bit else 600.0)
        pulses.append(float(trail_space_us) if bit_pos == nb - 1 else 600.0)
    return pulses


def encode_rc5_pulses_us(
    addr: int,
    cmd: int,
    *,
    toggle: int = 0,
    corrupt_manchester: bool = False,
    trail_space_us: float = NOMINAL_TRAIL_SPACE_US,
) -> list[float]:
    """Encode 14-bit Philips RC-5 bi-phase Manchester (`S1=1, S2=1, toggle, 5b addr, 6b cmd` MSB-first).

    Convention:
      - bit `1` = Space -> Mark mid-bit transition `(0, 1)`
      - bit `0` = Mark -> Space mid-bit transition `(1, 0)`
    Leading space half-bits merge into pre-burst idle silence; trailing space half-bits merge
    into post-burst `trail_space_us`.
    """
    t_bit = int(toggle) & 1
    a5 = int(addr) & 0x1F
    c6 = int(cmd) & 0x3F
    word14 = (1 << 13) | (1 << 12) | (t_bit << 11) | (a5 << 6) | c6

    half_bits: list[int] = []
    for shift in range(13, -1, -1):
        b = (word14 >> shift) & 1
        if b == 1:
            half_bits.extend((0, 1))
        else:
            half_bits.extend((1, 0))

    if corrupt_manchester:
        # Force a 3-half-bit mark violation in the middle of the payload
        half_bits[14] = 1
        half_bits[15] = 1

    # Strip leading 0s (indistinguishable from pre-frame idle silence)
    start = 0
    while start < len(half_bits) and half_bits[start] == 0:
        start += 1
    # Strip trailing 0s (merged into end-of-frame trailing idle space)
    end = len(half_bits)
    while end > start and half_bits[end - 1] == 0:
        end -= 1

    active = half_bits[start:end]
    if not active:
        raise ValueError("RC-5 active half-bit sequence cannot be empty")

    pulses: list[float] = []
    idx = 0
    while idx < len(active):
        val = active[idx]
        run = 1
        while idx + run < len(active) and active[idx + run] == val:
            run += 1
        pulses.append(run * 889.0)
        idx += run

    # `active` starts with 1 and ends with 1, so `len(pulses)` is odd; append trailing idle space
    pulses.append(float(trail_space_us))
    return pulses


def encode_raw_ac_pulses_us(
    button_id: int = POWER,
    *,
    num_pairs: int = 24,
    header_mark_us: float = 3456.0,
    header_space_us: float = 1728.0,
    trail_space_us: float = NOMINAL_TRAIL_SPACE_US,
) -> list[float]:
    """Encode deterministic 24-pair proprietary split-AC raw timing fingerprint (`IR_PROTO_RAW_CLONE`).

    Uses Kaseikyo/AC-class `3456 us` + `1728 us` (`324`-tick) header and `432 us` base unit
    so standard 4-protocol decoders flag it as unknown/OOD while the 68-slot hardware cloner
    captures and replays every `(mark, space)` pair tick-for-tick.
    """
    if not (4 <= num_pairs <= 64):
        raise ValueError(f"num_pairs must be in 4..64, got {num_pairs}")
    payload_bits = num_pairs - 2
    digest = hashlib.sha256(f"silicon-lab-m3-raw-ac:{int(button_id)}".encode("utf-8")).digest()
    bit_word = int.from_bytes(digest[:8], "big") ^ ((int(button_id) & 0xFF) << 3)

    pulses: list[float] = [float(header_mark_us), float(header_space_us)]
    for b_idx in range(payload_bits):
        bit = (bit_word >> b_idx) & 1
        pulses.append(432.0)
        pulses.append(1296.0 if bit else 432.0)
    pulses.append(432.0)
    pulses.append(float(trail_space_us))
    return pulses


def encode_remote_button_pulses_us(
    remote_name: str,
    button_id: int,
    *,
    toggle: int = 0,
    corrupt_integrity: bool = False,
) -> dict[str, Any]:
    """Encode one of the 8 universal living-room buttons for a named remote profile."""
    if remote_name not in REMOTE_PROFILES:
        raise ValueError(f"Unknown remote profile {remote_name!r}; expected {sorted(REMOTE_PROFILES)}")
    btn = int(button_id)
    if btn not in IR_BUTTONS:
        raise ValueError(f"Unknown button_id {button_id!r}; expected 1..8")

    prof = REMOTE_PROFILES[remote_name]
    proto = int(prof["proto"])
    addr = int(prof["addr"])
    cmd = int(prof["commands"][btn])

    if proto == IR_PROTO_NEC:
        bad_cinv = (((~cmd) & 0xFF) ^ 0x04) if corrupt_integrity else None
        pulses = encode_nec_pulses_us(addr, cmd, cmd_inv=bad_cinv)
    elif proto == IR_PROTO_SAMSUNG32:
        bad_cinv = (((~cmd) & 0xFF) ^ 0x02) if corrupt_integrity else None
        pulses = encode_samsung32_pulses_us(addr, cmd, cmd_inv=bad_cinv)
    elif proto == IR_PROTO_SONY_SIRC12:
        pulses = encode_sony_sirc12_pulses_us(addr, cmd, num_bits=10 if corrupt_integrity else 12)
    elif proto == IR_PROTO_RC5:
        pulses = encode_rc5_pulses_us(addr, cmd, toggle=toggle, corrupt_manchester=corrupt_integrity)
    elif proto == IR_PROTO_RAW_CLONE:
        pulses = encode_raw_ac_pulses_us(btn, num_pairs=24)
    else:
        raise ValueError(f"Unsupported protocol id {proto}")

    return {
        "remote_name": remote_name,
        "proto": proto,
        "proto_name": IR_PROTO_NAMES[proto],
        "carrier_hz": int(prof["carrier_hz"]),
        "addr": addr,
        "cmd": cmd,
        "button_id": btn,
        "button_name": IR_BUTTONS[btn],
        "corrupt_integrity": bool(corrupt_integrity),
        "pulses_us": pulses,
    }


@dataclass(frozen=True)
class IrChannelConfig:
    """Physical living-room optical & battery oscillator impairment parameters."""

    clock_drift_pct: float = 0.0    # -18.0 .. +18.0% weak coin-cell RC oscillator stretch/shrink
    mark_shrink_us: float = 0.0     # -160.0 .. +120.0 us ambient sunlight / TSOP AGC mark asymmetry
    glitch_ticks: int = 0           # 0 or 1: single-tick optical dropout + idle low spike
    corrupt_integrity: bool = False


def pulses_us_to_tick_stream(
    pulses_us: Sequence[float],
    *,
    lead_idle_ticks: int = 24,
    tail_idle_ticks: int = 500,
) -> list[int]:
    """Quantize `[mark0, space0, mark1, space1, ...]` us into active-low `62.5 kHz` `ir_rx_n` ticks."""
    if not pulses_us:
        return [1] * max(1, int(lead_idle_ticks) + int(tail_idle_ticks))

    clean = [float(p) for p in pulses_us]
    if any(p <= 0.0 for p in clean):
        raise ValueError("All pulse durations in pulses_us must be strictly positive")

    stream: list[int] = [1] * max(4, int(lead_idle_ticks))
    # All pairs except trailing lead-out gap are emitted directly; trailing gap uses >= tail_idle_ticks
    n_items = len(clean)
    for idx, dur_us in enumerate(clean):
        is_mark = (idx % 2) == 0
        is_final_space = (not is_mark) and (idx == n_items - 1)
        if is_final_space:
            ticks = max(int(tail_idle_ticks), int(round(dur_us / TICK_US)))
        else:
            ticks = max(1, int(round(dur_us / TICK_US)))
        level = 0 if is_mark else 1
        stream.extend([level] * ticks)

    if (n_items % 2) == 1:
        stream.extend([1] * max(TIMEOUT_TICKS + 32, int(tail_idle_ticks)))
    elif len(stream) < TIMEOUT_TICKS + 16:
        stream.extend([1] * (TIMEOUT_TICKS + 16))
    return stream


def tick_stream_to_pulses_us(
    tick_stream: Sequence[int],
    *,
    active_low: bool = True,
) -> list[float]:
    """Extract alternating `[mark0, space0, ...]` us from a `62.5 kHz` tick stream."""
    mark_val = 0 if active_low else 1
    n = len(tick_stream)
    idx = 0
    while idx < n and int(tick_stream[idx]) != mark_val:
        idx += 1
    if idx >= n:
        return []

    pulses: list[float] = []
    expecting_mark = True
    while idx < n:
        target = mark_val if expecting_mark else (1 - mark_val)
        run = 0
        while idx < n and int(tick_stream[idx]) == target:
            run += 1
            idx += 1
        if not expecting_mark and idx >= n:
            pulses.append(min(float(run), float(TIMEOUT_TICKS)) * TICK_US)
        else:
            pulses.append(float(run) * TICK_US)
        expecting_mark = not expecting_mark
    return pulses


def apply_ir_channel(
    pulses_us: Sequence[float],
    config: IrChannelConfig | None = None,
    *,
    clock_drift_pct: float | None = None,
    mark_shrink_us: float | None = None,
    glitch_ticks: int | None = None,
    lead_idle_ticks: int = 28,
    tail_idle_ticks: int = 500,
) -> dict[str, Any]:
    """Apply battery RC clock drift, TSOP sunlight mark-shrinkage, and 1-tick optical glitches.

    1. Transmitter battery RC clock drift stretches/shrinks every mark and space uniformly
       by `scale = 1.0 + clock_drift_pct / 100.0`.
    2. Ambient sunlight / TSOP AGC optical asymmetry shifts each mark by `mark_shrink_us`
       and the immediately following space by `-mark_shrink_us`, preserving pair period
       `mark + space` while distorting mark/space duty cycle.
    3. `glitch_ticks == 1` injects both a 1-tick spurious low spike during pre-burst idle
       silence AND a 1-tick high optical dropout inside the first mark!
    """
    cfg = config or IrChannelConfig()
    drift = float(cfg.clock_drift_pct if clock_drift_pct is None else clock_drift_pct)
    shrink = float(cfg.mark_shrink_us if mark_shrink_us is None else mark_shrink_us)
    glitches = int(cfg.glitch_ticks if glitch_ticks is None else glitch_ticks)

    if not (-25.0 <= drift <= 25.0):
        raise ValueError(f"clock_drift_pct {drift} outside physical range [-25, +25]%")
    if not (-220.0 <= shrink <= 220.0):
        raise ValueError(f"mark_shrink_us {shrink} outside physical range [-220, +220] us")
    if glitches not in (0, 1):
        raise ValueError(f"glitch_ticks must be 0 or 1, got {glitches}")

    scale = 1.0 + (drift / 100.0)
    raw = [float(p) * scale for p in pulses_us]
    impaired_us: list[float] = []
    min_pulse_us = 128.0  # 8 ticks physical TSOP minimum envelope floor

    idx = 0
    while idx < len(raw):
        m_val = raw[idx]
        if idx + 1 < len(raw):
            s_val = raw[idx + 1]
            is_final_gap = (idx + 1 == len(raw) - 1) and (s_val >= 5000.0)
            # Clamp delta so neither mark nor space goes non-physical, preserving pair sum!
            lo_delta = -(m_val - min_pulse_us)
            hi_delta = (s_val - min_pulse_us) if not is_final_gap else 220.0
            eff_delta = max(lo_delta, min(hi_delta, shrink))
            impaired_us.append(round(m_val + eff_delta, 2))
            impaired_us.append(round(s_val - (0.0 if is_final_gap else eff_delta), 2))
            idx += 2
        else:
            eff_delta = max(-(m_val - min_pulse_us), shrink)
            impaired_us.append(round(m_val + eff_delta, 2))
            idx += 1

    ir_rx_n = pulses_us_to_tick_stream(
        impaired_us,
        lead_idle_ticks=lead_idle_ticks,
        tail_idle_ticks=tail_idle_ticks,
    )

    injected_glitch_cycles: list[int] = []
    if glitches == 1:
        # 1) Spurious 1-tick low optical noise spike during pre-burst idle silence
        if lead_idle_ticks >= 12:
            idle_spike_idx = lead_idle_ticks // 2
            ir_rx_n[idle_spike_idx] = 0
            injected_glitch_cycles.append(idle_spike_idx)
        # 2) 1-tick optical dropout (`0 -> 1 -> 0`) inside the first mark
        first_mark_start = -1
        first_mark_len = 0
        for pos, bit in enumerate(ir_rx_n):
            if pos >= lead_idle_ticks - 1 and bit == 0:
                if first_mark_start < 0:
                    first_mark_start = pos
                first_mark_len += 1
            elif first_mark_start >= 0:
                break
        if first_mark_start >= 0 and first_mark_len >= 8:
            drop_idx = first_mark_start + (first_mark_len // 2)
            ir_rx_n[drop_idx] = 1
            injected_glitch_cycles.append(drop_idx)

    return {
        "pulses_us": impaired_us,
        "ir_rx_n": ir_rx_n,
        "clock_drift_pct": drift,
        "mark_shrink_us": shrink,
        "glitch_ticks": glitches,
        "injected_glitch_cycles": injected_glitch_cycles,
    }


apply_ir_impairments = apply_ir_channel


def assign_ir_group_split(episode_group: str) -> str:
    """Deterministically assign `episode_group` to `train` (60%), `val` (20%), or `holdout` (20%)."""
    digest = hashlib.sha256(f"silicon-lab-m3-ir:{episode_group}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % 1000
    if bucket < 600:
        return "train"
    if bucket < 800:
        return "val"
    return "holdout"


def verify_zero_ir_group_leakage(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Assert zero `group_id` overlap across `train`, `val`, and `holdout`; return group counts."""
    by_split: dict[str, set[str]] = {"train": set(), "val": set(), "holdout": set()}
    for rec in records:
        sp = str(rec["split"])
        if sp not in by_split:
            raise ValueError(f"Unexpected split {sp!r}")
        by_split[sp].add(str(rec["group_id"]))

    if (by_split["train"] & by_split["val"]) or (by_split["train"] & by_split["holdout"]) or (
        by_split["val"] & by_split["holdout"]
    ):
        raise AssertionError("Group leakage detected across IR dataset splits")
    return {sp: len(groups) for sp, groups in by_split.items()}


def build_ir_training_dataset(
    *,
    episodes_per_remote: int = 70,
    raw_ood_episodes: int = 36,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Build leak-free SHA-256 group-split IR burst & pair-strobe dataset.

    Generates realistic clean, moderate, and harsh (`+/-16%` battery drift + `+/-140 us`
    sunlight mark-shrinkage) bursts across all 4 standard remotes + unknown AC raw bursts
    and noise/corrupted episodes, collecting exact hardware pair-strobe feature rows via
    `ir.dsp_ir_ref.collect_burst_training_rows`.
    """
    from .dsp_ir_ref import collect_burst_training_rows

    rng = random.Random(seed)
    pair_rows: list[dict[str, Any]] = []
    burst_episodes: list[dict[str, Any]] = []

    for r_idx, remote_name in enumerate(STANDARD_REMOTE_NAMES):
        for ep_i in range(episodes_per_remote):
            group_id = f"std:{remote_name}:ep{ep_i:04d}"
            split = assign_ir_group_split(group_id)
            btn_id = ALL_BUTTON_IDS[(ep_i + r_idx) % len(ALL_BUTTON_IDS)]
            toggle = (ep_i // len(ALL_BUTTON_IDS)) & 1

            # Cover clean, moderate, and harsh (+/-16% drift + +/-140 us sunlight) regimes
            regime_slot = ep_i % 5
            if regime_slot == 0:
                drift = rng.uniform(-5.0, 5.0)
                shrink = rng.uniform(-35.0, 35.0)
                harsh = False
            elif regime_slot in (1, 2):
                drift = rng.choice((-1.0, 1.0)) * rng.uniform(12.5, 16.8)
                shrink = rng.uniform(-148.0, -95.0)
                harsh = True
            else:
                drift = rng.choice((-1.0, 1.0)) * rng.uniform(12.0, 16.8)
                shrink = rng.choice((-1.0, 1.0)) * rng.uniform(85.0, 118.0)
                if shrink < 0:
                    shrink = rng.uniform(-148.0, -100.0)
                harsh = True

            glitch = 1 if (ep_i % 4 == 1) else 0
            enc = encode_remote_button_pulses_us(remote_name, btn_id, toggle=toggle)
            chan = apply_ir_channel(
                enc["pulses_us"],
                clock_drift_pct=drift,
                mark_shrink_us=shrink,
                glitch_ticks=glitch,
                lead_idle_ticks=20,
                tail_idle_ticks=470,
            )

            ep_meta = {
                "group_id": group_id,
                "split": split,
                "remote_name": remote_name,
                "proto": enc["proto"],
                "addr": enc["addr"],
                "cmd": enc["cmd"],
                "button_id": btn_id,
                "clock_drift_pct": round(drift, 3),
                "mark_shrink_us": round(shrink, 2),
                "glitch_ticks": glitch,
                "harsh_stress": harsh,
                "is_ood_episode": False,
                "ir_rx_n": chan["ir_rx_n"],
                "pulses_us": chan["pulses_us"],
            }
            burst_episodes.append(ep_meta)
            pair_rows.extend(collect_burst_training_rows(ep_meta))

    # Unknown AC / projector / runt noise OOD episodes
    for ep_i in range(raw_ood_episodes):
        group_id = f"ood:raw_ac:ep{ep_i:04d}"
        split = assign_ir_group_split(group_id)
        btn_id = ALL_BUTTON_IDS[ep_i % len(ALL_BUTTON_IDS)]
        drift = rng.uniform(-15.0, 15.0)
        shrink = rng.uniform(-120.0, 100.0)

        kind = ep_i % 3
        if kind == 0:
            pulses = encode_raw_ac_pulses_us(btn_id, num_pairs=24, header_mark_us=3456.0, header_space_us=1728.0)
            true_first_proto = IR_PROTO_RAW_CLONE
        elif kind == 1:
            # High-header projector raw protocol (14500 us + 7200 us -> > 1300 ticks sum)
            pulses = encode_raw_ac_pulses_us(btn_id, num_pairs=16, header_mark_us=14500.0, header_space_us=7000.0)
            true_first_proto = IR_PROTO_RAW_CLONE
        else:
            # Short optical noise runt burst (< 70 ticks total)
            pulses = [420.0, 480.0, NOMINAL_TRAIL_SPACE_US]
            true_first_proto = IR_PROTO_NONE

        chan = apply_ir_channel(
            pulses,
            clock_drift_pct=drift,
            mark_shrink_us=shrink,
            glitch_ticks=0,
            lead_idle_ticks=20,
            tail_idle_ticks=470,
        )
        ep_meta = {
            "group_id": group_id,
            "split": split,
            "remote_name": "unknown_ac_raw",
            "proto": true_first_proto,
            "addr": 0,
            "cmd": 0,
            "button_id": BTN_NONE,
            "clock_drift_pct": round(drift, 3),
            "mark_shrink_us": round(shrink, 2),
            "glitch_ticks": 0,
            "harsh_stress": False,
            "is_ood_episode": True,
            "ir_rx_n": chan["ir_rx_n"],
            "pulses_us": chan["pulses_us"],
        }
        burst_episodes.append(ep_meta)
        pair_rows.extend(collect_burst_training_rows(ep_meta))

    group_counts = verify_zero_ir_group_leakage(pair_rows)
    verify_zero_ir_group_leakage(burst_episodes)
    return {
        "schema": "silicon-lab-m3/ir-dataset-v1",
        "group_counts": group_counts,
        "pair_rows": pair_rows,
        "burst_episodes": burst_episodes,
    }


def build_ir_showcase_scenarios() -> list[dict[str, Any]]:
    """Build 8 deterministic physical showcase scenarios for benchtop verification & viewer presets."""
    scenarios: list[dict[str, Any]] = []

    specs: tuple[dict[str, Any], ...] = (
        {
            "id": "samsung_vol_down_sunlight_drift",
            "title": "Samsung TV VOL_DOWN (-15.5% Dying Coin-Cell + -135 us Sunlight Shrink)",
            "remote_name": "samsung_tv",
            "button_id": VOL_DOWN,
            "clock_drift_pct": -15.5,
            "mark_shrink_us": -135.0,
            "glitch_ticks": 0,
            "corrupt_integrity": False,
            "expect_classical_pass": False,
            "expect_logicnet_pass": True,
            "expect_cloner_replay": True,
        },
        {
            "id": "sony_bravia_mute_drift_shrink",
            "title": "Sony Bravia MUTE (-14.5% Drift + -140 us TSOP Mark Shrinkage)",
            "remote_name": "sony_bravia",
            "button_id": MUTE,
            "clock_drift_pct": -14.5,
            "mark_shrink_us": -140.0,
            "glitch_ticks": 0,
            "corrupt_integrity": False,
            "expect_classical_pass": False,
            "expect_logicnet_pass": True,
            "expect_cloner_replay": True,
        },
        {
            "id": "philips_rc5_vol_up_biphase_stress",
            "title": "Philips Hi-Fi RC-5 VOL_UP (+15.5% Warm Drift + +105 us Stretch)",
            "remote_name": "philips_hifi_rc5",
            "button_id": VOL_UP,
            "clock_drift_pct": 15.5,
            "mark_shrink_us": 105.0,
            "glitch_ticks": 0,
            "corrupt_integrity": False,
            "expect_classical_pass": False,
            "expect_logicnet_pass": True,
            "expect_cloner_replay": True,
        },
        {
            "id": "crunchlabs_nec17_power_clean",
            "title": "17-Key NEC Remote POWER (Clean 38 kHz Bench Reference)",
            "remote_name": "crunchlabs_nec17",
            "button_id": POWER,
            "clock_drift_pct": 0.0,
            "mark_shrink_us": 0.0,
            "glitch_ticks": 0,
            "corrupt_integrity": False,
            "expect_classical_pass": True,
            "expect_logicnet_pass": True,
            "expect_cloner_replay": True,
        },
        {
            "id": "optical_glitch_majority_immunity",
            "title": "Samsung TV VOL_UP + Fluorescent 1-Tick Optical Spike & Mark Dropout",
            "remote_name": "samsung_tv",
            "button_id": VOL_UP,
            "clock_drift_pct": 2.0,
            "mark_shrink_us": -20.0,
            "glitch_ticks": 1,
            "corrupt_integrity": False,
            "expect_classical_pass": True,
            "expect_logicnet_pass": True,
            "expect_cloner_replay": True,
        },
        {
            "id": "corrupted_cmd_complement_guard",
            "title": "NEC Corrupted ~cmd Checksum Rejection Guard (integrity_ok == 0)",
            "remote_name": "crunchlabs_nec17",
            "button_id": MUTE,
            "clock_drift_pct": 0.0,
            "mark_shrink_us": 0.0,
            "glitch_ticks": 0,
            "corrupt_integrity": True,
            "expect_classical_pass": False,
            "expect_logicnet_pass": False,
            "expect_cloner_replay": False,
        },
        {
            "id": "unknown_ac_24pair_instant_clone",
            "title": "Proprietary 24-Pair Split-AC Burst -> Instant 38 kHz Hardware Clone Replay",
            "remote_name": "unknown_ac_raw",
            "button_id": POWER,
            "clock_drift_pct": -6.0,
            "mark_shrink_us": -45.0,
            "glitch_ticks": 0,
            "corrupt_integrity": False,
            "expect_classical_pass": False,
            "expect_logicnet_pass": False,
            "expect_cloner_replay": True,
        },
        {
            "id": "crunchlabs_nec17_play_pause_sunlight",
            "title": "17-Key NEC PLAY_PAUSE (+16.0% Battery Drift + -140 us Direct Window Sun)",
            "remote_name": "crunchlabs_nec17",
            "button_id": PLAY_PAUSE,
            "clock_drift_pct": 16.0,
            "mark_shrink_us": -140.0,
            "glitch_ticks": 1,
            "corrupt_integrity": False,
            "expect_classical_pass": False,
            "expect_logicnet_pass": True,
            "expect_cloner_replay": True,
        },
    )

    for sp in specs:
        enc = encode_remote_button_pulses_us(
            sp["remote_name"],
            sp["button_id"],
            corrupt_integrity=sp["corrupt_integrity"],
        )
        chan = apply_ir_channel(
            enc["pulses_us"],
            clock_drift_pct=sp["clock_drift_pct"],
            mark_shrink_us=sp["mark_shrink_us"],
            glitch_ticks=sp["glitch_ticks"],
            lead_idle_ticks=28,
            tail_idle_ticks=490,
        )
        scenarios.append({
            **sp,
            "proto": enc["proto"],
            "proto_name": enc["proto_name"],
            "carrier_hz": enc["carrier_hz"],
            "addr": enc["addr"],
            "cmd": enc["cmd"],
            "button_name": enc["button_name"],
            "nominal_pulses_us": enc["pulses_us"],
            "impaired_pulses_us": chan["pulses_us"],
            "ir_rx_n": chan["ir_rx_n"],
            "injected_glitch_cycles": chan["injected_glitch_cycles"],
        })
    return scenarios
