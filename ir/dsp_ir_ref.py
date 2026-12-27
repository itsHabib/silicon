"""Bit-Exact Zero-Multiplier 62.5 kHz IR Decoder & Hardware Cloner Reference (ir/dsp_ir_ref.py).

Every register width, 3-tap majority glitch filter, shift-add drift/sunlight normalization wire,
Manchester half-bit state transition, and 68-slot instant hardware cloner replay counter here
matches `rtl_m3/` (`ir_tick_capture.sv`, `ir_classical_core.sv`, `ir_logicnet_core.sv`,
`ir_cloner_top.sv`) cycle-for-cycle and pin-for-pin with 0 mismatches in `iverilog`/`vvp`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence

from .protocols import (
    BTN_NONE,
    CH_DOWN,
    CH_UP,
    INPUT,
    IR_PROTO_BY_NAME,
    IR_PROTO_NAMES,
    IR_PROTO_NEC,
    IR_PROTO_NONE,
    IR_PROTO_RAW_CLONE,
    IR_PROTO_RC5,
    IR_PROTO_SAMSUNG32,
    IR_PROTO_SONY_SIRC12,
    MAX_CLONE_PAIRS,
    MUTE,
    PLAY_PAUSE,
    POWER,
    SAT_TICKS,
    TIMEOUT_TICKS,
    VOL_DOWN,
    VOL_UP,
    lookup_universal_button,
)

DEFAULT_WORKSHOP_DIR = Path(
    os.environ.get("SPECIALIST_WORKSHOP_DIR")
    or (Path(__file__).resolve().parents[2] / "specialist-workshop")
)

IR_FEATURE_NAMES: tuple[str, ...] = (
    "f0_mark",
    "f1_space",
    "f2_pair_sum",
    "f3_mark_minus_space",
    "f4_leader_mark",
    "f5_leader_space",
    "f6_norm_pd_margin",
    "f7_norm_pw_margin",
)

CAP_IDLE: int = 0
CAP_MARK: int = 1
CAP_SPACE: int = 2
CAP_OVERFLOW: int = 3

CLASSICAL_IR_PROTO_ACTIONS: tuple[str, ...] = (
    "NONE",
    "NEC",
    "SAMSUNG32",
    "SONY_SIRC12",
    "RC5",
    "RAW_CLONE",
)
CLASSICAL_IR_SLICER_ACTIONS: tuple[str, ...] = (
    "SLICE_00",
    "SLICE_10",
    "SLICE_01",
    "SLICE_11",
)
CLASSICAL_IR_OOD_ACTIONS: tuple[str, ...] = ("IN_DOMAIN", "OOD_ALERT")


def wrap_signed(val: int, bits: int) -> int:
    """Exact two's-complement wrap to `signed [bits-1:0]`."""
    mask = (1 << bits) - 1
    half = 1 << (bits - 1)
    u = int(val) & mask
    return u - (1 << bits) if u >= half else u


@dataclass(frozen=True)
class IrDecision:
    """Combinational output bundle of `module ir_decision_core`."""

    proto_vote: int
    bit_vote: int
    space_2t_vote: int
    is_leader_vote: int
    ood_vote: int
    cmp_mask: int


def compute_ir_features(
    *,
    mark_ticks: int,
    space_ticks: int,
    leader_mark: int,
    leader_space: int,
    locked_proto: int,
) -> dict[str, int]:
    """Multiplierless shift-add feature block matching `rtl_m3/ir_tick_capture.sv`."""
    mt = int(mark_ticks) & 0x7FF
    st = int(space_ticks) & 0x7FF
    lm = int(leader_mark) & 0x7FF
    ls = int(leader_space) & 0x7FF
    lp = int(locked_proto) & 0x7

    leader_sum = (lm + ls) & 0xFFF
    pair_sum = (mt + st) & 0xFFF
    mark_plus_ls = (mt + ls) & 0xFFF
    space_plus_lm = (st + lm) & 0xFFF

    if lp != IR_PROTO_NONE:
        regime = lp
    elif leader_sum >= 677:
        regime = IR_PROTO_NEC
    elif leader_sum >= 446:
        regime = IR_PROTO_SAMSUNG32
    elif leader_sum >= 144:
        regime = IR_PROTO_SONY_SIRC12
    else:
        regime = IR_PROTO_RC5

    nec_pd_ref = leader_sum >> 3
    sam_pd_ref = (leader_sum >> 3) + (leader_sum >> 4)
    sirc_pd_ref = leader_sum >> 1
    rc5_sp_ref = leader_sum + (leader_sum >> 2)

    if regime == IR_PROTO_NEC:
        f6 = pair_sum - nec_pd_ref
    elif regime == IR_PROTO_SAMSUNG32:
        f6 = pair_sum - sam_pd_ref
    elif regime == IR_PROTO_RC5:
        f6 = space_plus_lm - rc5_sp_ref
    else:
        f6 = pair_sum - sirc_pd_ref

    nec_pw_ref = (leader_sum >> 1) - (leader_sum >> 3)
    sam_pw_ref = (leader_sum >> 1) + (leader_sum >> 4)
    sirc_pw_ref = leader_sum >> 1
    rc5_pw_ref = leader_sum + (leader_sum >> 2)

    if regime == IR_PROTO_NEC:
        f7 = mark_plus_ls - nec_pw_ref
    elif regime == IR_PROTO_SAMSUNG32:
        f7 = mark_plus_ls - sam_pw_ref
    elif regime == IR_PROTO_SONY_SIRC12:
        f7 = mark_plus_ls - sirc_pw_ref
    else:
        f7 = mark_plus_ls - rc5_pw_ref

    return {
        "f0_mark": wrap_signed(mt, 14),
        "f1_space": wrap_signed(st, 14),
        "f2_pair_sum": wrap_signed(pair_sum, 14),
        "f3_mark_minus_space": wrap_signed(mt - st, 14),
        "f4_leader_mark": wrap_signed(lm, 14),
        "f5_leader_space": wrap_signed(ls, 14),
        "f6_norm_pd_margin": wrap_signed(f6, 14),
        "f7_norm_pw_margin": wrap_signed(f7, 14),
    }


def classical_ir_proto_scalar_policy(f0_mark: int, f1_space: int) -> str:
    """Pure scalar `<=` nominal `+/-10%` leader classifier for Specialist Workshop `ast_xray`."""
    if f0_mark <= 18:
        return "NONE"
    if not (f0_mark <= 49) and (f0_mark <= 62):
        if not (f1_space <= 49) and (f1_space <= 62):
            return "RC5"
        return "RAW_CLONE"
    if not (f0_mark <= 134) and (f0_mark <= 165):
        if not (f1_space <= 32) and (f1_space <= 43):
            return "SONY_SIRC12"
        return "RAW_CLONE"
    if not (f0_mark <= 252) and (f0_mark <= 309):
        if not (f1_space <= 252) and (f1_space <= 309):
            return "SAMSUNG32"
        return "RAW_CLONE"
    if not (f0_mark <= 505) and (f0_mark <= 618):
        if not (f1_space <= 252) and (f1_space <= 309):
            return "NEC"
        return "RAW_CLONE"
    return "RAW_CLONE"


def classical_ir_slicer_scalar_policy(active_proto: int, f0_mark: int, f1_space: int) -> str:
    """Pure scalar `<=` nominal bit slicer mirroring `rtl_m3/ir_classical_core.sv`."""
    if active_proto <= 0:
        return "SLICE_00"
    if active_proto <= 2:
        if f1_space <= 70:
            return "SLICE_00"
        return "SLICE_10"
    if active_proto <= 3:
        if f0_mark <= 56:
            return "SLICE_00"
        return "SLICE_10"
    if active_proto <= 4:
        if f0_mark <= 84:
            if f1_space <= 84:
                return "SLICE_00"
            return "SLICE_01"
        if f1_space <= 84:
            return "SLICE_10"
        return "SLICE_11"
    return "SLICE_00"


def classical_ir_data_ood_scalar_policy(active_proto: int, f0_mark: int) -> str:
    """Pure scalar `<=` nominal data-mark guard mirroring `rtl_m3/ir_classical_core.sv`."""
    if active_proto <= 0:
        return "OOD_ALERT"
    if active_proto <= 2:
        if not (f0_mark <= 26) and (f0_mark <= 44):
            return "IN_DOMAIN"
        return "OOD_ALERT"
    if active_proto <= 3:
        if not (f0_mark <= 18) and (f0_mark <= 134):
            return "IN_DOMAIN"
        return "OOD_ALERT"
    if active_proto <= 4:
        if not (f0_mark <= 18) and (f0_mark <= 165):
            return "IN_DOMAIN"
        return "OOD_ALERT"
    return "OOD_ALERT"


def classical_ir_core_decide(
    w: Mapping[str, int],
    locked_proto: int = IR_PROTO_NONE,
    is_first_pair: int = 1,
) -> IrDecision:
    """Bit-exact Python mirror of `rtl_m3/ir_classical_core.sv`."""
    f0 = wrap_signed(int(w["f0_mark"]), 14)
    f1 = wrap_signed(int(w["f1_space"]), 14)
    lproto = int(locked_proto) & 0x7
    first = int(is_first_pair) & 1

    c0 = int(f0 <= 18)
    c1 = int(f0 <= 49)
    c2 = int(f0 <= 62)
    c3 = int(f0 <= 134)
    c4 = int(f0 <= 165)
    c5 = int(f0 <= 252)
    c6 = int(f0 <= 309)
    c7 = int(f0 <= 505)
    c8 = int(f0 <= 618)
    c9 = int(f1 <= 32)
    c10 = int(f1 <= 43)
    c11 = int(f1 <= 49)
    c12 = int(f1 <= 62)
    c13 = int(f1 <= 252)
    c14 = int(f1 <= 309)

    s_pd = int(f1 <= 70)
    s_pw = int(f0 <= 56)
    s_rc5_m = int(f0 <= 84)
    s_rc5_s = int(f1 <= 84)
    d_nec_lo = int(f0 <= 26)
    d_nec_hi = int(f0 <= 44)

    if c0:
        proto_vote = IR_PROTO_NONE
    elif (not c1) and c2 and (not c11) and c12:
        proto_vote = IR_PROTO_RC5
    elif (not c3) and c4 and (not c9) and c10:
        proto_vote = IR_PROTO_SONY_SIRC12
    elif (not c5) and c6 and (not c13) and c14:
        proto_vote = IR_PROTO_SAMSUNG32
    elif (not c7) and c8 and (not c13) and c14:
        proto_vote = IR_PROTO_NEC
    else:
        proto_vote = IR_PROTO_RAW_CLONE

    is_leader_vote = int(
        proto_vote in (IR_PROTO_NEC, IR_PROTO_SAMSUNG32, IR_PROTO_SONY_SIRC12, IR_PROTO_RC5)
    )
    active_proto = lproto if lproto != IR_PROTO_NONE else proto_vote

    if active_proto in (IR_PROTO_NEC, IR_PROTO_SAMSUNG32):
        bit_vote = 1 - s_pd
        space_2t_vote = 0
        data_ood = int(bool(d_nec_lo or (not d_nec_hi)))
    elif active_proto == IR_PROTO_SONY_SIRC12:
        bit_vote = 1 - s_pw
        space_2t_vote = 0
        data_ood = int(bool(c0 or (not c3)))
    elif active_proto == IR_PROTO_RC5:
        bit_vote = 1 - s_rc5_m
        space_2t_vote = 1 - s_rc5_s
        data_ood = int(bool(c0 or (not c4)))
    else:
        bit_vote = 0
        space_2t_vote = 0
        data_ood = 1

    ood_vote = int(proto_vote == IR_PROTO_RAW_CLONE) if first else data_ood

    cmp_bits = (
        c0,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
        c8,
        c9,
        c10,
        c11,
        c12,
        c13,
        c14,
        s_pd,
        s_pw,
    )
    cmp_mask = 0
    for b_idx, b_val in enumerate(cmp_bits):
        if b_val:
            cmp_mask |= 1 << b_idx

    return IrDecision(
        proto_vote=proto_vote,
        bit_vote=bit_vote,
        space_2t_vote=space_2t_vote,
        is_leader_vote=is_leader_vote,
        ood_vote=ood_vote,
        cmp_mask=cmp_mask,
    )


def _rc5_feed_half(
    ph: int,
    prev_h: int,
    bits: int,
    bcnt: int,
    merr: int,
    h_val: int,
    en: int,
) -> tuple[int, int, int, int, int]:
    """Single half-bit Manchester transition matching `rtl_m3/ir_tick_capture.sv`."""
    if not en:
        return ph, prev_h, bits, bcnt, merr
    h = int(h_val) & 1
    if ph == 0:
        return 1, h, bits, bcnt, merr
    # ph == 1: mid-bit transition check
    if prev_h == h:
        return 0, prev_h, bits, bcnt, 1
    if bcnt < 32:
        nxt_bits = ((bits << 1) | h) & 0xFFFFFFFF
        return 0, prev_h, nxt_bits, bcnt + 1, merr
    return 0, prev_h, bits, bcnt, merr


def _hardware_button_lut(proto: int, addr: int, cmd: int) -> int:
    """Exact hardware lookup table matching `rtl_m3/ir_tick_capture.sv`."""
    res = lookup_universal_button(proto, addr, cmd)
    if res not in (
        BTN_NONE,
        VOL_UP,
        VOL_DOWN,
        MUTE,
        POWER,
        INPUT,
        CH_UP,
        CH_DOWN,
        PLAY_PAUSE,
    ):
        return BTN_NONE
    return res


@dataclass
class IrClonerState:
    """Cycle-accurate register model of `rtl_m3/ir_cloner_top.sv` (`ir_tick_capture` + core)."""

    clone_slots: int = MAX_CLONE_PAIRS
    no_glitch_filter: bool = False
    bad_checksum: bool = False
    clone_drop_last: bool = False

    # 3-tap majority filter shift register (idle active-low high = 1)
    rx_tap0: int = 1
    rx_tap1: int = 1
    rx_tap2: int = 1

    # Mark/space pair capture registers
    cap_state: int = CAP_IDLE
    cur_mark: int = 0
    cur_space: int = 0
    pair_count: int = 0

    pair_strobe: int = 0
    pair_last: int = 0
    pair_idx: int = 0
    mark_ticks: int = 0
    space_ticks: int = 0
    leader_mark: int = 0
    leader_space: int = 0

    # Multi-protocol frame decoder FSM registers
    locked_proto: int = IR_PROTO_NONE
    shift_bits: int = 0
    bit_cnt: int = 0
    rc5_half_phase: int = 0
    rc5_prev_half: int = 0
    rc5_manch_err: int = 0
    ood_seen: int = 0

    rx_proto: int = IR_PROTO_NONE
    rx_addr: int = 0
    rx_cmd: int = 0
    rx_button: int = BTN_NONE
    rx_bits: int = 0
    rx_bit_count: int = 0
    integrity_ok: int = 0
    frame_valid: int = 0
    ood_alert: int = 0

    # 68-slot Hardware Instant-Clone Ring Buffer & 38 kHz Carrier Replay registers
    clone_recording: int = 0
    clone_mark_mem: list[int] = field(default_factory=list)
    clone_space_mem: list[int] = field(default_factory=list)
    clone_len: int = 0
    clone_ready: int = 0
    clone_active: int = 0
    rep_phase: int = 0
    rep_idx: int = 0
    rep_rem: int = 0
    carrier_tog: int = 0
    clone_done: int = 0

    def __post_init__(self) -> None:
        if not self.clone_mark_mem:
            self.clone_mark_mem = [0] * self.clone_slots
        if not self.clone_space_mem:
            self.clone_space_mem = [0] * self.clone_slots

    def reset(self) -> None:
        self.rx_tap0 = 1
        self.rx_tap1 = 1
        self.rx_tap2 = 1

        self.cap_state = CAP_IDLE
        self.cur_mark = 0
        self.cur_space = 0
        self.pair_count = 0

        self.pair_strobe = 0
        self.pair_last = 0
        self.pair_idx = 0
        self.mark_ticks = 0
        self.space_ticks = 0
        self.leader_mark = 0
        self.leader_space = 0

        self.locked_proto = IR_PROTO_NONE
        self.shift_bits = 0
        self.bit_cnt = 0
        self.rc5_half_phase = 0
        self.rc5_prev_half = 0
        self.rc5_manch_err = 0
        self.ood_seen = 0

        self.rx_proto = IR_PROTO_NONE
        self.rx_addr = 0
        self.rx_cmd = 0
        self.rx_button = BTN_NONE
        self.rx_bits = 0
        self.rx_bit_count = 0
        self.integrity_ok = 0
        self.frame_valid = 0
        self.ood_alert = 0

        self.clone_recording = 0
        self.clone_mark_mem = [0] * self.clone_slots
        self.clone_space_mem = [0] * self.clone_slots
        self.clone_len = 0
        self.clone_ready = 0
        self.clone_active = 0
        self.rep_phase = 0
        self.rep_idx = 0
        self.rep_rem = 0
        self.carrier_tog = 0
        self.clone_done = 0

    def maj_rx_n(self) -> int:
        if self.no_glitch_filter:
            return self.rx_tap0 & 1
        t0, t1, t2 = self.rx_tap0 & 1, self.rx_tap1 & 1, self.rx_tap2 & 1
        return (t0 & t1) | (t1 & t2) | (t0 & t2)

    def outputs(
        self,
        core_fn: Callable[[Mapping[str, int], int, int], IrDecision] = classical_ir_core_decide,
    ) -> dict[str, int]:
        """Combinational post-edge pin outputs matching `ir_cloner_top.sv`."""
        maj = self.maj_rx_n()
        feats = compute_ir_features(
            mark_ticks=self.mark_ticks,
            space_ticks=self.space_ticks,
            leader_mark=self.leader_mark,
            leader_space=self.leader_space,
            locked_proto=self.locked_proto,
        )
        is_first_pair = int(self.pair_idx == 0)
        dec = core_fn(feats, self.locked_proto, is_first_pair)

        clone_tx_env = int(self.clone_active == 1 and self.rep_phase == 0)
        clone_tx_carrier = int(clone_tx_env == 1 and self.carrier_tog == 1)
        clone_ir_led_n = 1 - clone_tx_carrier

        return {
            "maj_rx_n": maj,
            "capturing": int(self.cap_state != CAP_IDLE),
            "pair_strobe": self.pair_strobe,
            "pair_idx": self.pair_idx,
            "mark_ticks": self.mark_ticks,
            "space_ticks": self.space_ticks,
            "leader_mark": self.leader_mark,
            "leader_space": self.leader_space,
            **feats,
            "proto_vote": dec.proto_vote,
            "bit_vote": dec.bit_vote,
            "space_2t_vote": dec.space_2t_vote,
            "is_leader_vote": dec.is_leader_vote,
            "ood_vote": dec.ood_vote,
            "cmp_mask": dec.cmp_mask,
            "locked_proto": self.locked_proto,
            "rx_proto": self.rx_proto,
            "rx_addr": self.rx_addr,
            "rx_cmd": self.rx_cmd,
            "rx_button": self.rx_button,
            "rx_bits": self.rx_bits,
            "rx_bit_count": self.rx_bit_count,
            "integrity_ok": self.integrity_ok,
            "frame_valid": self.frame_valid,
            "ood_alert": self.ood_alert,
            "clone_len": self.clone_len,
            "clone_ready": self.clone_ready,
            "clone_active": self.clone_active,
            "clone_tx_env": clone_tx_env,
            "clone_tx_carrier": clone_tx_carrier,
            "clone_ir_led_n": clone_ir_led_n,
            "clone_done": self.clone_done,
        }

    def step(
        self,
        *,
        rst: int,
        valid: int,
        ir_rx_n: int,
        clone_arm: int,
        clone_fire: int,
        core_fn: Callable[[Mapping[str, int], int, int], IrDecision] = classical_ir_core_decide,
    ) -> None:
        """Advance all hardware registers by one `posedge clk`."""
        if rst:
            self.reset()
            return
        if not valid:
            return

        # Pre-edge combinational signals derived from current registers
        maj = self.maj_rx_n()
        if self.pair_strobe:
            pre_out = self.outputs(core_fn)
            proto_vote = pre_out["proto_vote"]
            bit_vote = pre_out["bit_vote"]
            space_2t_vote = pre_out["space_2t_vote"]
            is_leader_vote = pre_out["is_leader_vote"]
            ood_vote = pre_out["ood_vote"]
        else:
            proto_vote = IR_PROTO_NONE
            bit_vote = 0
            space_2t_vote = 0
            is_leader_vote = 0
            ood_vote = 0

        # Default 1-tick strobe clears
        next_pair_strobe = 0
        next_pair_last = self.pair_last
        next_pair_idx = self.pair_idx
        next_mark_ticks = self.mark_ticks
        next_space_ticks = self.space_ticks
        next_leader_mark = self.leader_mark
        next_leader_space = self.leader_space

        next_cap_state = self.cap_state
        next_cur_mark = self.cur_mark
        next_cur_space = self.cur_space
        next_pair_count = self.pair_count

        next_locked_proto = self.locked_proto
        next_shift_bits = self.shift_bits
        next_bit_cnt = self.bit_cnt
        next_rc5_ph = self.rc5_half_phase
        next_rc5_prev = self.rc5_prev_half
        next_rc5_merr = self.rc5_manch_err
        next_ood_seen = self.ood_seen

        next_rx_proto = self.rx_proto
        next_rx_addr = self.rx_addr
        next_rx_cmd = self.rx_cmd
        next_rx_button = self.rx_button
        next_rx_bits = self.rx_bits
        next_rx_bit_count = self.rx_bit_count
        next_integrity_ok = self.integrity_ok
        next_frame_valid = 0
        next_ood_alert = self.ood_alert

        next_clone_recording = self.clone_recording
        next_clone_len = self.clone_len
        next_clone_ready = self.clone_ready
        clone_write_slot = -1
        clone_write_mark = 0
        clone_write_space = 0

        # --- Stage 1: Frame Decoder FSM consumes previous cycle's registered `pair_strobe` ---
        if self.pair_strobe:
            if self.pair_idx == 0:
                next_locked_proto = proto_vote
                next_shift_bits = 0
                next_bit_cnt = 0
                next_ood_seen = int((not is_leader_vote) or (ood_vote == 1))
                next_ood_alert = int(ood_vote == 1)
                if proto_vote == IR_PROTO_RC5:
                    # Implicit leading SPACE half-bit h[0]=0 of S1=1
                    ph0, prev0, bits0, cnt0, merr0 = 1, 0, 0, 0, 0
                    ph1, prev1, bits1, cnt1, merr1 = _rc5_feed_half(
                        ph0, prev0, bits0, cnt0, merr0, 1, 1
                    )
                    ph2, prev2, bits2, cnt2, merr2 = _rc5_feed_half(
                        ph1, prev1, bits1, cnt1, merr1, 1, bit_vote
                    )
                    s1_en = int((self.pair_last == 0) or (ph2 == 1))
                    s2_en = int((self.pair_last == 0) and (space_2t_vote == 1))
                    ph3, prev3, bits3, cnt3, merr3 = _rc5_feed_half(
                        ph2, prev2, bits2, cnt2, merr2, 0, s1_en
                    )
                    ph4, prev4, bits4, cnt4, merr4 = _rc5_feed_half(
                        ph3, prev3, bits3, cnt3, merr3, 0, s2_en
                    )
                    next_rc5_ph = ph4
                    next_rc5_prev = prev4
                    next_shift_bits = bits4
                    next_bit_cnt = cnt4
                    next_rc5_merr = merr4
                else:
                    next_rc5_ph = 0
                    next_rc5_prev = 0
                    next_rc5_merr = 0
            else:
                if (self.pair_last == 0) and (ood_vote == 1):
                    next_ood_seen = 1
                    next_ood_alert = 1
                elif (self.pair_last == 1) and (self.locked_proto != IR_PROTO_RAW_CLONE) and (ood_vote == 1):
                    next_ood_seen = 1
                    next_ood_alert = 1

                if self.locked_proto in (IR_PROTO_NEC, IR_PROTO_SAMSUNG32):
                    if (self.pair_last == 0) and (self.bit_cnt < 32):
                        next_shift_bits = ((bit_vote & 1) << 31) | (self.shift_bits >> 1)
                        next_bit_cnt = self.bit_cnt + 1
                elif self.locked_proto == IR_PROTO_SONY_SIRC12:
                    if self.bit_cnt < 12:
                        low12 = ((bit_vote & 1) << 11) | ((self.shift_bits & 0xFFF) >> 1)
                        next_shift_bits = low12
                        next_bit_cnt = self.bit_cnt + 1
                elif self.locked_proto == IR_PROTO_RC5:
                    ph1, prev1, bits1, cnt1, merr1 = _rc5_feed_half(
                        self.rc5_half_phase,
                        self.rc5_prev_half,
                        self.shift_bits,
                        self.bit_cnt,
                        self.rc5_manch_err,
                        1,
                        1,
                    )
                    ph2, prev2, bits2, cnt2, merr2 = _rc5_feed_half(
                        ph1, prev1, bits1, cnt1, merr1, 1, bit_vote
                    )
                    s1_en = int((self.pair_last == 0) or (ph2 == 1))
                    s2_en = int((self.pair_last == 0) and (space_2t_vote == 1))
                    ph3, prev3, bits3, cnt3, merr3 = _rc5_feed_half(
                        ph2, prev2, bits2, cnt2, merr2, 0, s1_en
                    )
                    ph4, prev4, bits4, cnt4, merr4 = _rc5_feed_half(
                        ph3, prev3, bits3, cnt3, merr3, 0, s2_en
                    )
                    next_rc5_ph = ph4
                    next_rc5_prev = prev4
                    next_shift_bits = bits4
                    next_bit_cnt = cnt4
                    next_rc5_merr = merr4

            # End-of-burst frame completion & integrity verification
            if self.pair_last:
                fin_proto = next_locked_proto
                fin_bits = next_shift_bits
                fin_cnt = next_bit_cnt
                fin_ood = next_ood_seen

                b0 = fin_bits & 0xFF
                b1 = (fin_bits >> 8) & 0xFF
                b2 = (fin_bits >> 16) & 0xFF
                b3 = (fin_bits >> 24) & 0xFF

                if fin_proto == IR_PROTO_NEC:
                    chk = True if self.bad_checksum else (((b0 ^ b1) == 0xFF) and ((b2 ^ b3) == 0xFF))
                    ok = int((fin_cnt == 32) and (fin_ood == 0) and chk)
                    addr_out = b0
                    cmd_out = b2
                elif fin_proto == IR_PROTO_SAMSUNG32:
                    chk = True if self.bad_checksum else ((b0 == b1) and ((b2 ^ b3) == 0xFF))
                    ok = int((fin_cnt == 32) and (fin_ood == 0) and chk)
                    addr_out = b0
                    cmd_out = b2
                elif fin_proto == IR_PROTO_SONY_SIRC12:
                    ok = int((fin_cnt == 12) and (fin_ood == 0))
                    cmd_out = fin_bits & 0x7F
                    addr_out = (fin_bits >> 7) & 0x1F
                elif fin_proto == IR_PROTO_RC5:
                    s12_ok = ((fin_bits >> 12) & 0x3) == 0x3
                    ok = int(
                        (fin_cnt == 14)
                        and (fin_ood == 0)
                        and (next_rc5_merr == 0)
                        and (next_rc5_ph == 0)
                        and s12_ok
                    )
                    addr_out = (fin_bits >> 6) & 0x1F
                    cmd_out = fin_bits & 0x3F
                else:
                    ok = 0
                    addr_out = 0
                    cmd_out = 0

                next_rx_proto = fin_proto
                next_rx_addr = addr_out
                next_rx_cmd = cmd_out
                next_rx_bits = fin_bits
                next_rx_bit_count = fin_cnt
                next_integrity_ok = ok
                next_rx_button = _hardware_button_lut(fin_proto, addr_out, cmd_out) if ok else BTN_NONE
                next_frame_valid = ok
                if fin_proto == IR_PROTO_RAW_CLONE:
                    next_ood_alert = 1

        # --- Stage 2: 3-Tap Majority Shift Register & Mark/Space Run-Length Capture ---
        self.rx_tap2 = self.rx_tap1
        self.rx_tap1 = self.rx_tap0
        self.rx_tap0 = int(ir_rx_n) & 1

        clone_fire_start = (
            (not self.clone_active)
            and bool(int(clone_fire))
            and bool(self.clone_ready)
            and (self.clone_len > 0)
        )

        if self.cap_state == CAP_IDLE:
            if maj == 0:
                next_cap_state = CAP_MARK
                next_cur_mark = 1
                next_cur_space = 0
                next_pair_count = 0
                next_locked_proto = IR_PROTO_NONE
                next_ood_alert = 0
                if int(clone_arm) and (not self.clone_active) and (not clone_fire_start):
                    next_clone_recording = 1
                    next_clone_ready = 0
                    next_clone_len = 0
                else:
                    next_clone_recording = 0
        elif self.cap_state == CAP_MARK:
            if maj == 0:
                next_cur_mark = self.cur_mark + 1 if self.cur_mark < SAT_TICKS else SAT_TICKS
            else:
                next_cap_state = CAP_SPACE
                next_cur_space = 1
        elif self.cap_state == CAP_SPACE:
            if maj == 1:
                if (self.cur_space + 1) >= TIMEOUT_TICKS:
                    # End-of-burst framing timeout at 450 ticks (7.2 ms)
                    done_space = TIMEOUT_TICKS
                    next_pair_strobe = 1
                    next_pair_last = 1
                    next_pair_idx = self.pair_count
                    next_mark_ticks = self.cur_mark
                    next_space_ticks = done_space
                    if self.pair_count == 0:
                        next_leader_mark = self.cur_mark
                        next_leader_space = done_space
                    if self.clone_recording and self.pair_count < self.clone_slots:
                        clone_write_slot = self.pair_count
                        clone_write_mark = self.cur_mark
                        clone_write_space = done_space
                        next_clone_len = self.pair_count + 1
                    if self.clone_recording:
                        next_clone_ready = 1
                        next_clone_recording = 0
                    next_cap_state = CAP_IDLE
                    next_cur_mark = 0
                    next_cur_space = 0
                else:
                    next_cur_space = self.cur_space + 1
            else:
                # Falling edge `1 -> 0`: current (mark, space) pair completed; next mark starts!
                is_max_slot = self.pair_count >= (self.clone_slots - 1)
                next_pair_strobe = 1
                next_pair_last = 1 if is_max_slot else 0
                next_pair_idx = self.pair_count
                next_mark_ticks = self.cur_mark
                next_space_ticks = self.cur_space
                if self.pair_count == 0:
                    next_leader_mark = self.cur_mark
                    next_leader_space = self.cur_space
                if self.clone_recording and self.pair_count < self.clone_slots:
                    clone_write_slot = self.pair_count
                    clone_write_mark = self.cur_mark
                    clone_write_space = self.cur_space
                    next_clone_len = self.pair_count + 1
                if is_max_slot:
                    if self.clone_recording:
                        next_clone_ready = 1
                        next_clone_recording = 0
                    next_cap_state = CAP_OVERFLOW
                    next_cur_mark = 0
                    next_cur_space = 0
                else:
                    next_cap_state = CAP_MARK
                    next_cur_mark = 1
                    next_cur_space = 0
                    next_pair_count = self.pair_count + 1
        elif self.cap_state == CAP_OVERFLOW:
            if maj == 1:
                if (self.cur_space + 1) >= TIMEOUT_TICKS:
                    next_cap_state = CAP_IDLE
                    next_cur_mark = 0
                    next_cur_space = 0
                else:
                    next_cur_space = self.cur_space + 1
            else:
                next_cur_space = 0

        # --- Stage 3: Hardware Instant-Clone Replay State Machine ---
        next_clone_active = self.clone_active
        next_rep_phase = self.rep_phase
        next_rep_idx = self.rep_idx
        next_rep_rem = self.rep_rem
        next_carrier_tog = self.carrier_tog
        next_clone_done = 0

        if not self.clone_active:
            if int(clone_fire) and self.clone_ready and self.clone_len > 0:
                next_clone_active = 1
                next_rep_phase = 0
                next_rep_idx = 0
                next_rep_rem = self.clone_mark_mem[0]
                next_carrier_tog = 1
        else:
            if self.rep_phase == 0:
                # Replaying MARK ticks
                if self.rep_rem > 1:
                    next_rep_rem = self.rep_rem - 1
                    next_carrier_tog = 1 - self.carrier_tog
                else:
                    next_rep_phase = 1
                    next_rep_rem = self.clone_space_mem[self.rep_idx]
                    next_carrier_tog = 0
            else:
                # Replaying SPACE ticks
                if self.rep_rem > 1:
                    next_rep_rem = self.rep_rem - 1
                else:
                    step_margin = 2 if (self.clone_drop_last and self.clone_len > 1) else 1
                    if (self.rep_idx + step_margin) < self.clone_len:
                        nxt_i = self.rep_idx + 1
                        next_rep_idx = nxt_i
                        next_rep_phase = 0
                        next_rep_rem = self.clone_mark_mem[nxt_i]
                        next_carrier_tog = 1
                    else:
                        next_clone_active = 0
                        next_rep_phase = 0
                        next_rep_idx = 0
                        next_rep_rem = 0
                        next_carrier_tog = 0
                        next_clone_done = 1

        # Commit NBA register updates
        self.cap_state = next_cap_state
        self.cur_mark = next_cur_mark
        self.cur_space = next_cur_space
        self.pair_count = next_pair_count

        self.pair_strobe = next_pair_strobe
        self.pair_last = next_pair_last
        self.pair_idx = next_pair_idx
        self.mark_ticks = next_mark_ticks
        self.space_ticks = next_space_ticks
        self.leader_mark = next_leader_mark
        self.leader_space = next_leader_space

        self.locked_proto = next_locked_proto
        self.shift_bits = next_shift_bits
        self.bit_cnt = next_bit_cnt
        self.rc5_half_phase = next_rc5_ph
        self.rc5_prev_half = next_rc5_prev
        self.rc5_manch_err = next_rc5_merr
        self.ood_seen = next_ood_seen

        self.rx_proto = next_rx_proto
        self.rx_addr = next_rx_addr
        self.rx_cmd = next_rx_cmd
        self.rx_button = next_rx_button
        self.rx_bits = next_rx_bits
        self.rx_bit_count = next_rx_bit_count
        self.integrity_ok = next_integrity_ok
        self.frame_valid = next_frame_valid
        self.ood_alert = next_ood_alert

        self.clone_recording = next_clone_recording
        self.clone_len = next_clone_len
        self.clone_ready = next_clone_ready
        if clone_write_slot >= 0:
            self.clone_mark_mem[clone_write_slot] = clone_write_mark
            self.clone_space_mem[clone_write_slot] = clone_write_space

        self.clone_active = next_clone_active
        self.rep_phase = next_rep_phase
        self.rep_idx = next_rep_idx
        self.rep_rem = next_rep_rem
        self.carrier_tog = next_carrier_tog
        self.clone_done = next_clone_done


def simulate_ir_stream(
    ir_rx_n_stream: Sequence[int],
    *,
    core_fn: Callable[[Mapping[str, int], int, int], IrDecision] = classical_ir_core_decide,
    resets: Sequence[int] | None = None,
    valids: Sequence[int] | None = None,
    clone_arms: Sequence[int] | None = None,
    clone_fires: Sequence[int] | None = None,
    clone_slots: int = MAX_CLONE_PAIRS,
    no_glitch_filter: bool = False,
    bad_checksum: bool = False,
    clone_drop_last: bool = False,
    only_events: bool = False,
) -> list[dict[str, int]]:
    """Simulate a `62.5 kHz` `ir_rx_n` tick stream cycle-accurately matching `tb_ir_cloner.sv`."""
    n = len(ir_rx_n_stream)
    if resets is not None and len(resets) != n:
        raise ValueError(f"resets length ({len(resets)}) != stream length ({n})")
    if valids is not None and len(valids) != n:
        raise ValueError(f"valids length ({len(valids)}) != stream length ({n})")
    if clone_arms is not None and len(clone_arms) != n:
        raise ValueError(f"clone_arms length ({len(clone_arms)}) != stream length ({n})")
    if clone_fires is not None and len(clone_fires) != n:
        raise ValueError(f"clone_fires length ({len(clone_fires)}) != stream length ({n})")

    state = IrClonerState(
        clone_slots=clone_slots,
        no_glitch_filter=no_glitch_filter,
        bad_checksum=bad_checksum,
        clone_drop_last=clone_drop_last,
    )
    trace: list[dict[str, int]] = []
    for cyc, rx_val in enumerate(ir_rx_n_stream):
        r = 0 if resets is None else (1 if int(resets[cyc]) else 0)
        v = 1 if valids is None else (1 if int(valids[cyc]) else 0)
        arm = 0 if clone_arms is None else (1 if int(clone_arms[cyc]) else 0)
        fire = 0 if clone_fires is None else (1 if int(clone_fires[cyc]) else 0)
        rx_bit = 1 if int(rx_val) else 0

        state.step(
            rst=r,
            valid=v,
            ir_rx_n=rx_bit,
            clone_arm=arm,
            clone_fire=fire,
            core_fn=core_fn,
        )
        if only_events and not (state.pair_strobe or state.frame_valid or state.clone_done):
            continue
        outs = state.outputs(core_fn)
        trace.append({
            "cycle": cyc,
            "rst": r,
            "valid": v,
            "ir_rx_n": rx_bit,
            "clone_arm": arm,
            "clone_fire": fire,
            **outs,
        })
    return trace


def _oracle_pair_labels_for_episode(
    ep_meta: Mapping[str, Any],
    pair_events: Sequence[Mapping[str, int]],
) -> list[dict[str, int]]:
    """Derive exact ground-truth `(true_proto, true_bit, true_space_2t, true_ood, is_demod)` per pair."""
    proto = int(ep_meta["proto"])
    addr = int(ep_meta["addr"])
    cmd = int(ep_meta["cmd"])
    is_ood_ep = bool(ep_meta["is_ood_episode"])

    labels: list[dict[str, int]] = []
    if is_ood_ep:
        for idx, _ in enumerate(pair_events):
            labels.append({
                "true_proto": proto if idx == 0 else IR_PROTO_RAW_CLONE,
                "true_bit": 0,
                "true_space_2t": 0,
                "true_ood": int(proto == IR_PROTO_RAW_CLONE) if idx == 0 else 1,
                "is_first_pair": int(idx == 0),
                "is_demod_pair": 0,
            })
        return labels

    if proto in (IR_PROTO_NEC, IR_PROTO_SAMSUNG32):
        a1 = ((~addr) & 0xFF) if proto == IR_PROTO_NEC else (addr & 0xFF)
        c1 = (~cmd) & 0xFF
        byte_seq = (addr & 0xFF, a1, cmd & 0xFF, c1)
        data_bits: list[int] = []
        for bv in byte_seq:
            for bp in range(8):
                data_bits.append((bv >> bp) & 1)
        for idx, _ in enumerate(pair_events):
            if idx == 0:
                labels.append({
                    "true_proto": proto,
                    "true_bit": 0,
                    "true_space_2t": 0,
                    "true_ood": 0,
                    "is_first_pair": 1,
                    "is_demod_pair": 0,
                })
            elif 1 <= idx <= len(data_bits):
                labels.append({
                    "true_proto": proto,
                    "true_bit": data_bits[idx - 1],
                    "true_space_2t": 0,
                    "true_ood": 0,
                    "is_first_pair": 0,
                    "is_demod_pair": 1,
                })
            else:
                # Trailing stop pulse
                labels.append({
                    "true_proto": proto,
                    "true_bit": 0,
                    "true_space_2t": 0,
                    "true_ood": 0,
                    "is_first_pair": 0,
                    "is_demod_pair": 0,
                })
        return labels

    if proto == IR_PROTO_SONY_SIRC12:
        word12 = ((addr & 0x1F) << 7) | (cmd & 0x7F)
        for idx, _ in enumerate(pair_events):
            if idx == 0:
                labels.append({
                    "true_proto": proto,
                    "true_bit": 0,
                    "true_space_2t": 0,
                    "true_ood": 0,
                    "is_first_pair": 1,
                    "is_demod_pair": 0,
                })
            else:
                bit_pos = min(11, idx - 1)
                labels.append({
                    "true_proto": proto,
                    "true_bit": (word12 >> bit_pos) & 1,
                    "true_space_2t": 0,
                    "true_ood": 0,
                    "is_first_pair": 0,
                    "is_demod_pair": 1,
                })
        return labels

    if proto == IR_PROTO_RC5:
        # In RC-5, every pair's mark_2t and space_2t follows the normalized drift/sunlight identity
        for idx, ev in enumerate(pair_events):
            is_last = int(ev["space_ticks"] >= TIMEOUT_TICKS)
            labels.append({
                "true_proto": proto,
                "true_bit": int(ev["f7_norm_pw_margin"] > 0),
                "true_space_2t": 0 if is_last else int(ev["f6_norm_pd_margin"] > 0),
                "true_ood": 0,
                "is_first_pair": int(idx == 0),
                "is_demod_pair": 1,
            })
        return labels

    raise ValueError(f"Unsupported standard protocol {proto}")


def collect_burst_training_rows(ep_meta: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Step hardware capture state over `ep_meta['ir_rx_n']` and extract pair-strobe training rows."""
    true_proto = int(ep_meta["proto"])
    is_ood_ep = bool(ep_meta["is_ood_episode"])

    def oracle_lock_core(w: Mapping[str, int], locked_proto: int, is_first_pair: int) -> IrDecision:
        p = true_proto if not is_ood_ep else int(ep_meta["proto"])
        is_ldr = int(p in (IR_PROTO_NEC, IR_PROTO_SAMSUNG32, IR_PROTO_SONY_SIRC12, IR_PROTO_RC5))
        return IrDecision(
            proto_vote=p,
            bit_vote=0,
            space_2t_vote=0,
            is_leader_vote=is_ldr,
            ood_vote=int(is_ood_ep),
            cmp_mask=0,
        )

    trace = simulate_ir_stream(ep_meta["ir_rx_n"], core_fn=oracle_lock_core, only_events=True)
    pair_events = [row for row in trace if row["pair_strobe"] == 1]
    oracle_labels = _oracle_pair_labels_for_episode(ep_meta, pair_events)

    rows: list[dict[str, Any]] = []
    for ev, lbl in zip(pair_events, oracle_labels):
        is_last = int(ev["space_ticks"] >= TIMEOUT_TICKS)
        rows.append({
            "split": str(ep_meta["split"]),
            "group_id": str(ep_meta["group_id"]),
            "remote_name": str(ep_meta["remote_name"]),
            "locked_proto": IR_PROTO_NONE if lbl["is_first_pair"] else true_proto,
            "is_first_pair": lbl["is_first_pair"],
            "is_demod_pair": lbl["is_demod_pair"],
            "is_last_pair": is_last,
            "true_proto": lbl["true_proto"],
            "true_bit": lbl["true_bit"],
            "true_space_2t": lbl["true_space_2t"],
            "true_ood": lbl["true_ood"],
            "features": {name: int(ev[name]) for name in IR_FEATURE_NAMES},
        })
    return rows


def _load_workshop_xray_readonly(workshop_dir: Path = DEFAULT_WORKSHOP_DIR) -> Any:
    """Import `workshop.ast_xray` strictly read-only, falling back to built-in stdlib xray when standalone."""
    if not isinstance(workshop_dir, (str, Path)):
        raise TypeError(f"workshop_dir must be a Path or str, got {type(workshop_dir).__name__}")
    from compiler.workshop_bridge import _load_workshop_readonly

    _, ws_xray, _, _ = _load_workshop_readonly(Path(workshop_dir))
    return ws_xray


def xray_ir_classical_baseline(workshop_dir: Path = DEFAULT_WORKSHOP_DIR) -> dict[str, Any]:
    """Prove `ir_classical_core.sv` has 0 dead branches & 100% totality via Specialist Workshop `ast_xray`."""
    ws_xray = _load_workshop_xray_readonly(workshop_dir)

    proto_rep = ws_xray.xray_policy_function(
        classical_ir_proto_scalar_policy,
        action_order=CLASSICAL_IR_PROTO_ACTIONS,
        repair=False,
    )
    slicer_rep = ws_xray.xray_policy_function(
        classical_ir_slicer_scalar_policy,
        action_order=CLASSICAL_IR_SLICER_ACTIONS,
        repair=False,
    )
    ood_rep = ws_xray.xray_policy_function(
        classical_ir_data_ood_scalar_policy,
        action_order=CLASSICAL_IR_OOD_ACTIONS,
        repair=False,
    )

    for label, rep in (
        ("ir_proto", proto_rep),
        ("ir_slicer", slicer_rep),
        ("ir_data_ood", ood_rep),
    ):
        cert = rep.initial_certificate
        if not cert.totality_ok:
            raise AssertionError(f"Classical {label} totality check failed: {cert.to_dict()}")
        if rep.dead_branch_lines != ():
            raise AssertionError(f"Classical {label} has dead branch lines: {rep.dead_branch_lines}")
        if rep.unharvested_conditions != ():
            raise AssertionError(
                f"Classical {label} has unharvested conditions: {rep.unharvested_conditions}"
            )

    # Cross-check scalar policy lattice against `classical_ir_core_decide`
    parity_checked = 0
    for cell in proto_rep.cell_space:
        w_probe = {
            "f0_mark": int(cell["f0_mark"]),
            "f1_space": int(cell["f1_space"]),
            "f2_pair_sum": int(cell["f0_mark"]) + int(cell["f1_space"]),
            "f3_mark_minus_space": int(cell["f0_mark"]) - int(cell["f1_space"]),
            "f4_leader_mark": int(cell["f0_mark"]),
            "f5_leader_space": int(cell["f1_space"]),
            "f6_norm_pd_margin": 0,
            "f7_norm_pw_margin": 0,
        }
        got_dec = classical_ir_core_decide(w_probe, locked_proto=IR_PROTO_NONE, is_first_pair=1)
        exp_proto_name = classical_ir_proto_scalar_policy(
            int(cell["f0_mark"]), int(cell["f1_space"])
        )
        if IR_PROTO_NAMES[got_dec.proto_vote] != exp_proto_name:
            raise AssertionError(
                f"Scalar proto policy {exp_proto_name} != classical_ir_core_decide "
                f"{IR_PROTO_NAMES[got_dec.proto_vote]} on {cell}"
            )
        parity_checked += 1

    for cell in slicer_rep.cell_space:
        ap = int(cell["active_proto"])
        if 0 <= ap <= 5:
            w_probe = {
                "f0_mark": int(cell["f0_mark"]),
                "f1_space": int(cell["f1_space"]),
                "f2_pair_sum": 0,
                "f3_mark_minus_space": 0,
                "f4_leader_mark": 0,
                "f5_leader_space": 0,
                "f6_norm_pd_margin": 0,
                "f7_norm_pw_margin": 0,
            }
            got_dec = classical_ir_core_decide(w_probe, locked_proto=ap, is_first_pair=0)
            if ap == IR_PROTO_NONE:
                continue
            exp_slice = classical_ir_slicer_scalar_policy(
                ap, int(cell["f0_mark"]), int(cell["f1_space"])
            )
            got_slice = f"SLICE_{got_dec.bit_vote}{got_dec.space_2t_vote}"
            if got_slice != exp_slice:
                raise AssertionError(f"Scalar slicer {exp_slice} != {got_slice} on {cell}")
            parity_checked += 1

    total_cells = (
        int(proto_rep.initial_certificate.cells_checked)
        + int(slicer_rep.initial_certificate.cells_checked)
        + int(ood_rep.initial_certificate.cells_checked)
    )
    combined_sha = hashlib.sha256(
        (
            f"{proto_rep.initial_certificate.table_sha256}:"
            f"{slicer_rep.initial_certificate.table_sha256}:"
            f"{ood_rep.initial_certificate.table_sha256}"
        ).encode("utf-8")
    ).hexdigest()

    return {
        "verified": True,
        "totality_ok": True,
        "dead_branch_lines": [],
        "unharvested_conditions": [],
        "cells_checked": total_cells,
        "parity_cells_verified": parity_checked,
        "table_sha256": combined_sha,
        "proto_action_order": list(IR_PROTO_BY_NAME.keys()),
    }
