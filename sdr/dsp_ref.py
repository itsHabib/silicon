"""Bit-Exact Zero-Multiplier Integer DSP & Packet FSM Hardware Reference (sdr/dsp_ref.py).

Every arithmetic step here uses exact two's-complement bit widths, arithmetic floor right-shifts
(matching SystemVerilog `$signed(...) >>> k`), and zero multipliers. `rtl_m2/` MUST match this
reference with 0 mismatches across every clock cycle for WIDTH in {10, 6, 4}.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .protocol import (
    CRC8_POLY,
    MOD_BPSK,
    MOD_FSK2,
    MOD_IDLE,
    MOD_OOK_MANCH,
    MOD_OOK_PWM,
    MOD_QPSK,
    SYNC_BYTE,
)

# 6-stage vectoring CORDIC arctan table in 8-bit brads (256 brads = 2*pi):
# round(atan(2^-k) * 128 / pi) for k = 0..5 -> (32, 19, 10, 5, 3, 1)
CORDIC_ATAN_TAB: tuple[int, ...] = (32, 19, 10, 5, 3, 1)

FEATURE_NAMES: tuple[str, ...] = (
    "f0_env",
    "f1_env_rel",
    "f2_manch_delta",
    "f3_env_mad",
    "f4_dphi_rel",
    "f5_dphi_mad",
    "f6_psk_cos",
    "f7_psk_sin",
)

# FSM states (3-bit hardware register fsm_state[2:0])
FSM_IDLE = 0
FSM_PREAMBLE = 1
FSM_SYNC = 2
FSM_PAYLOAD = 3
FSM_CRC = 4
FSM_VERIFY = 5
FSM_DONE = 6

FSM_STATE_NAMES: dict[int, str] = {
    FSM_IDLE: "IDLE",
    FSM_PREAMBLE: "PREAMBLE",
    FSM_SYNC: "SYNC",
    FSM_PAYLOAD: "PAYLOAD",
    FSM_CRC: "CRC",
    FSM_VERIFY: "VERIFY",
    FSM_DONE: "DONE",
}


def wrap_signed(val: int, bits: int) -> int:
    """Exact two's-complement wrap to `signed [bits-1:0]`."""
    mask = (1 << bits) - 1
    half = 1 << (bits - 1)
    u = int(val) & mask
    return u - (1 << bits) if u >= half else u


def clamp_signed(val: int, bits: int) -> int:
    """Saturate integer into `signed [bits-1:0]`."""
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    return max(lo, min(hi, int(val)))


def clamp_unsigned(val: int, bits: int) -> int:
    """Saturate integer into `[bits-1:0]`."""
    return max(0, min((1 << bits) - 1, int(val)))


def abs8(val_s8: int) -> int:
    """Exact 8-bit signed magnitude (`-128` -> `128`, fits in 9-bit unsigned `[8:0]`)."""
    v = wrap_signed(val_s8, 8)
    return -v if v < 0 else v


def quantize_iq_sample(val_float: float, width: int) -> tuple[int, bool]:
    """Quantize continuous baseband I or Q in [-1.0, +1.0) to `signed [width-1:0]`."""
    scale = (1 << (width - 1)) - 1
    scaled = float(val_float) * scale
    mag = int(abs(scaled) + 0.5)
    rounded = -mag if scaled < 0 else mag
    lo = -(1 << (width - 1))
    hi = (1 << (width - 1)) - 1
    code = max(lo, min(hi, rounded))
    return code, code != rounded


def cordic_vectoring(i_in: int, q_in: int, width: int) -> tuple[int, int]:
    """Combinational multiplierless 6-stage vectoring CORDIC matching `cordic_vec.sv`."""
    cw = width + 3
    xi = wrap_signed(i_in, width)
    yi = wrap_signed(q_in, width)

    if xi == 0 and yi == 0:
        return 0, 0

    if xi >= 0:
        x = wrap_signed(xi, cw)
        y = wrap_signed(yi, cw)
        z = 0
    elif yi >= 0:
        x = wrap_signed(yi, cw)
        y = wrap_signed(-xi, cw)
        z = 64
    else:
        x = wrap_signed(-yi, cw)
        y = wrap_signed(xi, cw)
        z = -64

    for k, atan_k in enumerate(CORDIC_ATAN_TAB):
        dx = y >> k
        dy = x >> k
        if y < 0:
            x = wrap_signed(x - dx, cw)
            y = wrap_signed(y + dy, cw)
            z = wrap_signed(z - atan_k, 8)
        else:
            x = wrap_signed(x + dx, cw)
            y = wrap_signed(y - dy, cw)
            z = wrap_signed(z + atan_k, 8)

    x_pos = x if x > 0 else 0
    env_scaled = (x_pos >> 1) + (x_pos >> 3)
    env_w = clamp_unsigned(env_scaled, width)

    if width <= 4:
        phi_w = wrap_signed(z & 0xFC, 8)
    elif width <= 6:
        phi_w = wrap_signed(z & 0xFE, 8)
    else:
        phi_w = wrap_signed(z, 8)
    return env_w, phi_w


@dataclass
class DspState:
    """Cycle-accurate registers of `dsp_frontend.sv`."""

    width: int = 10
    have_prev: int = 0
    act_hist: list[int] = field(default_factory=lambda: [0] * 4)    # 1-bit L1 squelch history
    env_hist: list[int] = field(default_factory=lambda: [0] * 16)   # unsigned [W-1:0]
    phi_hist: list[int] = field(default_factory=lambda: [0] * 17)   # signed [7:0]
    dphi_hist: list[int] = field(default_factory=lambda: [0] * 16)  # signed [7:0]
    env_avg_q3: int = 0    # signed [13:0] (8 * env_avg on 10-bit scale)
    env_mad_q3: int = 0    # signed [13:0] (8 * env_mad on 10-bit scale)
    cfo_q4: int = 0        # signed [11:0] (16 * mean_dphi_1)
    dphi_mad_q3: int = 0   # signed [13:0] (8 * mean_|dphi_1 - cfo|)

    def reset(self) -> None:
        self.have_prev = 0
        self.act_hist = [0] * 4
        self.env_hist = [0] * 16
        self.phi_hist = [0] * 17
        self.dphi_hist = [0] * 16
        self.env_avg_q3 = 0
        self.env_mad_q3 = 0
        self.cfo_q4 = 0
        self.dphi_mad_q3 = 0

    def outputs(self) -> dict[str, int]:
        """Combinational wires derived purely from registered state (matches Verilog wire assigns)."""
        shift = 10 - self.width
        env10_0 = self.env_hist[0] << shift
        env10_1 = self.env_hist[1] << shift
        env10_2 = self.env_hist[2] << shift
        env10_3 = self.env_hist[3] << shift
        act_cnt4 = self.act_hist[0] + self.act_hist[1] + self.act_hist[2] + self.act_hist[3]
        env_mean4 = (env10_0 + env10_1 + env10_2 + env10_3) >> 2
        env_onset = env_mean4 if act_cnt4 >= 3 else 0

        sum8_late = sum(self.env_hist[0:8]) << shift
        sum8_early = sum(self.env_hist[8:16]) << shift
        sum16 = sum8_early + sum8_late

        f0_env = wrap_signed(sum16 >> 4, 14)
        env_avg = self.env_avg_q3 >> 3
        f1_env_rel = wrap_signed(f0_env - env_avg, 14)
        f2_manch_delta = wrap_signed((sum8_early - sum8_late) >> 3, 14)
        f3_env_mad = wrap_signed(self.env_mad_q3 >> 3, 14)

        raw_dphi_sum16 = wrap_signed(sum(self.dphi_hist), 14)
        f4_dphi_rel = wrap_signed(raw_dphi_sum16 - self.cfo_q4, 14)
        f5_dphi_mad = wrap_signed(self.dphi_mad_q3, 14)

        raw_dphi_16 = wrap_signed(self.phi_hist[0] - self.phi_hist[16], 8)
        cfo_sym8 = wrap_signed(self.cfo_q4, 8)
        dphi_sym_rel = wrap_signed(raw_dphi_16 - cfo_sym8, 8)

        f6_psk_cos = wrap_signed((64 - abs8(dphi_sym_rel)) << 2, 14)
        f7_psk_sin = wrap_signed((64 - abs8(wrap_signed(dphi_sym_rel - 64, 8))) << 2, 14)

        raw_psk_cos = wrap_signed((64 - abs8(raw_dphi_16)) << 2, 14)
        raw_psk_sin = wrap_signed((64 - abs8(wrap_signed(raw_dphi_16 - 64, 8))) << 2, 14)

        dphi_0_abs = abs8(self.dphi_hist[0])
        inst_spike = int((env10_0 >= 490 and dphi_0_abs > 80) or (f5_dphi_mad > 430 and f0_env > 140))

        env_edge = ((env10_0 - env10_1) >= 140) or (((env10_1 - env10_0) >= 140) and (f2_manch_delta < -80))
        dphi_edge = (
            env10_0 >= 180
            and env10_1 >= 180
            and ((self.dphi_hist[0] >= 0) != (self.dphi_hist[1] >= 0))
            and abs8(self.dphi_hist[0] - self.dphi_hist[1]) >= 28
        )
        edge_pulse = int(env_edge or dphi_edge)

        return {
            "env10": env10_0,
            "env_onset": env_onset,
            "phi8": self.phi_hist[0],
            "dphi1": self.dphi_hist[0],
            "cfo_q4": self.cfo_q4,
            "f0_env": f0_env,
            "f1_env_rel": f1_env_rel,
            "f2_manch_delta": f2_manch_delta,
            "f3_env_mad": f3_env_mad,
            "f4_dphi_rel": f4_dphi_rel,
            "f5_dphi_mad": f5_dphi_mad,
            "f6_psk_cos": f6_psk_cos,
            "f7_psk_sin": f7_psk_sin,
            "raw_dphi_sum16": raw_dphi_sum16,
            "raw_psk_cos": raw_psk_cos,
            "raw_psk_sin": raw_psk_sin,
            "inst_spike": inst_spike,
            "edge_pulse": edge_pulse,
        }

    def step(self, rst: int, valid: int, i_in: int, q_in: int, freeze_trackers: int, carrier_active: int) -> None:
        """Update DSP front-end registers on `posedge clk`."""
        if rst:
            self.reset()
            return
        if not valid:
            return

        env_w, phi_w = cordic_vectoring(i_in, q_in, self.width)
        dphi_1 = wrap_signed(phi_w - self.phi_hist[0], 8) if self.have_prev else 0
        shift = 10 - self.width
        env10_new = env_w << shift
        l1_mag10 = (abs(wrap_signed(i_in, self.width)) + abs(wrap_signed(q_in, self.width))) << shift
        act_new = int(l1_mag10 >= 192)

        self.have_prev = 1
        self.act_hist = [act_new] + self.act_hist[:3]
        self.env_hist = [env_w] + self.env_hist[:15]
        self.phi_hist = [phi_w] + self.phi_hist[:16]
        self.dphi_hist = [dphi_1] + self.dphi_hist[:15]

        dphi_clamped = max(-64, min(63, dphi_1))
        e10_1 = self.env_hist[1] << shift
        e10_2 = self.env_hist[2] << shift
        e10_3 = self.env_hist[3] << shift
        act_new_cnt4 = self.act_hist[0] + self.act_hist[1] + self.act_hist[2] + self.act_hist[3]
        onset_now = (
            act_new_cnt4 >= 3
            and (((env10_new + e10_1 + e10_2 + e10_3) >> 2) > 135)
        )

        if (carrier_active or onset_now) and not freeze_trackers:
            self.env_avg_q3 = wrap_signed(
                self.env_avg_q3 + (((env10_new << 3) - self.env_avg_q3) >> 4), 14
            )
            self.cfo_q4 = clamp_signed(
                self.cfo_q4 + (((dphi_clamped << 4) - self.cfo_q4) >> 4), 12
            )

        if carrier_active or onset_now:
            env_diff = abs(env10_new - (self.env_avg_q3 >> 3))
            self.env_mad_q3 = wrap_signed(
                self.env_mad_q3 + (((env_diff << 3) - self.env_mad_q3) >> 4), 14
            )
            cfo_est = self.cfo_q4 >> 4
            dphi_diff = min(127, abs(dphi_1 - cfo_est))
            self.dphi_mad_q3 = wrap_signed(
                self.dphi_mad_q3 + (((dphi_diff << 3) - self.dphi_mad_q3) >> 4), 14
            )
        else:
            self.env_avg_q3 = wrap_signed(self.env_avg_q3 - (self.env_avg_q3 >> 3), 14)
            self.env_mad_q3 = wrap_signed(self.env_mad_q3 - (self.env_mad_q3 >> 3), 14)
            self.cfo_q4 = clamp_signed(self.cfo_q4 - (self.cfo_q4 >> 3), 12)
            self.dphi_mad_q3 = wrap_signed(self.dphi_mad_q3 - (self.dphi_mad_q3 >> 3), 14)


@dataclass
class CoreDecision:
    """Combinational output bus of any decision core (`classical`, `gbdt`, `logicnet`)."""

    mod_vote: int       # 0..5 (MOD_IDLE .. MOD_QPSK)
    bit_b1: int         # primary bit for `active_mod` (1-bit mods: bit; QPSK: MSB b_hi)
    bit_b0: int         # secondary bit for `active_mod` (QPSK: LSB b_lo; 0 for 1-bit mods)
    ood_vote: int       # 1 if out-of-domain / jammer anomaly detected
    cmp_mask: int = 0   # bit-vector of active hardware comparators / LUT hidden neurons


def classical_core_decide(w: dict[str, int], locked_mod: int = MOD_IDLE) -> CoreDecision:
    """Hand-tuned fixed-threshold baseline core (uncompensated for CFO / multipath pedestal).

    Subject to Specialist Workshop Symbolic AST X-Ray (`workshop.ast_xray`).
    """
    f0 = w["f0_env"]
    f1 = w["f1_env_rel"]
    f2 = w["f2_manch_delta"]
    f3 = w["f3_env_mad"]
    f5 = w["f5_dphi_mad"]
    raw_df = w["raw_dphi_sum16"]
    raw_cos = w["raw_psk_cos"]
    raw_sin = w["raw_psk_sin"]

    # Combinational comparator bank
    c0 = int(f0 <= 70)                         # squelch gate
    c1 = int(f3 <= 78)                         # constant-envelope (FSK/PSK) vs OOK
    c2 = int((abs(f2) - (abs(f1) << 1)) <= 80) # OOK_PWM (high |f1|, mod |f2|) vs OOK_MANCH (high |f2|, ~0 |f1|)
    c3 = int(f5 <= 145)                        # PSK vs 2-FSK frequency deviation
    c4 = int(abs(raw_sin) <= 56)               # DBPSK vs pi/4-DQPSK quadrature component
    c5 = int(f0 <= 185)                        # fixed uncompensated OOK-PWM threshold (breaks under multipath pedestal!)
    c6 = int(f2 <= 0)                          # G.E. Thomas Manchester polarity (f2 > 0 -> 1, f2 <= 0 -> 0)
    c7 = int(raw_df <= 0)                      # fixed zero-centered 2-FSK discriminator (breaks under CFO!)
    c8 = int(raw_cos <= 0)                     # fixed uncompensated DBPSK cosine sign (breaks under CFO!)
    c9 = int(raw_sin <= 0)                     # fixed uncompensated DQPSK sine sign (breaks under CFO!)
    mask = (
        c0 | (c1 << 1) | (c2 << 2) | (c3 << 3) | (c4 << 4)
        | (c5 << 5) | (c6 << 6) | (c7 << 7) | (c8 << 8) | (c9 << 9)
    )

    ood = int(f5 > 430 and f0 > 150)

    if c0:
        mod_vote = MOD_IDLE
    elif not c1:
        mod_vote = MOD_OOK_PWM if c2 else MOD_OOK_MANCH
    else:
        if not c3:
            mod_vote = MOD_FSK2
        else:
            mod_vote = MOD_BPSK if c4 else MOD_QPSK

    active_mod = locked_mod if locked_mod != MOD_IDLE else mod_vote

    if active_mod == MOD_OOK_PWM:
        b1, b0 = int(not c5), 0
    elif active_mod == MOD_OOK_MANCH:
        b1, b0 = int(not c6), 0
    elif active_mod == MOD_FSK2:
        b1, b0 = int(not c7), 0
    elif active_mod == MOD_BPSK:
        b1, b0 = int(c8), 0
    elif active_mod == MOD_QPSK:
        b1 = int(c9)   # sin <= 0 -> b_hi = 1
        b0 = int(c8)   # cos <= 0 -> b_lo = 1
    else:
        b1, b0 = 0, 0

    return CoreDecision(mod_vote=mod_vote, bit_b1=b1, bit_b0=b0, ood_vote=ood, cmp_mask=mask)


@dataclass
class PacketFsmState:
    """Cycle-accurate Mealy/Moore Universal Remote Packet Decoder (`packet_fsm.sv`)."""

    dynamic_timing: bool = False
    glitch_blanking: bool = False

    state: int = FSM_IDLE
    phase_cnt: int = 0          # 4-bit symbol clock phase 0..15 (15 = end-of-symbol strobe)
    preamble_syms: int = 0      # 4-bit symbol count during preamble (0..8)
    sync_timeout: int = 0       # 8-bit sample timeout hunting for 0xD3
    bit_cnt: int = 0            # 5-bit counter for payload (16) and CRC (8)
    locked_mod: int = MOD_IDLE  # latched modulation 1..5
    mod_votes: list[int] = field(default_factory=lambda: [0] * 6)
    shift_reg: int = 0          # 8-bit sliding shift register
    crc_reg: int = 0            # 8-bit hardware LFSR CRC-8 (poly 0x07)
    rx_device: int = 0
    rx_button: int = 0
    rx_crc: int = 0
    crc_ok: int = 0
    frame_valid: int = 0
    ood_streak: int = 0
    ood_alert: int = 0
    drop_hold: int = 0
    prev_b1: int = 0
    prev_b0: int = 0
    nudge_cooldown: int = 0
    pll_err: int = 0            # signed 3-bit [-4..+3] 2nd-order Early-Late CDR loop filter

    def reset(self) -> None:
        self.state = FSM_IDLE
        self.phase_cnt = 0
        self.preamble_syms = 0
        self.sync_timeout = 0
        self.bit_cnt = 0
        self.locked_mod = MOD_IDLE
        self.mod_votes = [0] * 6
        self.shift_reg = 0
        self.crc_reg = 0
        self.rx_device = 0
        self.rx_button = 0
        self.rx_crc = 0
        self.crc_ok = 0
        self.frame_valid = 0
        self.ood_streak = 0
        self.ood_alert = 0
        self.drop_hold = 0
        self.prev_b1 = 0
        self.prev_b0 = 0
        self.nudge_cooldown = 0
        self.pll_err = 0

    @property
    def carrier_active(self) -> int:
        return int(self.state != FSM_IDLE)

    @property
    def freeze_trackers(self) -> int:
        return int(
            self.state in (FSM_SYNC, FSM_PAYLOAD, FSM_CRC, FSM_VERIFY, FSM_DONE)
            or (self.state == FSM_PREAMBLE and self.preamble_syms == 7 and self.phase_cnt == 15)
        )

    @property
    def sym_strobe_pin(self) -> int:
        return int(
            self.state in (FSM_PREAMBLE, FSM_SYNC, FSM_PAYLOAD, FSM_CRC)
            and self.phase_cnt == 15
        )

    def step(self, rst: int, valid: int, w: dict[str, int], core: CoreDecision) -> int:
        """Advance FSM on `posedge clk`. Returns `sym_strobe`."""
        if rst:
            self.reset()
            return 0
        if not valid:
            self.frame_valid = 0
            return 0

        self.frame_valid = 0
        sym_strobe = 0

        ood_warmup_done = (
            self.state not in (FSM_IDLE, FSM_DONE)
            and not (self.state == FSM_PREAMBLE and self.preamble_syms < 3)
            and w["f0_env"] > 140
        )
        raw_ood = int(((core.ood_vote or w["inst_spike"]) and ood_warmup_done))
        if raw_ood:
            self.ood_streak = min(15, self.ood_streak + 1)
        elif self.ood_streak > 0:
            self.ood_streak -= 1
        threshold_ood = 6 if self.glitch_blanking else 3
        if self.ood_streak >= threshold_ood:
            self.ood_alert = 1

        if self.glitch_blanking and w["inst_spike"]:
            use_b1, use_b0 = self.prev_b1, self.prev_b0
        else:
            use_b1, use_b0 = core.bit_b1, core.bit_b0
            self.prev_b1, self.prev_b0 = use_b1, use_b0

        onset_now = int(w["env_onset"] > 135)
        carrier_now = int(w["f0_env"] > 64 or onset_now)

        if self.state == FSM_IDLE:
            if onset_now:
                # 3 active samples have entered env_hist[0..2]; sample 3 enters now -> phase = 3
                self.state = FSM_PREAMBLE
                self.phase_cnt = 3
                self.preamble_syms = 0
                self.mod_votes = [0] * 6
                self.locked_mod = MOD_IDLE
                self.ood_streak = 0
                self.ood_alert = 0
                self.drop_hold = 0
                self.nudge_cooldown = 0
                self.pll_err = 0
            return 0

        if self.state == FSM_DONE:
            if not carrier_now:
                self.drop_hold += 1
                if self.drop_hold >= 8:
                    self.state = FSM_IDLE
                    self.locked_mod = MOD_IDLE
                    self.drop_hold = 0
            else:
                self.drop_hold = 0
            return 0

        if self.state in (FSM_PREAMBLE, FSM_SYNC):
            if w["f0_env"] <= 48 and not onset_now:
                self.drop_hold += 1
                if self.drop_hold >= 8:
                    self.state = FSM_IDLE
                    self.locked_mod = MOD_IDLE
                    self.drop_hold = 0
                    return 0
            else:
                self.drop_hold = 0

        if self.nudge_cooldown > 0:
            self.nudge_cooldown -= 1

        next_phase = (self.phase_cnt + 1) & 0xF
        if (
            self.dynamic_timing
            and self.locked_mod not in (MOD_OOK_PWM, MOD_BPSK, MOD_QPSK)
            and w["edge_pulse"]
            and self.nudge_cooldown == 0
        ):
            # 2nd-order Early-Late CDR loop filter: require 2 net same-sign boundary hits before nudging
            if self.phase_cnt in (2, 3):
                if self.pll_err <= -1:
                    next_phase = self.phase_cnt  # 17 clocks/sym (retard early clock)
                    self.pll_err = 0
                    self.nudge_cooldown = 12
                else:
                    self.pll_err = max(-4, self.pll_err - 1)
            elif self.phase_cnt in (12, 13):
                if self.pll_err >= 1:
                    next_phase = (self.phase_cnt + 2) & 0xF  # 15 clocks/sym (advance slow clock without skipping 15)
                    self.pll_err = 0
                    self.nudge_cooldown = 12
                else:
                    self.pll_err = min(3, self.pll_err + 1)

        is_sample_edge = (self.phase_cnt == 15)
        self.phase_cnt = next_phase

        if self.state == FSM_PREAMBLE:
            if is_sample_edge:
                sym_strobe = 1
                self.preamble_syms += 1
                # Vote on symbols 3..7 after boxcar & IIR trackers have settled
                if self.preamble_syms >= 3 and 1 <= core.mod_vote <= 5:
                    self.mod_votes[core.mod_vote] = min(15, self.mod_votes[core.mod_vote] + 1)
                if self.preamble_syms == 8:
                    best_mod = MOD_OOK_PWM
                    best_cnt = -1
                    for m_id in range(1, 6):
                        if self.mod_votes[m_id] > best_cnt:
                            best_cnt = self.mod_votes[m_id]
                            best_mod = m_id
                    self.locked_mod = best_mod
                    self.state = FSM_SYNC
                    self.shift_reg = 0
                    self.sync_timeout = 0
            return sym_strobe

        if self.state == FSM_SYNC:
            self.sync_timeout += 1
            if self.sync_timeout > 192:
                self.state = FSM_DONE
                self.drop_hold = 0
                return 0
            if is_sample_edge:
                sym_strobe = 1
                if self.locked_mod == MOD_QPSK:
                    self.shift_reg = ((self.shift_reg << 2) | ((use_b1 & 1) << 1) | (use_b0 & 1)) & 0xFF
                else:
                    self.shift_reg = ((self.shift_reg << 1) | (use_b1 & 1)) & 0xFF
                if self.shift_reg == SYNC_BYTE:
                    self.state = FSM_PAYLOAD
                    self.bit_cnt = 0
                    self.crc_reg = 0
                    self.shift_reg = 0
                    self.drop_hold = 0
            return sym_strobe

        if self.state == FSM_PAYLOAD:
            if is_sample_edge:
                sym_strobe = 1
                if self.locked_mod == MOD_QPSK:
                    bits_in = ((use_b1 & 1), (use_b0 & 1))
                else:
                    bits_in = (use_b1 & 1,)
                for b in bits_in:
                    if self.state != FSM_PAYLOAD:
                        break
                    self.shift_reg = ((self.shift_reg << 1) | b) & 0xFF
                    fb = ((self.crc_reg >> 7) & 1) ^ b
                    self.crc_reg = ((self.crc_reg << 1) & 0xFF) ^ (CRC8_POLY if fb else 0)
                    self.bit_cnt += 1
                    if self.bit_cnt == 8:
                        self.rx_device = self.shift_reg
                    elif self.bit_cnt == 16:
                        self.rx_button = self.shift_reg
                        self.state = FSM_CRC
                        self.bit_cnt = 0
                        self.shift_reg = 0
            return sym_strobe

        if self.state == FSM_CRC:
            if is_sample_edge:
                sym_strobe = 1
                if self.locked_mod == MOD_QPSK:
                    bits_in = ((use_b1 & 1), (use_b0 & 1))
                else:
                    bits_in = (use_b1 & 1,)
                for b in bits_in:
                    if self.state != FSM_CRC:
                        break
                    self.shift_reg = ((self.shift_reg << 1) | b) & 0xFF
                    self.bit_cnt += 1
                    if self.bit_cnt == 8:
                        self.rx_crc = self.shift_reg
                        self.state = FSM_VERIFY
            return sym_strobe

        if self.state == FSM_VERIFY:
            self.crc_ok = int(self.rx_crc == self.crc_reg)
            self.frame_valid = 1
            self.state = FSM_DONE
            self.drop_hold = 0
            return 0

        return sym_strobe


def simulate_receiver_stream(
    iq_samples: list[tuple[int, int]],
    *,
    width: int = 10,
    core_fn: Callable[[dict[str, int], int], CoreDecision] = classical_core_decide,
    dynamic_timing: bool = False,
    glitch_blanking: bool = False,
    resets: list[int] | None = None,
    valids: list[int] | None = None,
) -> list[dict[str, int]]:
    """Run exact cycle-by-cycle streaming fixed-point simulation matching top-level RTL."""
    dsp = DspState(width=width)
    fsm = PacketFsmState(dynamic_timing=dynamic_timing, glitch_blanking=glitch_blanking)
    trace: list[dict[str, int]] = []

    for idx, (i_val, q_val) in enumerate(iq_samples):
        rst = 0 if resets is None else int(resets[idx])
        val = 1 if valids is None else int(valids[idx])

        w = dsp.outputs()
        core = core_fn(w, fsm.locked_mod)
        freeze = fsm.freeze_trackers
        active = fsm.carrier_active

        fsm.step(rst, val, w, core)
        dsp.step(rst, val, i_val, q_val, freeze, active)

        w_after = dsp.outputs()
        core_after = core_fn(w_after, fsm.locked_mod)
        sym_strobe = int(bool(val) and bool(fsm.sym_strobe_pin))
        trace.append({
            "cycle": idx,
            "rst": rst,
            "valid": val,
            "i_in": wrap_signed(i_val, width),
            "q_in": wrap_signed(q_val, width),
            "env10": w_after["env10"],
            "phi8": w_after["phi8"],
            "dphi1": w_after["dphi1"],
            "cfo_q4": w_after["cfo_q4"],
            "f0_env": w_after["f0_env"],
            "f1_env_rel": w_after["f1_env_rel"],
            "f2_manch_delta": w_after["f2_manch_delta"],
            "f3_env_mad": w_after["f3_env_mad"],
            "f4_dphi_rel": w_after["f4_dphi_rel"],
            "f5_dphi_mad": w_after["f5_dphi_mad"],
            "f6_psk_cos": w_after["f6_psk_cos"],
            "f7_psk_sin": w_after["f7_psk_sin"],
            "raw_dphi_sum16": w_after["raw_dphi_sum16"],
            "raw_psk_cos": w_after["raw_psk_cos"],
            "raw_psk_sin": w_after["raw_psk_sin"],
            "mod_vote": core_after.mod_vote,
            "bit_b1": core_after.bit_b1,
            "bit_b0": core_after.bit_b0,
            "cmp_mask": core_after.cmp_mask,
            "sym_strobe": sym_strobe,
            "fsm_state": fsm.state,
            "locked_mod": fsm.locked_mod,
            "rx_device": fsm.rx_device,
            "rx_button": fsm.rx_button,
            "rx_crc": fsm.rx_crc,
            "crc_reg": fsm.crc_reg,
            "crc_ok": fsm.crc_ok,
            "frame_valid": fsm.frame_valid,
            "ood_alert": fsm.ood_alert,
        })
    return trace
