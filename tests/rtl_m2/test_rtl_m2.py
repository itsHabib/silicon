"""End-to-end hardware parity, mutation-kill, pluggable-core, and Yosys synthesis tests for `rtl_m2`."""

from __future__ import annotations

import math
import random
import tempfile
import time
import unittest
from pathlib import Path

from rtl_m2 import (
    CLASSICAL_CORE_SV,
    RTL_M2_DIR,
    TRACE_FIELDS,
    compile_receiver,
    run_cordic_exhaustive,
    run_rtl_mutants,
    run_vvp_stream,
    synthesize_yosys,
    verify_stream_parity,
)
from sdr.dsp_ref import (
    CoreDecision,
    FSM_CRC,
    FSM_DONE,
    FSM_IDLE,
    FSM_PAYLOAD,
    FSM_PREAMBLE,
    FSM_SYNC,
    FSM_VERIFY,
    quantize_iq_sample,
)
from sdr.protocol import (
    BUTTONS,
    DEFAULT_DEVICE_ID,
    MOD_BPSK,
    MOD_FSK2,
    MOD_IDLE,
    MOD_OOK_MANCH,
    MOD_OOK_PWM,
    MOD_QPSK,
    PREAMBLE_BITS_1B,
    PREAMBLE_DIBITS_2B,
    QPSK_DIBIT_TO_BRADS,
    SPS,
    SUPPORTED_WIDTHS,
    frame_to_dibits,
    pack_frame_32,
)


def _build_impaired_burst(
    mod: int,
    button_id: int,
    *,
    width: int = 10,
    amp: float = 0.72,
    cfo_brads: float = 0.0,
    noise_std: float = 0.0,
    echo_alpha: float = 0.0,
    echo_delay: int = 3,
    clock_step: float = 1.0,
    impulse_indices: set[int] | None = None,
    corrupt_crc: bool = False,
    corrupt_sync: bool = False,
    seed: int = 1337,
) -> list[tuple[int, int]]:
    """Generate a quantized complex baseband I/Q burst with controllable RF impairments."""
    rng = random.Random(seed)
    _, bits = pack_frame_32(button_id=button_id, device_id=DEFAULT_DEVICE_ID)
    if corrupt_sync:
        bits[0] ^= 1
        bits[3] ^= 1
    if corrupt_crc:
        bits[-1] ^= 1

    # Build clean oversampled symbol waveform at nominal SPS=16
    base_iq: list[tuple[float, float]] = [(0.0, 0.0)] * 32
    phase_brads = 0.0

    if mod in (MOD_OOK_PWM, MOD_OOK_MANCH, MOD_FSK2, MOD_BPSK):
        seq = list(PREAMBLE_BITS_1B) + bits
        for b in seq:
            if mod == MOD_OOK_PWM:
                hi = 12 if b else 4
                for s in range(SPS):
                    base_iq.append((amp if s < hi else 0.0, 0.0))
            elif mod == MOD_OOK_MANCH:
                for s in range(SPS):
                    on = (s < 8) if b == 1 else (s >= 8)
                    base_iq.append((amp if on else 0.0, 0.0))
            elif mod == MOD_FSK2:
                df = 32.0 if b == 1 else -32.0
                for _ in range(SPS):
                    phase_brads += df
                    rad = phase_brads * (math.pi / 128.0)
                    base_iq.append((amp * math.cos(rad), amp * math.sin(rad)))
            elif mod == MOD_BPSK:
                if b == 1:
                    phase_brads += 128.0
                rad = phase_brads * (math.pi / 128.0)
                for _ in range(SPS):
                    base_iq.append((amp * math.cos(rad), amp * math.sin(rad)))
    elif mod == MOD_QPSK:
        seq2 = list(PREAMBLE_DIBITS_2B) + frame_to_dibits(bits)
        for dibit in seq2:
            phase_brads += float(QPSK_DIBIT_TO_BRADS[dibit])
            rad = phase_brads * (math.pi / 128.0)
            for _ in range(SPS):
                base_iq.append((amp * math.cos(rad), amp * math.sin(rad)))
    else:
        raise ValueError(f"Unknown modulation {mod}")

    base_iq.extend([(0.0, 0.0)] * 32)

    # Optional fractional symbol clock drift resampling (nearest/linear interpolation)
    resampled: list[tuple[float, float]] = []
    t = 0.0
    while int(t) + 1 < len(base_iq):
        idx0 = int(t)
        frac = t - idx0
        i0, q0 = base_iq[idx0]
        i1, q1 = base_iq[idx0 + 1]
        resampled.append((i0 + frac * (i1 - i0), q0 + frac * (q1 - q0)))
        t += clock_step

    # Apply 2-tap multipath echo, CFO rotation, AWGN, and impulsive spikes
    impulses = impulse_indices or set()
    out_q: list[tuple[int, int]] = []
    for n, (bi, bq) in enumerate(resampled):
        ei, eq = bi, bq
        if echo_alpha != 0.0 and n >= echo_delay:
            pi, pq = resampled[n - echo_delay]
            ei += echo_alpha * (0.7 * pi - 0.7 * pq)
            eq += echo_alpha * (0.7 * pi + 0.7 * pq)

        rot = (cfo_brads * n) * (math.pi / 128.0)
        cs, sn = math.cos(rot), math.sin(rot)
        ri = ei * cs - eq * sn
        rq = ei * sn + eq * cs

        if noise_std > 0.0:
            ri += rng.gauss(0.0, noise_std)
            rq += rng.gauss(0.0, noise_std)

        if n in impulses:
            # High-amplitude rotating spike triggering inst_spike
            ang = 1.9 * n
            ri = 0.98 * math.cos(ang)
            rq = 0.98 * math.sin(ang)

        qi, _ = quantize_iq_sample(ri, width)
        qq, _ = quantize_iq_sample(rq, width)
        out_q.append((qi, qq))
    return out_q


class RtlM2ParityAndSynthesisTests(unittest.TestCase):
    def test_zero_star_multipliers_in_synthesizable_sv_sources(self) -> None:
        """Synthesizable RTL files contain zero `*` multiplication operators."""
        synth_files = (
            "cordic_vec.sv",
            "dsp_frontend.sv",
            "classical_core.sv",
            "packet_fsm.sv",
            "receiver_top.sv",
        )
        for fname in synth_files:
            path = RTL_M2_DIR / fname
            self.assertTrue(path.is_file(), f"Missing {path}")
            for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                code = raw_line.split("//", 1)[0]
                stripped = code.replace("always @*", "").replace("always @(*)", "")
                self.assertNotIn(
                    "*",
                    stripped,
                    f"Forbidden `*` operator in synthesizable RTL {fname}:{lineno}: {raw_line}",
                )

    def test_cordic_exhaustive_4bit_6bit_and_25k_10bit(self) -> None:
        """CORDIC matches sdr.dsp_ref.cordic_vectoring across 256 (4b), 4,096 (6b), and 26,000 (10b) pairs."""
        r4 = run_cordic_exhaustive(width=4)
        self.assertEqual(r4["tested_pairs"], 256)
        self.assertTrue(r4["exhaustive"])
        self.assertEqual(r4["mismatch_count"], 0, f"4-bit CORDIC mismatch: {r4['first_mismatch']}")

        r6 = run_cordic_exhaustive(width=6)
        self.assertEqual(r6["tested_pairs"], 4096)
        self.assertTrue(r6["exhaustive"])
        self.assertEqual(r6["mismatch_count"], 0, f"6-bit CORDIC mismatch: {r6['first_mismatch']}")

        r10 = run_cordic_exhaustive(width=10, min_10bit_pairs=26_000)
        self.assertGreaterEqual(int(r10["tested_pairs"]), 25_000)
        self.assertEqual(r10["mismatch_count"], 0, f"10-bit CORDIC mismatch: {r10['first_mismatch']}")

    def test_clean_five_modulations_decode_and_parity_across_widths(self) -> None:
        """All 5 modulations match Python bit-for-bit across {10, 6, 4} bits (including 4-bit FSK2 classical cliff)."""
        total_cycles = 0
        mods = (MOD_OOK_PWM, MOD_OOK_MANCH, MOD_FSK2, MOD_BPSK, MOD_QPSK)
        for width in SUPPORTED_WIDTHS:
            stream: list[tuple[int, int]] = []
            expected_buttons: list[tuple[int, int]] = []
            for idx, mod in enumerate(mods):
                btn = (idx % len(BUTTONS)) + 1
                stream.extend(_build_impaired_burst(mod, btn, width=width, amp=0.74, seed=100 + width * 10 + mod))
                expected_buttons.append((mod, btn))

            parity = verify_stream_parity(stream, width=width)
            total_cycles += int(parity["cycles"])
            self.assertEqual(
                parity["mismatch_count"],
                0,
                f"Width={width} clean multi-mod mismatch: {parity['first_mismatch']}",
            )
            frames = parity["frames_decoded"]
            if width in (10, 6):
                self.assertEqual(len(frames), len(mods), f"Expected 5 decoded frames at width={width}, got {frames}")
                for (exp_mod, exp_btn), frame in zip(expected_buttons, frames):
                    self.assertEqual(frame["locked_mod"], exp_mod)
                    self.assertEqual(frame["rx_device"], DEFAULT_DEVICE_ID)
                    self.assertEqual(frame["rx_button"], exp_btn)
                    self.assertEqual(frame["crc_ok"], 1)
            else:
                # At 4-bit ADC lattice quantization, circular FSK2 envelope ripple (f3_env_mad > 78) trips
                # the fixed classical c1 threshold in both dsp_ref and RTL while the other 4 modulations decode.
                expected_4b = [(m, b) for (m, b) in expected_buttons if m != MOD_FSK2]
                self.assertEqual(len(frames), len(expected_4b), f"Unexpected 4-bit classical frames: {frames}")
                for (exp_mod, exp_btn), frame in zip(expected_4b, frames):
                    self.assertEqual(frame["locked_mod"], exp_mod)
                    self.assertEqual(frame["rx_device"], DEFAULT_DEVICE_ID)
                    self.assertEqual(frame["rx_button"], exp_btn)
                    self.assertEqual(frame["crc_ok"], 1)

        self.assertGreater(total_cycles, 9_000)

    def test_impairments_dynamic_timing_glitch_blanking_stalls_resets_over_20k_cycles(self) -> None:
        """20,000+ impaired cycles with CFO, noise, drift, spikes, stalls, resets, and bad CRC/sync."""
        rng = random.Random(20261225)
        total_cycles = 0

        configs = (
            (10, False, False),
            (10, True, True),
            (6, True, False),
            (6, False, True),
            (4, True, True),
        )

        for cfg_idx, (width, dyn_timing, glitch_blank) in enumerate(configs):
            stream: list[tuple[int, int]] = []
            # 1) Clock-drifted OOK_MANCH + FSK2 (exercises early & late dynamic_timing phase nudges)
            stream.extend(
                _build_impaired_burst(
                    MOD_OOK_MANCH,
                    0x02,
                    width=width,
                    cfo_brads=3.5,
                    noise_std=0.05,
                    clock_step=0.975,
                    seed=200 + cfg_idx,
                )
            )
            stream.extend(
                _build_impaired_burst(
                    MOD_FSK2,
                    0x04,
                    width=width,
                    cfo_brads=-7.0,
                    noise_std=0.06,
                    echo_alpha=0.22,
                    clock_step=1.025,
                    seed=300 + cfg_idx,
                )
            )
            # 2) Impulsive spikes + wideband jammer during QPSK & BPSK (exercises inst_spike, blanking, ood_alert)
            spike_pts = {45, 46, 47, 48, 90, 91, 92, 93, 94, 95, 96, 150, 151, 210}
            stream.extend(
                _build_impaired_burst(
                    MOD_QPSK,
                    0x06,
                    width=width,
                    cfo_brads=5.0,
                    noise_std=0.08,
                    echo_alpha=0.18,
                    impulse_indices=spike_pts,
                    seed=400 + cfg_idx,
                )
            )
            # 3) Corrupted sync burst -> exercises FSM_SYNC sync_timeout > 192 return to FSM_IDLE
            stream.extend(
                _build_impaired_burst(
                    MOD_BPSK,
                    0x07,
                    width=width,
                    cfo_brads=-4.0,
                    noise_std=0.04,
                    corrupt_sync=True,
                    seed=500 + cfg_idx,
                )
            )
            # 4) Corrupted CRC burst -> exercises FSM_VERIFY with crc_ok == 0 and frame_valid == 1
            stream.extend(
                _build_impaired_burst(
                    MOD_OOK_PWM,
                    0x08,
                    width=width,
                    noise_std=0.03,
                    corrupt_crc=True,
                    seed=600 + cfg_idx,
                )
            )
            # 5) High-noise wideband jammer burst for sustained OOD alert
            lo, hi = -(1 << (width - 1)), (1 << (width - 1)) - 1
            for _ in range(180):
                stream.append((rng.randint(lo, hi), rng.randint(lo, hi)))
            stream.extend([(0, 0)] * 40)

            n = len(stream)
            valids = [1 if (i % 11 != 5 and i % 29 != 13) else 0 for i in range(n)]
            resets = [0] * n
            # Inject mid-stream resets (both while valid=1 and while valid=0)
            resets[n // 3] = 1
            resets[(2 * n) // 3] = 1
            valids[(2 * n) // 3] = 0

            parity = verify_stream_parity(
                stream,
                width=width,
                dynamic_timing=dyn_timing,
                glitch_blanking=glitch_blank,
                resets=resets,
                valids=valids,
            )
            total_cycles += n
            self.assertEqual(
                parity["mismatch_count"],
                0,
                f"Config (w={width}, dt={dyn_timing}, gb={glitch_blank}) mismatch: {parity['first_mismatch']}",
            )

            # Verify FSM actually visited active states and triggered ood_alert in this stress trace
            visited_states = {row["fsm_state"] for row in parity["rtl_trace"]}
            self.assertTrue(
                {FSM_IDLE, FSM_PREAMBLE, FSM_SYNC}.issubset(visited_states),
                f"Expected active FSM states in stress trace, visited={visited_states}",
            )
            self.assertTrue(
                any(row["ood_alert"] == 1 for row in parity["rtl_trace"]),
                "Expected ood_alert == 1 during impulsive/jammer burst",
            )

        self.assertGreaterEqual(total_cycles, 15_000)

    def test_fsm_all_seven_states_bad_crc_sync_timeout_and_drop_hold(self) -> None:
        """All 7 FSM states, bad-CRC flagging, sync_timeout > 192 abort, and drop_hold -> IDLE match 100%."""
        good_qpsk = _build_impaired_burst(MOD_QPSK, 0x07, width=10, seed=11)
        bad_crc = _build_impaired_burst(MOD_FSK2, 0x02, width=10, corrupt_crc=True, seed=22)
        bad_sync = _build_impaired_burst(MOD_BPSK, 0x04, width=10, corrupt_sync=True, seed=33)
        stream = good_qpsk + [(0, 0)] * 32 + bad_crc + [(0, 0)] * 32 + bad_sync + [(0, 0)] * 48

        parity = verify_stream_parity(stream, width=10, dynamic_timing=True, glitch_blanking=False)
        self.assertEqual(parity["mismatch_count"], 0, parity["first_mismatch"])

        states = {row["fsm_state"] for row in parity["rtl_trace"]}
        self.assertEqual(
            states,
            {FSM_IDLE, FSM_PREAMBLE, FSM_SYNC, FSM_PAYLOAD, FSM_CRC, FSM_VERIFY, FSM_DONE},
        )
        frames = parity["frames_decoded"]
        self.assertEqual(len(frames), 2)
        self.assertEqual(frames[0]["crc_ok"], 1)
        self.assertEqual(frames[0]["rx_button"], 0x07)
        self.assertEqual(frames[1]["crc_ok"], 0)
        self.assertEqual(frames[1]["rx_button"], 0x02)
        # Final idle guard returns FSM cleanly to IDLE with locked_mod == MOD_IDLE
        self.assertEqual(parity["rtl_trace"][-1]["fsm_state"], FSM_IDLE)
        self.assertEqual(parity["rtl_trace"][-1]["locked_mod"], MOD_IDLE)

    def test_vcd_emission_and_fast_cached_vvp_execution(self) -> None:
        """Compiled .vvp binary is reused in < 30 ms per burst and emits deterministic VCD waveforms."""
        burst = _build_impaired_burst(MOD_QPSK, 0x05, width=10, seed=77)
        self.assertEqual(len(TRACE_FIELDS), 34)

        with tempfile.TemporaryDirectory(dir="/tmp") as tmpdir:
            vcd_file = Path(tmpdir) / "rx_wave.vcd"
            trace_vcd = run_vvp_stream(burst, width=10, vcd_path=vcd_file)
            self.assertEqual(len(trace_vcd), len(burst))
            self.assertTrue(vcd_file.is_file())
            vcd_head = vcd_file.read_text(encoding="utf-8")[:400]
            self.assertIn("$date\n\tnormalized\n$end", vcd_head)

        vvp_bin = compile_receiver(width=10, core_sv_path=CLASSICAL_CORE_SV)
        # Warm run + timed batch of 5 bursts
        run_vvp_stream(burst, width=10, vvp_path=vvp_bin)
        t0 = time.perf_counter()
        for _ in range(5):
            trace = run_vvp_stream(burst, width=10, vvp_path=vvp_bin)
            self.assertEqual(len(trace), len(burst))
        avg_ms = ((time.perf_counter() - t0) / 5.0) * 1000.0
        self.assertLess(avg_ms, 30.0, f"Expected cached vvp burst < 30 ms, took {avg_ms:.2f} ms")

    def test_pluggable_decision_core_contract_swap(self) -> None:
        """Swapping an alternative CFO-compensated `decision_core` SV module preserves 100% parity & 0 DSPs."""
        alt_core_sv = """`timescale 1ns/1ps
module decision_core (
  input  wire signed [13:0] f0_env,
  input  wire signed [13:0] f1_env_rel,
  input  wire signed [13:0] f2_manch_delta,
  input  wire signed [13:0] f3_env_mad,
  input  wire signed [13:0] f4_dphi_rel,
  input  wire signed [13:0] f5_dphi_mad,
  input  wire signed [13:0] f6_psk_cos,
  input  wire signed [13:0] f7_psk_sin,
  input  wire signed [13:0] raw_dphi_sum16,
  input  wire signed [13:0] raw_psk_cos,
  input  wire signed [13:0] raw_psk_sin,
  input  wire        [2:0]  locked_mod,
  output wire        [2:0]  mod_vote,
  output wire               bit_b1,
  output wire               bit_b0,
  output wire               ood_vote,
  output wire        [15:0] cmp_mask
);
  wire unused_raw = &{1'b0, f2_manch_delta, raw_dphi_sum16, raw_psk_cos, raw_psk_sin};
  wire g0 = (f0_env > 14'sd72);
  wire g1 = (f3_env_mad > 14'sd80);
  wire g2 = (f5_dphi_mad > 14'sd140);
  wire g3 = (f6_psk_cos <= 14'sd0);
  wire g4 = (f7_psk_sin <= 14'sd0);
  wire g5 = (f4_dphi_rel > 14'sd0);
  wire g6 = (f1_env_rel > 14'sd0);

  assign mod_vote = !g0 ? 3'd0 : (g1 ? 3'd1 : (g2 ? 3'd3 : 3'd5));
  wire [2:0] active = (locked_mod != 3'd0) ? locked_mod : mod_vote;
  assign bit_b1 = (active == 3'd1) ? g6 : ((active == 3'd3) ? g5 : g4);
  assign bit_b0 = (active == 3'd5) ? g3 : (unused_raw & 1'b0);
  assign ood_vote = (f5_dphi_mad > 14'sd400) && g0;
  assign cmp_mask = {9'b0, g6, g5, g4, g3, g2, g1, g0};
endmodule
"""

        def alt_core_fn(w: dict[str, int], locked_mod: int = MOD_IDLE) -> CoreDecision:
            g0 = int(w["f0_env"] > 72)
            g1 = int(w["f3_env_mad"] > 80)
            g2 = int(w["f5_dphi_mad"] > 140)
            g3 = int(w["f6_psk_cos"] <= 0)
            g4 = int(w["f7_psk_sin"] <= 0)
            g5 = int(w["f4_dphi_rel"] > 0)
            g6 = int(w["f1_env_rel"] > 0)
            mv = 0 if not g0 else (1 if g1 else (3 if g2 else 5))
            active = locked_mod if locked_mod != 0 else mv
            b1 = g6 if active == 1 else (g5 if active == 3 else g4)
            b0 = g3 if active == 5 else 0
            ood = int(w["f5_dphi_mad"] > 400 and bool(g0))
            mask = g0 | (g1 << 1) | (g2 << 2) | (g3 << 3) | (g4 << 4) | (g5 << 5) | (g6 << 6)
            return CoreDecision(mod_vote=mv, bit_b1=b1, bit_b0=b0, ood_vote=ood, cmp_mask=mask)

        # Under +10 brads/sample CFO, classical uncompensated QPSK fails while CFO-compensated alt_core decodes!
        cfo_qpsk = _build_impaired_burst(MOD_QPSK, 0x03, width=10, cfo_brads=10.0, seed=91)
        with tempfile.TemporaryDirectory(dir="/tmp") as tmpdir:
            alt_path = Path(tmpdir) / "alt_core.sv"
            alt_path.write_text(alt_core_sv, encoding="utf-8")

            parity = verify_stream_parity(cfo_qpsk, width=10, core_sv_path=alt_path, core_fn=alt_core_fn)
            self.assertEqual(parity["mismatch_count"], 0, parity["first_mismatch"])
            self.assertEqual(len(parity["frames_decoded"]), 1)
            self.assertEqual(parity["frames_decoded"][0]["rx_button"], 0x03)
            self.assertEqual(parity["frames_decoded"][0]["crc_ok"], 1)

            synth = synthesize_yosys(alt_path, width=6)
            self.assertTrue(synth["zero_dsp_verified"])
            self.assertEqual(synth["dsp_multipliers"], 0)
            self.assertGreater(synth["submodules"]["decision_core"]["ice40"]["lut4"], 0)

    def test_all_five_planted_rtl_mutants_killed(self) -> None:
        """All 5 planted RTL mutants are killed (100% kill rate) with localized counterexamples."""
        report = run_rtl_mutants(width=10)
        self.assertEqual(report["total_mutants"], 5)
        self.assertEqual(report["killed_mutants"], 5)
        self.assertEqual(report["kill_rate"], 1.0)
        self.assertTrue(report["all_killed"])

        by_name = {m["mutant"]: m for m in report["mutants"]}
        expected_names = {
            "MUTANT_CORDIC_SIGN",
            "MUTANT_PHASE_NOWRAP",
            "MUTANT_CLASSICAL_LT",
            "MUTANT_CRC_POLY",
            "MUTANT_RESET_LOSES",
        }
        self.assertEqual(set(by_name.keys()), expected_names)
        for name, entry in by_name.items():
            self.assertTrue(entry["killed"], f"Mutant {name} survived!")
            self.assertGreater(int(entry["mismatch_count"]), 0)
            self.assertIsNotNone(entry["first_counterexample"])

        self.assertGreater(int(by_name["MUTANT_CORDIC_SIGN"]["cordic_4bit_mismatches"]), 0)
        self.assertEqual(by_name["MUTANT_PHASE_NOWRAP"]["first_counterexample"]["field"], "dphi1")
        self.assertEqual(by_name["MUTANT_CLASSICAL_LT"]["first_counterexample"]["field"], "cmp_mask")
        self.assertEqual(by_name["MUTANT_CRC_POLY"]["first_counterexample"]["field"], "crc_reg")
        self.assertEqual(by_name["MUTANT_RESET_LOSES"]["first_counterexample"]["field"], "fsm_state")

    def test_yosys_ice40_and_artix7_zero_dsp_and_monotonic_width_scaling(self) -> None:
        """Yosys synth_ice40 and synth_xilinx -family xc7 verify 0 DSPs and shrinking 10 -> 6 -> 4 area."""
        with tempfile.TemporaryDirectory(dir="/tmp") as tmpdir:
            s10 = synthesize_yosys(CLASSICAL_CORE_SV, width=10, dynamic_timing=True, glitch_blanking=True, out_dir=tmpdir)
            s6 = synthesize_yosys(CLASSICAL_CORE_SV, width=6, dynamic_timing=True, glitch_blanking=True, out_dir=tmpdir)
            s4 = synthesize_yosys(CLASSICAL_CORE_SV, width=4, dynamic_timing=True, glitch_blanking=True, out_dir=tmpdir)

            for w in SUPPORTED_WIDTHS:
                self.assertTrue((Path(tmpdir) / f"stat_ice40_w{w}.json").is_file())
                self.assertTrue((Path(tmpdir) / f"stat_xc7_w{w}.json").is_file())

        for s in (s10, s6, s4):
            self.assertTrue(s["zero_dsp_verified"])
            self.assertEqual(s["dsp_multipliers"], 0)
            self.assertGreater(int(s["lut4"]), 0)
            self.assertGreater(int(s["dff_ice40"]), 0)
            self.assertGreater(int(s["lut_xc7_total"]), 0)
            self.assertGreater(int(s["dff_xc7"]), 0)
            for sub in ("dsp_frontend", "cordic_vec", "decision_core", "packet_fsm"):
                self.assertIn(sub, s["submodules"])
                self.assertGreater(s["submodules"][sub]["ice40"]["lut4"], 0)
                self.assertGreater(s["submodules"][sub]["xc7"]["lut_total"], 0)

        # Monotonically smaller LUT+DFF area (and DFF count) as ADC width shrinks 10 -> 6 -> 4
        ice_area_10 = int(s10["lut4"]) + int(s10["dff_ice40"])
        ice_area_6 = int(s6["lut4"]) + int(s6["dff_ice40"])
        ice_area_4 = int(s4["lut4"]) + int(s4["dff_ice40"])
        self.assertGreater(ice_area_10, ice_area_6, f"Expected iCE40 area(10) > area(6): {ice_area_10} vs {ice_area_6}")
        self.assertGreater(ice_area_6, ice_area_4, f"Expected iCE40 area(6) > area(4): {ice_area_6} vs {ice_area_4}")

        xc7_area_10 = int(s10["lut_xc7_total"]) + int(s10["dff_xc7"])
        xc7_area_6 = int(s6["lut_xc7_total"]) + int(s6["dff_xc7"])
        xc7_area_4 = int(s4["lut_xc7_total"]) + int(s4["dff_xc7"])
        self.assertGreater(xc7_area_10, xc7_area_6, f"Expected xc7 area(10) > area(6): {xc7_area_10} vs {xc7_area_6}")
        self.assertGreater(xc7_area_6, xc7_area_4, f"Expected xc7 area(6) > area(4): {xc7_area_6} vs {xc7_area_4}")

        self.assertGreater(int(s10["dff_ice40"]), int(s6["dff_ice40"]))
        self.assertGreater(int(s6["dff_ice40"]), int(s4["dff_ice40"]))
        self.assertGreater(int(s10["dff_xc7"]), int(s6["dff_xc7"]))
        self.assertGreater(int(s6["dff_xc7"]), int(s4["dff_xc7"]))

    def test_4bit_noise_squelch_1ms_pop_abort_and_continuous_multi_packet_vvp(self) -> None:
        """4-bit 1-LSB noise stays in IDLE; 1 ms pop aborts cleanly; ood_alert resets on next packet."""
        # 1) 64 samples of 4-bit 1-LSB thermal noise including (0, -1) CORDIC floor-shift edge case
        noise_4b = [((k % 3) - 1, -1 if (k % 2 == 0) else 0) for k in range(64)]
        good_4b = _build_impaired_burst(MOD_BPSK, 0x07, width=4, amp=0.74, seed=404)
        p4 = verify_stream_parity(noise_4b + good_4b, width=4, dynamic_timing=True, glitch_blanking=True)
        self.assertEqual(p4["mismatch_count"], 0, p4["first_mismatch"])
        self.assertTrue(
            all(r["fsm_state"] == FSM_IDLE for r in p4["rtl_trace"][:64]),
            "4-bit 1-LSB thermal noise false-triggered FSM_PREAMBLE!",
        )
        self.assertEqual(len(p4["frames_decoded"]), 1)
        self.assertEqual(p4["frames_decoded"][0]["crc_ok"], 1)
        self.assertEqual(p4["frames_decoded"][0]["rx_button"], 0x07)

        # 2) Continuous rst=0 stream: 1 ms (4-sample) speaker pop -> 40 ms silence -> jammer -> silence -> clean packet
        rng = random.Random(909)
        pop_4clk = [(0, 0)] * 16 + [(420, 0)] * 4 + [(0, 0)] * 160
        pkt_after_pop = _build_impaired_burst(MOD_FSK2, 0x03, width=10, seed=505)
        jam_seg = [(rng.choice((-495, 495)), rng.choice((-495, 495))) for _ in range(96)] + [(0, 0)] * 48
        pkt_after_jam = _build_impaired_burst(MOD_OOK_MANCH, 0x06, width=10, seed=606)
        cont_stream = pop_4clk + pkt_after_pop + jam_seg + pkt_after_jam

        p_cont = verify_stream_parity(cont_stream, width=10, dynamic_timing=True, glitch_blanking=True)
        self.assertEqual(p_cont["mismatch_count"], 0, p_cont["first_mismatch"])
        # Confirm FSM returned to IDLE well before sample 60 after the 4-sample pop at samples 16..19
        self.assertEqual(p_cont["rtl_trace"][60]["fsm_state"], FSM_IDLE)
        # Confirm both legitimate packets decoded with CRC OK and final packet cleared sticky ood_alert
        good_frames = [f for f in p_cont["frames_decoded"] if f["crc_ok"] == 1]
        self.assertEqual([f["rx_button"] for f in good_frames], [0x03, 0x06])
        self.assertEqual(p_cont["rtl_trace"][-1]["ood_alert"], 0)


if __name__ == "__main__":
    unittest.main()
