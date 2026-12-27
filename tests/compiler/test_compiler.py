"""End-to-end verification of Workshop X-Ray, Oblivious GBDT, LUT-LogicNet & SV Compiler."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import subprocess
import time
import unittest
from typing import Any

from compiler import (
    emit_gbdt_sv,
    emit_logicnet_sv,
    evaluate_gbdt_python,
    evaluate_logicnet_python,
    fit_gbdt,
    fit_logicnet,
    fit_workshop_diagnostic_tree,
    measure_quantization_ceiling,
    scan_escape_hatches,
    synthesize_sv_yosys,
    verify_compiler_mutants,
    verify_sv_parity_vvp,
    xray_classical_baseline,
)
from compiler.emit_sv import PORT_DECLARATION_LINES
from sdr.dsp_ref import (
    DspState,
    FEATURE_NAMES,
    PacketFsmState,
    classical_core_decide,
    quantize_iq_sample,
    simulate_receiver_stream,
    wrap_signed,
)
from sdr.protocol import (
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


def generate_analog_rf_burst(
    mod: int,
    button_id: int,
    *,
    amp: float = 0.76,
    cfo_brads: float = 0.0,
    pedestal: float = 0.06,
    echo_alpha: float = 0.0,
    echo_delay: int = 3,
    echo_phase: float = 0.5,
    snr_db: float = 20.0,
    jammer: bool = False,
    seed: int = 1,
) -> tuple[list[tuple[float, float]], list[tuple[int, int]]]:
    """Synthesize continuous complex baseband `I[n], Q[n]` + ground-truth symbol bits."""
    rng = random.Random(seed)
    _, frame_bits = pack_frame_32(button_id)

    iq_clean: list[complex] = [0.0 + 0.0j] * 32
    sym_truth: list[tuple[int, int]] = []

    if jammer:
        # High-power wideband phase-hopping / chirp jammer anomaly
        ang = rng.uniform(0.0, 2.0 * math.pi)
        for _ in range(32 * SPS):
            ang += rng.choice((-1.9, -1.35, 1.35, 1.9, 2.45))
            j_amp = min(0.98, amp * rng.uniform(0.82, 1.15))
            iq_clean.append(j_amp * complex(math.cos(ang), math.sin(ang)))
            if len(iq_clean) % SPS == 0:
                sym_truth.append((0, 0))
    else:
        if mod == MOD_QPSK:
            dibits = list(PREAMBLE_DIBITS_2B) + frame_to_dibits(frame_bits)
            sym_seq: list[Any] = dibits
            sym_truth = [(int(b1), int(b0)) for b1, b0 in dibits]
        else:
            bits = list(PREAMBLE_BITS_1B) + frame_bits
            sym_seq = bits
            sym_truth = [(int(b), 0) for b in bits]

        phase = rng.uniform(-0.35, 0.35)
        th_prev = phase
        th_curr = phase
        bpsk_alt = 1.0

        for sym_pos, sym in enumerate(sym_seq):
            if mod == MOD_BPSK:
                th_prev = th_curr
                if sym == 1 and sym_pos > 0:
                    th_curr += bpsk_alt * (126.0 * 2.0 * math.pi / 256.0)
                    bpsk_alt = -bpsk_alt
            elif mod == MOD_QPSK:
                th_prev = th_curr
                th_curr += QPSK_DIBIT_TO_BRADS[sym] * (2.0 * math.pi / 256.0)

            for s in range(SPS):
                if mod == MOD_OOK_PWM:
                    duty = 12 if sym == 1 else 4
                    env = amp if s < duty else amp * pedestal
                    z = env * complex(math.cos(phase), math.sin(phase))
                elif mod == MOD_OOK_MANCH:
                    high = (s < 8) if sym == 1 else (s >= 8)
                    env = amp if high else amp * pedestal
                    z = env * complex(math.cos(phase), math.sin(phase))
                elif mod == MOD_FSK2:
                    phase += (32.0 if sym == 1 else -32.0) * (2.0 * math.pi / 256.0)
                    z = amp * complex(math.cos(phase), math.sin(phase))
                elif mod == MOD_BPSK:
                    z = amp * complex(math.cos(th_curr), math.sin(th_curr))
                else:
                    w = (
                        0.5 * (1.0 - math.cos(math.pi * (s + 1) / 3.0))
                        if (sym_pos > 0 and s < 2)
                        else 1.0
                    )
                    ang = th_prev + (th_curr - th_prev) * w
                    z = amp * complex(math.cos(ang), math.sin(ang))
                iq_clean.append(z)

    iq_clean.extend([0.0 + 0.0j] * 24)

    # Apply 2-tap multipath echo, CFO rotation, and AWGN
    echo_rot = echo_alpha * complex(math.cos(echo_phase), math.sin(echo_phase))
    p_sig = 0.5 * (amp * amp)
    sigma = math.sqrt(p_sig / (10.0 ** (snr_db / 10.0)) / 2.0)
    cfo_rad = cfo_brads * (2.0 * math.pi / 256.0)

    iq_noisy: list[tuple[float, float]] = []
    for n, z0 in enumerate(iq_clean):
        z_mp = z0 + (echo_rot * iq_clean[n - echo_delay] if (echo_alpha != 0.0 and n >= echo_delay) else 0j)
        rot = complex(math.cos(cfo_rad * n), math.sin(cfo_rad * n))
        z_cfo = z_mp * rot
        ir = z_cfo.real + rng.gauss(0.0, sigma)
        qr = z_cfo.imag + rng.gauss(0.0, sigma)
        iq_noisy.append((ir, qr))

    return iq_noisy, sym_truth


def extract_burst_symbol_rows(
    iq_float: list[tuple[float, float]],
    sym_truth: list[tuple[int, int]],
    *,
    mod: int,
    width: int,
    jammer: bool = False,
    scenario: str = "clean",
    burst_id: str = "b0",
) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    """Quantize `iq_float` to `width` bits, step `DspState`, and harvest symbol-strobe rows."""
    iq_q = [
        (quantize_iq_sample(ir, width)[0], quantize_iq_sample(qr, width)[0])
        for ir, qr in iq_float
    ]
    dsp = DspState(width=width)
    fsm = PacketFsmState()
    rows: list[dict[str, Any]] = []

    # Sample ambient guard state before carrier onset at cycle 24 -> MOD_IDLE
    sym_idx = 0
    for cyc, (i_val, q_val) in enumerate(iq_q):
        w = dsp.outputs()
        if cyc in (18, 26) and not jammer:
            rows.append({
                **{k: w[k] for k in FEATURE_NAMES},
                "raw_dphi_sum16": w["raw_dphi_sum16"],
                "raw_psk_cos": w["raw_psk_cos"],
                "raw_psk_sin": w["raw_psk_sin"],
                "mod_class": MOD_IDLE,
                "bit_b1": 0,
                "bit_b0": 0,
                "ood_vote": 0,
                "width": width,
                "scenario": scenario,
                "burst_id": burst_id,
            })

        if jammer:
            # Clock DSP with carrier_active=1 after guard so MAD trackers settle on jammer
            active = int(cyc >= 33)
            dsp.step(0, 1, i_val, q_val, 0, active)
            if cyc >= 32 + 4 * SPS and (cyc - 32) % SPS == 15 and sym_idx < len(sym_truth):
                wj = dsp.outputs()
                rows.append({
                    **{k: wj[k] for k in FEATURE_NAMES},
                    "raw_dphi_sum16": wj["raw_dphi_sum16"],
                    "raw_psk_cos": wj["raw_psk_cos"],
                    "raw_psk_sin": wj["raw_psk_sin"],
                    "mod_class": MOD_IDLE,
                    "bit_b1": 0,
                    "bit_b0": 0,
                    "ood_vote": 1,
                    "width": width,
                    "scenario": "jammer",
                    "burst_id": burst_id,
                })
                sym_idx += 1
            continue

        # Feed ideal oracle modulation lock into FSM during data collection so symbol
        # strobes align identically across widths & scenarios without leaking into features.
        oracle_core = classical_core_decide(w, fsm.locked_mod)
        if sym_idx < len(sym_truth):
            tb1, tb0 = sym_truth[sym_idx]
            oracle_core.mod_vote = mod
            oracle_core.bit_b1 = tb1
            oracle_core.bit_b0 = tb0
            oracle_core.ood_vote = 0

        freeze = fsm.freeze_trackers
        active = fsm.carrier_active
        strobe = fsm.step(0, 1, w, oracle_core)
        dsp.step(0, 1, i_val, q_val, freeze, active)

        if strobe and sym_idx < len(sym_truth):
            tb1, tb0 = sym_truth[sym_idx]
            # Skip first 3 preamble symbols while boxcar/IIR trackers warm up (matches FSM voting >=3)
            if sym_idx >= 3:
                rows.append({
                    **{k: w[k] for k in FEATURE_NAMES},
                    "raw_dphi_sum16": w["raw_dphi_sum16"],
                    "raw_psk_cos": w["raw_psk_cos"],
                    "raw_psk_sin": w["raw_psk_sin"],
                    "mod_class": mod,
                    "bit_b1": tb1,
                    "bit_b0": tb0 if mod == MOD_QPSK else 0,
                    "ood_vote": 0,
                    "sample_weight": 2.5 if sym_idx < 8 else 1.0,
                    "width": width,
                    "scenario": scenario,
                    "burst_id": burst_id,
                })
            sym_idx += 1

    return rows, iq_q


def build_compiler_datasets() -> dict[str, Any]:
    """Build leak-free group-split training, holdout, and multi-width ceiling datasets."""
    train_rows: list[dict[str, Any]] = []
    holdout_rows: list[dict[str, Any]] = []
    paired_ceiling_rows: list[dict[str, Any]] = []
    holdout_bursts: list[dict[str, Any]] = []

    for split_name, base_seed, buttons in (
        ("train", 10_000, (0x01, 0x02, 0x03, 0x04, 0x05)),
        ("holdout", 50_000, (0x06, 0x07, 0x08)),
    ):
        dst = train_rows if split_name == "train" else holdout_rows
        b_counter = 0

        for mod in (MOD_OOK_PWM, MOD_OOK_MANCH, MOD_FSK2, MOD_BPSK, MOD_QPSK):
            # 1. Clean (10/6-bit) & 4-bit CORDIC ripple (`width == 4`) across widths {10, 6, 4}
            for width in (10, 6, 4):
                n_bursts_w = 8 if (width == 4 and split_name == "train") else (6 if width == 4 else 2)
                for rep in range(n_bursts_w):
                    btn = buttons[rep % len(buttons)]
                    b_counter += 1
                    seed = base_seed + b_counter * 17
                    # At 4-bit ADC width (`amp=0.73` + mild crystal offset), 4-bit CORDIC
                    # truncation ripple elevates f3_env_mad > 78 where fixed classical c1 fails.
                    w_amp = 0.73 if width == 4 else 0.76
                    w_snr = 22.0 if width == 4 else 20.5
                    w_cfo = (3.0 if rep % 2 == 0 else -3.0) if width == 4 else 0.0
                    iq_f, truth = generate_analog_rf_burst(
                        mod, btn, amp=w_amp, cfo_brads=w_cfo, pedestal=0.06, snr_db=w_snr, seed=seed
                    )
                    sc = "width4_ripple" if width == 4 else "clean"
                    b_rows, iq_q = extract_burst_symbol_rows(
                        iq_f, truth, mod=mod, width=width, scenario=sc,
                        burst_id=f"{split_name}_clean_{b_counter}",
                    )
                    dst.extend(b_rows)
                    if split_name == "holdout" and width == 4 and mod in (MOD_FSK2, MOD_BPSK):
                        holdout_bursts.append({
                            "scenario": "width4_ripple",
                            "mod": mod,
                            "width": 4,
                            "button_id": btn,
                            "iq_q": iq_q,
                        })

            # 2. CFO-stressed bursts (`cfo != 0`, widths 10 & 6)
            cfo_grid = (-6.5, -4.5, 4.5, 6.5) if split_name == "train" else (-5.5, 5.0, -4.8)
            for cfo in cfo_grid:
                for width in (10, 6):
                    b_counter += 1
                    btn = buttons[b_counter % len(buttons)]
                    seed = base_seed + 1000 + b_counter * 23
                    iq_f, truth = generate_analog_rf_burst(
                        mod, btn, amp=0.76, cfo_brads=cfo, pedestal=0.06, snr_db=19.5, seed=seed
                    )
                    b_rows, iq_q = extract_burst_symbol_rows(
                        iq_f, truth, mod=mod, width=width, scenario="cfo",
                        burst_id=f"{split_name}_cfo_{b_counter}",
                    )
                    dst.extend(b_rows)
                    if split_name == "holdout" and width == 10 and mod in (MOD_BPSK, MOD_QPSK):
                        holdout_bursts.append({
                            "scenario": "cfo",
                            "mod": mod,
                            "width": 10,
                            "button_id": btn,
                            "iq_q": iq_q,
                        })
                    # Record paired 10/6/4-bit features on CFO bursts for pipeline_ceiling
                    if width == 10:
                        r6, _ = extract_burst_symbol_rows(iq_f, truth, mod=mod, width=6, scenario="cfo")
                        r4, _ = extract_burst_symbol_rows(iq_f, truth, mod=mod, width=4, scenario="cfo")
                        for row10, row6, row4 in zip(b_rows, r6, r4):
                            if row10["mod_class"] != MOD_IDLE:
                                paired_ceiling_rows.append({
                                    "mod_class": row10["mod_class"],
                                    "bit_b1": row10["bit_b1"],
                                    "bit_b0": row10["bit_b0"],
                                    "w10": row10,
                                    "w6": row6,
                                    "w4": row4,
                                })

        # 3. Multipath / pedestal OOK_PWM bursts (lifts 0-bit f0_env > 185, breaking classical c5!)
        ped_grid = (0.34, 0.38, 0.42) if split_name == "train" else (0.36, 0.40)
        for ped in ped_grid:
            for width in (10, 6):
                for btn in buttons[:2]:
                    b_counter += 1
                    seed = base_seed + 3000 + b_counter * 31
                    iq_f, truth = generate_analog_rf_burst(
                        MOD_OOK_PWM, btn, amp=0.88, cfo_brads=3.0, pedestal=ped,
                        echo_alpha=0.18, echo_delay=2, snr_db=20.0, seed=seed,
                    )
                    b_rows, iq_q = extract_burst_symbol_rows(
                        iq_f, truth, mod=MOD_OOK_PWM, width=width, scenario="multipath_pwm",
                        burst_id=f"{split_name}_mp_{b_counter}",
                    )
                    dst.extend(b_rows)
                    if split_name == "holdout" and width == 10:
                        holdout_bursts.append({
                            "scenario": "multipath_pwm",
                            "mod": MOD_OOK_PWM,
                            "width": 10,
                            "button_id": btn,
                            "iq_q": iq_q,
                        })

        # 4. Out-of-Domain wideband jammer bursts
        n_jam = 6 if split_name == "train" else 4
        for j in range(n_jam):
            b_counter += 1
            seed = base_seed + 5000 + b_counter * 37
            iq_f, truth = generate_analog_rf_burst(
                MOD_IDLE, buttons[0], amp=0.88, snr_db=16.0, jammer=True, seed=seed
            )
            b_rows, _ = extract_burst_symbol_rows(
                iq_f, truth, mod=MOD_IDLE, width=10 if j % 2 == 0 else 6,
                jammer=True, scenario="jammer", burst_id=f"{split_name}_jam_{b_counter}",
            )
            dst.extend(b_rows)

    return {
        "train_rows": train_rows,
        "holdout_rows": holdout_rows,
        "paired_ceiling_rows": paired_ceiling_rows,
        "holdout_bursts": holdout_bursts,
    }


def score_decision_fn(rows: list[dict[str, Any]], fn: Any, *, locked: bool = False) -> dict[str, float]:
    """Compute modulation accuracy, active-bit accuracy, combined accuracy, and OOD accuracy."""
    in_dom = [r for r in rows if r["ood_vote"] == 0]
    active_sym = [r for r in in_dom if r["mod_class"] != MOD_IDLE]

    mod_hits = 0
    joint_hits = 0
    for r in in_dom:
        dec = fn(r, r["mod_class"] if locked else MOD_IDLE)
        mod_ok = (dec.mod_vote == r["mod_class"])
        if mod_ok:
            mod_hits += 1
        if r["mod_class"] == MOD_QPSK:
            bit_ok = (dec.bit_b1 == r["bit_b1"] and dec.bit_b0 == r["bit_b0"])
        elif r["mod_class"] == MOD_IDLE:
            bit_ok = (dec.bit_b1 == 0 and dec.bit_b0 == 0)
        else:
            bit_ok = (dec.bit_b1 == r["bit_b1"] and dec.bit_b0 == 0)
        if (locked or mod_ok) and bit_ok:
            joint_hits += 1

    bit_hits = 0
    for r in active_sym:
        dec = fn(r, r["mod_class"])
        if r["mod_class"] == MOD_QPSK:
            ok = (dec.bit_b1 == r["bit_b1"] and dec.bit_b0 == r["bit_b0"])
        else:
            ok = (dec.bit_b1 == r["bit_b1"] and dec.bit_b0 == 0)
        if ok:
            bit_hits += 1

    ood_hits = sum(1 for r in rows if fn(r, MOD_IDLE).ood_vote == r["ood_vote"])
    return {
        "mod_acc": mod_hits / max(1, len(in_dom)),
        "locked_bit_acc": bit_hits / max(1, len(active_sym)),
        "joint_acc": joint_hits / max(1, len(in_dom)),
        "ood_acc": ood_hits / max(1, len(rows)),
    }


class SiliconCompilerM2Tests(unittest.TestCase):
    """Comprehensive hardware-in-the-loop tests for Builder C (`compiler/`)."""

    DATA: dict[str, Any] = {}
    GBDT_MODEL: dict[str, Any] = {}
    GBDT_FIT_SECONDS: float = 0.0
    LOGICNET_MODEL: dict[str, Any] = {}
    LOGICNET_FIT_SECONDS: float = 0.0
    PARITY_VECTORS: list[dict[str, Any]] = []
    SYNTH_STATS: dict[str, Any] = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls.DATA = build_compiler_datasets()
        train_rows = cls.DATA["train_rows"]
        holdout_rows = cls.DATA["holdout_rows"]

        t0 = time.perf_counter()
        cls.GBDT_MODEL = fit_gbdt(train_rows)
        cls.GBDT_FIT_SECONDS = time.perf_counter() - t0

        t1 = time.perf_counter()
        cls.LOGICNET_MODEL = fit_logicnet(train_rows)
        cls.LOGICNET_FIT_SECONDS = time.perf_counter() - t1

        # Assemble 5,400+ hardware parity vectors spanning holdout, train, all locked_mod values,
        # and random full-range signed-14b corner vectors.
        rng = random.Random(20261225)
        vecs: list[dict[str, Any]] = []
        for idx, r in enumerate(holdout_rows + train_rows):
            vecs.append({**r, "locked_mod": idx % 6})
        while len(vecs) < 5400:
            rand_w = {name: rng.randint(-600, 600) for name in FEATURE_NAMES}
            rand_w["raw_dphi_sum16"] = rng.randint(-800, 800)
            rand_w["raw_psk_cos"] = rng.randint(-300, 300)
            rand_w["raw_psk_sin"] = rng.randint(-300, 300)
            vecs.append({**rand_w, "locked_mod": rng.randint(0, 5)})
        # Add extreme 14-bit signed boundary vectors (-8192, +8191, 0)
        for extreme in (-8192, -8191, -1, 0, 1, 8190, 8191):
            w_ext = {name: extreme for name in FEATURE_NAMES}
            vecs.append({**w_ext, "locked_mod": MOD_IDLE})
        cls.PARITY_VECTORS = vecs

    def test_01_workshop_xray_classical_baseline_zero_bugs(self) -> None:
        from compiler.workshop_bridge import DEFAULT_WORKSHOP_DIR

        env = {**os.environ, "TMPDIR": "/tmp"}
        before_st = (
            subprocess.run(
                ["git", "-C", str(DEFAULT_WORKSHOP_DIR), "status", "--porcelain"],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            ).stdout
            if DEFAULT_WORKSHOP_DIR.is_dir()
            else ""
        )

        cert = xray_classical_baseline()
        serialized = json.dumps(cert, sort_keys=True)
        self.assertTrue(len(serialized) > 100)
        self.assertTrue(cert["verified"])
        self.assertTrue(cert["totality_ok"])
        self.assertEqual(cert["dead_branch_lines"], [])
        self.assertEqual(cert["unharvested_conditions"], [])
        self.assertGreater(cert["cells_checked"], 10000)
        self.assertGreaterEqual(len(cert["harvested_axes"]), 10)
        self.assertEqual(len(cert["table_sha256"]), 64)
        self.assertTrue(cert["ood_gate_certificate"]["totality_ok"])
        self.assertEqual(cert["ood_gate_certificate"]["dead_branch_lines"], [])

        # Also prove standalone zero-dependency fallback works when sibling checkout is absent!
        standalone_ws = Path("/tmp/nonexistent_specialist_workshop_standalone_probe")
        fb_cert = xray_classical_baseline(workshop_dir=standalone_ws)
        self.assertTrue(fb_cert["verified"])
        self.assertTrue(fb_cert["totality_ok"])
        self.assertEqual(fb_cert["dead_branch_lines"], [])
        self.assertEqual(fb_cert["provenance"]["workshop_dir"], "builtin-stdlib-fallback")

        # Confirm Specialist Workshop checkout had zero files added or altered by our bridge
        after_st = (
            subprocess.run(
                ["git", "-C", str(DEFAULT_WORKSHOP_DIR), "status", "--porcelain"],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            ).stdout
            if DEFAULT_WORKSHOP_DIR.is_dir()
            else ""
        )
        self.assertEqual(before_st, after_st)

    def test_02_workshop_quantization_ceiling_and_diagnostic_tree(self) -> None:
        paired = self.DATA["paired_ceiling_rows"]
        self.assertGreaterEqual(len(paired), 400)
        report = measure_quantization_ceiling(paired, target_accuracy=0.88)
        json.dumps(report, sort_keys=True)

        stage_names = [s["stage_name"] for s in report["stages"]]
        self.assertEqual(
            stage_names,
            [
                "iq_10bit_features",
                "iq_6bit_features",
                "iq_4bit_features",
                "naive_uncompensated_2feat",
            ],
        )
        accs = [s["attainable_accuracy"] for s in report["stages"]]
        self.assertGreater(accs[0], 0.94)
        self.assertGreater(accs[2], 0.85)
        self.assertLess(accs[3], 0.60)
        self.assertEqual(report["bottleneck_stage"], "naive_uncompensated_2feat")
        self.assertTrue(len(report["top_field_rescues"]) > 0)
        self.assertGreater(report["top_field_rescues"][0]["accuracy_gain"], 0.15)

        diag_tree = fit_workshop_diagnostic_tree(
            self.DATA["train_rows"][:1200],
            feature_names=FEATURE_NAMES,
            max_depth=4,
        )
        json.dumps(diag_tree, sort_keys=True)
        self.assertGreater(diag_tree["split_count"], 3)
        self.assertGreater(diag_tree["train_accuracy"], 0.80)
        self.assertEqual(len(diag_tree["provenance"]["head_commit"]), 40)

    def test_03_gbdt_speed_structure_and_rf_accuracy_lift(self) -> None:
        train_rows = self.DATA["train_rows"]
        holdout = self.DATA["holdout_rows"]
        self.assertGreaterEqual(len(train_rows), 3000)
        self.assertLess(self.GBDT_FIT_SECONDS, 1.5, f"GBDT fit took {self.GBDT_FIT_SECONDS:.3f}s")

        # JSON serializable + strict comparator bank & signed [10:0] safety bounds
        json.dumps(self.GBDT_MODEL, sort_keys=True)
        self.assertEqual(self.GBDT_MODEL["depth"], 4)
        self.assertLessEqual(self.GBDT_MODEL["unique_comparator_count"], 24)
        self.assertGreater(self.GBDT_MODEL["deduplicated_comparators_saved"], 16)

        # Verify worst-case sum across all trees + bias fits strictly in signed [10:0] [-1024..1023]
        for h_name, b_val in self.GBDT_MODEL["head_biases"].items():
            max_pos = int(b_val)
            min_neg = int(b_val)
            for tree in self.GBDT_MODEL["trees"]:
                if h_name in tree["leaves"]:
                    tbl = tree["leaves"][h_name]
                    self.assertEqual(len(tbl), 16)
                    self.assertTrue(all(-127 <= v <= 127 for v in tbl))
                    max_pos += max(tbl)
                    min_neg += min(tbl)
            self.assertGreaterEqual(min_neg, -1024)
            self.assertLessEqual(max_pos, 1023)

        gbdt_fn = lambda r, lm: evaluate_gbdt_python(self.GBDT_MODEL, r, lm)

        # 1) CFO slice lift vs classical baseline
        cfo_all = [r for r in holdout if r["scenario"] == "cfo"]
        cfo_psk = [r for r in cfo_all if r["mod_class"] in (MOD_BPSK, MOD_QPSK)]
        cls_cfo_all = score_decision_fn(cfo_all, classical_core_decide)
        gbdt_cfo_all = score_decision_fn(cfo_all, gbdt_fn)
        cls_cfo_psk = score_decision_fn(cfo_psk, classical_core_decide)
        gbdt_cfo_psk = score_decision_fn(cfo_psk, gbdt_fn)
        self.assertLess(cls_cfo_all["joint_acc"], 0.60)
        self.assertGreater(gbdt_cfo_all["joint_acc"], 0.92)
        self.assertLess(cls_cfo_psk["locked_bit_acc"], 0.20)
        self.assertGreater(gbdt_cfo_psk["locked_bit_acc"], 0.96)
        self.assertGreater(gbdt_cfo_psk["joint_acc"] - cls_cfo_psk["joint_acc"], 0.50)

        # 2) Multipath pedestal OOK_PWM lift vs classical baseline
        mp_pwm = [r for r in holdout if r["scenario"] == "multipath_pwm"]
        cls_mp = score_decision_fn(mp_pwm, classical_core_decide)
        gbdt_mp = score_decision_fn(mp_pwm, gbdt_fn)
        self.assertLess(cls_mp["locked_bit_acc"], 0.55)
        self.assertGreater(gbdt_mp["locked_bit_acc"], 0.95)
        self.assertGreater(gbdt_mp["joint_acc"], 0.95)

        # 3) 4-bit CORDIC ripple FSK2 & BPSK classification (> 95% burst lock & > 40% symbol lift!)
        w4_fsk_bpsk = [
            r for r in holdout
            if r["width"] == 4 and r["scenario"] == "width4_ripple"
            and r["mod_class"] in (MOD_FSK2, MOD_BPSK)
        ]
        cls_w4 = score_decision_fn(w4_fsk_bpsk, classical_core_decide)
        gbdt_w4 = score_decision_fn(w4_fsk_bpsk, gbdt_fn)
        self.assertLess(cls_w4["mod_acc"], 0.55)
        self.assertGreater(gbdt_w4["mod_acc"] - cls_w4["mod_acc"], 0.35)
        self.assertGreater(gbdt_w4["locked_bit_acc"], 0.98)

        w4_bursts = [b for b in self.DATA["holdout_bursts"] if b["width"] == 4]
        cls_w4_lock = sum(
            1 for b in w4_bursts
            if any(r["frame_valid"] == 1 and r["locked_mod"] == b["mod"]
                   for r in simulate_receiver_stream(b["iq_q"], width=4, core_fn=classical_core_decide))
        ) / len(w4_bursts)
        gbdt_w4_lock = sum(
            1 for b in w4_bursts
            if any(r["frame_valid"] == 1 and r["locked_mod"] == b["mod"]
                   for r in simulate_receiver_stream(b["iq_q"], width=4, core_fn=gbdt_fn))
        ) / len(w4_bursts)
        self.assertLessEqual(cls_w4_lock, 0.55)
        self.assertGreater(gbdt_w4_lock, 0.95)

        # 4) Overall holdout & OOD jammer anomaly accuracy
        overall_gbdt = score_decision_fn(holdout, gbdt_fn)
        self.assertGreater(overall_gbdt["joint_acc"], 0.93)
        self.assertGreater(overall_gbdt["ood_acc"], 0.98)

    def test_04_logicnet_structure_and_rf_accuracy_lift(self) -> None:
        holdout = self.DATA["holdout_rows"]
        json.dumps(self.LOGICNET_MODEL, sort_keys=True)
        self.assertEqual(self.LOGICNET_MODEL["num_sensors"], 16)
        self.assertEqual(self.LOGICNET_MODEL["num_hidden"], 12)
        for hid in self.LOGICNET_MODEL["hidden_neurons"]:
            self.assertLessEqual(len(hid["fanin"]), 6)
        for out_n in self.LOGICNET_MODEL["output_neurons"]:
            self.assertLessEqual(len(out_n["fanin"]), 6)

        # Verify mod_vote output LUTs never produce invalid modulation codes 6 or 7 on ANY minterm
        m2 = int(self.LOGICNET_MODEL["output_neurons"][0]["lut_hex"], 16)
        m1 = int(self.LOGICNET_MODEL["output_neurons"][1]["lut_hex"], 16)
        m0 = int(self.LOGICNET_MODEL["output_neurons"][2]["lut_hex"], 16)
        for addr in range(64):
            code = (((m2 >> addr) & 1) << 2) | (((m1 >> addr) & 1) << 1) | ((m0 >> addr) & 1)
            self.assertLessEqual(code, 5, f"Invalid mod_vote={code} at minterm {addr}")

        ln_fn = lambda r, lm: evaluate_logicnet_python(self.LOGICNET_MODEL, r, lm)

        cfo_all = [r for r in holdout if r["scenario"] == "cfo"]
        cfo_psk = [r for r in cfo_all if r["mod_class"] in (MOD_BPSK, MOD_QPSK)]
        cls_cfo_all = score_decision_fn(cfo_all, classical_core_decide)
        ln_cfo_all = score_decision_fn(cfo_all, ln_fn)
        cls_cfo_psk = score_decision_fn(cfo_psk, classical_core_decide)
        ln_cfo_psk = score_decision_fn(cfo_psk, ln_fn)
        self.assertGreater(ln_cfo_all["joint_acc"], 0.92)
        self.assertGreater(ln_cfo_all["joint_acc"] - cls_cfo_all["joint_acc"], 0.35)
        self.assertGreater(ln_cfo_psk["locked_bit_acc"], 0.96)
        self.assertGreater(ln_cfo_psk["joint_acc"] - cls_cfo_psk["joint_acc"], 0.50)

        mp_pwm = [r for r in holdout if r["scenario"] == "multipath_pwm"]
        cls_mp = score_decision_fn(mp_pwm, classical_core_decide)
        ln_mp = score_decision_fn(mp_pwm, ln_fn)
        self.assertGreater(ln_mp["locked_bit_acc"], 0.95)
        self.assertGreater(ln_mp["locked_bit_acc"] - cls_mp["locked_bit_acc"], 0.40)

        w4_fsk_bpsk = [
            r for r in holdout
            if r["width"] == 4 and r["scenario"] == "width4_ripple"
            and r["mod_class"] in (MOD_FSK2, MOD_BPSK)
        ]
        cls_w4 = score_decision_fn(w4_fsk_bpsk, classical_core_decide)
        ln_w4 = score_decision_fn(w4_fsk_bpsk, ln_fn)
        self.assertGreater(ln_w4["mod_acc"] - cls_w4["mod_acc"], 0.35)
        self.assertGreater(ln_w4["locked_bit_acc"], 0.96)

        w4_bursts = [b for b in self.DATA["holdout_bursts"] if b["width"] == 4]
        ln_w4_lock = sum(
            1 for b in w4_bursts
            if any(r["frame_valid"] == 1 and r["locked_mod"] == b["mod"]
                   for r in simulate_receiver_stream(b["iq_q"], width=4, core_fn=ln_fn))
        ) / len(w4_bursts)
        self.assertGreater(ln_w4_lock, 0.95)

        overall_ln = score_decision_fn(holdout, ln_fn)
        self.assertGreater(overall_ln["joint_acc"], 0.93)
        self.assertGreater(overall_ln["ood_acc"], 0.98)

    def test_05_end_to_end_streaming_packet_recovery_lift(self) -> None:
        bursts = self.DATA["holdout_bursts"]
        self.assertGreaterEqual(len(bursts), 10)
        gbdt_fn = lambda w, lm: evaluate_gbdt_python(self.GBDT_MODEL, w, lm)
        ln_fn = lambda w, lm: evaluate_logicnet_python(self.LOGICNET_MODEL, w, lm)

        cls_ok = 0
        gbdt_ok = 0
        ln_ok = 0
        for b in bursts:
            for idx, fn in enumerate((classical_core_decide, gbdt_fn, ln_fn)):
                tr = simulate_receiver_stream(b["iq_q"], width=b["width"], core_fn=fn)
                valid_frames = [
                    r for r in tr
                    if r["frame_valid"] == 1 and r["crc_ok"] == 1 and r["rx_button"] == b["button_id"]
                ]
                if valid_frames:
                    if idx == 0:
                        cls_ok += 1
                    elif idx == 1:
                        gbdt_ok += 1
                    else:
                        ln_ok += 1

        self.assertLess(cls_ok, len(bursts) // 2)
        self.assertGreater(gbdt_ok, cls_ok)
        self.assertGreater(ln_ok, cls_ok)
        self.assertGreaterEqual(gbdt_ok, int(0.85 * len(bursts)))
        self.assertGreaterEqual(ln_ok, int(0.80 * len(bursts)))

    def test_06_sv_port_contract_and_5000_vector_vvp_parity(self) -> None:
        port_block = "\n".join(PORT_DECLARATION_LINES)
        sv_gbdt_shared = emit_gbdt_sv(self.GBDT_MODEL, share_comparators=True)
        sv_gbdt_unshared = emit_gbdt_sv(self.GBDT_MODEL, share_comparators=False)
        sv_logicnet = emit_logicnet_sv(self.LOGICNET_MODEL)

        for sv_code in (sv_gbdt_shared, sv_gbdt_unshared, sv_logicnet):
            self.assertIn(port_block, sv_code)
            code_no_attr = sv_code.replace("(*", "").replace("*)", "")
            self.assertNotIn("*", code_no_attr, "SystemVerilog must contain 0 '*' multipliers")
            # Confirm learned cores never reference raw uncompensated wires in logic expressions
            body_after_ports = sv_code.split(port_block, 1)[1]
            self.assertNotIn("raw_dphi_sum16", body_after_ports)
            self.assertNotIn("raw_psk_cos", body_after_ports)
            self.assertNotIn("raw_psk_sin", body_after_ports)

        # Confirm LogicNet LUT fabric contains ZERO '+', '-', '*' arithmetic operators
        fabric_section = sv_logicnet.split("module logicnet_lut_fabric", 1)[1].split("endmodule", 1)[0]
        code_lines = [
            ln.split("//", 1)[0]
            for ln in fabric_section.splitlines()
            if not ln.strip().startswith("//")
        ]
        # Strip port bit-range declarations `[15:0]`, `[2:0]`, `[5:0]` before scanning operators
        stripped_fabric = "\n".join(code_lines)
        self.assertNotIn("+", stripped_fabric)
        self.assertNotIn("-", stripped_fabric)
        self.assertNotIn("*", stripped_fabric)

        self.assertGreaterEqual(len(self.PARITY_VECTORS), 5000)

        gbdt_ref = lambda w, lm: evaluate_gbdt_python(self.GBDT_MODEL, w, lm)
        ln_ref = lambda w, lm: evaluate_logicnet_python(self.LOGICNET_MODEL, w, lm)

        res_gbdt_shared = verify_sv_parity_vvp(sv_gbdt_shared, self.PARITY_VECTORS, gbdt_ref)
        self.assertEqual(res_gbdt_shared["mismatch_count"], 0, f"{res_gbdt_shared['mismatches']}")

        res_gbdt_unshared = verify_sv_parity_vvp(sv_gbdt_unshared, self.PARITY_VECTORS, gbdt_ref)
        self.assertEqual(res_gbdt_unshared["mismatch_count"], 0, f"{res_gbdt_unshared['mismatches']}")

        res_ln = verify_sv_parity_vvp(sv_logicnet, self.PARITY_VECTORS, ln_ref)
        self.assertEqual(res_ln["mismatch_count"], 0, f"{res_ln['mismatches']}")

    def test_07_compiler_mutants_100_percent_killed(self) -> None:
        mut_report = verify_compiler_mutants(
            self.GBDT_MODEL,
            self.LOGICNET_MODEL,
            self.PARITY_VECTORS[:1200],
        )
        self.assertTrue(mut_report["all_killed"], f"Surviving mutants: {mut_report}")
        self.assertEqual(mut_report["kill_rate"], 1.0)
        self.assertEqual(mut_report["killed_mutants"], 3)

        # Confirm cmp_lt first counterexample occurs when comparator 0's feature == threshold
        comp0 = self.GBDT_MODEL["shared_comparators"][0]
        cmp_lt_entry = next(m for m in mut_report["mutants"] if m["name"] == "gbdt_cmp_lt")
        cx = cmp_lt_entry["first_counterexample"]
        self.assertIsNotNone(cx)
        self.assertEqual(cx["features"][comp0["feature"]], comp0["threshold"])

    def test_08_yosys_ice40_and_xc7_synthesis_and_sharing_savings(self) -> None:
        sv_gbdt_shared = emit_gbdt_sv(self.GBDT_MODEL, share_comparators=True)
        sv_gbdt_unshared = emit_gbdt_sv(self.GBDT_MODEL, share_comparators=False)
        sv_logicnet = emit_logicnet_sv(self.LOGICNET_MODEL)

        syn_shared = synthesize_sv_yosys(sv_gbdt_shared)
        syn_unshared = synthesize_sv_yosys(sv_gbdt_unshared)
        syn_logicnet = synthesize_sv_yosys(sv_logicnet)

        type(self).SYNTH_STATS = {
            "gbdt_shared": syn_shared,
            "gbdt_unshared": syn_unshared,
            "logicnet": syn_logicnet,
        }

        # 1) 0 DSP multipliers across all targets & architectures
        self.assertTrue(syn_shared["zero_dsp_multipliers"])
        self.assertTrue(syn_unshared["zero_dsp_multipliers"])
        self.assertTrue(syn_logicnet["zero_dsp_multipliers"])

        # 2) Measurable LUT + carry savings from Shared Threshold Comparator Bank
        self.assertLess(syn_shared["ice40"]["lut_cells"], syn_unshared["ice40"]["lut_cells"])
        self.assertLess(syn_shared["ice40"]["carry_cells"], syn_unshared["ice40"]["carry_cells"])
        self.assertLess(syn_shared["xc7"]["lut_cells"], syn_unshared["xc7"]["lut_cells"])
        self.assertLess(syn_shared["xc7"]["carry_cells"], syn_unshared["xc7"]["carry_cells"])

        # 3) Zero CARRY4 / SB_CARRY cells inside LogicNet LUT layers!
        fabric = syn_logicnet["logicnet_lut_fabric"]
        self.assertEqual(fabric["ice40_carry"], 0)
        self.assertEqual(fabric["xc7_carry"], 0)
        self.assertGreater(fabric["ice40_lut4"], 0)
        self.assertGreater(sum(fabric["xc7_cells"].values()), 0)

    def test_09_zero_escape_hatches(self) -> None:
        root = Path(__file__).resolve().parents[2]
        py_files = sorted((root / "compiler").glob("*.py")) + sorted(
            (root / "tests" / "compiler").glob("*.py")
        )
        self.assertGreaterEqual(len(py_files), 7)
        findings = scan_escape_hatches(py_files)
        self.assertEqual(findings, [], f"Escape hatches detected: {findings}")

    def test_10_stdlib_fallback_xray_detects_reassigned_dead_branch(self) -> None:
        from compiler.workshop_bridge import _load_workshop_readonly

        def _reassigned_dead_policy(x: int) -> str:
            x = 0
            if x <= 0:
                return "A"
            return "B"

        _, ws_xray_fb, _, _ = _load_workshop_readonly(Path("/tmp/nonexistent_standalone_ws"))
        rep_fb = ws_xray_fb.xray_policy_function(
            _reassigned_dead_policy,
            action_order=("A", "B"),
        )
        self.assertFalse(rep_fb.initial_certificate.verified)
        self.assertGreaterEqual(len(rep_fb.dead_branch_lines), 1)

        def _unauthorized_ifexp_policy(x: int) -> str:
            return "BAD" if x == 1 else "A"

        rep_bad_act = ws_xray_fb.xray_policy_function(
            _unauthorized_ifexp_policy,
            action_order=("A",),
        )
        self.assertFalse(rep_bad_act.initial_certificate.verified)
        self.assertFalse(rep_bad_act.initial_certificate.totality_ok)

        def _augassign_fallthrough_policy(x: int) -> str:
            x -= 100
            if x != 0:
                return "A"

        rep_aug = ws_xray_fb.xray_policy_function(
            _augassign_fallthrough_policy,
            action_order=("A",),
        )
        self.assertFalse(rep_aug.initial_certificate.verified)
        self.assertFalse(rep_aug.initial_certificate.totality_ok)

        # Prove standalone fallback `xray_classical_baseline` produces 100% JSON-serializable output (zero raw Fraction leaks)
        fb_base_cert = xray_classical_baseline(workshop_dir=Path("/tmp/nonexistent_standalone_ws"))
        fb_json = json.dumps(fb_base_cert, sort_keys=True)
        self.assertGreater(len(fb_json), 200)
        self.assertTrue(fb_base_cert["verified"])

        def _bigint_augassign_fallthrough_policy(x: int) -> str:
            x -= 100000000000000003
            if x != 0:
                return "A"

        rep_big = ws_xray_fb.xray_policy_function(
            _bigint_augassign_fallthrough_policy,
            action_order=("A",),
        )
        self.assertFalse(rep_big.initial_certificate.verified)
        self.assertFalse(rep_big.initial_certificate.totality_ok)

        # [Round-45] Integer-domain parity constraint `2*x == 1` on `x: int` has no integer witness
        def _int_unreachable_half_policy(x: int) -> str:
            return "B" if 2 * x == 1 else "A"

        rep_int_half = ws_xray_fb.xray_policy_function(
            _int_unreachable_half_policy,
            action_order=("A", "B"),
        )
        self.assertFalse(rep_int_half.initial_certificate.verified)

        def _float_reachable_half_policy(x: float) -> str:
            return "B" if 2 * x == 1 else "A"

        rep_flt_half = ws_xray_fb.xray_policy_function(
            _float_reachable_half_policy,
            action_order=("A", "B"),
        )
        self.assertTrue(rep_flt_half.initial_certificate.verified)


if __name__ == "__main__":
    unittest.main()
