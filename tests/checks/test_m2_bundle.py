"""Independent Key-1 Audit of the Sealed Silicon Lab M2 Hardware Bundle (`tests/checks/`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import unittest
import wave

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"


class TestM2SealedBundleInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        latest_file = BUILD / "latest_m2.txt"
        if not latest_file.is_file():
            raise unittest.SkipTest("No build/latest_m2.txt present; run `python3 run_m2.py` first.")
        run_name = latest_file.read_text(encoding="utf-8").strip()
        cls.run_dir = BUILD / run_name
        cls.manifest = json.loads((cls.run_dir / "manifest.json").read_text(encoding="utf-8"))
        cls.summary = json.loads((cls.run_dir / "summary.json").read_text(encoding="utf-8"))

    def test_01_sha256_manifest_seals_every_artifact(self) -> None:
        actual_files = {
            str(p.relative_to(self.run_dir).as_posix())
            for p in self.run_dir.rglob("*")
            if p.is_file() and p.name != "manifest.json"
        }
        self.assertEqual(set(self.manifest.keys()), actual_files)
        for rel_path, expected_sha in self.manifest.items():
            digest = hashlib.sha256((self.run_dir / rel_path).read_bytes()).hexdigest()
            self.assertEqual(digest, expected_sha, f"Tampered or stale digest on {rel_path}")

    def test_02_vvp_cycle_parity_and_100pct_mutant_kills(self) -> None:
        pm = self.summary["parity_and_mutants"]
        self.assertEqual(self.summary["escape_hatches"], 0)
        self.assertGreaterEqual(pm["total_streaming_vvp_cycles_verified"], 500_000)
        self.assertEqual(pm["streaming_mismatches"], 0)
        self.assertGreaterEqual(pm["cordic_vectors_verified"], 30_000)
        self.assertEqual(pm["cordic_mismatches"], 0)
        self.assertGreaterEqual(pm["combinational_core_vectors_verified"], 5_000)
        self.assertEqual(pm["combinational_core_mismatches"], 0)
        self.assertEqual(pm["total_mutants_tested"], 8)
        self.assertEqual(pm["total_mutants_killed"], 8)

    def test_03_zero_dsp_multipliers_and_pareto_scaling_across_18_yosys_runs(self) -> None:
        pareto = self.summary["pareto"]
        matrix = pareto["synthesis_matrix"]
        self.assertEqual(len(matrix), 9)  # 3 architectures x 3 bit-widths x (iCE40 + XC7) = 18 Yosys runs
        by_arch: dict[str, dict[int, dict]] = {}
        for row in matrix:
            self.assertEqual(row["dsp_multipliers"], 0)
            self.assertGreater(row["lut4"], 500)
            self.assertGreater(row["lut_xc7_total"], 300)
            by_arch.setdefault(row["arch"], {})[row["width"]] = row

        for arch, widths in by_arch.items():
            self.assertGreater(widths[10]["lut4"], widths[6]["lut4"], arch)
            self.assertGreater(widths[6]["lut4"], widths[4]["lut4"], arch)
            self.assertGreater(widths[10]["dff_ice40"], widths[6]["dff_ice40"], arch)
            self.assertGreater(widths[6]["dff_ice40"], widths[4]["dff_ice40"], arch)

        sharing = pareto["comparator_sharing"]
        self.assertGreaterEqual(sharing["ice40_cmp_bank_lut4_saved_pct"], 35.0)
        self.assertLess(sharing["ice40_cmp_bank_lut4_saved_pct"], 100.0)
        self.assertGreaterEqual(sharing["xc7_cmp_bank_lut_saved_pct"], 35.0)
        self.assertLess(sharing["xc7_cmp_bank_lut_saved_pct"], 100.0)
        self.assertGreaterEqual(sharing["ice40_lut4_saved_pct"], 10.0)
        self.assertLess(sharing["ice40_lut4_saved_pct"], 100.0)
        self.assertGreaterEqual(sharing["xc7_lut_saved_pct"], 10.0)
        self.assertLess(sharing["xc7_lut_saved_pct"], 100.0)

        # Learned architectures decisively beat classical slicer across >=8 dB multi-impairment waterfall
        curves = pareto["curves"]
        self.assertGreater(
            curves["gbdt_ensemble_w10"]["high_snr_8_20db_success_pct"],
            curves["classical_slicer_w10"]["high_snr_8_20db_success_pct"] + 15.0,
        )
        self.assertGreater(
            curves["lut_logicnet_fsm_w10"]["high_snr_8_20db_success_pct"],
            curves["classical_slicer_w10"]["high_snr_8_20db_success_pct"] + 10.0,
        )

    def test_04_workshop_ast_xray_and_quantization_ceiling(self) -> None:
        wp = self.summary["workshop_proofs"]
        xray = wp["classical_xray"]
        self.assertTrue(xray["verified"])
        self.assertTrue(xray["totality_ok"])
        self.assertEqual(xray["dead_branch_lines"], [])
        self.assertGreaterEqual(xray["cells_checked"], 50_000)

        stages = {s["stage_name"]: s["attainable_accuracy"] for s in wp["quantization_ceiling"]["stages"]}
        self.assertGreaterEqual(stages["iq_10bit_features"], stages["iq_6bit_features"])
        self.assertGreaterEqual(stages["iq_6bit_features"], stages["iq_4bit_features"])
        self.assertGreater(stages["iq_4bit_features"], stages["naive_uncompensated_2feat"] + 0.30)

    def test_05_scenarios_safety_guards_and_acoustic_wav_files(self) -> None:
        scenarios = {s["name"]: s for s in self.summary["scenarios"]}
        self.assertGreaterEqual(len(scenarios), 10)

        # Clean & 1-cycle SEU pass all 3 with 0 false OOD alert
        for sname in ("clean_fsk_mute", "acoustic_ota_qpsk_home", "fault_seu_1cycle"):
            for arch, out in scenarios[sname]["outcomes"].items():
                self.assertEqual(out["exact_match"], 1, f"{sname} {arch}")
                self.assertEqual(out["ood_alert"], 0, f"{sname} {arch}")

        # CFO & multipath break classical (with 0 spurious OOD alert) while both learned silicon cores recover packet + CRC-8
        for sname in ("cfo_fsk_mute", "multipath_pwm_power"):
            self.assertEqual(scenarios[sname]["outcomes"]["classical_slicer"]["exact_match"], 0)
            self.assertEqual(scenarios[sname]["outcomes"]["classical_slicer"]["ood_alert"], 0)
            self.assertEqual(scenarios[sname]["outcomes"]["gbdt_ensemble"]["exact_match"], 1)
            self.assertEqual(scenarios[sname]["outcomes"]["lut_logicnet_fsm"]["exact_match"], 1)

        # Clock-drifted Manchester + pedestal & 4-bit DBPSK + CFO recovered by LUT-LogicNet + FSM
        for sname in ("drift_manch_volup", "trunc4_bpsk_ok"):
            self.assertEqual(scenarios[sname]["outcomes"]["classical_slicer"]["exact_match"], 0)
            self.assertEqual(scenarios[sname]["outcomes"]["lut_logicnet_fsm"]["exact_match"], 1)
            self.assertEqual(scenarios[sname]["outcomes"]["lut_logicnet_fsm"]["ood_alert"], 0)

        # Jammers & sustained bursts assert ood_alert=1 with ZERO false command decode
        for sname in ("jammer_ood_burst", "fault_impulse_burst", "fault_rpitx_jammer"):
            for arch, out in scenarios[sname]["outcomes"].items():
                self.assertEqual(out["ood_alert"], 1, f"{sname} {arch}")
                self.assertEqual(out["exact_match"], 0, f"{sname} {arch}")

        # All 5 acoustic 48 kHz (9.6 kHz carrier) WAV presets exist and are valid 16-bit PCM WAVs
        presets = self.summary["acoustic_presets"]
        self.assertEqual(len(presets), 5)
        for p in presets:
            self.assertTrue(p["vvp_verified"])
            self.assertTrue(p["crc_ok"])
            wav_path = self.run_dir / p["wav_file"]
            with wave.open(str(wav_path), "rb") as wf:
                self.assertEqual(wf.getframerate(), 48_000)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getnchannels(), 1)
                self.assertGreaterEqual(wf.getnframes(), 5_280)


if __name__ == "__main__":
    unittest.main()
