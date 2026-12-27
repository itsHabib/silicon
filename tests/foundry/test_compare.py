"""Decision-only comparison: one measured feature versus a learned classifier."""

from fractions import Fraction
import json
from pathlib import Path
import tempfile
import unittest

from silicon_foundry import generate_demo_burst_dataset
from silicon_foundry.compare import _regions, compare


class CompareReceivers(unittest.TestCase):
    def test_inclusive_cuts_preserve_negative_values_and_exact_ties(self):
        for means in ({2: Fraction(-8), 0: Fraction(-2), 1: Fraction(4)},
                      {1: Fraction(-7, 2), 2: Fraction(1), 0: Fraction(21, 4)}):
            cuts, last = _regions(means)
            for x in (-8192, *range(-10, 11), 8191):
                nearest = min(means, key=lambda k: (abs(means[k] - x), k))
                self.assertEqual(next((k for hi, k in cuts if x <= hi), last), nearest)
        with self.assertRaisesRegex(ValueError, 'distinct'):
            _regions({0: Fraction(1), 1: Fraction(1)})

    def test_reject_leakage_overflow_and_missing_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "events.jsonl"
            for defect, reason in (("overlap", "leakage"), ("overflow", "14-bit"), ("no-test", "holdout")):
                rows = generate_demo_burst_dataset()
                if defect == "overlap":
                    rows[-1]["group_id"] = rows[0]["group_id"]
                elif defect == "overflow":
                    rows[-1]["features"]["f0_env_mean"] = 8192
                else:
                    rows = [r for r in rows if r["split"] != "holdout"]
                dataset.write_text("".join(json.dumps(r) + "\n" for r in rows))
                with self.assertRaisesRegex(ValueError, reason):
                    compare(dataset, "f0_env_mean", Path(tmp) / "result")
                self.assertFalse((Path(tmp) / "result").exists())

    def test_demo_compares_only_classes_on_identical_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "events.jsonl"
            dataset.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in generate_demo_burst_dataset()))
            out = Path(tmp) / "result"
            report = compare(dataset, "f0_env_mean", out)
            self.assertEqual(report["splits"]["split_row_counts"]["holdout"], 30)
            self.assertEqual(report["rtl_rows_compared"], 180)
            for name in ("level_rule", "learned"):
                design = report[name]
                self.assertEqual(design["holdout_errors"], 0)
                self.assertEqual((design["gate_vectors"], design["gate_mismatches"]), (180, 0))
                self.assertTrue(design["fault_detected"])
                self.assertGreater(design["transistors"], 0)
                self.assertTrue((out / name / "wafer_3d.html").is_file())
            self.assertTrue((out / "comparison.json").is_file())
            with self.assertRaisesRegex(ValueError, 'empty output directory'):
                compare(dataset, "f0_env_mean", out)


if __name__ == "__main__":
    unittest.main()
