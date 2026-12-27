"""Cost a one-feature rule and a compiled model on the same labeled events."""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import tempfile

from . import compile_dataset_to_logicnet_sv, evaluate_compiled_logicnet, tapeout_sv_to_cmos130


def _regions(means: dict[int, Fraction]) -> tuple[list[tuple[int, int]], int]:
    """Turn nearest-mean decisions into inclusive integer cuts. Lower label wins ties."""
    if len(set(means.values())) != len(means) or len(means) < 2:
        raise ValueError("Choose a feature with distinct training means for at least two classes.")
    order = sorted(means, key=means.get)
    cuts = []
    for left, right in zip(order, order[1:]):
        mid = (means[left] + means[right]) / 2
        upper = mid.numerator // mid.denominator
        if mid.denominator == 1 and right < left:
            upper -= 1
        cuts.append((upper, left))
    return cuts, order[-1]


def _check_predictions(sources: list[Path], rows: list[dict], names: list[str], bits: int,
                       expected: list[tuple[int, int]]) -> None:
    """Compare both class outputs with Python before comparing RTL with mapped gates."""
    with tempfile.TemporaryDirectory() as tmp:
        bench = Path(tmp) / "test.sv"
        data = Path(tmp) / "vectors.hex"
        ports = ", ".join(f"x[{i}]" for i in range(len(names)))
        bench.write_text(f"""module test;
  reg signed [13:0] x [0:{len(names)-1}];
  wire [{bits-1}:0] a,b;
  level_rule fixed_dut({ports},a);
  learned learned_dut({ports},b);
  integer i,j,f;
  initial begin
    f=$fopen("vectors.hex","r");
    for (i=0; i<{len(rows)}; i=i+1) begin
      for (j=0; j<{len(names)}; j=j+1)
        if ($fscanf(f,"%h",x[j])!=1) $fatal(1,"missing input");
      #1 $display("%0d %0d",a,b);
    end
  end
endmodule
""", encoding="utf-8")
        data.write_text("".join(f"{r['features'][k] & 0x3fff:x}\n" for r in rows for k in names))
        subprocess.run(["iverilog", "-g2012", "-s", "test", "-o", "test.vvp", *sources, bench],
                       cwd=tmp, check=True, timeout=60)
        result = subprocess.run(["vvp", "test.vvp"], cwd=tmp, check=True,
                                text=True, stdout=subprocess.PIPE, timeout=60)
        for i, (line, (a, b)) in enumerate(zip(result.stdout.splitlines(), expected, strict=True)):
            if line != f"{a} {b}":
                raise ValueError(f"RTL row {i} returned {line!r}, expected {a} {b}")


def compare(dataset: Path, feature: str, out: Path) -> dict:
    """Use training sessions for fitting and holdout sessions for measurement."""
    rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or not all(isinstance(r, dict) and isinstance(r.get("features"), dict) for r in rows):
        raise ValueError("Expected one JSON object with features per line.")
    for r in rows:
        if feature not in r["features"] or r.get("split") not in {"train", "val", "holdout"}:
            raise ValueError(f"Each reading needs {feature!r} and a train, val or holdout split.")
        if any(type(x) is not int or not -8192 <= x <= 8191 for x in r["features"].values()):
            raise ValueError("Readings must fit the signed 14-bit input range.")
    if not any(r["split"] == "holdout" for r in rows):
        raise ValueError("Keep at least one independent session for holdout.")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty output directory to preserve earlier results.")

    compiled = compile_dataset_to_logicnet_sv(rows, module_name="lut_core", verify_vvp=True)
    model = compiled["model"]
    names, bits = model["feature_names"], model["label_bits"]
    if feature not in names or not set(names).isdisjoint({"learned", "level_rule", "classifier"}):
        raise ValueError("Choose Verilog feature names distinct from the comparison modules.")
    labels = {r["label"] for r in rows}
    training = [r for r in rows if r["split"] == "train"]
    if labels != set(range(len(labels))) or labels != {r["label"] for r in training}:
        raise ValueError("Train on each label starting from zero.")
    means = {}
    for label in sorted(labels):
        xs = [r["features"][feature] for r in training if r["label"] == label]
        means[label] = Fraction(sum(xs), len(xs))
    cuts, last = _regions(means)

    # Both chips get the same inputs and expose only the class. Synthesis can drop
    # unused comparisons, including those used only by the model's debug output.
    inputs = "".join(f"  input wire signed [13:0] {k},\n" for k in names)
    ports = f"(\n{inputs}  output wire [{bits-1}:0] class_pred\n)"
    conditions = ""
    for upper, label in cuts:
        literal = ("-" if upper < 0 else "") + f"14'sd{abs(upper)}"
        conditions += f"    ({feature} <= {literal}) ? {bits}'d{label} :\n"
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    fixed, learned = out / "level_rule.sv", out / "learned.sv"
    fixed.write_text(f"module level_rule {ports};\n  assign class_pred =\n{conditions}    {bits}'d{last};\nendmodule\n")
    wires = ", ".join(f".{k}({k})" for k in names)
    learned.write_text(f"module learned {ports};\n  lut_core classifier({wires}, .class_pred(class_pred));\n"
                       f"endmodule\n\n{compiled['sv_source']}")
    expected = []
    for row in rows:
        x = row["features"][feature]
        baseline = min(means, key=lambda k: (abs(means[k] - x), k))
        expected.append((baseline, evaluate_compiled_logicnet(model, row["features"])["class_pred"]))
    _check_predictions([fixed, learned], rows, names, bits, expected)

    report = {"feature": feature, "training_means": {k: float(v) for k, v in means.items()},
              "inclusive_cuts": cuts, "above_last_cut": last, "splits": compiled["split_audit"],
              "rtl_rows_compared": len(rows)}
    held = [(r["label"], p) for r, p in zip(rows, expected) if r["split"] == "holdout"]
    for index, src in enumerate([fixed, learned]):
        chip = tapeout_sv_to_cmos130(src, src.stem, out / src.stem, vectors=[r["features"] for r in rows])
        if not chip["diagnosis"]["passed"]:
            raise ValueError(f"{src.stem} failed layout checks: {chip['diagnosis']['violations']}")
        stats, parity = chip["stats"], chip["parity"]
        report[src.stem] = {
            "holdout_errors": sum(y != p[index] for y, p in held),
            "false_alarms": sum(y == 0 and p[index] != 0 for y, p in held),
            "missed_events": sum(y != 0 and p[index] == 0 for y, p in held),
            "transistors": stats["transistor_count"],
            "active_area_um2": round(stats["active_cell_area_um2"], 2),
            "delay_ps": round(stats["critical_path_ps"], 1),
            "gate_vectors": parity["vectors_tested"], "gate_mismatches": parity["mismatches"],
            "fault_detected": parity["gate_mutant_killed"],
        }
    (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Foundry JSONL with label 0 for idle")
    parser.add_argument("--feature", required=True, help="Single feature for the nearest-mean rule")
    parser.add_argument("--out-dir", required=True, type=Path, help="New or empty results directory")
    args = parser.parse_args()
    try:
        result = compare(args.dataset, args.feature, args.out_dir)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(json.dumps({"passed": False, "error": str(exc)}))
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
