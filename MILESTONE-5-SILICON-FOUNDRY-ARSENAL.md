# Milestone 5 — Silicon Foundry and portable checks

## Start here

Use the [demo](README.md#build-your-first-circuit) to turn labeled readings into a simulated chip. Change the input data, inspect classification errors and verify the generated circuit against the Python predictions.

The demo separates three questions. Does the classifier generalize to other recordings? Does the implementation return the same bits? Are the drawn wires connected correctly?

The checks cover a supported subset of SystemVerilog, the included cell library and supplied vectors. Passing them does not establish fabrication readiness.

Use `python3 -m silicon_foundry demo --out-dir build/demo` to generate 180 examples. The file `build/demo/demo_burst_dataset.jsonl` has one reading per line. A shorter example with two features follows.

```json
{"group_id":"recording_07","split":"train","features":{"duration_ticks":35,"gap_ticks":106},"label":2}
```

Use the same feature names throughout and 14-bit signed integer readings by default. Give every row from a recording the same ID and split. Include all classes in training. Set aside separate sessions for tuning (`val`) and testing (`holdout`). Use class 0 for idle and consecutive positive integers for the event classes. Read `lut_compiler.accuracy.holdout` in `build/demo/report.json` for held-out accuracy and `lut_compiler.vvp.mismatches` for RTL disagreements. The [worked comparison](README.md#would-two-thresholds-do-the-job) shows how to measure mistakes and circuit cost separately.

## Architecture & Deliverables

### 1. Unified Foundry CLI & Library (`silicon_foundry/`)
- `python3 -m silicon_foundry diagnose <input.json_or_sv> [--out diagnosis.json]`:
  - Reports one of five regimes. Read the JSON result even on exit 0. Malformed files produce exit 2.
    1. `DSP_MULTIPLIER_TRAP` (`*`, `/`, `%`, or inferred DSP multipliers detected)
    2. `BIT_EXACT_PARITY_DRIFT` (`vvp` RTL or post-synth gate-level mismatches `> 0`, group-split leakage, or unkilled planted mutants)
    3. `PHYSICAL_DRC_LVS_VIOLATION` (unmapped `$` cells, inferred `DLATCH` latches, unlanded vias, open nets, or inter-net/power shorts in raw `.gds`)
    4. `CARRY_CHAIN_BLOAT` (tree/ensemble adder-tree transistor ratio `> 3.0×` `K=6` LUT target or carry chain dominating critical path)
    5. `TAPEOUT_READY` (the supplied checks passed)
- `python3 -m silicon_foundry compile-lut <dataset.jsonl> --out-sv <core.sv> [--module-name custom_lut_core] [--k 6] [--verify-vvp]`:
  - Audits `group_id` split cohorts (`train`, `val`, `holdout`) via `verify_zero_group_leakage`.
  - Trains shared signed threshold comparators + `K<=6` truth-table minterm fabric (`0` carry-ripple adder trees, `0` multipliers) on integer feature dictionaries.
  - Emits clean synthesizable SystemVerilog (`core.sv`) and, with `--verify-vvp`, runs `iverilog`/`vvp` equivalence across all dataset rows plus a planted comparator mutant kill proof.
- `python3 -m silicon_foundry tapeout <module.sv> --top <top_module> --out-dir <out_dir/>`:
  - Synthesizes a supported module with Yosys. Tests the mapped netlist, places and routes the cells, checks the resulting binary layout and writes the interactive `wafer_3d.html`.
- `python3 -m silicon_foundry gate [--sv ...] [--dataset ...] [--gds ...] [--die-json ...] [--demo]`:
  - Fail-closed (`exit 2` on any violation, `exit 0` when clean) consolidated audit CLI emitting machine-readable JSON violation codes.
- `python3 -m silicon_foundry studio [--out build/silicon-studio.html] [--verify]`:
  - Wraps `export_studio.py` cleanly under the unified foundry CLI.
- `python3 -m silicon_foundry demo --out-dir <dir>`:
  - Runs an end-to-end custom dataset -> `K=6` `LUT-LogicNet` `.sv` -> `vvp` parity -> `130 nm` CMOS `.gds` tapeout -> raw-`.gds` 3D LVS -> standalone `wafer_3d.html` in seconds.

### 2. Portable skills (`skills/`)
Each skill includes `SKILL.md` (with `No-shell / prose-only fallback`), `agents/openai.yaml`, and a zero-dependency executable `scripts/*_gate.py` (`exit 0` pass / `exit 2` fail-closed violation JSON, works standalone even when copied outside the repository to `$HOME/.claude/skills/` or `$HOME/.codex/skills/`):
1. `skills/lut-silicon-compiler/` (`scripts/lut_compiler_gate.py`)
2. `skills/cmos-gds-tapeout/` (`scripts/gds_lvs_gate.py`)
3. `skills/protocol-cloner-dsp/` (`scripts/protocol_dsp_gate.py`)

### 3. Playbook for smaller coding assistants (`docs/LOWER-MODEL-SILICON-PLAYBOOK.md`)
- A table maps the five diagnostic regimes to a repair and a check.
- Six examples cover common modeling, simulation and layout mistakes.
- Runnable commands exercise the demo, an intentional failure and portable checks.

### 4. Clean Public-Repository Packaging Allowlist
When initializing the standalone public repository (authored cleanly as `Free to Learn <courses@freetolearn.world>` with `0` host filesystem paths or personal email history), stage strictly the allowlisted Milestone 2–5 Silicon Lab & Foundry paths (`README.md`, `.gitignore`, `MILESTONE-2-SDR.md`, `MILESTONE-3-TONY-STARK.md`, `MILESTONE-4-3D-SILICON-THEATRE.md`, `MILESTONE-5-SILICON-FOUNDRY-ARSENAL.md`, `docs/`, `skills/`, `silicon_foundry/`, `asic/`, `compiler/`, `sdr/`, `ir/`, `rtl_m2/`, `rtl_m3/`, `firmware/`, `checks/`, `viewer/`, `serve.py`, `export_studio.py`, `run_m2.py`, `run_m3.py`, and `tests/{asic,checks,compiler,foundry,ir,rtl_m2,sdr,skills,viewer}/`). Omit every path outside this allowlist (including local IDE dot-folders, untracked build scratch outputs, internal notes, and pre-M2 prototype directories).
