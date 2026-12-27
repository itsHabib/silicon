---
name: lut-silicon-compiler
argument-hint: "[SystemVerilog decision core .sv, integer feature dataset .jsonl, or --demo]"
user_invocable: true
description: Audit zero-multiplier K=6 LUT-LogicNet SystemVerilog cores and integer feature datasets, block implicit DSP multipliers, unsigned-on-signed two's-complement comparator bugs, carry-chain bloat, inferred latches, and group-split leakage.
---

# Check generated Verilog and the data it learned from

A design can appear accurate because the test set repeats a training recording. It can also give the wrong answer for negative inputs or use an expensive multiplier. Check the recording groups and the generated circuit separately.

## Start here

Run commands from the root of [Silicon Lab](https://github.com/itsHabib/silicon) with Python 3.12 or later. If you copied this skill, open the directory containing this `SKILL.md` and use `scripts/lut_compiler_gate.py` as the script path.

```sh
python3 -I -S -B skills/lut-silicon-compiler/scripts/lut_compiler_gate.py --demo
```

The demo runs built-in examples and should exit 0 with `"passed": true`. Supply your own files for a review. A violation returns JSON and exit 2. Report exactly which inputs you checked. If execution is unavailable, label a manual review as unverified.

In a JSONL file, every line describes one sample. Put all readings from one recording in the same split with the same `group_id`. For example, a training row might look like this.

```json
{"group_id":"recording_07","split":"train","features":{"duration_ticks":35,"gap_ticks":106},"label":2}
```

Use separate recording IDs for `val` and `holdout`. The check can detect repeated IDs across sets. It cannot detect copied data mislabeled as new sessions. For runnable inputs, use `python3 -m silicon_foundry demo --out-dir build/demo` from the checkout with Icarus Verilog and Yosys.

The compiler gate audits files. The Foundry CLI trains and emits the circuit. The zero-adder limit applies to the lookup decision logic. Timing counters and packet logic can legitimately need addition. Use `--verify-yosys` to inspect synthesized logic as well as source patterns.

## 1. Check your files

```sh
# Audit a SystemVerilog decision core for 0 multipliers, signed comparators, 0 latches & 0 carry adders
TMPDIR=/tmp python3 skills/lut-silicon-compiler/scripts/lut_compiler_gate.py \
  --sv build/demo/demo_lut_core.sv \
  --max-carry-adders 0 \
  --verify-yosys

# Audit a training/evaluation JSONL dataset for pairwise-disjoint train/val/holdout group_id cohorts
TMPDIR=/tmp python3 skills/lut-silicon-compiler/scripts/lut_compiler_gate.py \
  --dataset build/demo/demo_burst_dataset.jsonl \
  --group-key group_id

```

`lut_compiler_gate.py` fails closed (`exit 2`) with structured JSON violations on:
1. **`MULTIPLIER_OR_DIVIDER_IN_RTL`:** Non-comment `*`, `/`, `%`, or `**` operators in signal expressions (safely ignoring `/*...*/`, `//...`, `` `timescale ``, `(* attr *)`, `@(*)`, `@*`, and `.*`).
2. **`UNSIGNED_LITERAL_ON_SIGNED_COMPARATOR`:** Comparing a `signed` port/signal or `$signed(...)` expression against an unsigned sized literal (`14'd50` instead of `14'sd50`), or comparing against a negative threshold without `signed` / `$signed(...)`.
3. **`INFERRED_LATCH_OR_UNMAPPED_CELL`:** Combinational `always_comb` / `always @*` `case` blocks missing `default:`, unmapped `$` / `DLATCH` primitives, or inferred `$dlatch` / `$mul` / DSP cells under `--verify-yosys`.
4. **`CARRY_CHAIN_BLOAT`:** Arithmetic `+` / `-` adder count exceeding `--max-carry-adders` (set `--max-carry-adders 0` for pure `K=6` LUT truth-table fabrics).
5. **`GROUP_SPLIT_LEAKAGE`:** Overlapping `group_id` values across `train`, `val`, or `holdout`, missing `group_id`, or trivial row-index keys (`row_id`, `index`, `random`).

## 2. Closed-Loop `K=6` `LUT-LogicNet` Compilation Recipe

Inside a Silicon Lab checkout, pair `lut_compiler_gate.py` with `python3 -m silicon_foundry`:

1. **Verify zero group leakage on the integer feature dataset:**
   ```sh
   TMPDIR=/tmp python3 skills/lut-silicon-compiler/scripts/lut_compiler_gate.py --dataset build/demo/demo_burst_dataset.jsonl
   ```
2. **Compile shared signed threshold comparators + `K=6` truth-table minterms and prove `vvp` bit-exactness + mutant kills:**
   ```sh
   TMPDIR=/tmp python3 -m silicon_foundry compile-lut build/demo/demo_burst_dataset.jsonl \
     --out-sv build/custom_lut_core.sv \
     --module-name custom_lut_core \
     --k 6 \
     --verify-vvp
   ```
3. **Gate the emitted RTL with Yosys cell audit (`0` DSPs, `0` latches, `0` carry adders):**
   ```sh
   TMPDIR=/tmp python3 skills/lut-silicon-compiler/scripts/lut_compiler_gate.py \
     --sv build/custom_lut_core.sv \
     --max-carry-adders 0 \
     --verify-yosys
   ```

See [`docs/LOWER-MODEL-SILICON-PLAYBOOK.md`](https://github.com/itsHabib/silicon/blob/main/docs/LOWER-MODEL-SILICON-PLAYBOOK.md) for the 5-regime decision matrix and `130 nm` CMOS synthesis benchmarks (`10.18×` fewer MOSFETs and `5.11×` higher `Fmax` vs GBDT adder trees).

## No-shell / prose-only fallback

When no shell or Python runtime is available:
1. **Check arithmetic.** Where an adder is allowed, a widened `(x << 1) + x` implements three times x. For signed values, `-3 >>> 1` gives −2 while integer division by two gives −1. Check rounding, width and overflow. When the budget forbids adders, try small lookup tables and remeasure accuracy.
2. **Enforce IEEE 1800 signed comparator hygiene:** Verify every signed port is declared `input wire signed [W-1:0]` and every relational comparison uses signed literals (`$signed(x) <= 14'sd50`, `$signed(x) <= -14'sd145`) — never unsigned `14'd50`.
3. **Audit split keys and testbench sensitivity:** Partition `train`, `val`, and `holdout` strictly by episode/burst `group_id`, include negative rail vectors (`-2^(W-1)`), and define at least one 1-comparator or 1-minterm mutant that the testbench must detect.
