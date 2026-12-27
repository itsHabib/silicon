---
name: cmos-gds-tapeout
argument-hint: "[binary .gds wafer, optional die.json layout, optional post-synthesis gates.v, or --demo]"
user_invocable: true
description: Independently parse IEEE binary GDSII streams (IBM excess-64 REAL8 units), audit 130 nm CMOS gate-level netlists for unmapped or latch cells, and enforce raw-polygon 3D layer-stack DRC/LVS (zero unlanded vias, zero open nets, zero shorts).
---

# Check a layout against the wires you intended

A router can report success even when the file it wrote contains a disconnected via. The checker reads the binary GDSII polygons. Add the matching placement and netlist files to check whether the drawn wires connect the intended terminals.

## Start here

Run commands from the root of [Silicon Lab](https://github.com/itsHabib/silicon) with Python 3.12 or later. If you copied this skill, open the directory containing this `SKILL.md` and use `scripts/gds_lvs_gate.py` as the script path.

```sh
python3 -I -S -B skills/cmos-gds-tapeout/scripts/gds_lvs_gate.py --demo
```

The demo runs built-in examples and should exit 0 with `"passed": true`. Supply your own files for a review. A violation returns JSON and exit 2. Report exactly which inputs you checked. If execution is unavailable, label a manual review as unverified.

For a working input set, run `python3 -m silicon_foundry demo --out-dir build/demo` in the checkout with Icarus Verilog and Yosys. Use the three files sharing the name `demo_lut_core`. The layout JSON supplies placement, cell pins and net assignments. The `.cmos_gates.v` file lists mapped cells. The checker audits supported cells, their counts against the layout, and their connections using the available wiring data. Simulate the logic separately to test what those gates compute. All three must come from the same build. With only the GDS file, the checker can inspect stream structure and via landings. It cannot infer your design intent.

This gate covers the lab’s 130 nm library and layer conventions. A physical shuttle requires the manufacturer’s rules and verification.

## 1. Check your files

```sh
# Check all three files together. Raw binary .gds + placed-and-routed die.json + post-synth CMOS gate netlist
TMPDIR=/tmp python3 skills/cmos-gds-tapeout/scripts/gds_lvs_gate.py \
  --gds build/demo/demo_lut_core.gds \
  --die-json build/demo/demo_lut_core.json \
  --gate-verilog build/demo/demo_lut_core.cmos_gates.v

# Standalone binary GDSII stream & via-landing audit (when die.json is unavailable)
TMPDIR=/tmp python3 skills/cmos-gds-tapeout/scripts/gds_lvs_gate.py \
  --gds build/demo/demo_lut_core.gds

```

`gds_lvs_gate.py` fails closed (`exit 2`) with structured JSON violations on:
1. **`INVALID_GDSII_STREAM_OR_REAL8_UNITS`:** Missing `HEADER` (`0x0002`) or terminal `ENDLIB` (`0x0400`), trailing garbage bytes, undefined `SREF` macros, unclosed `BOUNDARY` polygons, or invalid IBM System/360 excess-64 `REAL8` `UNITS` (requiring `1e-3` user unit and `1e-9 m` database unit -> `1 DBU = 1 nm`).
2. **`UNMAPPED_OR_LATCH_GATE_NETLIST`:** Any `$`-prefixed internal Yosys cell (`$_NAND_`, `$dlatch`, `$mul`) or `DLATCH` primitive remaining in `--gate-verilog`.
3. **`GDS_UNLANDED_VIA`:** Any `VIA1` polygon not overlapped by both `MET1` and `MET2`, or any `VIA2` polygon not overlapped by both `MET2` and `MET3` (explicitly blocking unphysical direct `VIA1<->VIA2` stacking without a `MET2` pad).
4. **`GDS_OPEN_SIGNAL_NET` / `GDS_SHORTED_NET_OR_POWER_RAIL`:** Flattens `SREF` `MET1` cell pin pads & `VDD`/`VSS` rails/straps plus top-level `VIA1`/`MET2`/`VIA2`/`MET3` `BOUNDARY` records via 3D Union-Find (`MET1 <-> VIA1 <-> MET2 <-> VIA2 <-> MET3`) and fails closed on any disconnected multi-pin net or any two nets / `VDD` / `VSS` sharing a 3D metal component.

## 2. End-to-End `130 nm` CMOS Tapeout & 3D Wafer Studio Workflow

Inside a Silicon Lab checkout, run `silicon_foundry tapeout` and seal the output with `gds_lvs_gate.py`:

```sh
# 1. Synthesize zero-multiplier RTL to cmos130.lib, prove gate-level vvp parity, route 3D metal & emit .gds + wafer_3d.html
TMPDIR=/tmp python3 -m silicon_foundry tapeout build/demo/demo_lut_core.sv \
  --top demo_lut_core \
  --out-dir build/tapeout_out/

# 2. Run independent raw-GDSII 3D polygon LVS & CMOS gate-netlist check
TMPDIR=/tmp python3 skills/cmos-gds-tapeout/scripts/gds_lvs_gate.py \
  --gds build/tapeout_out/demo_lut_core.gds \
  --die-json build/tapeout_out/demo_lut_core.json \
  --gate-verilog build/tapeout_out/demo_lut_core.cmos_gates.v
```

See [`docs/LOWER-MODEL-SILICON-PLAYBOOK.md`](https://github.com/itsHabib/silicon/blob/main/docs/LOWER-MODEL-SILICON-PLAYBOOK.md) for physical layer-stack rules and `130 nm` CMOS area/timing tables.

## No-shell / prose-only fallback

When no shell or Python runtime is available:
1. **Enforce strict 3D layer-stack adjacency:** Verify every `VIA1` connects `MET1` to an explicit `MET2` pad and every `VIA2` connects `MET2` to `MET3`; reject any router output that stacks `VIA1` directly onto `VIA2` without a `MET2` landing rectangle or places signal `VIA1` over horizontal `MET1` `VDD`/`VSS` rails.
2. **Audit post-synthesis gate netlists:** Confirm 100% of instantiated cells belong to the target CMOS standard-cell library (`INV_X1`, `NAND2_X1`, `NOR2_X1`, `AOI21_X1`, `OAI21_X1`, `MUX2_X1`, `XOR2_X1`, `DFF_P`, `TIEHI_X1`, `TIELO_X1`) with zero `$` internal cells or `DLATCH` primitives.
3. **Check GDSII binary invariants:** Require big-endian IEEE `GDSII` records starting with `HEADER` (`0x0002`), IBM excess-64 base-16 `REAL8` `UNITS` (`1e-3`, `1e-9`), closed 5-vertex `BOUNDARY` boxes (`xy[0] == xy[-1]`), and terminal `ENDLIB` (`0x0400`).
