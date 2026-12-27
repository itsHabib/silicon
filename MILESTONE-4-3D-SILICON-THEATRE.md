# Milestone 4 — How the 3D Studio works

## Try a timing prediction
In the [Studio](https://itshabib.github.io/silicon/), start **Dual-Die Race**. The two layouts answer a radio classification question using different circuits. Estimate how far the larger one will progress before the smaller one settles.
Press **Propagate Wave**. Drag the time slider to step through the result. Then choose a gate to inspect its transistor switches. The delay model uses estimated cell and wire delays. Signal levels are digital and the cutaway is illustrative.

## From netlist to display

### Layer 1 — Exact Topological CMOS Gate-DAG & Picosecond STA Wavefront Engine (`asic/gate_dag.py`)
1. **Bit-Exact Topological Netlist Compiler (`build_live_gate_dag`):**
   - Compiles every placed `130 nm` Open-CMOS die (`logicnet_core`, `ir_pulse_ai_core`, `tt_um_silicon_ai`, `gbdt_core`) into a compact DAG payload inside `asic/dies/*_view.json`:
     - Exact opcodes for all `16` physical standard cells (`TIELO_X1`, `TIEHI_X1`, `BUF_X1`, `INV_X1`, `NAND2_X1`, `NOR2_X1`, `NAND3_X1`, `NOR3_X1`, `AOI21_X1`, `OAI21_X1`, `AOI22_X1`, `OAI22_X1`, `XOR2_X1`, `MUX2_X1`, `DFF_P`, `FILL_X1`).
     - Kahn topological evaluation schedule + exact per-cell and per-net STA arrival times in `0.1 ps` integer units (`cell_arrival_tenths_ps`, `net_arrival_tenths_ps`).
     - Direct net linkage on every pre-expanded 3D Manhattan route (`net`, `arr_ps`) and every input/output bond-pad bus (`input_buses`, `output_buses`).
2. **Simulation comparison (`0` Mismatches vs `vvp`):**
   - Both `evaluate_gate_dag_python` and the browser/Node evaluator `evaluateGateDag` in `viewer/silicon3d_engine.js` must match `iverilog`/`vvp` post-synthesis CMOS gate-level simulation **100% bit-for-bit (`0` mismatches)** across combinational and sequential (`DFF_P` clocked) stimulus vectors on all 4 dies.

### Layer 2 — Three interactive views (`viewer/silicon3d_engine.js`)
1. **Radio trace** (`#cvHelix3D`, section 03)
   - Rotatable 3D architectural drafting cube (`Time t × In-Phase I[n] × Quadrature Q[n]`) synced with `S.cycle` and `S.zoomSpan`:
     - Volumetric phase-colored 3D `I/Q` wave ribbon + cursor ring at `S.cycle`.
     - Three live orthographic wall projections: back wall `I(t)`, floor `Q(t)`, and right end-face `(I, Q)` constellation plane + CORDIC phasor needle.
     - Keep the frame verdict hidden until the prediction in section 02.
2. **Layout and timing** (`#cvSilicon3D`, section 01)
   - **Volumetric 3D Extruded Prisms:** Shaded 3D silicon wafer slab, `N-Well` tubs, `P+`/`N+` active diffusion blocks, `130 nm` crimson polysilicon gate bridges, `MET1` `VDD (1.8V)` / `VSS (0.0V)` busbars, 3D `VIA1`/`VIA2` tungsten pillars, and `MET2`/`MET3` copper traces.
   - **`Layer spacing (1.0× ↔ 7.0×)` Slider:** Smoothly levitates all 6 physical semiconductor strata vertically in 3D with architectural margin callouts (`z0 P-SUB/N-WELL` through `z5 MET3 COPPER`).
   - **Live Signal Energization & Picosecond Time-Microscope (`0 ps → T_crit ps`):**
     - Driven live by the active RF sample (`S.cycle` -> `logicnet_core` / `gbdt_core`), active `38 kHz` IR pulse pair (`ir_pulse_ai_core`), or Tiny Tapeout clock step (`tt_um_silicon_ai`).
     - Scrub or play `t_ps` from `0 ps` to `critical_path_ps` to watch `1.8V` logic waves and `0↔1` switching wavefront halos propagate across physical gates, vias, and copper wires.
   - **Dual-Die Race** uses a shared time axis. When LogicNet settles at 2,070.4 ps, about 19% of the tree ensemble’s 10,731.9 ps delay has elapsed. The path ratio is 5.18×. Clock estimates also include a setup allowance.
3. **Transistor cutaway** (`#cvMosfet3D`, section 01)
   - Rotatable volumetric 3D transistor cutaway for the selected standard cell (auto-seeded to a critical-path gate on load):
     - Shows `P-Substrate`, `N-Well`, `P+` PMOS pull-up diffusion (`VDD = 1.8V`), `N+` NMOS pull-down diffusion (`VSS = 0.0V`), translucent `SiO2` gate oxide, extruded `130 nm` polysilicon gate fingers with live pin voltages, tungsten contacts, and glowing hole/electron inversion channels (`PMOS` conducting when `gate = 0V`, `NMOS` conducting when `gate = 1.8V`).
     - Interactive pin-flip buttons (`A`, `B`, ...) let users manually toggle individual `130 nm` polysilicon gate fingers `0V ↔ 1.8V` in 3D or sync live to the wafer netlist.

### Layer 3 — Standalone export
Run `python3 -m silicon_foundry studio --out build/silicon-studio.html` after `python3 run_m2.py` followed by `python3 run_m3.py`. Append `--verify` to validate the saved file.
The exporter inlines the scripts, style and selected data. A content security policy with `connect-src 'none'` keeps the simulation offline. The verifier checks script integrity, file hashes, raw layouts and the `#FAF8F4` theme.
The [local server](README.md#rebuild-the-full-studio) adds custom inputs and hardware controls.
