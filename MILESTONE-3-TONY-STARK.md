# Milestone 3 — A modeled CMOS layout and an infrared receiver

## 1. Two experiments
- Map a learned receiver to the supplied 130 nm teaching library. Use the generated polygons and netlist to check whether each intended wire connects.
- Simulate infrared capture, decoding and replay. Compare two classifiers against the same input. The four example layouts include only the infrared decision core from this experiment.
- Timing, energy and area are estimates. The layout uses a simplified layer map, contact model and rule set. A foundry requires its own process kit and signoff checks.
- [Run the builds](README.md#rebuild-the-full-studio) to regenerate the results.

---

## 2. Subsystem A — `130 nm` Open-CMOS Standard-Cell Synthesis, Placer/Router, STA & Binary `GDSII` Tapeout (`asic/`)

### 2.1 Physical `130 nm` Standard-Cell Library (`asic/cmos130.lib`, `asic/cmos130_cells.sv`, `asic/cell_geometries.py`)
- **Grid & Wafer Units:** `1 DBU = 1 nm` (`1000 DBU = 1.0 µm`). Standard-cell site width `SITE_W = 480 nm` (`0.48 µm`), row height `ROW_H = 2720 nm` (`2.72 µm`), matching real `130 nm` CMOS standard-cell proportions inside a **Tiny Tapeout 1×1 Tile (`160.0 µm × 100.0 µm` = `160,000 nm × 100,000 nm`)**.
- **Cells Supported by Yosys `dfflibmap -liberty` & `abc -liberty`:**
  - `BUF_X1` (`3` sites, `4` MOSFETs: `2P + 2N`), `INV_X1` (`2` sites, `2` MOSFETs: `1P + 1N`)
  - `NAND2_X1` (`3` sites, `4` MOSFETs), `NOR2_X1` (`3` sites, `4` MOSFETs)
  - `NAND3_X1` (`4` sites, `6` MOSFETs), `NOR3_X1` (`4` sites, `6` MOSFETs)
  - `AOI21_X1` (`4` sites, `6` MOSFETs), `OAI21_X1` (`4` sites, `6` MOSFETs)
  - `AOI22_X1` (`5` sites, `8` MOSFETs), `OAI22_X1` (`5` sites, `8` MOSFETs)
  - `XOR2_X1` (`6` sites, `10` MOSFETs), `MUX2_X1` (`5` sites, `8` MOSFETs)
  - `DFF_P` (`10` sites, `20` MOSFETs: master-slave transmission-gate positive-edge DFF)
  - Constant drivers `TIEHI_X1` and `TIELO_X1` each use 2 sites and 2 MOSFETs. The remaining cell, `FILL_X1`, maintains rail and well continuity with no transistors. There are 15 functional macros and one filler.
- **Physical `GDSII` Layer Map (`SkyWater/Open-CMOS 130 nm` convention):**
  - `(64, 20)` `NWELL` (top half of every cell row `y in [1360..2720] nm`, flipped on alternate rows or continuous per row)
  - `(65, 20)` `DIFF` (`P+` active diffusion in `NWELL` + `N+` active diffusion in P-substrate)
  - `(93, 44)` / `(94, 20)` `NSDM` / `PSDM` source/drain implants
  - `(66, 20)` `POLY` (`130 nm`-wide vertical polysilicon transistor gate fingers crossing `N-DIFF` and `P-DIFF`!)
  - `(66, 44)` `LICON` connects metal 1 to diffusion or polysilicon. Supply taps require their own diffusion islands.
  - `(68, 20)` `MET1` includes the 400 nm power rails, internal connections and pin pads.
  - `(68, 44)` `VIA1` connects metal 1 and metal 2.
  - `(69, 20)` `MET2` (horizontal inter-cell signal routing tracks)
  - `(69, 44)` `VIA2` (`MET2 -> MET3` pillar)
  - `(70, 20)` `MET3` (vertical inter-row signal & clock trunks)
  - `(81, 4)` `PRBOUNDARY` (die & cell boundary outline)

### 2.2 Gate-Level `vvp` Equivalence, Placement/Routing, STA & Binary `.gds` DRC (`asic/synth_cmos.py`, `asic/place_route.py`, `asic/sta.py`, `asic/gdsii.py`, `asic/drc.py`, `asic/tiny_tapeout.py`)
- **`synthesize_to_cmos130(sv_paths, top_module, out_dir)`:**
  - Runs `yosys` (`proc; opt; flatten; memory; opt; techmap; opt; dfflibmap -liberty cmos130.lib; abc -liberty cmos130.lib; opt_clean -purge; write_json; write_verilog -noattr`).
  - **Gate-Level `vvp` Equivalence Verifier (`verify_gate_level_vvp`):** Simulates the emitted `*.cmos_gates.v` + `asic/cmos130_cells.sv` against the original RTL in `iverilog`/`vvp` across `>= 512` stimulus vectors/cycles -> must report **`0` pin mismatches**!
- **Placement, Multi-Layer Routing & Cone Provenance (`place_and_route_cmos_die`):**
  - Linear-ordering / barycenter wirelength-minimizing row placer packing cells into `2.72 µm` rows inside the target die (`160 × 100 µm` Tiny Tapeout tile or tight core die with `>= 55%` core utilization), filling empty sites with `FILL_X1` for unbroken `VDD`/`VSS` & `NWELL` continuity.
  - Multi-layer Manhattan router assigning non-overlapping `MET2` horizontal tracks + `MET3` vertical trunks + `VIA1`/`VIA2` contacts for netlist connections and boundary I/O pins (`ui_in`, `uo_out`, `clk`, `rst_n`).
  - **Signal Cone Provenance:** Traces backward/forward through the netlist so each placed cell and routed net is tagged with its semantic functional group (e.g., `sensor_bank`, `hidden_lut_h0..h11`, `output_lut`, `comparator_bank`, `adder_tree`, `ir_leader_norm`, `ir_clone_ram`, `crc_lfsr`) + exact driving outputs, powering 1-click 3D cone highlighting in the browser!
- **Static Timing Analysis (`run_sta`):**
  - Computes pin-to-pin topological arrival times (`intrinsic_ps + fanout_cap_ff * load_ps_per_ff` + wire Manhattan capacitance), returning exact `critical_path_ps`, `fmax_mhz`, `estimated_energy_pj`, and the ordered list of critical-path cell IDs & nets.
- **Binary `GDSII` Compiler & Independent DRC Reader (`write_gdsii_bytes`, `parse_gdsii_structures`, `verify_die_drc`):**
  - The binary reader decodes GDSII records including base-16 excess-64 REAL8 values for units. It uses the Python standard library.
  - `verify_die_drc` parses the binary `.gds` back from bytes and mechanically verifies: valid `REAL8` `UNITS`, all `SREF` targets defined, `0` overlapping active cells (`AABB` sweep), `100%` cells inside `PRBOUNDARY`, `100%` row width covered by active + `FILL_X1` rails, and `0` unconnected net pins.
- **Tiny Tapeout Wrapper (`asic/tiny_tapeout.py`):**
  - `asic/tiny_tapeout.py` emits `tt_um_silicon_ai.v`, `logicnet_core.sv` and `info.yaml` under the generated bundle. The example combines a radio classifier, a 28-bit feature register and a CRC-8 check. It still needs integration and verification against a current shuttle template.

---

## 3. Infrared capture and replay

### 3.1 Consumer `38 kHz` IR Protocols & Living-Room Optical Channel (`ir/protocols.py`, `ir/dsp_ir_ref.py`)
- The demodulated envelope is sampled at 62.5 kHz (16 µs per tick). The receiver removes the optical carrier before this stage.
- Four protocol examples and a raw recording mode
  1. `PROTO_NEC` (`3'd1`): `9000 µs` (`562` ticks) leader mark + `4500 µs` (`281` ticks) space, `32` pulse-distance bits (`562 µs` mark + `562 µs` `'0'` / `1687 µs` `'1'` space), `[addr, ~addr, cmd, ~cmd]` integrity check.
  2. `PROTO_SAMSUNG32` (`3'd2`): `4500 µs` (`281` ticks) leader mark + `4500 µs` (`281` ticks) space, `32` pulse-distance bits, `[addr, addr, cmd, ~cmd]` integrity check.
  3. `PROTO_SONY_SIRC12` (`3'd3`): `2400 µs` (`150` ticks) leader mark + `600 µs` (`38` ticks) space, `12` pulse-width bits (`600 µs` `'0'` / `1200 µs` `'1'` mark + `600 µs` space, LSB-first: `7-bit cmd` + `5-bit addr`).
  4. `PROTO_PHILIPS_RC5` (`3'd4`): Bi-phase Manchester (`889 µs` = `56` ticks per half-bit), `14` bits (`S1=1, S2=1, Toggle, 5-bit addr, 6-bit cmd`).
  5. `PROTO_RAW_CLONE` records an unknown envelope as up to 68 mark/space pairs. Tick resolution, range limits and the end-of-frame timeout affect replay.
- **Canonical Universal Button Map (`8` Living-Room Keys):**
  - `VOL_UP`, `VOL_DOWN`, `MUTE`, `POWER`, `INPUT`, `CH_UP`, `CH_DOWN`, `PLAY_PAUSE` mapped consistently across Samsung TV, Sony Bravia, Philips/Marantz Hi-Fi, and CrunchLabs 17-Key NEC remotes.
- **Physical Optical & Battery Impairments (`apply_ir_impairments`):**
  - Weak coin-cell RC clock drift (`-18% .. +18%` uniform tick stretch/shrink), TSOP AGC ambient-sunlight mark shrinkage (`-160 .. +120 µs`: every mark shrinks by $\Delta$ while every space grows by $+\Delta$, preserving period while distorting duty cycle!), optical bounce glitches (`1..2` tick dropouts/spikes), and bad-complement/truncated frames.

### 3.2 Zero-Multiplier Streaming IR SystemVerilog + Hardware Cloner (`rtl_m3/` & `ir/train_ir_ai.py`)
- **`rtl_m3/ir_tick_capture.sv`:**
  - 3-tap majority glitch filter on `ir_rx_n` (`0` single-tick false edges!).
  - The 11-bit counters measure `mark_ticks` and `space_ticks`. In `rtl_m3/ir_tick_capture.sv` the NEC pulse-distance margin `f6_norm_pd_margin` is the pair sum minus one eighth of the opening mark and space combined, rounded down. For a 562 + 281 tick header the reference is 105. A 35 + 35 pair gives −35 and a 35 + 105 pair gives +35. The separate width feature `f7_norm_pw_margin` uses the current mark and the opening space. Samsung, Sony and RC-5 each have their own formulas.
  - Set `clone_arm` before the first mark. Wait for `clone_ready`, then pulse `clone_fire` for one valid sample. Use `clone_tx_env` to gate a separate carrier. The sample-rate toggle `clone_tx_carrier` produces 31.25 kHz during a mark. An emitter for a 38 kHz receiver needs a faster clock or hardware PWM.
- **Classical Fixed-Window Core (`rtl_m3/ir_classical_core.sv`, AST X-Rayed via Specialist Workshop) vs Compiled `K=6` LUT-LogicNet Pulse-AI Core (`rtl_m3/ir_logicnet_core.sv`):**
  - Both conform to identical pluggable combinational port contract `ir_decision_core` (`0` `*` operators, `0` DSPs).
  - `100%` cycle-accurate bit-exact parity (`0` mismatches) between Python reference `ir/dsp_ir_ref.py` and `iverilog`/`vvp` simulation across `50,000+` streaming ticks, plus `5/5` planted IR mutants killed, plus Yosys `synth_ice40`, `synth_xilinx`, and `130 nm` CMOS synthesis!

### 3.3 Arduino Nano (ATmega328P) and Mac USB bridge

Start with the [one-button bench](docs/IR-BENCH.md). Run `python3 -m ir.bench preview` without a board. The CLI accepts a complete NEC or Samsung32 command. The broader protocol simulations and raw FPGA replay have separate limits.

- **`firmware/crunchlabs_ir_bench/crunchlabs_ir_bench.ino`:**
  - The firmware prefers D9 for a demodulated active-low receiver. Verify the receiver pinout and voltage before wiring. Use an isolated bench and a current-limited driver for an emitter.
  - Timer1 runs at 2 MHz, giving 0.5 µs per capture count. The firmware allows the 9 ms NEC opening mark, ends on a 7.5 ms space and exchanges whole microseconds as JSON lines. A stuck mark or overflowing capture is discarded.
  - D3 carries a separate Timer2 PWM signal at about 38 kHz during a mark. Transmit only to your own test receiver.
- **`ir/usb_bridge.py`:**
  - Pure-stdlib macOS `/dev/cu.usbmodem*` & `/dev/cu.usbserial*` port discovery (`stty` / `termios` POSIX non-blocking reader/writer — zero `pyserial` pip dependency required!), Pronto-Hex & raw microsecond parser/exporter, and seamless conversion to `62.5 kHz` `ir_rx_n` hardware bitstreams for `vvp`!

---

## 4. Upgraded `#FAF8F4` Benchtop Instrument (`viewer/` + `serve.py` + `run_m3.py`)
- **`run_m3.py`:** Extends the verified bundle (`build/latest_m3.txt` + backwards-compatible `build/latest_m2.txt`) with:
  - `asic/dies/{logicnet_core,gbdt_core,ir_pulse_ai_core,tt_um_silicon_ai}.{json,gds,cmos_gates.v}` and `asic/tiny_tapeout/`
  - `summary_m3.json`, `ir/scenarios/*.json`, `ir/ir_logicnet_model.json` and `firmware/crunchlabs_ir_bench.ino`
  - Every artifact SHA-256 sealed in `manifest.json`!
- **`serve.py` Loopback Endpoints (Strict `127.0.0.1` + Origin/Host/Size Guards):**
  - Preserves all M2 routes (`/data_m2/*`, `POST /api/m2/simulate`, `POST /api/m2/decode-wav`) 100% untouched.
  - Adds `/data_m3/*`, `POST /api/m3/ir-simulate` (runs real `vvp` on Classical vs Pulse-AI + Hardware Cloner replay!), `GET /api/m3/usb-ports` & `POST /api/m3/usb-blast` (talks to CrunchLabs Nano if plugged in, or returns clean hardware-ready status when offline).
- **`viewer/index.html`, `viewer/style.css`, `viewer/app.js` (Light Theme `#FAF8F4` ONLY):**
  - Section 07 compares simulated infrared envelopes and decoder verdicts. The local server enables new simulations and optional USB access.
  - Section 01 opens the wafer viewer and the per-cell transistor cutaway. Download the GDSII files to inspect the underlying shapes.
