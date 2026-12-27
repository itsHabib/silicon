# Checking a circuit written by a small coding model

A radio receiver must decide whether a burst is noise or a command. Your coding assistant has written a classifier that looks right on the training data. A single unsigned comparison can still make the circuit read a negative signal as a large positive one.

Start with a deliberate mistake. Run the two checks below from the repository root with Python 3.12 or newer. If you need the code, see [Build your first circuit in README.md](../README.md#build-your-first-circuit). The opening check only needs Python. Here `y = 1` flags a possible command when the signed reading `x` is at most 145. Expect both checks to flag the mistake. The second should stop the build.

```sh
mkdir -p build/check
echo "module check_sign(input signed [13:0] x, output y); assign y = x <= 14'd145; endmodule" > build/check/sign.sv
python3 -m silicon_foundry diagnose build/check/sign.sv
python3 -m silicon_foundry gate --sv build/check/sign.sv
```

Both reports should say `"passed": false` and identify `UNSIGNED_COMPARATOR_ON_SIGNED_WIRE`. For a readable input, `diagnose` exits 0 even when it finds a defect. The gate exits 2. Change `14'd145` to `14'sd145` in `build/check/sign.sv` and rerun just the two Python commands. Both reports should now say `"passed": true`. For `x = -1`, the intended comparison now returns true. A malformed file should give exit 2 from either command.

## Read the result

The tools group related problems into five regimes. A synthesis tool such as Yosys turns the source into a netlist, a list of gates and wires. Mapping selects actual cells from a library. A test vector supplies one set of input values. More than one thing can go wrong. Read all the reported violations, fix the smallest reproducible example, and rerun the same check.

| Reported regime | Evidence to inspect | What to try |
| --- | --- | --- |
| `DSP_MULTIPLIER_TRAP` | Arithmetic operators or a multiplier in the synthesized circuit | Compare a fixed-width shift and add with the original full-width product on boundary inputs. Check the mapped design. |
| `BIT_EXACT_PARITY_DRIFT` | Mismatched simulated bits, mixed signedness, a recording session shared between training and testing, or an undetected test fault | Check the first differing input, its width and its capture session. |
| `PHYSICAL_DRC_LVS_VIOLATION` | A latch, an unmapped cell, a disconnected contact, or two wires connected by mistake | Assign every output in each combinational branch. Check the layout against the netlist. |
| `CARRY_CHAIN_BLOAT` | Too many arithmetic adders or an expensive tree of sums | Fit a small lookup table. Compare errors and delay on the same task. |
| `TAPEOUT_READY` | The checks you supplied passed | Record which files and vectors you checked. A source-only pass says nothing about a missing layout. Fabrication requires a separate foundry flow. |

## Six ways a convincing result can be wrong

### Trap 1: A convenient expression costs hardware

A multiplier can consume a dedicated digital signal processing (DSP) block. A constant factor of three can use `(x << 1) + x` if you widen the operands first. Division and signed right shift round negative numbers differently. Test zero, minus one and both extremes of the input range. Use `--verify-yosys` with the standalone Python checker `lut_compiler_gate.py` below to check the synthesized cells as well as the source.

### Trap 2: Removing multipliers still leaves a long path

In a gradient-boosted decision tree ensemble (GBDT), each tree follows a series of decisions to a score. The circuit adds those scores. Carry bits take time to cross the adders. In the alternative LogicNet design, up to six threshold answers select one of 64 stored answers per lookup table (LUT). It learns a different decision function. For each design, count correctly decoded commands out of all transmitted commands on unseen recordings. Also count false commands during silence.

The following estimates use a model of a 130 nanometer (nm) chipmaking process.

| Modeled 130 nm decision core | Transistors | Active area | Longest path | Estimated clock | Estimated energy |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12-tree GBDT | 14,740 | 12,912.38 µm² | 10,731.9 ps | 92.85 MHz | 23.6427 pJ |
| K=6 LUT-LogicNet | 1,448 | 1,334.32 µm² | 2,070.4 ps | 474.29 MHz | 1.2973 pJ |

In the bundled example the GBDT uses 10.18× as many transistors, 9.68× the active area and 18.22× the estimated energy. Its longest path takes 5.18× as long. The LogicNet clock estimate is 5.11× higher because both clock periods include 38 ps of setup time. These are model estimates for two decision cores. A receiver also needs filtering and a clocked packet decoder.

### Trap 3: A negative input looks positive

In the opening example the unsigned literal makes the 14 bits of −1 compare as 16,383. The intended threshold stays **+145**. With the signed input and `x <= 14'sd145`, try −8192, −1, 144, 145, 146 and 8191. Expect `1 1 1 1 0 0`. If 145 fails, check for a missing equality.

### Trap 4: Good results come from one recording

Put a recording session identifier in the `group_id` field of each row. The option `--group-key group_id` tells the checker which field to use. Keep every sample from the same capture session together. Assign whole sessions to training, validation or final evaluation. A unique ID per row cannot protect against a repeated recording. Lock the final sessions while tuning.

For radio, compare the frequency reading with a running estimate of the center frequency when the transmitter and receiver disagree on frequency. For infrared, stretch a pulse of light (a mark) and shorten the following gap (a space). For example, a sensor could turn a 560 µs pulse and a 560 µs gap into 640 µs and 480 µs. Both parts now miss a ±10% window, but the total is still 1,120 µs. A decoder using that total can keep the same bit. Also check the timing of the opening pulse pattern (the leader). Three votes from one wire still count as one sample. Use distinct times and check the packet’s checksum or the copy of its command with every bit inverted before acting on a decoded command.

### Trap 5: The router declares a connection that is missing

GDSII is the binary drawing of the circuit. Design rule checks (DRC) examine geometry. Layout versus schematic (LVS) asks whether the drawing connects the intended terminals. A vertical connection called VIA1 must land on both metal 1 and metal 2. VIA2 must land on metal 2 and metal 3. Check both contacts, even when they appear directly above one another. Pass the layout, its JSON description and the mapped Verilog together.

### Trap 6: The test never observes a wrong output

A test can clock a circuit without checking a single valid output. Count the vectors, compare the predicted bits with simulation, then deliberately flip a table entry or gate. A detected fault is a killed mutant. Expect zero mismatches on the original and at least one on the changed circuit. Even perfect implementation agreement can reproduce an inaccurate classifier.

## Run a complete check

Use Python 3.12 or later with Icarus Verilog (including its simulator, `vvp`) and Yosys on your path. On macOS run `brew install icarus-verilog yosys`. See [README.md under Build your first circuit](../README.md#build-your-first-circuit) for setup. This example uses the synthetic data and artifacts made by the demo. Run each command only after the previous one passes.

```sh
out=build/checked
python3 -m silicon_foundry demo --out-dir "$out"
python3 skills/lut-silicon-compiler/scripts/lut_compiler_gate.py \
  --dataset "$out/demo_burst_dataset.jsonl" --group-key group_id \
  --sv "$out/demo_lut_core.sv" --max-carry-adders 0 --verify-yosys
python3 skills/cmos-gds-tapeout/scripts/gds_lvs_gate.py \
  --gds "$out/demo_lut_core.gds" --die-json "$out/demo_lut_core.json" \
  --gate-verilog "$out/demo_lut_core.cmos_gates.v"
python3 skills/protocol-cloner-dsp/scripts/protocol_dsp_gate.py \
  --sv rtl_m3/ir_tick_capture.sv --require-guards
```

Open `build/checked/report.json`. For this example, look for these two sets of counts.

| Section and field inside it | Inputs | Original mismatches | Mismatches with fault |
| --- | ---: | ---: | ---: |
| `lut_compiler` → `vvp` | 180 | 0 | 60 after changing one lookup entry |
| `cmos130_tapeout` → `parity` | 180 | 0 | 180 after inverting one gate output |

Only inputs that use the changed table entry see the first fault. The second fault flips a bit that the test checks on every input.

The final check examines the separate infrared receiver. With `--require-guards`, it looks for source patterns that filter brief glitches and check a packet using a checksum or a byte and its complement. Simulate real pulse sequences and measure the output before connecting a transmitter.

If a check fails, give the assistant the command, the failing input, the JSON violations and the desired output. Ask it to explain the first discrepancy, change one thing and rerun the original case plus a nearby passing case. Preserve both results. The `--demo` flag on a checker runs built-in examples. Supply your own files for a review.
