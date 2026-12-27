# Silicon Lab

A remote sends **Mute**, but a slight shift in radio frequency makes the receiver miss the button press. Could a circuit trained on examples recover it? Which design would fit a budget of 2,000 transistors for the decision alone?

**[Open the 3D Silicon Studio](https://itshabib.github.io/silicon/)**. Choose **Dual-Die Race**, then **Propagate Wave**. Watch two receiver designs process the same input and compare their delays. Speed alone can’t tell you whether they recover Mute. Choose **Predict a decode** to test your guess. No board or installation required.

The radio sends bits as two tones. We measure their phase change per sample in units of 1/256 of a turn. Normally they read −32 and +32. Imagine subtracting 34 from both readings. A receiver using zero as its only cutoff still has to tell them apart. Its two competitors can also use a moving estimate of the center.

The picture shows a **modeled chip**. A gate combines input bits. Its switches are transistors (MOSFETs). The count covers the decision gates after the radio has measured the signal. The 130 nm label names the modeled manufacturing process.

![A simulated 130 nm receiver with its power, signal and transistor layers separated](docs/images/hero-3d-exploded-wafer.png)

## What can I use it for?

- **Check a receiver.** Compare a fixed threshold with two learned circuits on a noisy radio trace. After making a prediction, choose **First Divergence** to see where they disagree. In **Infrared**, compare a distorted input with its filtered and replayed pulses.
- **Decide whether a model earns its space.** Train on labeled integer readings, compare missed events and false alarms with a simple rule, then check the size of the circuit. The example below works without a board.
- **Review generated hardware.** Run the [three portable checks](#install-the-portable-skills) against a real file. Catch unsigned comparisons, missing input filters and disconnected wires. The [playbook](docs/LOWER-MODEL-SILICON-PLAYBOOK.md) starts with a one-character bug you can reproduce.

## Build your first circuit

From a terminal, use Python 3.12 or later, [Icarus Verilog](https://formulae.brew.sh/formula/icarus-verilog) for simulation and [Yosys](https://formulae.brew.sh/formula/yosys) for mapping the circuit to gates. On macOS, Homebrew provides both tools. The Python code uses the standard library.

```sh
brew install icarus-verilog yosys
git clone https://github.com/itsHabib/silicon.git
cd silicon
python3 -m silicon_foundry demo --out-dir build/demo
```

Open **`build/demo/wafer_3d.html`** in a browser. Choose **Step Vector** to load new readings, flip a gate’s input pin between 0 and 1 and inspect the transistors that switch. This smaller circuit classifies synthetic radio bursts. The four designs in the linked Studio are separate examples.

| Look in `build/demo/` | What to check |
| --- | --- |
| `demo_burst_dataset.jsonl` | 180 labeled samples from 18 sessions. Each session goes into exactly one set for training, tuning or final testing. |
| `demo_lut_core.sv` | The SystemVerilog circuit. Up to six yes/no answers select an entry in each lookup table (K=6). |
| `report.json` | Accuracy compares predictions with labels. Simulation compares the circuit with Python on every tested input. Check that changing the circuit deliberately causes a mismatch. |
| `demo_lut_core.gds` and `demo_lut_core.json` | The binary layout and a description of what should connect. The checker reads back the polygons to find broken or shorted wires. |

### Would two thresholds do the job?

A sensor that wakes a device for every burst of noise wastes power. Try the decision on the demo data. Class 0 means idle, 1 means a steady signal and 2 means pulses. Pick one reading, average signal strength (`f0_env_mean`), and predict the class whose training average is closest.

```sh
python3 -m silicon_foundry.compare build/demo/demo_burst_dataset.jsonl \
  --feature f0_env_mean --out-dir build/compare
```

The command fits both designs on the training sessions. It builds two chips with the same input pins and only the class as output, checks the bits against Python and tests the mapped gates. Open **`build/compare/comparison.json`** and each design’s **`wafer_3d.html`**. Use a new output directory on each run.

| Default example | Errors on 30 unseen samples | Transistors | Modeled delay |
| --- | ---: | ---: | ---: |
| `level_rule` · nearest training average | 0 | 70 | 375.9 ps |
| `learned` · compiled lookup tables | 0 | 196 | 579.7 ps |

Open `build/compare/level_rule.sv`. The simple circuit needs only two comparisons. Readings up to 124 mean idle, 125–248 mean pulses and anything higher means steady. Before running this, predict what happens between 248 and 249. This tiny test feeds the signal-strength pin of the generated rule. The rule ignores the other pins.

```sh
cat > build/compare/probe.sv <<'SV'
module probe;
  reg signed [13:0] x;
  wire [1:0] y;
  level_rule rule(.f0_env_mean(x), .class_pred(y));
  initial for (x = 248; x <= 249; x = x+1) #1 $display("%0d -> %0d", x, y);
endmodule
SV
iverilog -g2012 -s probe -o build/compare/probe.vvp build/compare/level_rule.sv build/compare/probe.sv
vvp build/compare/probe.vvp
```

Expect `248 -> 2` and `249 -> 1`. Change the loop to run from 124 through 125 to find the other boundary.

Inside the learned model a comparison such as “is the reading at most 12?” supplies one bit of a table address. The original demo also outputs internal comparison bits for debugging. When a chip only needs to report the class, the synthesis tool can discard gates used only for debugging.

**Try the smaller circuit first for this task.** The test covers only three unseen synthetic sessions. Freeze both designs before comparing them on new recordings. Check how often silence triggered an event (`false_alarms`) and how often an event looked like silence (`missed_events`). The error count also includes confusing one kind of event with another.

### Try your own readings

Start with a labeled event you can reproduce, such as distinguishing idle time from a short or long button press. Collect multiple sessions under different conditions. Use the demo file as a template. Each line has this shape.

```json
{"group_id":"session_07","split":"train","features":{"duration_ticks":35,"gap_ticks":106},"label":2}
```

Put each recording in one split. Use `train` to fit, `val` to tune and `holdout` for the final test. Spreading samples from one recording across splits can let a model recognize the room instead of the event. Include each class in training, use the same features on every row and keep signed integers in range (−8192 to 8191 at the default 14 bits). Use consecutive labels starting at zero for idle. For the comparison, replace the dataset and set `--feature duration_ticks`. The selected reading needs distinct training averages for the classes. Verify that the inputs are available at decision time. An answer encoded in a filename or session ID defeats the experiment.

```sh
# First run the workflow on the demo, then point data at your own JSONL file.
data=build/demo/demo_burst_dataset.jsonl
python3 -m silicon_foundry compile-lut "$data" --k 6 --verify-vvp \
  --module-name receiver --out-sv build/receiver.sv --out-model build/receiver.json
python3 -m silicon_foundry gate --sv build/receiver.sv --dataset "$data"
python3 -m silicon_foundry tapeout build/receiver.sv --top receiver --out-dir build/receiver
```

The `--verify-vvp` option asks Icarus to simulate the generated circuit. The `tapeout` command turns the source into a layout. Inspect `build/receiver/wafer_3d.html`.

`diagnose` explains a valid input and exits 0 even if the report says `"passed": false`. For a build, use `gate`. It exits 2 on a violation. A `TAPEOUT_READY` result covers only the supplied checks. The 130 nm cell library, layouts and timing estimates are educational models. Physical fabrication requires a foundry process kit and its own verification.

## Inspect the four designs

![The lookup circuit settles while the tree ensemble is still propagating on the same time scale](docs/images/dual-die-picosecond-race.png)

| Bundled design | Transistors | Longest modeled path | What it does |
| --- | ---: | ---: | --- |
| LUT-LogicNet | 1,448 | 2,070.4 ps | Uses shared comparisons and lookup tables for radio decisions |
| Gradient-boosted trees (GBDT) | 14,740 | 10,731.9 ps | Adds scores from 12 trees for the same task |
| Infrared classifier | 834 | 1,422.6 ps | Classifies pulse features inside a separate capture and replay system |
| Tiny Tapeout example | 2,510 | 2,431.8 ps | Loads readings a byte at a time and checks a packet |

The lookup design fits the opening budget. Both radio designs avoid multipliers. The tree still needs a chain of adders. Its longest path takes about **5.18×** as long in the model. Each addition can depend on a carry from a previous bit. The maximum clock estimate (Fmax) also allows time for inputs to stabilize before the next clock edge. A picosecond (ps) is one trillionth of a second. None of these figures measures a physical board.

![Inside a logic gate, input voltages control transistor channels](docs/images/mosfet-130nm-cutaway.png)

<details>
<summary>See the radio signal and infrared capture</summary>

![The radio signal's two components plotted against time](docs/images/rf-iq-3d-helix.png)

![Simulated infrared receiver input and replay envelope](docs/images/ir-38khz-hardware-cloner.png)

The radio trace shows two perpendicular components of a signal (I and Q). Rotation reveals the change in phase. The infrared example stores up to 68 light pulses and their following gaps at 16 µs per sample. This on/off pattern is the envelope. A transmitter also needs to flash the light rapidly within each pulse, near 38 kHz. The simulated tick toggle is 31.25 kHz. The example does not establish compatibility with a particular device.

</details>

## Install the portable skills

The checks run independently from the repository with Python alone. The optional `--verify-yosys` flag also needs Yosys. A demo checks the installation. Replace `--demo` with the file arguments in the [playbook](docs/LOWER-MODEL-SILICON-PLAYBOOK.md) to audit your design.

```sh
python3 -I -S -B skills/lut-silicon-compiler/scripts/lut_compiler_gate.py --demo
python3 -I -S -B skills/cmos-gds-tapeout/scripts/gds_lvs_gate.py --demo
python3 -I -S -B skills/protocol-cloner-dsp/scripts/protocol_dsp_gate.py --demo
```

Choose **one** destination below. [Codex](https://developers.openai.com/codex/skills/) and [Antigravity](https://antigravity.google/docs/customization-discovery/) can share `$HOME/.agents/skills`. Use the agent-specific paths if your setup already loads those directories. [Claude Code](https://code.claude.com/docs/en/skills) uses its own directory.

```sh
dest="$HOME/.agents/skills"        # Shared discovery
# dest="$HOME/.codex/skills"       # Codex-specific installations
# dest="$HOME/.claude/skills"      # Claude Code
# dest="$HOME/.gemini/config/skills"  # Antigravity app and CLI
mkdir -p "$dest"
for skill in lut-silicon-compiler cmos-gds-tapeout protocol-cloner-dsp; do
  if [ -e "$dest/$skill" ]; then echo "Already installed: $skill"; continue; fi
  cp -R "skills/$skill" "$dest/"
done
```

Try asking your assistant to check `build/receiver.sv` with `lut-silicon-compiler`, explain the first violation and rerun the same input after correcting it. Each [skill](skills/) includes a prose checklist for readers without a shell.

## Rebuild the full Studio

For just the interactive examples, right-click [the standalone HTML](https://raw.githubusercontent.com/itsHabib/silicon/main/docs/index.html), choose **Save Link As** and open the saved `.html` file. A clone already includes it at `docs/index.html`. GitHub Pages serves the same file. Its embedded assets work offline and its content security policy blocks network connections.

To generate new traces, run the builds in order. Allow several minutes. The local server adds custom simulation, microphone decoding and optional USB hardware controls.

```sh
export TMPDIR=/tmp
python3 run_m2.py
python3 run_m3.py
python3 -m silicon_foundry studio --out build/silicon-studio.html
python3 -m silicon_foundry studio --verify --out build/silicon-studio.html
python3 serve.py
```

Visit [the local bench](http://127.0.0.1:4632/). After both builds and export, run the tests with Node.js 20 or later and Python.

```sh
node --test tests/viewer/test_silicon3d_engine.mjs
for suite in asic checks compiler foundry ir rtl_m2 sdr skills viewer; do
  python3 -B -m unittest discover -s "tests/$suite" -v || break
done
```

[Radio design](MILESTONE-2-SDR.md) · [CMOS and infrared](MILESTONE-3-TONY-STARK.md) · [3D engine](MILESTONE-4-3D-SILICON-THEATRE.md) · [Foundry CLI and packaging](MILESTONE-5-SILICON-FOUNDRY-ARSENAL.md)
