# Silicon Lab

Your radio remote sends **Mute**. One tone means zero and a higher tone means one. Both drift below a fixed cutoff, so the receiver reads only zeros. Every receiver in this experiment gets the original tone measurements before it decides the bits. Can a better rule recover Mute? Would a circuit trained on examples do better?

Silicon Lab is a home workshop for building small machines that recognize signals. Try a radio or infrared experiment, turn the decision into digital gates, and see how many transistors and how much time it costs.

**[Open the 3D Studio](https://itshabib.github.io/silicon/)** and choose **Dual-Die Race**, then **Propagate Wave**. Two trained designs race on the same readings. LogicNet uses lookup tables. Its rival adds scores from decision trees. A fast answer can be wrong. Choose **Predict a decode** to find out which receivers recovered Mute. On a phone, tap a finish time, drag to rotate, or expand the chip and pinch to zoom. No installation required.

Each layer in the picture is part of a modeled 130 nm chip. In the Studio, tap a gate and choose **Inspect gate** on a phone or scroll to the cutaway on desktop. Flip an input to see the switches inside. **Critical path** marks the slowest route. The prediction result tells you whether the receiver got the right command.

![A simulated 130 nm receiver with its power, signal and transistor layers separated](docs/images/hero-3d-exploded-wafer.png)

<details>
<summary>See the Studio on a phone</summary>

<img src="docs/images/mobile-chip.png" width="300" alt="A LogicNet chip and touch controls on a phone">
<img src="docs/images/mobile-race.png" width="300" alt="The same phone comparing both chips at the moment LogicNet settles">

</details>

## What do you want to build?

| Start here | What you can try | What you need |
| --- | --- | --- |
| [A spare remote button](docs/IR-BENCH.md) | Inspect a simulated Mute command. Record one press from your own remote and send it back to your TV. | Python for the preview. A classic ATmega328P Nano, a 38 kHz receiver and a 940 nm LED with a resistor for replay. |
| [A radio with two bits per sample](docs/HOME-LAB.md) | Each sample is a pair of readings. Keep only their signs. Count how many complete commands survive. | Python. Uses simulated signals. |
| [A learned circuit](#build-your-first-circuit) | Train a signal detector and compare it with two thresholds. Take home tested SystemVerilog and a 3D model. | Python, Icarus Verilog and Yosys. |
| [Three portable hardware checks](docs/LOWER-MODEL-SILICON-PLAYBOOK.md) | Catch a signed comparison bug, missing pulse filter or broken wire. | Python. [Install the skills](#install-the-portable-skills) or run the scripts directly. |

**Try both signal experiments.** These commands use Python 3.12 or later and the standard library. They never open a device.

```sh
git clone https://github.com/itsHabib/silicon.git
cd silicon
python3 -m ir.bench preview
python3 -m sdr.quadrants
```

The first prints two decodes of the same synthetic button. The second recovers **28 of 55** simulated radio commands using only signs. This test is given the packet start and signal format. Its score can’t be compared directly with a full receiver that must find both. The [project notebook](docs/HOME-LAB.md) explains the shortcut. It also sketches a camera-free hand dial, a remote that tries to recognize a ceiling bounce and a pen that turns a desk into a touch surface.

## Where does the intelligence go?

A **software-defined radio (SDR)** processes radio samples in code. Here you can follow a decision from a Python receiver into wires. The radio example uses a simulated signal. The [audio experiment](https://itshabib.github.io/silicon/#secLive) plays a related signal through a speaker. The [infrared bench](https://itshabib.github.io/silicon/#secIrCloner) uses pulses of light.

1. **Measure.** The [front end](rtl_m2/dsp_frontend.sv) extracts readings such as signal strength and frequency relative to a moving center.
2. **Learn.** The computer fits comparisons and truth tables. In the radio [LogicNet design](compiler/logicnet.py), six yes/no answers select one of 64 possible output bits in a lookup table. During inference the gates implement those choices directly.
3. **Share.** The [tree design](compiler/gbdt.py) uses 48 split decisions but needs only 20 distinct comparisons. One comparator can feed many branches. Adding the tree scores still takes time.
4. **Remember.** A [state machine](rtl_m2/packet_fsm.sv) tracks where the receiver is in the packet. It checks the device, button and checksum. The learned circuit handles the uncertain bit decision.
5. **Check.** Simulate the emitted SystemVerilog against the Python model, then compare decoded commands against their actual labels. A perfect hardware match can reproduce a model’s mistakes perfectly.

### Would correcting the frequency alone fix Mute?

Plot two successive samples as arrows from the origin. The first number, I, points along the horizontal axis. The second, Q, points along the vertical axis. An arrow changing from rightward `(10, 0)` to upward `(0, 10)` turns a quarter turn counterclockwise. The receiver counts one full turn as 256, so this change is +64. Clockwise changes are negative.

Imagine two tones at −32 and +32 per sample. Subtract 34 from each. Both now fall below zero. In the simulated Studio trace at cycle 175, the 16 phase changes at cycles 160–175 sum to −36. Subtract the estimated center of −761 and you get **+725**. A simple sign check now gives the correct bit.

<details>
<summary>Where did −761 come from?</summary>

During the packet’s alternating opening pattern, the [tracker](sdr/dsp_ref.py) updates a running estimate one sample at a time. It stores 16 times the estimated phase change so it can subtract directly from a 16-sample sum. This is a running average with more weight on recent samples. It freezes when the opening pattern ends.

At cycle 158 the estimate was −743. The next phase change was −70. The tracker limits that to −64, scales it by 16 and moves one sixteenth of the way toward it, rounding down. Check the last update in Python.

```python
estimate = -743
estimate += (16 * (-64) - estimate) // 16
print(estimate, -36 - estimate)
```

Expect `-761 725`. In the Studio, choose **First Divergence** after your prediction to see these values.

</details>

After [building the radio bundle](#rebuild-the-full-studio) with `python3 run_m2.py`, run `python3 -m sdr.compare_center`. This [Python replay](sdr/compare_center.py) gives all four receivers identical 10-bit inputs and fixed sample timing. It turns off glitch removal. The Studio’s full LogicNet receiver has extra timing recovery and filtering.

| Decision | Mute example | Exact two-tone packets out of 55 | Exact packets across five signal formats out of 275 |
| --- | --- | ---: | ---: |
| Fixed cutoff | Miss | 12 | 37 |
| Cutoff after centering | Hit | 12 | 37 |
| Boosted trees | Hit | 18 | 75 |
| LogicNet | Hit | 17 | 79 |

Centering is enough for the Mute example, which has a larger frequency shift than the sweep. Both simple rules decoded the same 12 two-tone test packets. All four missed 33. Every test packet contains a transmission, so these numbers tell us nothing about false triggers in a quiet room.

**The next test** is a speaker-to-microphone trial in a new room with the same receivers, plus a recording of ordinary background noise. Count wrong buttons, missed presses and unwanted actions. Keep the smallest circuit that meets the requirements.

## Build your first circuit

From a terminal, use Python 3.12 or later, [Icarus Verilog](https://formulae.brew.sh/formula/icarus-verilog) for simulation and [Yosys](https://formulae.brew.sh/formula/yosys) for mapping the circuit to gates. On macOS, Homebrew provides both tools. In the clone from the previous step, run the following commands.

```sh
brew install icarus-verilog yosys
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

Open `build/compare/level_rule.sv`. The simple circuit needs only two comparisons. The training averages in `comparison.json` are 34.175 for idle, 215.75 for pulses and 281.7 for steady. Their midpoints are 124.9625 and 248.725. Readings up to 124 mean idle, 125–248 mean pulses and anything higher means steady. Before running this, predict what happens between 248 and 249. This tiny test feeds the signal-strength pin of the generated rule. The rule ignores the other pins.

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

If you have a budget of 2,000 transistors for the radio decision alone, only the lookup design fits. Both radio designs avoid multipliers. The tree still needs a chain of adders. Its longest path takes about **5.18×** as long in the model. Each addition can depend on a carry from a previous bit. The maximum clock estimate (Fmax) also allows time for inputs to stabilize before the next clock edge. A picosecond (ps) is one trillionth of a second. None of these figures measures a physical board.

![Inside a logic gate, input voltages control transistor channels](docs/images/mosfet-130nm-cutaway.png)

<details>
<summary>See the radio signal and infrared capture</summary>

![The radio signal's two components plotted against time](docs/images/rf-iq-3d-helix.png)

![Simulated infrared receiver input and replay envelope](docs/images/ir-38khz-hardware-cloner.png)

The radio trace shows two perpendicular components of a signal (I and Q). Rotation reveals the change in phase. The infrared example stores up to 68 light pulses and their following gaps at 16 µs per sample. This on/off pattern is the envelope. A transmitter also needs to flash the light rapidly within each pulse, near 38 kHz. The FPGA’s internal 31.25 kHz toggle is useful for simulation. A board needs its own 38 kHz source, switched by the envelope. The [one-button bench](docs/IR-BENCH.md) uses the Nano’s Timer2 to produce the flashes. Compatibility still depends on the device.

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
