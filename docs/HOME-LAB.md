# A radio receiver with two bits per sample

How much of a signal can you throw away and still hear a button press? You’re building a tiny radio receiver. Every sample has two signed numbers, I and Q. They locate a moving dot on a plot. In this example one tone makes the dot turn clockwise for zero. The other turns it counterclockwise for one.

Twenty bits give the dot’s position. Just two give its quadrant, the quarter of the plot it occupies. If you can still tell which way it turns, you might build a simpler circuit. But one wrong bit can spoil a command.

**Guess how many of 55 simulated commands survive with two bits per sample.** Try it without an antenna. Use Python 3.12 or later. If you already have a [Silicon Lab clone](https://github.com/itsHabib/silicon), just run the last line from the project folder.

```sh
git clone https://github.com/itsHabib/silicon.git
cd silicon
python3 -m sdr.quadrants
```

Look for `exact_packets` in each result. An exact packet has all 32 command bits correct, including its check byte.

## Read rotation with a table

Plot I horizontally and Q vertically. Number the top-right quadrant 0 and count counterclockwise through 1, 2 and 3. A move from 0 to 1 earns +1. A move from 0 to 3 earns −1. Staying put or jumping across the origin scores zero because we can’t tell the direction.

| From ↓ / To → | 0 (+,+) | 1 (−,+) | 2 (−,−) | 3 (+,−) |
| --- | ---: | ---: | ---: | ---: |
| **0** | 0 | +1 | 0 | −1 |
| **1** | −1 | 0 | +1 | 0 |
| **2** | 0 | −1 | 0 | +1 |
| **3** | +1 | 0 | −1 | 0 |

[Poke the table](../sdr/quadrants.py) with a dot that goes around once. Predict the score, run these lines in Python, then reverse `path` and try again.

```python
from sdr.quadrants import TURN
path = [0, 1, 2, 3, 0]
print(sum(TURN[a][b] for a, b in zip(path, path[1:])))
```

You should see +4, then −4. Two bits of history and two new bits select a row and column. This table is hand-designed. It’s small enough to check all 16 transitions in a [test](../tests/sdr/test_compare_center.py).

The [signal generator](../sdr/modulator.py) sends 16 samples per bit. For each bit the decoder adds 15 turns. The packet starts with eight alternating bits, a reference pattern called a preamble. Its average score sets the cutoff for the next 32 bits. The full-resolution version keeps the strength of each turn by taking a signed cross product of consecutive samples. Both versions use the same cutoff procedure.

| Same 55 two-tone commands | Exact 32-bit words | Wrong bits out of 1,760 |
| --- | ---: | ---: |
| 10 bits each for I and Q | 38 | 72 |
| One sign each for I and Q | 28 | 115 |

**The catch** is that both versions know the start of each packet and its signal format. The test keeps a fixed clock even when the simulated signal runs slightly slow. Neither decoder has to discover a transmission in silence. The [full receiver comparison](../README.md#where-does-the-intelligence-go) has those additional jobs. The two-bit version discards information after sampling. Proving it saves hardware will require synthesizing the whole receiver, including timing and detection.

### One wrong bit, up close

In the [test generator](../checks/pareto_m2.py), take the two-tone Power press at 8 dB signal-to-noise ratio, trial index 3. The sender runs 1.35% slow. Both versions read the first 31 bits correctly.

The last bit starts with samples `(−289, −248)` and `(62, −321)`. That moves from quadrant 2 to 3, scoring +1. The full calculation keeps the magnitudes and scores `(−289 × −321) − (−248 × 62) = 108,145`. The remaining 14 turns matter too.

Run these lines in Python from the repository root. Index 32 skips the quiet lead-in. The first eight windows are the preamble. The last bit is window 39, counting from zero.

```python
from checks.pareto_m2 import build_waterfall_episodes
packets = build_waterfall_episodes(trials_per_mod=5)
p = next(e for e in packets if e["mod_name"] == "FSK2" and e["snr_db"] == 8 and e["trial"] == 3)
samples = p["iq_by_width"][10][32:]
windows = [samples[k*16:(k+1)*16] for k in range(40)]
print(windows[39])
```

In the same session, total the 15 turns for each window and compare each last-bit score with its own cutoff. The eight sign scores should be `10, −5, 10, −5, 11, −4, 8, −4`. Their sum is 21.

```python
from sdr.quadrants import TURN, quadrant
def scores(f):
    return [sum(f(a, b) for a, b in zip(w, w[1:])) for w in windows]
for seq in (scores(lambda a, b: TURN[quadrant(*a)][quadrant(*b)]), scores(lambda a, b: a[0]*b[1] - a[1]*b[0])):
    print(seq[:8], sum(seq[:8]) / 8, seq[39])
```

| Decoder | Last-bit score | Cutoff | Chosen bit |
| --- | ---: | ---: | ---: |
| Full samples | 251,357 | 253,652 | 0 |
| Signs | 3 | 2.625 | 1 |

The word changes from `0xD3420176` to `0xD3420177`. The button byte is still `01`, but the last byte is the checksum. A receiver checking the checksum should refuse the command. This experiment just counts the error.

## Make the signal leave the computer

On your phone, open [itshabib.github.io/silicon](https://itshabib.github.io/silicon/#secLive). To get there from the top of the 3D Studio, tap **Explore → Audio**. Choose **FSK2 · MUTE (9.6 kHz, 174 ms)** and tap **.WAV for Phone TX**. Save the file and find it in Downloads. It contains a short sound carrying the bits. The 9.6 kHz carrier can be audible. Keep playback low and use a speaker.

For a real round trip, install [Icarus Verilog and Yosys](../README.md#build-your-first-circuit) and build the local Studio on your Mac. Run these in the clone and leave the final command running.

```sh
export TMPDIR=/tmp
python3 run_m2.py
python3 run_m3.py
python3 serve.py
```

Open [`http://127.0.0.1:4632/#secLive`](http://127.0.0.1:4632/#secLive) on the Mac and choose the same Mute preset. First use **Test Room-Echo** for a simulated run. Then disable automatic playback, choose the microphone recording button, allow local microphone access and play the WAV once from the phone during the 1.2 second window. Check for `Decoded MUTE (0x02)` and a good CRC-8 checksum in the LogicNet result. Here Icarus simulates the full receiver circuit. This is separate from the quadrant test. Repeat in a different room and note any failures. Stop the server with Control-C. This tests sound traveling through air. No RF transmitter is involved.

## What to try after the first remote button

The [one-button recorder](IR-BENCH.md) and the simulated two-bit experiment are available now. These next builds are proposals. Each starts with something you can show another person and a way to find out if you fooled yourself.

| Build | First demonstration | What would change our minds |
| --- | --- | --- |
| **Pocket remote** | Save one validated press in the Nano’s nonvolatile memory. Unplug the computer, power the board separately and replay it with a physical button. | Power-cycle it ten times. Require the same code each time, one action per tap and no transmission at startup. |
| **Bank shot** | Aim a remote at a receiver, then bounce the same command off the ceiling. Try to light different indicators using only changes in pulse timing. | Alternate aim randomly and test again in daylight. If it is guessing the room or distance, keep one action per button. |
| **Air knob** | Move a hand toward or away from a laptop. Plot the tiny change in reflected sound and turn an onscreen dial. Start with a visible dial and no device actions. | Compare a direction threshold with a learned rule in a second room. Count false movements during five minutes of typing. |
| **Two-bit radio on a board** | Give a small circuit the same synthetic recordings as above. Replace the known packet start with a detector, then test with signals from your own desk sensor using a receive-only SDR. | Compare missed commands, false triggers in silence and mapped gates at the same clock. A cheaper bit decision may still need an expensive detector. |
| **Desk stylus** | Flash infrared and make a click at the pen tip. Use the difference in arrival times at two microphones to guess which of four desk regions you tapped. | Calibrate once, move a mug into the way, then try a new grid of taps. If echoes dominate, measure that limit before attempting handwriting. |

**The compiler experiment worth sharing across these builds** is a second output for a learned table. A one-output, six-input table has 64 entries of one bit, or eight bytes of raw answers. Emit those answers into the Nano’s program memory as well as SystemVerilog. Run the same saved pulses through both and compare every decision with Python. Count the extra code for thresholds, memory loads and state, then measure actual latency and memory use. If a simpler fixed rule wins on fresh recordings, use it.

A second experiment could merge histories that always lead to identical future behavior. Check all state transitions before and after sharing, then compare gates and wiring. That is how a change in data structure could become a smaller physical circuit.
