# Give your TV a spare Mute button

You press Mute once. Can a small board remember those flashes of infrared light and make your TV react exactly once later? First check that the recording is complete. Two decoders try to read the same button code. The bench blocks replay if neither can verify it or if they disagree.

**Try it with no parts.** With Python 3.12 or later, run `git clone https://github.com/itsHabib/silicon.git`, then `cd silicon`. If you already have a clone, start at its root. Run the following command.

```sh
python3 -m ir.bench preview
```

Expect `34 pairs` and two lines with `NEC address 0x00, command 0x47`. The label `Fixed` means a decoder with preset timing windows. `LogicNet` learned its timing decisions from examples. NEC is the pulse format, `0x00` identifies the example device and `0x47` is its Mute key. The `0x` prefix marks numbers written in hexadecimal. Your TV may use another code. Each pair is a **mark** (rapid flashes of light) followed by a **space** (no light). The example starts with about 9,000 microseconds of flashing and 4,500 of silence. The LED flickers roughly 38,000 times a second during a mark. That rate is the **carrier**. The receiver strips away that flicker. We save the durations, decode the eight-bit device address and command, and check the repeated or inverted bytes. The command simulates a button press without opening USB or sending light. [Try a distorted press in the Studio](https://itshabib.github.io/silicon/#secIrCloner) to see how a fixed timing window can fail.

## What works today

The [Mac tool](../ir/bench.py) records one short press and saves the measured durations in a file. The [Nano sketch](../firmware/crunchlabs_ir_bench/crunchlabs_ir_bench.ino) times the incoming pulses and drives a fresh carrier during replay. The fixed and learned decoders run in Python. You can do this without an FPGA, SDR dongle, EDA tools or the Studio server.

**Bench status.** The sketch compiled for the ATmega328P. Tests exercised the timing loop and a simulated USB link. A physical TV test is still pending. This first workflow supports **standard 38 kHz NEC and Samsung32** frames of 34 mark/space pairs. A demodulating sensor reports when the light is present, so it cannot measure the original carrier frequency. Check the manual for your remote model. Look for “NEC” or “Samsung32” and “38 kHz”. A brand name alone is insufficient. If unsure, try the receive-only test. Even two matching captures leave the carrier unknown. Use a documented 38 kHz remote for the first replay. Bluetooth-only controls, extended NEC, long air-conditioner frames and held-button repeats are outside this workflow.

## Check your parts before buying

| Item | What to look for |
| --- | --- |
| Board and cable | A [classic Arduino Nano](https://docs.arduino.cc/hardware/nano/) with ATmega328P, 5 V, 16 MHz and a USB **data** cable. Check the chip and board markings. Other Nano families have different timers. |
| Receiver | An active-low, 5 V compatible, 38 kHz **demodulating** receiver. Reuse a known one or use the [Vishay TSOP38238](https://www.digikey.com/en/products/detail/vishay-semiconductor-opto-division/TSOP38238/1681362) with a 100 nF ceramic capacitor. |
| Replay only | [Vishay TSAL6200](https://www.digikey.com/en/products/detail/vishay-semiconductor-opto-division/TSAL6200/1681339) 940 nm infrared LED and a 470 Ω series resistor, ¼ W. |
| Connections | Breadboard, jumpers and a common ground. Use USB power only. |

The two optical parts were listed at US $0.84 and $0.50 respectively when checked, before shipping, tax and passives. Start with receive only.

## Wire an isolated receiver

**Uploading replaces the existing sketch.** Locate the working source and restore instructions first or use a spare Nano. With power off, separate it from the original kit, including all other connections on D2–D12. Leave D3 empty. If reusing a receiver module with a board attached, follow its own marked pinout and supply rating. Route its compatible output to D9. Only use the drawing below for the named bare part.

**Bare TSOP38238, looking at its rounded lens with leads down.** Check [Vishay page 2](https://www.vishay.com/docs/82491/tsop382.pdf#page=2). Looking at the back reverses the order.

```text
    ┌───────────┐
    │     ◉     │  lens facing you
    └───────────┘
      │   │   │
      1   2   3
     OUT GND  VS
      │   │   │
      D9 GND  5V   Nano
```

On a [standard breadboard](https://learn.sparkfun.com/tutorials/how-to-use-a-breadboard/all), A10 through E10 share a metal clip. A11 through E11 are a separate clip. Verify this layout on yours. Turn it so the numbers increase from left to right and the lens faces you. Keep the Nano on separate rows or use jumpers to a second breadboard.

Check the board’s printed layout against its documentation. If you have a multimeter, you can test an **empty, unpowered** board in continuity mode. Touch the probes together to hear a beep. Put spare jumpers in A10 and E10 and touch one probe to each exposed end. They should beep. Move the second jumper to E11 and expect silence. Stop if the clips don’t match the table.

| Clip | Bare receiver lead | Jumper to Nano | Ceramic capacitor |
| --- | --- | --- | --- |
| 10 | C10 ← left, OUT | A10 → D9 | — |
| 11 | C11 ← middle, GND | A11 → GND | E11 ← first leg |
| 12 | C12 ← right, VS | A12 → 5V | E12 ← second leg |

Use one 100 nF ceramic capacitor across clips 11 and 12 to reduce electrical noise on the receiver supply. Either leg can face ground. Each sensor lead must be on its own clip. Double-check ground and 5V before connecting USB.

## Record two presses

1. Install [Arduino IDE 2 for macOS](https://www.arduino.cc/en/software/). Connect the isolated Nano to your Mac. In the IDE, use **Tools → Board → Boards Manager**, search for **Arduino AVR Boards** and click **Install**. [Arduino’s board installation guide](https://support.arduino.cc/hc/en-us/articles/360016119519-Add-boards-to-Arduino-IDE) shows the screens.
2. Use **File → Open** to open [`firmware/crunchlabs_ir_bench/crunchlabs_ir_bench.ino`](../firmware/crunchlabs_ir_bench/crunchlabs_ir_bench.ino) in your clone. Choose **Tools → Board → Arduino AVR Boards → Arduino Nano**. Under **Tools → Port**, select the USB port that appears when you connect this board.
3. Under **Tools → Processor**, choose **ATmega328P** for a classic Nano sold by Arduino since 2018. Earlier and some compatible boards use **ATmega328P (Old Bootloader)**. Check [Arduino’s processor guide](https://support.arduino.cc/hc/en-us/articles/4401874304274-Select-the-right-processor-for-Arduino-Nano). If the original sketch is recoverable, click the right-arrow **Upload** button and wait for [upload completion](https://support.arduino.cc/hc/en-us/articles/4733418441116-Upload-a-sketch-in-Arduino-IDE). Close Serial Monitor. For a compile-only check, see below.
4. Run `python3 -m ir.bench ports`. Match the port to the one you just used. Set `PORT` to its exact path. In the example below, **replace the sample port** before recording.

```sh
PORT=/dev/cu.usbserial-EXAMPLE
python3 -m ir.bench record --port "$PORT" mute-a.json
python3 -m ir.bench preview mute-a.json
python3 -m ir.bench record --port "$PORT" mute-b.json
python3 -m ir.bench preview mute-b.json
```

After each **Ready** prompt, point the remote at the receiver and tap Mute once within 15 seconds. Choose a new file name on a retry. Compare the protocol, address and command for both files. The durations can vary. Stop if the codes differ. A decoder can say `rejected` if the timing falls outside its limits. The program accepts one verified decode if the other rejects the frame. For your first TV test, aim for two clean decodes on both recordings. Even that only confirms a repeatable code. It cannot prove the carrier frequency or that the TV will respond. The last 7.5 ms gap is the bench’s end marker. The first 9 ms NEC mark has its own longer timeout.

## Replay once

Unplug USB. Check [the TSAL6200 polarity drawing on page 4](https://www.vishay.com/docs/81010/tsal6200.pdf#page=4). Wire **D3 → 470 Ω → LED anode (+)** and **LED cathode (−) → GND**. The resistor limits current to under 11 mA even if you ignore the LED voltage drop. The [classic Nano pinout](https://docs.arduino.cc/resources/pinouts/A000005-full-pinout.pdf) specifies 20 mA per pin. Keep the resistor in place. This is a short-range desk test.

For a fresh TSAL6200, the long lead is the anode. The shorter lead at the flat rim is the cathode. For example, run D3 to C16, put the resistor from A16 to A20, the long LED leg in C20 and the short one in C21. Connect A21 to B11. This shares the receiver’s ground through the A11 jumper to Nano GND. Leave the receiver on its original clips. For a trimmed or unidentified part, verify polarity before connecting it.

Reconnect USB, verify `PORT` again, point the LED at your own TV’s IR window from a few centimeters away and run one command.

```sh
python3 -m ir.bench replay --port "$PORT" mute-a.json
```

**Pass when the TV changes mute state once.** A Nano acknowledgment only confirms that the sketch completed its output loop. If the reply is lost, check the TV before trying again. The tool never automatically repeats a transmission.

| Symptom | Next check |
| --- | --- |
| No USB port or board handshake | Check the cable, selected board and firmware version. Close any program using the serial port. |
| Timeout or rejected frame | Check supply, ground, OUT, protocol and carrier. Try a short tap away from direct sunlight. |
| Correct code, no response | Check LED orientation, aim and distance. Try the original remote at the same spot. Leave the series resistor in place. |

## Verify or extend it

With [Arduino CLI](https://docs.arduino.cc/arduino-cli/) installed, these commands compile without uploading. The test uses a simulated serial port and a C++ compiler on macOS.

```sh
arduino-cli core install arduino:avr
arduino-cli compile --fqbn arduino:avr:nano:cpu=atmega328 firmware/crunchlabs_ir_bench
python3 -B -m unittest tests.ir.test_ir_m3.TestBench
```

The [FPGA implementation](../rtl_m3/ir_cloner_top.sv) is a separate path. It captures a filtered envelope and replays it at 16 µs per tick. A board must supply its own clock, pin mapping and near-38 kHz carrier. The `clone_tx_env` signal turns the carrier on for a mark and off for a space. Never connect a 5 V signal directly to a 3.3 V FPGA input. For a computer-free remote, the next milestone is a physical replay button and one saved frame that survives disconnecting USB. [See the next experiments](HOME-LAB.md).
