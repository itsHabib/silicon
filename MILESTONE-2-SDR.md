# M2 · SDR & RF Intelligence-to-Silicon Lab

[Overview](README.md) · [M3: 130 nm CMOS & IR Cloner](MILESTONE-3-TONY-STARK.md) · [M4: 3D Silicon Theatre](MILESTONE-4-3D-SILICON-THEATRE.md) · [M5: Foundry CLI & Skills](MILESTONE-5-SILICON-FOUNDRY-ARSENAL.md) · [Playbook for smaller coding assistants](docs/LOWER-MODEL-SILICON-PLAYBOOK.md)

> **The experiment**
>
> Open the [3D Silicon Studio](https://itshabib.github.io/silicon/) and select **Predict a decode**. Leave the default Mute experiment selected. Its two tones normally advance by −32 and +32 binary angle units per sample (256 units per turn). The simulated offset of −34 moves both below the fixed cutoff of zero. The fixed rule sees the uncorrected sum. The tree ensemble and lookup network can also use the offset-corrected sum. Predict which receivers still recover the packet, then choose **First Divergence**. At cycle 175, compare `raw_dphi_sum16` (−36) with `f4_dphi_rel` (+725). The running estimator updates during the preamble and freezes at sync. Its scaled value, −761, differs from the injected offset because it also sees the tones and noise. The corrected sum is −36 − (−761) = 725.
>
> To repeat locally with Python 3.12+, Icarus Verilog and Yosys, run `python3 run_m2.py`, then `python3 serve.py`. Open [the local viewer](http://127.0.0.1:4632/). Add `python3 run_m3.py` before serving to include the layouts and IR examples.
>
> An incoming complex baseband `I[n], Q[n]` radio stream carries a **32-bit Universal Remote Command Packet** (`Sync 0xD3 · Device 0x42 · Button ID · CRC-8`) modulated in **OOK-PWM, OOK-Manchester, 2-FSK, DBPSK, or π/4-DQPSK** and corrupted by **AWGN (`-4 dB` to `+20 dB`), Carrier Frequency Offset (`CFO`), multipath echo, symbol clock drift, ADC bit truncation (`10 -> 6 -> 4` bits), and impulsive burst interference**.
>
> We feed that raw `I/Q` stream through a **zero-multiplier (`0` DSP blocks) streaming SystemVerilog front-end** (vectoring CORDIC envelope & phase, instantaneous frequency discriminator, CIC/boxcar matched integrators, and L1 crest/deviation trackers) into **three competing hardware architectures compiled directly to gates**:
> 1. **Classical Fixed Slicer + Squelch (`classical_core.sv`)** — uses fixed thresholds. A bundled syntax-tree check looks for unreachable branches in the reference. Passing this check cannot rule out every bug or predict performance in a new room.
> 2. **Compiled Oblivious GBDT Ensemble (`gbdt_core.sv`)** — adds 12 tree scores. Each depth uses the same comparison across a tree. The hardware has a deduplicated **shared threshold comparator bank**, 4-input LUT leaf minterm tables, and a balanced signed adder tree.
> 3. **Compiled LUT-LogicNet + Temporal Packet FSM (`logicnet_core.sv` + `packet_fsm.sv`)** — direct `K <= 6` fan-in truth-table LUT hidden neurons paired with a clocked Mealy/Moore timing-recovery, glitch-blanking, sync, and hardware CRC-8 decoder (`raw noisy I/Q in -> verified remote button + modulation class + alert for out-of-distribution signals out`).
>
> **Audio loopback.** The lab can modulate a packet onto a 9.6 kHz acoustic carrier in a 48 kHz WAV file. Test the file first. Optional speaker and microphone tests depend on the room and the device response. Start at low volume.

---

## Book & Physical RF Grounding

1. ***Practical SDR: A Practical Guide to Software-Defined Radio* (David & Paul Clark, No Starch Press):**
   - **Ch. 8 (*The Physics of Radio Signals*):** SNR defined relative to complex baseband signal power vs. noise variance ($\text{SNR}_{\text{dB}} = 10\log_{10}(P_{\text{sig}}/P_{\text{noise}})$).
   - **Ch. 10 (*Modulation — A Word on Digital Modulation*):** Digital keying as discrete carrier state control across amplitude (OOK), frequency (2-FSK continuous-phase CPFSK), and phase (DBPSK, $\pi/4$-DQPSK).
   - **Ch. 11 (*SDR Hardware Under the Hood — IQ Sampling & IQ Signals*):** Quadrature downconversion via $I(t) = r(t) \cdot 2\cos(2\pi f_c t)$ and $Q(t) = -r(t) \cdot 2\sin(2\pi f_c t)$ followed by low-pass image rejection and ADC bit quantization (`10-bit`, `6-bit`, `4-bit` dynamic range and clipping).
2. ***The Wireless Cookbook* (Bill Zimmerman, No Starch Press):**
   - **Ch. 1 & Ch. 6 (*Wireless Fundamentals & Sub-GHz Physical Layer*):** Separation of the OSI Physical Layer (`I/Q` modulation, SNR/dBm link margin, spread/narrowband interference) from Data-Link packet framing (wakeup preamble, sync header, payload, integrity check).
3. ***Practical IoT Hacking* (Fotis Chantzis et al., No Starch Press):**
   - **Ch. 15 (*Hacking the Smart Home — 433 MHz Wireless Sensors & Remotes*):** Real-world 433.92 MHz ISM remotes and alarm sensors exhibiting crystal offset (e.g. `433.850 MHz` vs `433.920 MHz`, `-70 kHz` CFO) plus wireless jammer/noise anomaly detection (`ood_alert`).

---

## Frozen Physical & Protocol Specification

| Parameter | Specification |
|---|---|
| **Baseband Oversampling** | `SPS = 16` complex `I/Q` samples per symbol (`f_bb = 4,000 Hz` in acoustic mode, normalized `1` sample/clock in RTL). |
| **Acoustic OTA Mode** | `f_audio = 48,000 Hz` 16-bit PCM mono WAV, quadrature carrier `f_c = 9,600 Hz` (configurable `6–12 kHz`), decimation `M = 12` -> `4,000 Hz` complex baseband (`250 Baud`, `~180 ms` per packet burst). |
| **5 Modulations** | `1: OOK_PWM` (`25%` vs `75%` pulse duty, PT2262/EV1527 style), `2: OOK_MANCH` (IEEE 802.3 mid-bit transition `1->0` vs `0->1`), `3: FSK2` (CPFSK $\Delta\phi = \pm \pi/4$ rad/sample = $\pm 32$ brads/sample), `4: BPSK` (DBPSK $0^\circ / 180^\circ$ with raised-cosine transitions), `5: QPSK` ($\pi/4$-DQPSK Gray-coded $\{\pm 45^\circ, \pm 135^\circ\}$, `2` bits/symbol). |
| **Burst & 32-Bit Frame** | `32`-sample ambient guard -> `8`-symbol balanced wakeup preamble -> **`32-bit Universal Remote Frame`**: `Sync [31:24] = 8'hD3`, `Device [23:16] = 8'h42`, `Button [15:8]` (`0x01 POWER`, `0x02 MUTE`, `0x03 VOL_UP`, `0x04 VOL_DOWN`, `0x05 CH_UP`, `0x06 CH_DOWN`, `0x07 OK`, `0x08 HOME`), `CRC-8 [7:0]` (poly `0x07` over `[23:8]`) -> `24`-sample guard. |
| **RF Impairments** | AWGN (`-4 dB` to `+20 dB`), CFO (frequency offsets depend on modulation, reaching ±36 binary angle units per sample in the 2-FSK stress cases), 2-tap multipath echo ($\alpha e^{j\psi} z[n-\tau]$), fractional clock drift ($\pm 3\%$ symbol period skew), and impulsive burst / wideband jammer interference. |
| **ADC Quantization** | Signed two's-complement `10-bit` (`[-512..511]`), `6-bit` (`[-32..31]`), and `4-bit` (`[-8..7]`) with explicit clipping count and native parameterized RTL synthesis. |

---

## Implementation

### Layer 1 · Working End-to-End Silicon Skeleton
- Keep all 10-, 6- and 4-bit versions of a burst in the same split using one `group_id`. Generate simulated baseband and `9.6 kHz` acoustic bursts across five modulations and eight buttons. Hash the source WAV before room effects and quantization. Keep training fixed and skip known sources in later splits. The default run has 25 distinct training sources, 8 for validation and 7 for holdout. All are synthetic.
- Synthesizable zero-multiplier `rtl_m2/` streaming front-end (`cordic_vec.sv`, `dsp_frontend.sv`) + `receiver_top.sv` with one decision core at a time (`classical_core.sv`, `gbdt_core.sv` or `logicnet_core.sv` from the M2 bundle’s `cores/` directory) compiling cleanly under `iverilog -g2012` and `yosys` (`synth_ice40` & `synth_xilinx -family xc7`) with **`0` DSP multiplier cells**.
- One command (`python3 run_m2.py`) fits the models on the training split, X-rays the baseline, emits SystemVerilog, runs `vvp` hardware verification, runs 18 Yosys synthesis passes, verifies acoustic WAV loopback, and writes a SHA-256-sealed bundle served by `python3 serve.py`.

### Layer 2 · Noise, fault injection and cost
- **100% Cycle-Accurate Bit-Exact Parity (`0` mismatches):** Every output wire (`env`, `phi`, `mod_class`, `sym_strobe`, `raw_bit`, `fsm_state`, `crc_ok`, `frame_valid`, `decoded_button`, `ood_alert`) in Python fixed-point reference matches `vvp` SystemVerilog simulation cycle-for-cycle across `50,000+` streaming `I/Q` samples.
- **100% Mutant Kill Rate & Workshop Proofs:** Planted hardware mutants (CORDIC sign flip, phase wrap truncation, GBDT `<=` to `<` boundary split, adder sign-extension drop, LogicNet truth-table bit flip, CRC-8 poly bit flip, hysteresis bypass) MUST all fail verification with localized counterexamples. Specialist Workshop `ast_xray` audits the classical policy and `pipeline_ceiling` quantifies exact mutual-information loss across `10-bit -> 6-bit -> 4-bit` ADC truncation.
- **SNR Waterfall × Hardware Area Pareto Matrix & Fault Injection:** Full `-4 dB` to `+20 dB` BER & Packet-Success curves across clean, CFO-stressed, multipath-echo, and impulsive-jammer channels paired against real Yosys `SB_LUT4` / `LUT6` / `DFF` / `CARRY` counts across `10-bit`, `6-bit`, and `4-bit` widths, plus mid-packet single-event ADC MSB fault injection.

### Layer 3 · Interactive scopes
- Warm, precision benchtop instrument aesthetic (`#FAF8F4` paper background, `#1A1917` charcoal ink, high-contrast cobalt/vermilion I/Q traces, zero dark cyber-neon, zero fake JS simulation).
- **Predict-First Hardware Challenges:** Hide decoded circuit verdicts initially (`Orient -> Predict -> Reveal -> Scrub to ≠ First Divergence Cycle -> Wire-to-Verilog & Yosys Gate X-Ray`).
- **Sample-Synced 3-Pane Scope:** Live I/Q Constellation (with `10/6/4-bit` ADC quantization lattice) + Baseband CORDIC Envelope/Frequency Scope + Multi-Wire Digital Logic Analyzer (`sym_strobe`, active `cmp_k` / LUT neuron wires, `mod_class`, stacked `classical` vs `gbdt` vs `logicnet` symbol bits, `fsm_state`, `crc_lfsr`, `frame_valid`, `ood_alert`).
- **Live `vvp` Hardware Loopback & Acoustic OTA Chirp:** Play or download any `9.6 kHz` quadrature WAV burst, record from Mac microphone (or run room-echo loopback), and run actual `vvp` hardware simulation on `127.0.0.1:4632` in `< 250 ms`.
- **Test the boundary.** Predict a result, reveal the three traces, jump to the first divergence and reset. The verdicts should disappear until the next guess.
