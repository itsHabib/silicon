---
name: protocol-cloner-dsp
argument-hint: "[streaming RF/IR SystemVerilog .sv, microsecond/Pronto pulse capture .json, or --demo]"
user_invocable: true
description: Audit multiplierless streaming RF/IR DSP & 38 kHz hardware-cloner RTL for shift-add CORDIC/CIC compliance, 3-tap majority glitch filters, and CRC/checksum integrity guards, and stress-test pulse captures against coin-cell RC drift and sunlight mark shrinkage.
---

# Check infrared pulses and streaming receiver logic

A short optical glitch can look like a real edge. Sunlight can shorten marks at the output of an infrared receiver such as a TSOP module. Check the raw pulse sequence and the logic that accepts a frame before using a recording.

## Start here

Run commands from the root of [Silicon Lab](https://github.com/itsHabib/silicon) with Python 3.12 or later. If you copied this skill, open the directory containing this `SKILL.md` and use `scripts/protocol_dsp_gate.py` as the script path.

```sh
python3 -I -S -B skills/protocol-cloner-dsp/scripts/protocol_dsp_gate.py --demo
```

The demo runs built-in examples and should exit 0 with `"passed": true`. Supply your own files for a review. A violation returns JSON and exit 2. Report exactly which inputs you checked. If execution is unavailable, label a manual review as unverified.

A pulse capture is a JSON object with `pulses_us` containing alternating mark and space lengths in microseconds, starting with a mark. A mark is the time light is present. A space is the following gap. This short test exercises two different durations. It is not a complete command.

```sh
mkdir -p build
echo '{"pulses_us":[9000,4500,562,562,562,1688,562,8000]}' > build/capture.json
```

Alternatively `pronto_hex` takes a string in the Pronto Hex remote-control format. The timing test compares the decoded bits of a reference with those after ±15% drift and 120 µs of mark shrinkage. The original normalized reading is the reference. An unmatched or missing bit counts against the score. The 80% floor measures bit agreement across both trials. The short example passes by default because the selected mode is `leader_normalized` (1.0 agreement). The fixed-window score of 0.0 is a comparison. Add `--slicer-mode fixed_window` to the pulse command to select that mode and reproduce exit 2. It cannot establish device compatibility or verify a complete command. The RTL check searches for filter and integrity patterns. Simulate glitch, checksum failure and clean frames as well.

## 1. Check your files

```sh
# Audit streaming RF/IR front-end & frame-decoder RTL (enforcing 0 multipliers + glitch & integrity guards)
TMPDIR=/tmp python3 skills/protocol-cloner-dsp/scripts/protocol_dsp_gate.py \
  --sv rtl_m3/ir_tick_capture.sv \
  --require-guards

# Audit a microsecond or Pronto Hex pulse capture JSON against 68-pair ring-buffer limits & harsh drift/sunlight
TMPDIR=/tmp python3 skills/protocol-cloner-dsp/scripts/protocol_dsp_gate.py \
  --pulses-json build/capture.json

```

`protocol_dsp_gate.py` fails closed (`exit 2`) with structured JSON violations on:
1. **`MULTIPLIER_IN_STREAMING_DSP`:** Any non-comment `*`, `/`, `%`, or `**` arithmetic operator inside streaming CORDIC, CIC/boxcar, or tick-capture SystemVerilog.
2. **`MISSING_GLITCH_OR_INTEGRITY_GUARD`:** Missing majority/blanking glitch filter (such as 3-tap `(t0 & t1) | (t1 & t2) | (t0 & t2)`) or missing frame integrity verification (`CRC-8`, `integrity_ok`, `(addr ^ addr_inv) == 8'hFF`, `~cmd`) when `--require-guards` is active.
3. **`INVALID_OR_OVERFLOW_PULSE_CAPTURE`:** Non-finite (`NaN`/`Inf`), `<= 0`, empty, odd-length, or `> 136`-element (`> 68` `(mark, space)` hardware cloner slots) microsecond pulse bursts, or less than 80% bit agreement in the selected mode under simulated `±15%` coin-cell RC clock drift + `-120 µs` sunlight mark shrinkage.

## 2. Shift-Add Self-Normalization & 68-Slot Hardware Cloner Pattern

1. **Baseband RF (`sdr/` & `rtl_m2/`):** Use unrolled shift-add CORDIC vectoring (`x - (y >>> i)`) for envelope/phase, power-of-two boxcar shifts (`>>> 4`, `>>> 3`), tracked carrier frequency offset (CFO) baseline subtraction (`dphi_rel = raw_dphi_sum16 - cfo_base`), envelope pedestal subtraction (`env_rel = f0_env - env_avg`), 1-cycle SEU glitch blanking, `0xD3` sync correlation, and `CRC-8` (`0x07`) packet verification.
2. **`38 kHz` Infrared Cloner (`ir/` & `rtl_m3/`):** Pass active-low `ir_rx_n` through a 3-tap majority filter, derive pulse-distance and pulse-width margins from the frame's own captured leader via shift-add ratios (`leader_sum >>> 3`, `(leader_sum >>> 1) - (leader_sum >>> 3)`), check NEC and Samsung byte complements or RC-5 Manchester transitions, and store at most 68 mark/space pairs. Firing replays the sampled envelope. A physical 38 kHz emitter needs a separate carrier generator. The example’s per-tick toggle at 62.5 kHz produces 31.25 kHz.

See [`docs/LOWER-MODEL-SILICON-PLAYBOOK.md`](https://github.com/itsHabib/silicon/blob/main/docs/LOWER-MODEL-SILICON-PLAYBOOK.md) for Trap 1 and Trap 4 derivations.

## No-shell / prose-only fallback

When no shell or Python runtime is available:
1. **Audit streaming operators:** Confirm all CORDIC, moving-average, and ratio blocks use only `+`, `-`, `<<`, `>>`, and arithmetic `>>>` shifts (`0` `*`, `/`, `%`).
2. **Require physical front-end guards:** Precede edge/symbol counters with a 3-tap majority or blanking glitch filter, and gate `frame_valid` / `pkt_valid` on explicit `CRC` or byte-complement checksums.
3. **Normalize timing against the burst header:** Compute mark/space decision thresholds as shift-add fractions of the captured leader `(leader_mark + leader_space)` to account for timing drift, and cap raw hardware-cloner bursts to even `(mark, space)` arrays of `2..136` positive finite durations (`<= 68` pairs).
