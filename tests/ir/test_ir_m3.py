"""End-to-End Verification Suite for Milestone 3 38 kHz IR Cloner, Pulse-AI & Nano Firmware."""

from __future__ import annotations

from argparse import Namespace
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import pty
import re
import select
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

from ir import (
    bench,
    ALL_BUTTON_IDS,
    IR_BUTTONS,
    IR_PROTO_NEC,
    IR_PROTO_NONE,
    IR_PROTO_RAW_CLONE,
    IR_PROTO_RC5,
    IR_PROTO_SAMSUNG32,
    IR_PROTO_SONY_SIRC12,
    MUTE,
    POWER,
    REMOTE_PROFILES,
    VOL_DOWN,
    VOL_UP,
    apply_ir_channel,
    build_ir_showcase_scenarios,
    build_ir_training_dataset,
    classical_ir_core_decide,
    encode_nec_pulses_us,
    encode_raw_ac_pulses_us,
    encode_rc5_pulses_us,
    encode_remote_button_pulses_us,
    encode_samsung32_pulses_us,
    encode_sony_sirc12_pulses_us,
    evaluate_ir_episode_recovery,
    evaluate_ir_logicnet_python,
    list_macos_usb_serial_ports,
    parse_user_pulses_us,
    pronto_hex_to_pulses_us,
    pulses_us_to_pronto_hex,
    pulses_us_to_tick_stream,
    send_nano_json_command,
    simulate_ir_stream,
    tick_stream_to_pulses_us,
    train_and_compile_ir_logicnet,
    verify_zero_ir_group_leakage,
    xray_ir_classical_baseline,
)
from rtl_m3 import (
    IR_CLASSICAL_CORE_SV,
    IR_LOGICNET_CORE_SV,
    run_ir_mutants,
    run_ir_vvp_stream,
    synthesize_ir_yosys,
    verify_ir_stream_parity,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIRMWARE_INO = REPO_ROOT / "firmware" / "crunchlabs_ir_bench" / "crunchlabs_ir_bench.ino"
MODEL_JSON = REPO_ROOT / "ir" / "ir_logicnet_model.json"

_MOCK_ARDUINO_H = """#pragma once
#include <stddef.h>
#include <stdint.h>

#define INPUT 0x0
#define OUTPUT 0x1
#define INPUT_PULLUP 0x2
#define LOW 0x0
#define HIGH 0x1
#define F(str_literal) (str_literal)

inline void pinMode(uint8_t, uint8_t) {}
inline void digitalWrite(uint8_t, uint8_t) {}
inline int digitalRead(uint8_t) { return HIGH; }

class MockSerialPort {
 public:
  void begin(unsigned long) {}
  int available() { return 0; }
  int read() { return -1; }
  void print(const char*) {}
  void print(char) {}
  void print(int) {}
  void print(unsigned int) {}
  void print(long) {}
  void print(unsigned long) {}
  void println(const char*) {}
  void println(char) {}
  void println(int) {}
  void println(unsigned int) {}
};

extern MockSerialPort Serial;
MockSerialPort Serial;
"""

_MOCK_AVR_IO_H = """#pragma once
#include <stdint.h>

#define _BV(bit) (1U << (bit))
#define CS11 1
#define CS20 0
#define WGM20 0
#define WGM22 3
#define COM2B1 5
#define PD3 3
#define PB1 1

extern volatile uint8_t PINB;
struct MockTimer1Counter {
  uint16_t v = 0U;
  const uint16_t *d9 = nullptr;
  bool edge = false;
  MockTimer1Counter& operator=(uint16_t nv) { v = nv; edge = false; return *this; }
  operator uint16_t() {
    if (!d9) { v = static_cast<uint16_t>(v + 4000U); return v; }
    if (!edge && ++v == 2U * *d9) {
      PINB ^= _BV(PB1);
      ++d9;
      edge = true;
    }
    return v;
  }
};

extern volatile uint8_t PIND;
extern volatile uint8_t DDRD;
extern volatile uint8_t PORTD;
extern volatile uint8_t TCCR1A;
extern volatile uint8_t TCCR1B;
extern MockTimer1Counter TCNT1;
extern volatile uint8_t TCCR2A;
extern volatile uint8_t TCCR2B;
extern volatile uint8_t TCNT2;
extern volatile uint8_t OCR2A;
extern volatile uint8_t OCR2B;

volatile uint8_t PIND = 0xFFU;
volatile uint8_t PINB = 0xFFU;
volatile uint8_t DDRD = 0U;
volatile uint8_t PORTD = 0U;
volatile uint8_t TCCR1A = 0U;
volatile uint8_t TCCR1B = 0U;
MockTimer1Counter TCNT1;
volatile uint8_t TCCR2A = 0U;
volatile uint8_t TCCR2B = 0U;
volatile uint8_t TCNT2 = 0U;
volatile uint8_t OCR2A = 0U;
volatile uint8_t OCR2B = 0U;
"""


class TestBench(unittest.TestCase):
    """No physical serial devices are opened."""

    def exercise(self, args, replies):
        master, slave = pty.openpty()
        port = os.ttyname(slave)
        requests = []
        out = io.StringIO()

        def respond():
            line = bytearray()
            while True:
                if not select.select([master], [], [], 0.05)[0]:
                    if done.is_set():
                        return
                    continue
                line.extend(os.read(master, 512))
                while b"\n" in line:
                    raw, _, line = line.partition(b"\n")
                    requests.append(json.loads(raw))
                    if replies:
                        os.write(master, replies.pop(0))

        done = threading.Event()
        worker = threading.Thread(target=respond, daemon=True)
        worker.start()
        try:
            with patch("ir.bench.list_macos_usb_serial_ports", return_value=[{"device": port}]), redirect_stdout(out):
                try:
                    bench.run(Namespace(action=args[0], file=Path(args[1]), port=port))
                    status = 0
                except (OSError, ValueError) as exc:
                    out.write(str(exc))
                    status = 2
        finally:
            done.set()
            worker.join(timeout=2)
            os.close(master)
            os.close(slave)
        self.assertFalse(worker.is_alive())
        self.assertFalse(replies, out.getvalue())
        return status, requests, out.getvalue()

    def test_record_preview_and_replay_once(self):
        pulses = [round(x) for x in encode_nec_pulses_us(0, 0x47, trail_space_us=7500)]
        capture = {"event": "ir_capture", "pin": 9, "count": len(pulses), "pulses_us": pulses}
        event = (json.dumps(capture) + "\n").encode()
        pong = b'{"event":"pong","bench":2,"tx_pin":3}\n'
        boot = b'{"event":"boot"}\n'
        done = b'{"event":"blast_done","count":68,"tx_pin":3,"khz":38}\n'
        ping = {"cmd": "ping"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mute.json"
            # Simulate a reset. Ignore events before identification and retain
            # the new capture buffered in the same serial read as the reply.
            stale = b'{"event":"ir_capture","pin":9,"count":2,"pulses_us":[500,7500]}\n'
            rc, calls, output = self.exercise(["record", str(path)], [boot + stale, pong + pong + event])
            self.assertEqual((rc, calls), (0, [ping, ping]), output)
            self.assertEqual(parse_user_pulses_us(path.read_text()), pulses)
            self.assertIn("LogicNet  NEC", output)
            self.assertIn("command 0x47", output)
            with patch("ir.bench.nano_port") as usb, redirect_stdout(io.StringIO()):
                bench.main(["preview"])
                bench.main(["preview", str(path)])
                with self.assertRaises(FileExistsError):
                    bench.run(Namespace(action="record", file=path, port="ignored"))
                usb.assert_not_called()
            blast = {"cmd": "blast", "khz": 38, "pulses_us": pulses}
            for reply, status in ((event + done, 0), (boot, 2), (done.replace(b"68", b"66"), 2)):
                rc, calls, output = self.exercise(["replay", str(path)], [pong, reply])
                self.assertEqual((rc, calls), (status, [ping, blast]), output)
            rc, calls, output = self.exercise(["replay", str(path)], [b'{"event":"pong","tx_pin":3}\n'])
            self.assertEqual((rc, calls), (2, [ping]), output)

    def test_reject_incomplete_or_invalid_frames(self):
        pulses = [round(x) for x in encode_samsung32_pulses_us(7, 15)]
        bad = [round(x) for x in encode_samsung32_pulses_us(7, 15, cmd_inv=0)]
        with redirect_stdout(io.StringIO()), tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mute.json"
            self.assertEqual(bench.inspect_frame({"khz": 38, "count": 68, "pulses_us": pulses}), pulses)
            for malformed in (pulses[:-2], pulses + [500, 7500], bad, pulses[:-1] + [100],
                              [True] + pulses[1:], [7500] + pulses[1:], [4500, 4500, 50000] + pulses[3:]):
                frame = {"count": len(malformed), "pulses_us": malformed}
                wire = (json.dumps(dict(frame, event="ir_capture", pin=9)) + "\n").encode()
                rc, calls, output = self.exercise(["record", str(path)], [b'{"event":"pong","bench":2,"tx_pin":3}\n' + wire])
                self.assertEqual((rc, calls), (2, [{"cmd": "ping"}]), output)
                self.assertFalse(path.exists())
                path.write_text(json.dumps(dict(frame, khz=38)))
                with patch("ir.bench._replay") as transmit:
                    with self.assertRaises(ValueError):
                        bench.run(Namespace(action="replay", file=path, port="ignored"))
                    transmit.assert_not_called()
                path.unlink()

    def test_sketch_capture(self):
        nec = [round(x) for x in encode_nec_pulses_us(0, 0x47)]
        with tempfile.TemporaryDirectory() as tmp:
            inc = Path(tmp)
            (inc / "Arduino.h").write_text(_MOCK_ARDUINO_H)
            (inc / "avr").mkdir()
            (inc / "avr/io.h").write_text(_MOCK_AVR_IO_H)
            source = inc / "capture.cpp"
            source.write_text(
                '#include <cassert>\n'
                f'#include "{FIRMWARE_INO}"\n'
                'void run(const uint16_t *edges) {\n'
                '  g_locked_rx_pin = -1; g_drain_pin = -1; PINB = 0;\n'
                '  TCNT1.d9 = edges; capture_ir_burst(9);\n'
                '}\n'
                'int main() {\n'
                f'  uint16_t nec[] = {{{",".join(map(str, nec[:-1]))},0}};\n'
                '  run(nec); assert(g_locked_rx_pin == 9 && g_drain_pin == -1);\n'
                '  for (int i = 0; i < 67; ++i) assert(g_pulses_us[i] == nec[i]);\n'
                '  assert(g_pulses_us[67] == 7500);\n'
                '  uint16_t stuck[] = {9000, 4500, 14000, 500, 0};\n'
                '  run(stuck); assert(g_locked_rx_pin == -1 && g_drain_pin == 9);\n'
                '  uint16_t full[138] = {};\n'
                '  for (int i = 0; i < 135; ++i) full[i] = 550;\n'
                '  run(full); assert(g_locked_rx_pin == 9 && g_pulses_us[135] == 7500);\n'
                '  full[135] = full[136] = 550;\n'
                '  run(full); assert(g_locked_rx_pin == -1 && g_drain_pin == 9);\n'
                '}\n'
            )
            exe = inc / "capture"
            subprocess.run(["/usr/bin/clang++", "-std=c++17", "-I", tmp, str(source), "-o", str(exe)], check=True)
            subprocess.run([str(exe)], timeout=5, check=True)


class TestMilestone3IrCloner(unittest.TestCase):
    """Comprehensive hardware, Pulse-AI, firmware, and domain-hygiene verification for M3 IR."""

    dataset: dict
    logicnet_model: dict

    @classmethod
    def setUpClass(cls) -> None:
        compiled = train_and_compile_ir_logicnet(
            out_sv_path=IR_LOGICNET_CORE_SV,
            out_json_path=MODEL_JSON,
        )
        cls.logicnet_model = compiled["model"]
        cls.dataset = compiled["dataset"]

    def test_01_protocols_and_remote_profiles(self) -> None:
        self.assertEqual(
            (IR_PROTO_NONE, IR_PROTO_NEC, IR_PROTO_SAMSUNG32, IR_PROTO_SONY_SIRC12, IR_PROTO_RC5, IR_PROTO_RAW_CLONE),
            (0, 1, 2, 3, 4, 5),
        )
        self.assertEqual(len(IR_BUTTONS), 8)
        self.assertEqual(
            set(REMOTE_PROFILES.keys()),
            {"samsung_tv", "sony_bravia", "philips_hifi_rc5", "crunchlabs_nec17", "unknown_ac_raw"},
        )

        nec_p = encode_nec_pulses_us(0x00, 0x45)
        self.assertEqual(len(nec_p), 68)  # leader + 32 data + stop = 34 pairs
        self.assertEqual((round(nec_p[0] / 16.0), round(nec_p[1] / 16.0)), (562, 281))

        sam_p = encode_samsung32_pulses_us(0x07, 0x0B)
        self.assertEqual(len(sam_p), 68)
        self.assertEqual((round(sam_p[0] / 16.0), round(sam_p[1] / 16.0)), (281, 281))

        sirc_p = encode_sony_sirc12_pulses_us(0x01, 0x14)
        self.assertEqual(len(sirc_p), 26)  # leader + 12 bits = 13 pairs
        self.assertEqual((round(sirc_p[0] / 16.0), round(sirc_p[1] / 16.0)), (150, 38))

        rc5_p = encode_rc5_pulses_us(0x10, 0x10, toggle=0)
        self.assertEqual(len(rc5_p) % 2, 0)
        self.assertEqual((round(rc5_p[0] / 16.0), round(rc5_p[1] / 16.0)), (56, 56))

        raw_p = encode_raw_ac_pulses_us(POWER, num_pairs=24)
        self.assertEqual(len(raw_p), 48)

        # Every standard remote profile + every universal button decodes cleanly in hardware ref
        for remote_name in ("samsung_tv", "sony_bravia", "philips_hifi_rc5", "crunchlabs_nec17"):
            for btn_id in ALL_BUTTON_IDS:
                enc = encode_remote_button_pulses_us(remote_name, btn_id)
                rx_ticks = pulses_us_to_tick_stream(enc["pulses_us"])
                events = simulate_ir_stream(rx_ticks, core_fn=classical_ir_core_decide, only_events=True)
                valid = [r for r in events if r["frame_valid"] == 1]
                self.assertEqual(len(valid), 1, f"Failed clean decode for {remote_name} btn={btn_id}")
                self.assertEqual(valid[0]["rx_proto"], enc["proto"])
                self.assertEqual(valid[0]["rx_addr"], enc["addr"])
                self.assertEqual(valid[0]["rx_cmd"], enc["cmd"])
                self.assertEqual(valid[0]["rx_button"], btn_id)
                self.assertEqual(valid[0]["integrity_ok"], 1)

    def test_02_impairments_and_leak_free_dataset(self) -> None:
        base = encode_samsung32_pulses_us(0x07, 0x07)
        impaired = apply_ir_channel(
            base,
            clock_drift_pct=-15.0,
            mark_shrink_us=-130.0,
            glitch_ticks=1,
        )
        # Verify TSOP mark shrinkage preserves pair period `mark + space` under drift
        scale = 0.85
        expected_leader_sum = (base[0] + base[1]) * scale
        actual_leader_sum = impaired["pulses_us"][0] + impaired["pulses_us"][1]
        self.assertAlmostEqual(actual_leader_sum, expected_leader_sum, places=1)
        self.assertLess(impaired["pulses_us"][0], base[0] * scale - 100.0)
        self.assertGreater(impaired["pulses_us"][1], base[1] * scale + 100.0)
        self.assertEqual(len(impaired["injected_glitch_cycles"]), 2)

        group_counts = verify_zero_ir_group_leakage(self.dataset["pair_rows"])
        self.assertGreater(group_counts["train"], 100)
        self.assertGreater(group_counts["val"], 30)
        self.assertGreater(group_counts["holdout"], 30)

    def test_03_classical_ast_xray_zero_dead_branches(self) -> None:
        from ir.dsp_ir_ref import DEFAULT_WORKSHOP_DIR

        ws_dir = DEFAULT_WORKSHOP_DIR
        before_pyc = (
            {str(p): p.stat().st_mtime_ns for p in (ws_dir / "workshop").rglob("*.pyc")}
            if ws_dir.is_dir()
            else {}
        )

        xray = xray_ir_classical_baseline()
        self.assertTrue(xray["verified"])
        self.assertTrue(xray["totality_ok"])
        self.assertEqual(xray["dead_branch_lines"], [])
        self.assertEqual(xray["unharvested_conditions"], [])
        self.assertGreater(xray["cells_checked"], 500)

        # Confirm Specialist Workshop checkout has 0 tracked diffs and 0 new/modified .pyc files
        if ws_dir.is_dir():
            diff_proc = subprocess.run(
                ["git", "-C", str(ws_dir), "diff", "--name-only"],
                capture_output=True,
                text=True,
                env={**os.environ, "TMPDIR": "/tmp"},
                check=True,
            )
            self.assertEqual(diff_proc.stdout.strip(), "")
            after_pyc = {str(p): p.stat().st_mtime_ns for p in (ws_dir / "workshop").rglob("*.pyc")}
            self.assertEqual(after_pyc, before_pyc)

    def test_04_pulse_ai_vs_classical_holdout_bakeoff(self) -> None:
        self.assertEqual(self.logicnet_model["num_sensors"], 16)
        self.assertEqual(self.logicnet_model["fanin_k"], 6)

        sv_txt = IR_LOGICNET_CORE_SV.read_text(encoding="utf-8")
        fab_match = re.search(
            r"module\s+ir_logicnet_lut_fabric\b(.*?)endmodule",
            sv_txt,
            flags=re.S,
        )
        self.assertIsNotNone(fab_match)
        fab_code = "\n".join(
            line for line in fab_match.group(1).splitlines()
            if not line.strip().startswith("//")
        )
        for arith_op in ("+", "-", "*", "/"):
            self.assertNotIn(arith_op, fab_code)

        holdout_eps = [ep for ep in self.dataset["burst_episodes"] if ep["split"] == "holdout"]
        ai_fn = lambda w, lp, fp: evaluate_ir_logicnet_python(self.logicnet_model, w, lp, fp)

        c_rep = evaluate_ir_episode_recovery(holdout_eps, classical_ir_core_decide)
        a_rep = evaluate_ir_episode_recovery(holdout_eps, ai_fn)

        self.assertLess(c_rep["harsh_recovery_rate"], 0.40)
        self.assertLess(c_rep["overall_recovery_rate"], 0.40)
        self.assertGreaterEqual(a_rep["harsh_recovery_rate"], 0.92)
        self.assertGreaterEqual(a_rep["overall_recovery_rate"], 0.92)
        self.assertEqual(a_rep["ood_false_accepts"], 0)

    def test_05_vvp_50k_tick_parity_and_instant_hardware_cloner(self) -> None:
        scenarios = build_ir_showcase_scenarios()
        self.assertEqual(len(scenarios), 8)

        ai_fn = lambda w, lp, fp: evaluate_ir_logicnet_python(self.logicnet_model, w, lp, fp)

        big_stream: list[int] = []
        big_resets: list[int] = []
        big_arms: list[int] = []
        big_fires: list[int] = []

        for idx, sc in enumerate(scenarios):
            rx_seg = list(sc["ir_rx_n"])
            big_stream.extend(rx_seg)
            big_resets.extend([1 if (idx == 0 and c == 2) else 0 for c in range(len(rx_seg))])
            big_arms.extend([1] * len(rx_seg))
            big_fires.extend([0] * len(rx_seg))

            # Replay window (`clone_fire = 1` pulses 12 ticks after capture finishes)
            rep_len = len(rx_seg) + 420
            big_stream.extend([1] * rep_len)
            big_resets.extend([0] * rep_len)
            big_arms.extend([0] * rep_len)
            fire_seg = [0] * rep_len
            fire_seg[12] = 1
            big_fires.extend(fire_seg)

        self.assertGreaterEqual(len(big_stream), 50_000)

        parity_classical = verify_ir_stream_parity(
            big_stream,
            core_sv_path=IR_CLASSICAL_CORE_SV,
            core_fn=classical_ir_core_decide,
            resets=big_resets,
            clone_arms=big_arms,
            clone_fires=big_fires,
        )
        self.assertTrue(parity_classical["ok"], f"Classical mismatch: {parity_classical['first_mismatch']}")
        self.assertEqual(parity_classical["mismatch_count"], 0)
        self.assertEqual(len(parity_classical["clone_completions"]), 8)

        parity_ai = verify_ir_stream_parity(
            big_stream,
            core_sv_path=IR_LOGICNET_CORE_SV,
            core_fn=ai_fn,
            resets=big_resets,
            clone_arms=big_arms,
            clone_fires=big_fires,
        )
        self.assertTrue(parity_ai["ok"], f"Pulse-AI mismatch: {parity_ai['first_mismatch']}")
        self.assertEqual(parity_ai["mismatch_count"], 0)
        self.assertEqual(len(parity_ai["clone_completions"]), 8)

        # Verify Instant Hardware Cloner round-trip on alien 24-pair unknown AC raw waveform in real `vvp`!
        raw_sc = next(s for s in scenarios if s["id"] == "unknown_ac_24pair_instant_clone")
        b1_rx = list(raw_sc["ir_rx_n"])
        rep_pad = [1] * (len(b1_rx) + 300)
        s1 = b1_rx + rep_pad
        arms1 = [1] * len(b1_rx) + [0] * len(rep_pad)
        fires1 = [0] * len(s1)
        fires1[len(b1_rx) + 10] = 1

        trace1 = run_ir_vvp_stream(
            s1,
            core_sv_path=IR_LOGICNET_CORE_SV,
            clone_arms=arms1,
            clone_fires=fires1,
        )
        b1_pairs = [(r["mark_ticks"], r["space_ticks"]) for r in trace1 if r["pair_strobe"] == 1]
        self.assertEqual(len(b1_pairs), 24)
        self.assertEqual(trace1[-1]["clone_len"], 24)
        self.assertEqual(sum(1 for r in trace1 if r["clone_done"] == 1), 1)
        # Verify carrier wire toggled during replayed mark ticks
        self.assertGreater(sum(1 for r in trace1 if r["clone_tx_carrier"] == 1), 100)

        # Feed active-low demodulated replay envelope (`1 - clone_tx_env`) back into `ir_rx_n` as Burst 2!
        replayed_rx_n = [1] * 24 + [1 - r["clone_tx_env"] for r in trace1 if r["clone_active"] == 1] + [1] * 60
        trace2 = run_ir_vvp_stream(replayed_rx_n, core_sv_path=IR_LOGICNET_CORE_SV)
        b2_pairs = [(r["mark_ticks"], r["space_ticks"]) for r in trace2 if r["pair_strobe"] == 1]
        self.assertEqual(b2_pairs, b1_pairs)

        # Also verify replayed drifted Samsung VOL_DOWN burst decodes `VOL_DOWN` identically on Burst 2!
        sam_sc = next(s for s in scenarios if s["id"] == "samsung_vol_down_sunlight_drift")
        sb1 = list(sam_sc["ir_rx_n"])
        spad = [1] * (len(sb1) + 300)
        st1 = run_ir_vvp_stream(
            sb1 + spad,
            core_sv_path=IR_LOGICNET_CORE_SV,
            clone_arms=[1] * len(sb1) + [0] * len(spad),
            clone_fires=[1 if i == len(sb1) + 8 else 0 for i in range(len(sb1) + len(spad))],
        )
        sam_replay_rx = [1] * 24 + [1 - r["clone_tx_env"] for r in st1 if r["clone_active"] == 1] + [1] * 60
        st2 = run_ir_vvp_stream(sam_replay_rx, core_sv_path=IR_LOGICNET_CORE_SV)
        valid2 = [r for r in st2 if r["frame_valid"] == 1]
        self.assertEqual(len(valid2), 1)
        self.assertEqual(valid2[0]["rx_proto"], IR_PROTO_SAMSUNG32)
        self.assertEqual(valid2[0]["rx_button"], VOL_DOWN)

    def test_06_five_mutants_killed_and_yosys_zero_dsp(self) -> None:
        mut_report = run_ir_mutants(self.logicnet_model)
        self.assertEqual(mut_report["total_mutants"], 5)
        self.assertEqual(mut_report["killed_mutants"], 5)
        self.assertTrue(mut_report["all_killed"])

        syn_classical = synthesize_ir_yosys(IR_CLASSICAL_CORE_SV)
        syn_logicnet = synthesize_ir_yosys(IR_LOGICNET_CORE_SV)

        for syn in (syn_classical, syn_logicnet):
            self.assertTrue(syn["zero_dsp"])
            self.assertTrue(syn["zero_latches"])
            self.assertEqual(syn["ice40"]["dsp"], 0)
            self.assertEqual(syn["xc7"]["dsp"], 0)
            self.assertGreater(syn["ice40"]["lut4"], 50)
            self.assertGreater(syn["xc7"]["lut_total"], 50)

        self.assertIsNotNone(syn_logicnet["lut_fabric"])
        self.assertEqual(syn_logicnet["lut_fabric"]["ice40"]["carry"], 0)
        self.assertEqual(syn_logicnet["lut_fabric"]["xc7"]["carry4"], 0)

    def test_07_usb_bridge_pronto_hex_and_nano_firmware_clang_check(self) -> None:
        # 1) Pronto Hex (`0000 006D ...`) encode + decode round-trip
        nec_pulses = encode_nec_pulses_us(0x00, 0x46)
        pronto = pulses_us_to_pronto_hex(nec_pulses, carrier_hz=38_000)
        self.assertTrue(pronto.startswith("0000 006D 0022 0000 "))
        decoded = pronto_hex_to_pulses_us(pronto)
        self.assertEqual(decoded["freq_word"], "006D")
        self.assertEqual(decoded["pair_count"], 34)
        self.assertAlmostEqual(decoded["pulses_us"][0], 9000.0, delta=35.0)
        self.assertAlmostEqual(decoded["pulses_us"][1], 4500.0, delta=35.0)

        # 2) User pulse parser (Pronto, JSON, signed LIRC/CSV) + tick stream round-trip
        p_from_pronto = parse_user_pulses_us(pronto)
        self.assertEqual(len(p_from_pronto), 68)
        p_from_json = parse_user_pulses_us(json.dumps({"pulses_us": [2400, 600, 1200, 600]}))
        self.assertEqual(p_from_json, [2400.0, 600.0, 1200.0, 600.0])
        p_from_lirc = parse_user_pulses_us("+9000, -4500, +562, -1688")
        self.assertEqual(p_from_lirc, [9000.0, 4500.0, 562.0, 1688.0])

        ticks = pulses_us_to_tick_stream([2400.0, 600.0, 1200.0, 8000.0], lead_idle_ticks=12, tail_idle_ticks=460)
        recovered_us = tick_stream_to_pulses_us(ticks)
        self.assertEqual(recovered_us[:3], [2400.0, 608.0, 1200.0])

        # 3) Non-blocking macOS `/dev/cu.usb*` port scan + POSIX `termios` JSON-line PTY round-trip
        real_ports = list_macos_usb_serial_ports("/dev")
        self.assertIsInstance(real_ports, list)

        with tempfile.TemporaryDirectory(prefix="m3_usb_dev_", dir="/tmp") as tmpdir:
            fake_dev = Path(tmpdir)
            (fake_dev / "cu.usbserial-1420").write_text("", encoding="utf-8")
            (fake_dev / "cu.usbmodem1101").write_text("", encoding="utf-8")
            (fake_dev / "tty.Bluetooth-Incoming-Port").write_text("", encoding="utf-8")
            ports = list_macos_usb_serial_ports(fake_dev)
            self.assertEqual([p["name"] for p in ports], ["cu.usbmodem1101", "cu.usbserial-1420"])

        master_fd, slave_fd = pty.openpty()
        slave_name = os.ttyname(slave_fd)
        received_cmds: list[dict] = []

        def pty_responder() -> None:
            buf = bytearray()
            while b"\n" not in buf:
                chunk = os.read(master_fd, 256)
                if not chunk:
                    break
                buf.extend(chunk)
            line = buf.decode("utf-8").strip()
            if line:
                received_cmds.append(json.loads(line))
                os.write(master_fd, b'{"event":"pong","locked_rx_pin":9,"tx_pin":3}\n')

        worker = threading.Thread(target=pty_responder, daemon=True)
        worker.start()
        try:
            reply = send_nano_json_command(
                slave_name,
                {"cmd": "ping"},
                timeout_s=1.5,
                settle_s=0.0,
            )
            worker.join(timeout=1.5)
        finally:
            os.close(master_fd)
            os.close(slave_fd)

        self.assertEqual(received_cmds, [{"cmd": "ping"}])
        self.assertEqual(reply["event"], "pong")
        self.assertEqual(reply["locked_rx_pin"], 9)

        # Verify send_nano_json_command coerces float pulses_us from parse_user_pulses_us to clean integers
        master_fd2, slave_fd2 = pty.openpty()
        slave_name2 = os.ttyname(slave_fd2)
        blast_cmds: list[dict] = []

        def pty_blast_responder() -> None:
            buf = bytearray()
            while b"\n" not in buf:
                chunk = os.read(master_fd2, 512)
                if not chunk:
                    break
                buf.extend(chunk)
            line = buf.decode("utf-8").strip()
            if line:
                blast_cmds.append(json.loads(line))
                os.write(master_fd2, b'{"event":"blast_done","tx_pin":3,"khz":38,"count":4}\n')

        worker2 = threading.Thread(target=pty_blast_responder, daemon=True)
        worker2.start()
        try:
            float_pulses = parse_user_pulses_us("9000, 4500, 562.5, 562.0")
            blast_reply = send_nano_json_command(
                slave_name2,
                {"cmd": "blast", "khz": 38, "pulses_us": float_pulses},
                timeout_s=1.5,
                settle_s=0.0,
            )
            worker2.join(timeout=1.5)
        finally:
            os.close(master_fd2)
            os.close(slave_fd2)
        self.assertEqual(blast_cmds, [{"cmd": "blast", "khz": 38, "pulses_us": [9000, 4500, 562, 562]}])
        self.assertEqual(blast_reply["event"], "blast_done")

        # 4) `/usr/bin/clang++ -std=c++17 -fsyntax-only` compile check on `crunchlabs_ir_bench.ino`
        self.assertTrue(FIRMWARE_INO.is_file())
        with tempfile.TemporaryDirectory(prefix="m3_ino_clang_", dir="/tmp") as tmpdir:
            inc = Path(tmpdir)
            (inc / "Arduino.h").write_text(_MOCK_ARDUINO_H, encoding="utf-8")
            (inc / "avr").mkdir(parents=True, exist_ok=True)
            (inc / "avr" / "io.h").write_text(_MOCK_AVR_IO_H, encoding="utf-8")

            clang_cmd = [
                "/usr/bin/clang++",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsyntax-only",
                "-I",
                str(inc),
                "-x",
                "c++",
                str(FIRMWARE_INO),
            ]
            proc = subprocess.run(
                clang_cmd,
                capture_output=True,
                text=True,
                env={**os.environ, "TMPDIR": "/tmp"},
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"clang++ failed on {FIRMWARE_INO.name}:\n{(proc.stdout + proc.stderr).strip()}",
            )

            # Execute compiled firmware host harness directly on raw float JSON pulses_us `[9000.0,4500.0,562.6,562.0]`!
            harness_cpp = inc / "run_ino_host.cpp"
            harness_cpp.write_text(
                '#include <cassert>\n'
                '#include <cstring>\n'
                '#include <string>\n'
                '#include "Arduino.h"\n'
                '#include "avr/io.h"\n'
                f'#include "{FIRMWARE_INO}"\n'
                'int main() {\n'
                '  handle_blast_command("{\\"cmd\\":\\"blast\\",\\"khz\\":38,\\"pulses_us\\":[9000.0,4500.0,562.6,562.0]}");\n'
                '  assert(g_pulses_us[0] == 9000U);\n'
                '  assert(g_pulses_us[1] == 4500U);\n'
                '  assert(g_pulses_us[2] == 563U);\n'
                '  assert(g_pulses_us[3] == 562U);\n'
                '  return 0;\n'
                '}\n',
                encoding="utf-8",
            )
            bin_out = inc / "run_ino_host"
            subprocess.run(
                ["/usr/bin/clang++", "-std=c++17", "-I", str(inc), str(harness_cpp), "-o", str(bin_out)],
                check=True,
                capture_output=True,
                text=True,
                env={**os.environ, "TMPDIR": "/tmp"},
            )
            subprocess.run([str(bin_out)], check=True, env={**os.environ, "TMPDIR": "/tmp"})

    def test_08_domain_hygiene_and_zero_escape_hatches(self) -> None:
        # Build forbidden mechanical terms from split fragments so this test file itself stays 100% clean
        forbidden_stems = (
            "ro" + "bot",
            "du" + "ck",
            "mo" + "tor",
            "ser" + "vo",
            "tur" + "ret",
            "jo" + "int",
            "act" + "uat",
            "kine" + "matic",
        )
        forbidden_re = re.compile("|".join(forbidden_stems), flags=re.I)

        target_dirs = (
            REPO_ROOT / "ir",
            REPO_ROOT / "rtl_m3",
            REPO_ROOT / "firmware",
            REPO_ROOT / "tests" / "ir",
        )
        checked_files = 0
        py_files: list[Path] = []
        for d in target_dirs:
            for path in sorted(d.rglob("*")):
                if not path.is_file() or "__pycache__" in path.parts:
                    continue
                checked_files += 1
                txt = path.read_text(encoding="utf-8")
                hit = forbidden_re.search(txt)
                if hit is not None:
                    self.fail(
                        f"Forbidden non-circuit term {hit.group(0)!r} found in {path.relative_to(REPO_ROOT)}"
                    )
                if path.suffix == ".py":
                    py_files.append(path)

        self.assertGreaterEqual(checked_files, 12)

        # Specialist Workshop AST escape-hatch check if checkout is present
        from ir.dsp_ir_ref import DEFAULT_WORKSHOP_DIR

        ws_dir = DEFAULT_WORKSHOP_DIR
        if ws_dir.is_dir():
            import sys
            prev = sys.dont_write_bytecode
            sys.dont_write_bytecode = True
            try:
                if str(ws_dir) not in sys.path:
                    sys.path.append(str(ws_dir))
                import workshop.contract_lock as ws_contract
                findings = ws_contract.scan_impl_escape_hatches(py_files)
            finally:
                sys.dont_write_bytecode = prev
            self.assertEqual(findings, [], f"Escape hatches detected: {findings}")


if __name__ == "__main__":
    unittest.main()
