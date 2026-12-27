"""Standalone Out-of-Repo Portability & Fail-Closed Adversarial Tests for `skills/` & Playbook."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

from tests.asic.gds_mutations import ir_unlanded_via2, ir_overlapping_via2, ir_outside_die
from compiler import scan_escape_hatches
from ir.protocols import encode_nec_pulses_us

ROOT = Path(__file__).resolve().parents[2]
SKILLS_DIR = ROOT / "skills"
PLAYBOOK_PATH = ROOT / "docs" / "LOWER-MODEL-SILICON-PLAYBOOK.md"
BUILD_DIR = ROOT / "build"

SKILL_SPECS: tuple[tuple[str, str], ...] = (
    ("lut-silicon-compiler", "lut_compiler_gate.py"),
    ("cmos-gds-tapeout", "gds_lvs_gate.py"),
    ("protocol-cloner-dsp", "protocol_dsp_gate.py"),
)


def _parse_frontmatter(md_text: str) -> dict[str, str]:
    if not md_text.startswith("---\n"):
        raise AssertionError("SKILL.md must begin with YAML frontmatter `---`")
    end_idx = md_text.find("\n---\n", 4)
    if end_idx < 0:
        raise AssertionError("SKILL.md missing closing YAML frontmatter `---`")
    raw_yaml = md_text[4:end_idx]
    parsed: dict[str, str] = {}
    for ln in raw_yaml.splitlines():
        line = ln.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise AssertionError(f"Invalid YAML frontmatter line: {ln!r}")
        k, v = line.split(":", 1)
        parsed[k.strip()] = v.strip().strip('"').strip("'")
    return parsed


def _parse_openai_yaml(yaml_text: str) -> dict[str, str]:
    lines = [ln for ln in yaml_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines or lines[0].strip() != "interface:":
        raise AssertionError("agents/openai.yaml must start with `interface:`")
    fields: dict[str, str] = {}
    for ln in lines[1:]:
        if not ln.startswith("  ") or ":" not in ln:
            raise AssertionError(f"Expected 2-space indented key under interface:, got {ln!r}")
        k, v = ln.strip().split(":", 1)
        fields[k.strip()] = v.strip().strip('"').strip("'")
    return fields


def _strip_gds_layer_boundaries(gds_bytes: bytes, target_layer: int, target_datatype: int) -> bytes:
    """Remove all top-level BOUNDARY elements on `(target_layer, target_datatype)` from raw GDSII bytes."""
    records: list[tuple[int, int, bytes]] = []
    offset = 0
    n = len(gds_bytes)
    while offset < n:
        rec_len, rtype, dtype = struct.unpack_from(">HBB", gds_bytes, offset)
        records.append((rtype, dtype, gds_bytes[offset : offset + rec_len]))
        offset += rec_len

    out = bytearray()
    i = 0
    total = len(records)
    while i < total:
        rtype, _, raw = records[i]
        if rtype == 0x08:  # BOUNDARY
            elem_chunks = [raw]
            el_layer = -1
            el_dt = -1
            i += 1
            while i < total:
                er, _, eraw = records[i]
                elem_chunks.append(eraw)
                if er == 0x0D:
                    (el_layer,) = struct.unpack_from(">h", eraw, 4)
                elif er == 0x0E:
                    (el_dt,) = struct.unpack_from(">h", eraw, 4)
                elif er == 0x11:  # ENDEL
                    i += 1
                    break
                i += 1
            if (el_layer, el_dt) != (target_layer, target_datatype):
                for ch in elem_chunks:
                    out.extend(ch)
        else:
            out.extend(raw)
            i += 1
    return bytes(out)


def _inject_gds_boundary_before_endstr(
    gds_bytes: bytes,
    layer: int,
    datatype: int,
    bbox: tuple[int, int, int, int],
) -> bytes:
    """Inject one raw GDSII BOUNDARY rectangle right before the final top-level `ENDSTR`."""
    x0, y0, x1, y1 = bbox
    elem = bytearray()
    elem.extend(struct.pack(">HBB", 4, 0x08, 0x00))
    elem.extend(struct.pack(">HBBh", 6, 0x0D, 0x02, layer))
    elem.extend(struct.pack(">HBBh", 6, 0x0E, 0x02, datatype))
    elem.extend(struct.pack(">HBB10i", 44, 0x10, 0x03, x0, y0, x1, y0, x1, y1, x0, y1, x0, y0))
    elem.extend(struct.pack(">HBB", 4, 0x11, 0x00))

    # Final 8 bytes of a valid GDSII file are `ENDSTR` (00 04 07 00) + `ENDLIB` (00 04 04 00)
    tail_endstr_endlib = b"\x00\x04\x07\x00\x00\x04\x04\x00"
    if not gds_bytes.endswith(tail_endstr_endlib):
        raise AssertionError("Unexpected GDSII trailer bytes")
    return gds_bytes[:-8] + bytes(elem) + tail_endstr_endlib


class TestPortableSkillsAndPlaybook(unittest.TestCase):
    isolated_tmp: tempfile.TemporaryDirectory[str]
    isolated_skills_dir: Path
    clean_env: dict[str, str]
    m3_dies_dir: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.isolated_tmp = tempfile.TemporaryDirectory(prefix="isolated_skills_", dir="/tmp")
        cls.isolated_skills_dir = Path(cls.isolated_tmp.name) / "skills"
        shutil.copytree(SKILLS_DIR, cls.isolated_skills_dir)

        # Explicitly omit PYTHONPATH and run from /tmp to prove 100% standalone portability!
        cls.clean_env = {
            "PATH": os.environ.get("PATH", "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"),
            "TMPDIR": "/tmp",
        }
        latest_m3 = (BUILD_DIR / "latest_m3.txt").read_text(encoding="utf-8").strip()
        cls.m3_dies_dir = BUILD_DIR / latest_m3 / "asic" / "dies"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.isolated_tmp.cleanup()

    def _run_isolated_gate(self, skill_name: str, script_name: str, args: list[str]) -> subprocess.CompletedProcess[str]:
        script_path = self.isolated_skills_dir / skill_name / "scripts" / script_name
        return subprocess.run(
            [sys.executable, "-I", "-S", "-B", str(script_path), *args],
            cwd="/tmp",
            env=self.clean_env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_01_skill_frontmatter_prose_fallback_openai_yaml_and_executability(self) -> None:
        for skill_name, script_name in SKILL_SPECS:
            s_dir = SKILLS_DIR / skill_name
            skill_md = s_dir / "SKILL.md"
            openai_yaml = s_dir / "agents" / "openai.yaml"
            gate_py = s_dir / "scripts" / script_name

            self.assertTrue(skill_md.is_file(), f"Missing {skill_md}")
            self.assertTrue(openai_yaml.is_file(), f"Missing {openai_yaml}")
            self.assertTrue(gate_py.is_file(), f"Missing {gate_py}")
            self.assertTrue(os.access(gate_py, os.X_OK), f"Gate script must be chmod +x executable: {gate_py}")

            md_text = skill_md.read_text(encoding="utf-8")
            fm = _parse_frontmatter(md_text)
            self.assertEqual(fm.get("name"), skill_name)
            self.assertEqual(fm.get("user_invocable"), "true")
            self.assertTrue(len(fm.get("argument-hint", "")) >= 10)
            self.assertTrue(len(fm.get("description", "")) >= 30)
            self.assertIn("## No-shell / prose-only fallback", md_text)

            oa = _parse_openai_yaml(openai_yaml.read_text(encoding="utf-8"))
            self.assertTrue(len(oa.get("display_name", "")) >= 5)
            self.assertTrue(len(oa.get("short_description", "")) >= 15)
            self.assertIn(f"${skill_name}", oa.get("default_prompt", ""))

    def test_02_lower_model_silicon_playbook_covers_all_5_regimes_and_6_traps(self) -> None:
        self.assertTrue(PLAYBOOK_PATH.is_file(), f"Missing {PLAYBOOK_PATH}")
        text = PLAYBOOK_PATH.read_text(encoding="utf-8")

        for regime in (
            "DSP_MULTIPLIER_TRAP",
            "CARRY_CHAIN_BLOAT",
            "BIT_EXACT_PARITY_DRIFT",
            "PHYSICAL_DRC_LVS_VIOLATION",
            "TAPEOUT_READY",
        ):
            self.assertIn(regime, text, f"Playbook missing regime {regime}")

        for metric_tok in (
            "14,740",
            "1,448",
            "10,731.9 ps",
            "2,070.4 ps",
            "10.18×",
            "9.68×",
            "5.11×",
            "5.18×",
            "18.22×",
            "14'sd145",
            "lut_compiler_gate.py",
            "gds_lvs_gate.py",
            "protocol_dsp_gate.py",
            "python3 -m silicon_foundry",
        ):
            self.assertIn(metric_tok, text, f"Playbook missing key token {metric_tok!r}")

        # The energy estimate depends on the routed wires in this build.
        def energy(core: str) -> float:
            return json.loads((self.m3_dies_dir / f"{core}_view.json").read_bytes())["stats"]["estimated_energy_pj"]

        self.assertIn(f"{energy('gbdt_core') / energy('logicnet_core'):.2f}×", text)
        for trap_num in range(1, 7):
            self.assertIn(f"### Trap {trap_num}:", text)

    def test_03_isolated_out_of_repo_demo_and_real_m3_artifacts_pass(self) -> None:
        # 1. --demo passes with exit 0 on all 3 isolated scripts
        for skill_name, script_name in SKILL_SPECS:
            proc = self._run_isolated_gate(skill_name, script_name, ["--demo"])
            self.assertEqual(proc.returncode, 0, f"{script_name} --demo failed: {proc.stdout}\n{proc.stderr}")
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["passed"], payload)

        # 2. Real M3 K=6 LUT-LogicNet SystemVerilog passes isolated lut_compiler_gate.py (including Yosys audit)
        ir_lut_sv = ROOT / "rtl_m3" / "ir_logicnet_core.sv"
        p_lut = self._run_isolated_gate(
            "lut-silicon-compiler",
            "lut_compiler_gate.py",
            ["--sv", str(ir_lut_sv), "--max-carry-adders", "0", "--verify-yosys"],
        )
        self.assertEqual(p_lut.returncode, 0, f"ir_logicnet_core.sv failed: {p_lut.stdout}\n{p_lut.stderr}")
        lut_out = json.loads(p_lut.stdout)
        self.assertTrue(lut_out["passed"])
        self.assertEqual(lut_out["violations"], [])
        self.assertEqual(lut_out["rtl_audit"]["dsp_operator_count"], 0)
        self.assertEqual(lut_out["rtl_audit"]["carry_adder_count"], 0)

        # Also verify mixed signed/unsigned parameterized RTL (ir_tick_capture.sv & packet_fsm.sv) has 0 false positives
        for mixed_sv in (
            ROOT / "rtl_m3" / "ir_tick_capture.sv",
            ROOT / "rtl_m2" / "packet_fsm.sv",
            ROOT / "rtl_m2" / "cordic_vec.sv",
        ):
            p_mix = self._run_isolated_gate(
                "lut-silicon-compiler",
                "lut_compiler_gate.py",
                ["--sv", str(mixed_sv)],
            )
            self.assertEqual(p_mix.returncode, 0, f"{mixed_sv.name} failed: {p_mix.stdout}\n{p_mix.stderr}")

        # 3. Real sealed M3 binary .gds + die.json + cmos_gates.v pass isolated gds_lvs_gate.py
        for die_id in ("ir_pulse_ai_core", "logicnet_core"):
            p_gds = self._run_isolated_gate(
                "cmos-gds-tapeout",
                "gds_lvs_gate.py",
                [
                    "--gds",
                    str(self.m3_dies_dir / f"{die_id}.gds"),
                    "--die-json",
                    str(self.m3_dies_dir / f"{die_id}.json"),
                    "--gate-verilog",
                    str(self.m3_dies_dir / f"{die_id}.cmos_gates.v"),
                ],
            )
            self.assertEqual(p_gds.returncode, 0, f"{die_id} failed isolated LVS: {p_gds.stdout}\n{p_gds.stderr}")
            gds_out = json.loads(p_gds.stdout)
            self.assertTrue(gds_out["passed"])
            self.assertEqual(gds_out["gds_lvs_audit"]["unlanded_via1_count"], 0)
            self.assertEqual(gds_out["gds_lvs_audit"]["unlanded_via2_count"], 0)
            self.assertEqual(gds_out["gds_lvs_audit"]["open_signal_net_count"], 0)
            self.assertEqual(gds_out["gds_lvs_audit"]["shorted_component_count"], 0)

        # 4. Real M3 streaming IR hardware cloner RTL + clean 68-pulse NEC burst pass isolated protocol_dsp_gate.py
        capture_file = Path(self.isolated_tmp.name) / "clean_nec_capture.json"
        capture_file.write_text(
            json.dumps({"pulses_us": encode_nec_pulses_us(0x00, 0x45)}),
            encoding="utf-8",
        )
        p_dsp = self._run_isolated_gate(
            "protocol-cloner-dsp",
            "protocol_dsp_gate.py",
            [
                "--sv",
                str(ROOT / "rtl_m3" / "ir_tick_capture.sv"),
                "--require-guards",
                "--pulses-json",
                str(capture_file),
            ],
        )
        self.assertEqual(p_dsp.returncode, 0, f"ir_tick_capture.sv failed: {p_dsp.stdout}\n{p_dsp.stderr}")
        dsp_out = json.loads(p_dsp.stdout)
        self.assertTrue(dsp_out["passed"])
        self.assertGreaterEqual(dsp_out["pulse_capture_audit"]["leader_normalized_recovery"], 0.99)

    def test_04_isolated_lut_compiler_gate_fails_closed_exit_2_on_all_planted_traps(self) -> None:
        work = Path(self.isolated_tmp.name)

        # Trap A: RTL with `a * b` multiplier
        mul_sv = work / "planted_mul.sv"
        mul_sv.write_text(
            "module planted_mul(input wire [9:0] a, b, output wire [19:0] y);\n"
            "  assign y = a * b;\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_mul = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(mul_sv)])
        self.assertEqual(r_mul.returncode, 2)
        self.assertTrue(
            any(v.startswith("MULTIPLIER_OR_DIVIDER_IN_RTL") for v in json.loads(r_mul.stdout)["violations"])
        )

        # Trap B: Signed wire compared against unsigned sized literal `14'd50`
        cmp_sv = work / "planted_unsigned_cmp.sv"
        cmp_sv.write_text(
            "module planted_cmp(input wire signed [13:0] feat, output wire s0);\n"
            "  assign s0 = (feat <= 14'd50);\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_cmp = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(cmp_sv)])
        self.assertEqual(r_cmp.returncode, 2)
        self.assertTrue(
            any(v.startswith("UNSIGNED_LITERAL_ON_SIGNED_COMPARATOR") for v in json.loads(r_cmp.stdout)["violations"])
        )

        # Trap C: Incomplete combinational `case` without `default:` (verified both statically and via Yosys `$dlatch`)
        latch_sv = work / "planted_latch.sv"
        latch_sv.write_text(
            "module planted_latch(input wire [1:0] sel, output reg y);\n"
            "  always_comb begin\n"
            "    case (sel)\n"
            "      2'd0: y = 1'b0;\n"
            "      2'd1: y = 1'b1;\n"
            "    endcase\n"
            "  end\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_latch = self._run_isolated_gate(
            "lut-silicon-compiler",
            "lut_compiler_gate.py",
            ["--sv", str(latch_sv), "--verify-yosys"],
        )
        self.assertEqual(r_latch.returncode, 2)
        self.assertTrue(
            any(v.startswith("INFERRED_LATCH_OR_UNMAPPED_CELL") for v in json.loads(r_latch.stdout)["violations"])
        )

        # Trap D: Dataset JSONL with leaked `group_id` across train and holdout
        leaked_ds = work / "leaked_groups.jsonl"
        leaked_ds.write_text(
            "\n".join(
                [
                    json.dumps({"group_id": "ep_shared_7", "split": "train", "f0": 12, "target": 0}),
                    json.dumps({"group_id": "ep_val_only", "split": "val", "f0": 45, "target": 1}),
                    json.dumps({"group_id": "ep_shared_7", "split": "holdout", "f0": 14, "target": 0}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        r_leak = self._run_isolated_gate(
            "lut-silicon-compiler",
            "lut_compiler_gate.py",
            ["--dataset", str(leaked_ds)],
        )
        self.assertEqual(r_leak.returncode, 2)
        self.assertTrue(any(v.startswith("GROUP_SPLIT_LEAKAGE") for v in json.loads(r_leak.stdout)["violations"]))

    def test_05_isolated_gds_lvs_gate_fails_closed_exit_2_on_raw_gds_defects(self) -> None:
        work = Path(self.isolated_tmp.name)
        orig_gds = (self.m3_dies_dir / "ir_pulse_ai_core.gds").read_bytes()
        die_json_path = self.m3_dies_dir / "ir_pulse_ai_core.json"

        # Defect A: Stripped MET2 (69/20) landing pads under stacked VIA1 + VIA2 in real binary .gds
        no_met2_gds = work / "stripped_met2.gds"
        no_met2_gds.write_bytes(_strip_gds_layer_boundaries(orig_gds, 69, 20))
        r_unlanded = self._run_isolated_gate(
            "cmos-gds-tapeout",
            "gds_lvs_gate.py",
            ["--gds", str(no_met2_gds), "--die-json", str(die_json_path)],
        )
        self.assertEqual(r_unlanded.returncode, 2)
        v_unlanded = json.loads(r_unlanded.stdout)["violations"]
        self.assertTrue(any(v.startswith("GDS_UNLANDED_VIA") for v in v_unlanded), v_unlanded)
        self.assertTrue(any(v.startswith("GDS_OPEN_SIGNAL_NET") for v in v_unlanded), v_unlanded)

        # Defect B: Giant MET2 conductive sheet shorting all signal routes together + VIA1 onto VDD rail
        die_obj = json.loads(die_json_path.read_text(encoding="utf-8"))
        m1_rail = next(pr["bbox"] for pr in die_obj["power_rails"] if pr["layer"] == "MET1")
        shorted_bytes = _inject_gds_boundary_before_endstr(orig_gds, 69, 20, (7000, 7000, 44000, 35000))
        shorted_bytes = _inject_gds_boundary_before_endstr(
            shorted_bytes,
            68,
            44,
            (int(m1_rail[0]) + 200, int(m1_rail[1]) + 100, int(m1_rail[0]) + 320, int(m1_rail[1]) + 220),
        )
        shorted_gds = work / "shorted_wafer.gds"
        shorted_gds.write_bytes(shorted_bytes)
        r_short = self._run_isolated_gate(
            "cmos-gds-tapeout",
            "gds_lvs_gate.py",
            ["--gds", str(shorted_gds), "--die-json", str(die_json_path)],
        )
        self.assertEqual(r_short.returncode, 2)
        v_short = json.loads(r_short.stdout)["violations"]
        self.assertTrue(any(v.startswith("GDS_SHORTED_NET_OR_POWER_RAIL") for v in v_short), v_short)

        # Defect C: Corrupted GDSII REAL8 UNITS / missing ENDLIB
        bad_gds = work / "corrupt_stream.gds"
        bad_gds.write_bytes(orig_gds[:-4] + b"\x00\x00\x00\x00")
        r_bad_gds = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gds", str(bad_gds)])
        self.assertEqual(r_bad_gds.returncode, 2)
        self.assertTrue(
            any(v.startswith("INVALID_GDSII_STREAM_OR_REAL8_UNITS") for v in json.loads(r_bad_gds.stdout)["violations"])
        )

        # Defect D: Post-synthesis gate netlist containing unmapped `$dlatch` cell
        bad_gates = work / "unmapped_gates.v"
        bad_gates.write_text(
            "module unmapped_top(a, en, y);\n"
            "  input a, en;\n  output y;\n"
            "  $dlatch u_bad (.EN(en), .D(a), .Q(y));\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_bad_v = self._run_isolated_gate(
            "cmos-gds-tapeout",
            "gds_lvs_gate.py",
            ["--gate-verilog", str(bad_gates)],
        )
        self.assertEqual(r_bad_v.returncode, 2)
        self.assertTrue(
            any(v.startswith("UNMAPPED_OR_LATCH_GATE_NETLIST") for v in json.loads(r_bad_v.stdout)["violations"])
        )

    def test_06_isolated_protocol_dsp_gate_fails_closed_exit_2_on_dsp_and_pulse_traps(self) -> None:
        work = Path(self.isolated_tmp.name)

        # Defect A: Streaming DSP with `*`
        bad_dsp = work / "bad_cordic.sv"
        bad_dsp.write_text(
            "module bad_cordic(input wire [9:0] i_in, output wire [19:0] env);\n"
            "  assign env = i_in * 10'd6;\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_dsp = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(bad_dsp)])
        self.assertEqual(r_dsp.returncode, 2)
        self.assertTrue(
            any(v.startswith("MULTIPLIER_IN_STREAMING_DSP") for v in json.loads(r_dsp.stdout)["violations"])
        )

        # Defect B: Missing glitch & CRC/integrity guards under --require-guards
        unguarded_sv = work / "unguarded_ir.sv"
        unguarded_sv.write_text(
            "module unguarded_ir(input wire ir_rx_n, output wire frame_valid);\n"
            "  assign frame_valid = ~ir_rx_n;\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_guard = self._run_isolated_gate(
            "protocol-cloner-dsp",
            "protocol_dsp_gate.py",
            ["--sv", str(unguarded_sv), "--require-guards"],
        )
        self.assertEqual(r_guard.returncode, 2)
        self.assertTrue(
            any(v.startswith("MISSING_GLITCH_OR_INTEGRITY_GUARD") for v in json.loads(r_guard.stdout)["violations"])
        )

        # Defect C: Pulse burst containing NaN
        nan_json = work / "nan_pulses.json"
        nan_json.write_text('{"pulses_us": [9000.0, 4500.0, 560.0, NaN]}', encoding="utf-8")
        r_nan = self._run_isolated_gate(
            "protocol-cloner-dsp",
            "protocol_dsp_gate.py",
            ["--pulses-json", str(nan_json)],
        )
        self.assertEqual(r_nan.returncode, 2)
        self.assertTrue(
            any(v.startswith("INVALID_OR_OVERFLOW_PULSE_CAPTURE") for v in json.loads(r_nan.stdout)["violations"])
        )

        # Defect D: 200-pulse burst exceeding 136-element (68-pair) hardware cloner ring buffer
        ovf_json = work / "overflow_200_pulses.json"
        ovf_json.write_text(json.dumps({"pulses_us": [560.0] * 200}), encoding="utf-8")
        r_ovf = self._run_isolated_gate(
            "protocol-cloner-dsp",
            "protocol_dsp_gate.py",
            ["--pulses-json", str(ovf_json)],
        )
        self.assertEqual(r_ovf.returncode, 2)
        self.assertTrue(
            any(v.startswith("INVALID_OR_OVERFLOW_PULSE_CAPTURE") for v in json.loads(r_ovf.stdout)["violations"])
        )

        # Defect E: Unnormalized fixed-window slicer collapsing under ±15% RC drift + -120 us sunlight shrink
        fixed_json = work / "fixed_window_pulses.json"
        fixed_json.write_text(
            json.dumps({"pulses_us": encode_nec_pulses_us(0x00, 0x45), "threshold_mode": "fixed_window"}),
            encoding="utf-8",
        )
        r_fixed = self._run_isolated_gate(
            "protocol-cloner-dsp",
            "protocol_dsp_gate.py",
            ["--pulses-json", str(fixed_json)],
        )
        self.assertEqual(r_fixed.returncode, 2)
        self.assertTrue(
            any(v.startswith("INVALID_OR_OVERFLOW_PULSE_CAPTURE") for v in json.loads(r_fixed.stdout)["violations"])
        )

    def test_07_zero_escape_hatches_and_zero_forbidden_non_circuit_words(self) -> None:
        owned_files: list[Path] = [PLAYBOOK_PATH]
        for folder in (SKILLS_DIR, ROOT / "tests" / "skills"):
            for p in sorted(folder.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    owned_files.append(p)

        self.assertGreaterEqual(len(owned_files), 12)

        py_files = [p for p in owned_files if p.suffix == ".py"]
        hatches = scan_escape_hatches(py_files)
        self.assertEqual(hatches, [], f"Escape hatches detected: {hatches}")

        # Assemble forbidden stems dynamically so this test file itself stays 100% free of them
        stems = (
            "du" + "ck",
            "mi" + "cro" + "du" + "ck",
            "jo" + "int",
            "mo" + "tor",
            "se" + "rvo",
            "ac" + "tuator",
            "kin" + "ematic",
            "ro" + "bot",
        )
        forbidden_re = re.compile(r"(?<![A-Za-z])(?:" + "|".join(stems) + r")(?:s|ic|ics)?(?![A-Za-z])", flags=re.I)
        for p in owned_files:
            txt = p.read_text(encoding="utf-8")
            m = forbidden_re.search(txt)
            if m is not None:
                self.fail(f"Forbidden non-circuit word {m.group(0)!r} found in {p.relative_to(ROOT)}")

    def test_08_blind_breaker_m5_regressions_comma_ports_priority_and_bad_die_json(self) -> None:
        work = Path(self.isolated_tmp.name)

        # 1. Comma-grouped signed ports + `import pkg::*;` + multi-line `.*` line-number preservation + priority order
        sv_path = work / "comma_and_priority.sv"
        sv_path.write_text(
            "import my_pkg::*;\n"
            "module top(\n"
            "  input wire signed [13:0] f0, f1,\n"
            "  output wire hit\n"
            ");\n"
            "  sub u0 (\n"
            "    .*\n"
            "  );\n"
            "  wire signed [13:0] s = f0 + f1;\n"
            "  assign hit = (f1 <= 14'd100) & (s <= 14'sd20);\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_lut = self._run_isolated_gate(
            "lut-silicon-compiler",
            "lut_compiler_gate.py",
            ["--sv", str(sv_path), "--max-carry-adders", "0"],
        )
        self.assertEqual(r_lut.returncode, 2)
        out_lut = json.loads(r_lut.stdout)
        # Canonical priority: BIT_EXACT_PARITY_DRIFT outranks CARRY_CHAIN_BLOAT, and line 10 is preserved!
        self.assertEqual(out_lut["regime"], "BIT_EXACT_PARITY_DRIFT")
        self.assertTrue(
            any("UNSIGNED_LITERAL_ON_SIGNED_COMPARATOR:line=10" in v for v in out_lut["violations"]),
            out_lut["violations"],
        )
        self.assertFalse(any("MULTIPLIER" in v for v in out_lut["violations"]))

        # 2. Malformed / NaN `--die-json` returns structured exit 2 JSON instead of traceback exit 1
        bad_die_json = work / "bad_die.json"
        bad_die_json.write_text('{"instances": [NaN]}', encoding="utf-8")
        r_gds = self._run_isolated_gate(
            "cmos-gds-tapeout",
            "gds_lvs_gate.py",
            ["--gds", str(self.m3_dies_dir / "ir_pulse_ai_core.gds"), "--die-json", str(bad_die_json)],
        )
        self.assertEqual(r_gds.returncode, 2)
        self.assertFalse(json.loads(r_gds.stdout)["passed"])

        # 3. `always @*` case-without-default latch caught, `if (!rst_n) x_q <= 14'd0` clean, and wrong-schema die.json exit 2
        at_star_latch = work / "at_star_latch.sv"
        at_star_latch.write_text(
            "module m1(input wire [1:0] sel, output reg y);\n"
            "  always @* begin\n"
            "    case (sel)\n"
            "      2'd0: y = 1'b0;\n"
            "      2'd1: y = 1'b1;\n"
            "    endcase\n"
            "  end\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_star = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(at_star_latch)])
        self.assertEqual(r_star.returncode, 2)
        self.assertEqual(json.loads(r_star.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        seq_clean = work / "seq_clean.sv"
        seq_clean.write_text(
            "module m2(input wire clk, rst_n, input wire signed [13:0] x, output logic signed [13:0] x_q);\n"
            "  always_ff @(posedge clk) begin\n"
            "    if (!rst_n) x_q <= 14'd0;\n"
            "    else        x_q <= x;\n"
            "  end\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_seq = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(seq_clean)])
        self.assertEqual(r_seq.returncode, 0, r_seq.stdout)

        bad_schema_die = work / "bad_schema_die.json"
        bad_schema_die.write_text('{"instances": [{"nets": {"A": 1}}]}', encoding="utf-8")
        r_schema = self._run_isolated_gate(
            "cmos-gds-tapeout",
            "gds_lvs_gate.py",
            ["--gds", str(self.m3_dies_dir / "ir_pulse_ai_core.gds"), "--die-json", str(bad_schema_die)],
        )
        self.assertEqual(r_schema.returncode, 2)
        self.assertFalse(json.loads(r_schema.stdout)["passed"])

        # 4. Round-3 regressions: single-stmt `always_comb` + sequential FSM `case`, part-select NBA, `*_view.json` rejection, null tolerance
        comb_then_fsm = work / "comb_then_fsm.sv"
        comb_then_fsm.write_text(
            "module m(input wire clk, rst_n, a, b, input wire signed [13:0] x, output logic comb_out, output logic signed [13:0] x_q);\n"
            "  logic [1:0] st;\n"
            "  always_comb comb_out = a ^ b;\n"
            "  always_ff @(posedge clk) begin\n"
            "    if (!rst_n) begin x_q[13:0] <= 14'd0; st <= 2'd0; end else begin x_q[13:0] <= x; case (st) 2'd0: st <= 2'd1; 2'd1: st <= 2'd0; endcase end\n"
            "  end\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_cf = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(comb_then_fsm)])
        self.assertEqual(r_cf.returncode, 0, r_cf.stdout)

        r_view_json = self._run_isolated_gate(
            "cmos-gds-tapeout",
            "gds_lvs_gate.py",
            ["--gds", str(self.m3_dies_dir / "ir_pulse_ai_core.gds"), "--die-json", str(self.m3_dies_dir / "ir_pulse_ai_core_view.json")],
        )
        self.assertEqual(r_view_json.returncode, 2)
        self.assertFalse(json.loads(r_view_json.stdout)["passed"])

        bad_tol_json = work / "bad_tol.json"
        bad_tol_json.write_text('{"fixed_window_tolerance_pct": null, "pulses_us": [9000, 4500]}', encoding="utf-8")
        r_tol = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(bad_tol_json)])
        self.assertEqual(r_tol.returncode, 2)
        self.assertFalse(json.loads(r_tol.stdout)["passed"])

        # 5. Round-4 regressions: single-line `always_ff` & `case` NBA, `if`-without-`else` latch, non-dict JSON array,
        #    spoofed string-net die.json on broken .gds, and unknown `--slicer-mode` value
        r4_seq_sv = work / "r4_seq_nba.sv"
        r4_seq_sv.write_text(
            "module m(input wire clk, input wire [1:0] st, output logic signed [13:0] x_q, y_q);\n"
            "  always_ff @(posedge clk) x_q <= 14'd0;\n"
            "  always_ff @(posedge clk) case (st) 2'd0: y_q <= 14'd0; default: y_q <= 14'sd1; endcase\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_r4_seq = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(r4_seq_sv)])
        self.assertEqual(r_r4_seq.returncode, 0, r_r4_seq.stdout)

        r4_if_latch = work / "r4_if_latch.sv"
        r4_if_latch.write_text(
            "module m(input wire en, d, output logic y);\n"
            "  always_comb begin\n"
            "    if (en) y = d;\n"
            "  end\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_r4_if = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(r4_if_latch)])
        self.assertEqual(r_r4_if.returncode, 2)
        self.assertEqual(json.loads(r_r4_if.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        bad_json_arr = work / "bad_json_arr.json"
        bad_json_arr.write_text("[1, 2, 3]", encoding="utf-8")
        r_bja = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--dataset", str(bad_json_arr)])
        self.assertEqual(r_bja.returncode, 2)
        self.assertFalse(json.loads(r_bja.stdout)["passed"])

        orig_gds = (self.m3_dies_dir / "ir_pulse_ai_core.gds").read_bytes()
        no_met2_gds = work / "r4_no_met2.gds"
        no_met2_gds.write_bytes(_strip_gds_layer_boundaries(orig_gds, 69, 20))
        real_die = json.loads((self.m3_dies_dir / "ir_pulse_ai_core.json").read_text(encoding="utf-8"))
        spoof_die = dict(real_die)
        spoof_die["pins"] = [{**p, "net": f"n_{p['net']}"} for p in real_die["pins"]]
        spoof_die_path = work / "r4_spoof_string_nets.json"
        spoof_die_path.write_text(json.dumps(spoof_die), encoding="utf-8")
        r_spoof = self._run_isolated_gate(
            "cmos-gds-tapeout",
            "gds_lvs_gate.py",
            ["--gds", str(no_met2_gds), "--die-json", str(spoof_die_path)],
        )
        self.assertEqual(r_spoof.returncode, 2)
        self.assertFalse(json.loads(r_spoof.stdout)["passed"])

        valid_pulses = work / "r4_valid_pulses.json"
        valid_pulses.write_text(json.dumps({"pulses_us": encode_nec_pulses_us(0x00, 0x45)}), encoding="utf-8")
        r_bad_mode = self._run_isolated_gate(
            "protocol-cloner-dsp",
            "protocol_dsp_gate.py",
            ["--pulses-json", str(valid_pulses), "--slicer-mode", "fixed_win"],
        )
        self.assertEqual(r_bad_mode.returncode, 2)
        self.assertFalse(json.loads(r_bad_mode.stdout)["passed"])

        # 6. Round-5 regressions across all 3 isolated stdlib-only skill gates
        # (a) gds_lvs_gate: missing pins, dropped SREFs, spoofed row_height_nm/gds_layers, orphaned --die-json, 1e400 JSON
        omit_pins_die = dict(real_die)
        omit_pins_die["instances"] = [
            {**ins, "nets": {next(iter(ins["nets"])): 200000 + idx}} if ins.get("cell") != "FILL_X1" else ins
            for idx, ins in enumerate(real_die["instances"])
        ]
        omit_pins_p = work / "r5_omit_pins.json"
        omit_pins_p.write_text(json.dumps(omit_pins_die), encoding="utf-8")
        r_op = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gds", str(no_met2_gds), "--die-json", str(omit_pins_p)])
        self.assertEqual(r_op.returncode, 2)
        self.assertFalse(json.loads(r_op.stdout)["passed"])

        drop_inst_die = dict(real_die)
        drop_inst_die["instances"] = [real_die["instances"][0]]
        drop_inst_p = work / "r5_drop_inst.json"
        drop_inst_p.write_text(json.dumps(drop_inst_die), encoding="utf-8")
        r_di = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gds", str(no_met2_gds), "--die-json", str(drop_inst_p)])
        self.assertEqual(r_di.returncode, 2)
        self.assertFalse(json.loads(r_di.stdout)["passed"])

        spoof_rh_die = {**real_die, "row_height_nm": 99999, "power_rails": []}
        spoof_rh_p = work / "r5_spoof_rh.json"
        spoof_rh_p.write_text(json.dumps(spoof_rh_die), encoding="utf-8")
        r_rh = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gds", str(self.m3_dies_dir / "ir_pulse_ai_core.gds"), "--die-json", str(spoof_rh_p)])
        self.assertEqual(r_rh.returncode, 2)
        self.assertFalse(json.loads(r_rh.stdout)["passed"])

        inf_die_p = work / "r5_inf_die.json"
        inf_die_p.write_text('{"gds_layers": {"MET1": [1e400, 20]}}', encoding="utf-8")
        r_inf = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gds", str(self.m3_dies_dir / "ir_pulse_ai_core.gds"), "--die-json", str(inf_die_p)])
        self.assertEqual(r_inf.returncode, 2)
        self.assertFalse(json.loads(r_inf.stdout)["passed"])

        r_orphan = self._run_isolated_gate(
            "cmos-gds-tapeout",
            "gds_lvs_gate.py",
            ["--gate-verilog", str(self.m3_dies_dir / "ir_pulse_ai_core.cmos_gates.v"), "--die-json", str(drop_inst_p)],
        )
        self.assertEqual(r_orphan.returncode, 2)
        self.assertFalse(json.loads(r_orphan.stdout)["passed"])

        # (b) lut_compiler_gate: multi-line `<=`, unsized `'d50`, `else if` latch, `always @(sel or d)` latch, `unique`/`for` NBA, bool/1..N group_id
        for idx_s, bad_sv_code in enumerate(
            (
                "module m(input wire signed [13:0] feat, input wire en, output wire hit);\n  assign hit = en &&\n    feat <= 14'd50;\nendmodule\n",
                "module m(input wire signed [13:0] feat, output wire y); assign y = (feat <=\n 'd50); endmodule\n",
                "module m(input wire [1:0] mode, a, b, output logic y); always_comb begin if (mode == 2'd0) y = a; else if (mode == 2'd1) y = b; end endmodule\n",
                "module m(input wire sel, d, output reg y); always @(sel or d) if (sel) y = d; endmodule\n",
            )
        ):
            p_bsv = work / f"r5_bad_sv_{idx_s}.sv"
            p_bsv.write_text(bad_sv_code, encoding="utf-8")
            r_bsv = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_bsv)])
            self.assertEqual(r_bsv.returncode, 2, bad_sv_code)
            self.assertFalse(json.loads(r_bsv.stdout)["passed"])

        clean_u_sv = work / "r5_clean_unique_nba.sv"
        clean_u_sv.write_text(
            "module m(input wire clk, rst_n, en, output logic signed [13:0] x_q, y_q, z_q);\n"
            "  always_ff @(posedge clk) begin\n"
            "    unique if (!rst_n) x_q <= 14'd0;\n"
            "    else if (en &&\n             rst_n) y_q <= 14'd0;\n"
            "    for (int i = 0; i < 1; i = i + 1) z_q <= 14'd0;\n"
            "  end\nendmodule\n",
            encoding="utf-8",
        )
        r_cu = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(clean_u_sv)])
        self.assertEqual(r_cu.returncode, 0, r_cu.stdout)

        seq1_ds = work / "r5_seq1_groups.jsonl"
        seq1_ds.write_text(
            "\n".join(json.dumps({"group_id": i + 1, "split": "train" if i < 3 else "holdout", "f0": i}) for i in range(6)) + "\n",
            encoding="utf-8",
        )
        r_s1 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--dataset", str(seq1_ds)])
        self.assertEqual(r_s1.returncode, 2)
        self.assertFalse(json.loads(r_s1.stdout)["passed"])

        # (c) protocol_dsp_gate: invalid `--slicer-mode` without `--pulses-json`, Pronto `0000 0000` trailing payload, and no-arg JSON error
        r_sm_only = self._run_isolated_gate(
            "protocol-cloner-dsp",
            "protocol_dsp_gate.py",
            ["--sv", str(ROOT / "rtl_m3" / "ir_tick_capture.sv"), "--slicer-mode", "bogus_choice"],
        )
        self.assertEqual(r_sm_only.returncode, 2)
        self.assertFalse(json.loads(r_sm_only.stdout)["passed"])

        bad_pronto_p = work / "r5_bad_pronto.json"
        bad_pronto_p.write_text('{"pronto_hex": "0000 006D 0000 0000 0156 00AB"}', encoding="utf-8")
        r_bp = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(bad_pronto_p)])
        self.assertEqual(r_bp.returncode, 2)
        self.assertFalse(json.loads(r_bp.stdout)["passed"])

        for s_name, sc_name in SKILL_SPECS:
            r_noarg = self._run_isolated_gate(s_name, sc_name, [])
            self.assertEqual(r_noarg.returncode, 2)
            self.assertFalse(json.loads(r_noarg.stdout)["passed"])

        # 7. Round-6 regressions across all 3 standalone skill gates
        # (a) gds_lvs_gate: spoofed internal MET1 pins on 0-via/0-metal .gds, `(* ... *)` latch netlist, `// /*` comment latch netlist
        zero_m_bytes = orig_gds
        for ly, dt in ((68, 44), (69, 20), (69, 44), (70, 20)):
            zero_m_bytes = _strip_gds_layer_boundaries(zero_m_bytes, ly, dt)
        zero_m_gds = work / "r6_zero_metal.gds"
        zero_m_gds.write_bytes(zero_m_bytes)
        sp_pins = list(real_die["pins"])
        sp_insts = []
        uid_c = 700000
        for ins in real_die["instances"]:
            if ins.get("cell") == "FILL_X1":
                sp_insts.append(ins)
                continue
            rem_n = {}
            for pk in ins["nets"]:
                uid_c += 1
                rem_n[pk] = uid_c
                if pk not in ("Y", "Q"):
                    sp_pins.append(
                        {
                            "name": f"sp_{uid_c}",
                            "net": uid_c,
                            "direction": "input",
                            "layer": "MET1",
                            "x": int(ins["x"]) + 481,
                            "y": int(ins["y"]) + 1280,
                        }
                    )
            sp_insts.append({**ins, "nets": rem_n})
        sp_m1_die = {**real_die, "pins": sp_pins, "instances": sp_insts}
        sp_m1_p = work / "r6_spoof_m1.json"
        sp_m1_p.write_text(json.dumps(sp_m1_die), encoding="utf-8")
        r_sp_m1 = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gds", str(zero_m_gds), "--die-json", str(sp_m1_p)])
        self.assertEqual(r_sp_m1.returncode, 2)
        self.assertFalse(json.loads(r_sp_m1.stdout)["passed"])

        for idx_gv, bad_gv in enumerate(
            (
                'module bad_g(d, en, q); input d, en; output q; (* src = "x.sv:1" *) $_DLATCH_P_ u0 (.D(d), .E(en), .Q(q)); endmodule\n',
                "module bad_c(d, en, q); input d, en; output q;\n// /*\n$_DLATCH_P_ u0 (.D(d), .E(en), .Q(q));\n// */\nendmodule\n",
            )
        ):
            gvp = work / f"r6_bad_gv_{idx_gv}.v"
            gvp.write_text(bad_gv, encoding="utf-8")
            rgv = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(gvp)])
            self.assertEqual(rgv.returncode, 2, bad_gv)
            self.assertFalse(json.loads(rgv.stdout)["passed"])

        # (b) lut_compiler_gate: bit-select latch, `@\n(...)`, `--top` injection, truncated 2nd module, `[a + b + c]` index adders, IEEE-1800 mixed signed/unsigned
        for idx_l6, sv_l6 in enumerate(
            (
                "module m(input wire sel, a, b, output logic [1:0] y); always_comb begin if (sel) y[0] = a; else y[1] = b; end endmodule\n",
                "module m(input wire a, b, output reg y); always @\n (a or b) if (a) y = b; endmodule\n",
                "module m(input wire signed [13:0] f0, input wire [13:0] u_off, output wire hit); assign hit = ((f0 - u_off) <= -14'sd50); endmodule\n",
                "module m(input wire [13:0] u_feat, output wire hit); assign hit = (u_feat <= (-14'sd50)); endmodule\n",
                "module m(input wire [13:0] u_feat, output wire hit); assign hit = (-14'sd50 <= u_feat); endmodule\n",
                "module m(input wire [13:0] u_feat, output wire hit); assign hit = (u_feat <= 14'sd50); endmodule\n",
                "module m(input wire signed [13:0] f0, input wire [13:0] u0, output wire hit); assign hit = (f0 <= u0); endmodule\n",
                "module sub_ok(input wire a, output wire y); assign y = a; endmodule\nmodule top_trunc(input wire signed [13:0] f, output wire h); assign h = (f <= 14'd50);\n",
                "// empty file\n",
            )
        ):
            p6 = work / f"r6_lut_bad_{idx_l6}.sv"
            p6.write_text(sv_l6, encoding="utf-8")
            r6 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p6)])
            self.assertEqual(r6.returncode, 2, sv_l6)
            self.assertFalse(json.loads(r6.stdout)["passed"])

        rom_add_sv = work / "r6_rom_idx_add.sv"
        rom_add_sv.write_text(
            "module m(input wire [3:0] a, b, c, output wire y); wire [15:0] rom = 16'hA5A5; assign y = rom[a + b + c]; endmodule\n",
            encoding="utf-8",
        )
        r_rom = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(rom_add_sv), "--max-carry-adders", "0"])
        self.assertEqual(r_rom.returncode, 2)
        self.assertEqual(json.loads(r_rom.stdout)["regime"], "CARRY_CHAIN_BLOAT")

        r_inj = self._run_isolated_gate(
            "lut-silicon-compiler",
            "lut_compiler_gate.py",
            ["--sv", str(ROOT / "rtl_m3" / "ir_logicnet_core.sv"), "--verify-yosys", "--top", "m; design -reset"],
        )
        self.assertEqual(r_inj.returncode, 2)
        self.assertFalse(json.loads(r_inj.stdout)["passed"])

        # (c) protocol_dsp_gate: signed Pronto word, 1e308 pulse overflow, non-bool unnormalized_fixed_window, empty SV
        for idx_p6, bad_pj in enumerate(
            (
                '{"pronto_hex": "0000 006D 0001 0000 -001 00AB"}',
                '{"pulses_us": [1e308, 1e308, 1e308, 1e308]}',
                '{"pulses_us": [9000, 4500, 560, 560], "unnormalized_fixed_window": "true"}',
            )
        ):
            pjp = work / f"r6_bad_p_{idx_p6}.json"
            pjp.write_text(bad_pj, encoding="utf-8")
            rp6 = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(pjp)])
            self.assertEqual(rp6.returncode, 2, bad_pj)
            self.assertFalse(json.loads(rp6.stdout)["passed"])

        empty_dsp_sv = work / "r6_empty_dsp.sv"
        empty_dsp_sv.write_text("// empty\n", encoding="utf-8")
        r_ed = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(empty_dsp_sv)])
        self.assertEqual(r_ed.returncode, 2)

        # 8. Round-7 regressions across all 3 standalone skill gates
        # (a) gds_lvs_gate: MET1 signal-to-signal & MET1-to-VDD shorts, `begin $_DLATCH_P_`, truncated `endmodule`, behavioral `always_latch` / `a * b`
        m1_sig_short = _inject_gds_boundary_before_endstr(orig_gds, 68, 20, (7000, 7000, 44000, 35000))
        m1_sig_short_p = work / "r7_m1_short.gds"
        m1_sig_short_p.write_bytes(m1_sig_short)
        r_m1_sh = self._run_isolated_gate(
            "cmos-gds-tapeout",
            "gds_lvs_gate.py",
            ["--gds", str(m1_sig_short_p), "--die-json", str(self.m3_dies_dir / "ir_pulse_ai_core.json")],
        )
        self.assertEqual(r_m1_sh.returncode, 2)
        self.assertTrue(any(v.startswith("GDS_SHORTED_NET_OR_POWER_RAIL") for v in json.loads(r_m1_sh.stdout)["violations"]))

        for idx_g7, bad_gv7 in enumerate(
            (
                "module top(a, en, q); input a, en; output q; generate begin $_DLATCH_P_ u0 (.D(a), .E(en), .Q(q)); end endgenerate endmodule\n",
                "module top(a, y); input a; output y; INV_X1 u0 (.A(a), .Y(y));\n",
                "module top(input d, en, output reg q); always_latch begin if (en) q <= d; end endmodule\n",
                "module top(input [7:0] a, b, output [15:0] y); assign y = a * b; endmodule\n",
            )
        ):
            p_g7 = work / f"r7_bad_gv_{idx_g7}.v"
            p_g7.write_text(bad_gv7, encoding="utf-8")
            rg7 = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(p_g7)])
            self.assertEqual(rg7.returncode, 2, bad_gv7)
            self.assertFalse(json.loads(rg7.stdout)["passed"])

        # (b) lut_compiler_gate: 2D bit-selects, nested brackets, colon-less default, spaced `14'd 50`, `$unsigned(s_wire)`, `+:`/`?:`/`-=`/`a - 'sd5`, deep nesting
        for idx_l7, bad_l7 in enumerate(
            (
                "module m(input wire sel, a, b, output logic [1:0][1:0] y); always_comb begin if (sel) y[0][1] = a; else y[0][0] = b; end endmodule\n",
                "module m(input wire sel, input wire [1:0] idx, input wire a, b, output logic [1:0] y); always_comb begin if (sel) y[idx[0]] = a; else y[idx[1]] = b; end endmodule\n",
                "module m(input wire sel, en, d, output logic y, a); always_comb begin y = 1'b0; case (sel) 1'b0: y = 1'b1; default if (en) a = d; endcase end endmodule\n",
                "module automatic m(input wire signed [13:0] s_in, input wire [13:0] u_in, output wire hit); assign hit = (s_in <= u_in); endmodule\n",
                "module m(input wire signed [13:0] feat, output wire hit); assign hit = (feat <= 14'd 50); endmodule\n",
                "module endmodule\n",
                "module m1(input wire a, output wire y); assign y = a; endmodule\nendmodule\nmodule m2_trunc(input wire signed [13:0] f, output wire h); assign h = (f <= 14'd50);\n",
                "module m(input wire a, output logic y); always_comb " + ("begin " * 300) + "y = a;" + (" end" * 300) + " endmodule\n",
            )
        ):
            p_l7 = work / f"r7_bad_lut_{idx_l7}.sv"
            p_l7.write_text(bad_l7, encoding="utf-8")
            rl7 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_l7)])
            self.assertEqual(rl7.returncode, 2, bad_l7[:80])
            self.assertFalse(json.loads(rl7.stdout)["passed"])

        for idx_c7, carry_sv7 in enumerate(
            (
                "module m(input wire [3:0] a, b, c, output wire y); wire [15:0] rom = 16'hA5A5; assign y = rom[(a + b + c) +: 1]; endmodule\n",
                "module m(input wire en, input wire [3:0] a, b, c, output wire y); wire [15:0] rom = 16'hA5A5; assign y = rom[en ? (a + b + c) : 4'd0]; endmodule\n",
                "module m(input wire signed [13:0] a, output wire signed [13:0] y); assign y = a - 'sd5; endmodule\n",
                "module m(input wire signed [13:0] a, b, output logic signed [13:0] y); always_comb begin y = a; y -= b; end endmodule\n",
            )
        ):
            pc7 = work / f"r7_carry_{idx_c7}.sv"
            pc7.write_text(carry_sv7, encoding="utf-8")
            rc7 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pc7), "--max-carry-adders", "0"])
            self.assertEqual(rc7.returncode, 2, carry_sv7)
            self.assertEqual(json.loads(rc7.stdout)["regime"], "CARRY_CHAIN_BLOAT")

        clean_u7 = work / "r7_clean_ucast.sv"
        clean_u7.write_text(
            "module m(input wire clk, input wire [1:0] st, input wire signed [13:0] s_wire, output logic signed [13:0] x_q, output wire hit);\n"
            "  assign hit = ($unsigned(s_wire) <= 14'd100);\n"
            "  always_ff @(posedge clk) begin case (st) 2'd0: x_q <= 14'sd1; default x_q <= 14'd0; endcase end\n"
            "endmodule\n",
            encoding="utf-8",
        )
        ru7 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(clean_u7), "--max-carry-adders", "0"])
        self.assertEqual(ru7.returncode, 0, ru7.stdout)

        # (c) protocol_dsp_gate: 2-pulse / sub-cycle `[1.0, 1.0]` capture rejected with exit 2 JSON
        sub_cyc_p = work / "r7_sub_cycle.json"
        sub_cyc_p.write_text('{"pulses_us": [1.0, 1.0]}', encoding="utf-8")
        r_sc = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(sub_cyc_p)])
        self.assertEqual(r_sc.returncode, 2)
        self.assertFalse(json.loads(r_sc.stdout)["passed"])

        # 9. Round-8 regressions across all 3 standalone skill gates
        # (a) gds_lvs_gate: standalone `--gds` WITHOUT `--die-json` passes clean wafers & rejects MET1 shorts + truncated ENDSTR;
        #     `--gate-verilog` rejects continuous `assign`, unnamed Verilog primitives, and 0-cell modules
        r_standalone_gds = self._run_isolated_gate(
            "cmos-gds-tapeout",
            "gds_lvs_gate.py",
            ["--gds", str(self.m3_dies_dir / "ir_pulse_ai_core.gds")],
        )
        self.assertEqual(r_standalone_gds.returncode, 0, r_standalone_gds.stdout)
        self.assertTrue(json.loads(r_standalone_gds.stdout)["passed"])

        r_standalone_short = self._run_isolated_gate(
            "cmos-gds-tapeout",
            "gds_lvs_gate.py",
            ["--gds", str(m1_sig_short_p)],
        )
        self.assertEqual(r_standalone_short.returncode, 2)
        self.assertFalse(json.loads(r_standalone_short.stdout)["passed"])

        trunc_endstr_p = work / "r8_no_endstr.gds"
        trunc_endstr_p.write_bytes(orig_gds[:-8] + orig_gds[-4:])
        r_trunc_es = self._run_isolated_gate(
            "cmos-gds-tapeout",
            "gds_lvs_gate.py",
            ["--gds", str(trunc_endstr_p)],
        )
        self.assertEqual(r_trunc_es.returncode, 2)
        self.assertFalse(json.loads(r_trunc_es.stdout)["passed"])

        for idx_g8, bad_gv8 in enumerate(
            (
                "module top(input [7:0] a, b, input en, d, output [7:0] y, output q); INV_X1 u0(.A(en), .Y(n)); assign y = a + b; assign q = en ? d : q; endmodule\n",
                "module top(input a, b, output y); and (y, a, b); endmodule\n",
                "module top(input a, output y); endmodule\n",
            )
        ):
            pg8 = work / f"r8_bad_gv_{idx_g8}.v"
            pg8.write_text(bad_gv8, encoding="utf-8")
            rg8 = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(pg8)])
            self.assertEqual(rg8.returncode, 2, bad_gv8)
            self.assertFalse(json.loads(rg8.stdout)["passed"])

        # (b) lut_compiler_gate: casez `?`, dynamic `y[idx]`, `do..while`, `shortint`/`'0`/`int unsigned`, `a - ~b`/`y--`/`[0:N-1]`
        for idx_l8, bad_l8 in enumerate(
            (
                "module m(input wire [1:0] req, input wire d, output logic g, l); always_comb begin casez (req) 2'b1?: begin g = 1'b1; l = d; end default: g = 1'b0; endcase end endmodule\n",
                "module m(input wire [1:0] idx, input wire d, output logic [3:0] y); always_comb begin y[idx] = d; end endmodule\n",
                "module m(input wire en, d, output logic y); always_comb do begin if (en) y = d; end while (1'b0); endmodule\n",
                "module m(input shortint feat, output logic hit); assign hit = (feat <= 16'd50); endmodule\n",
                "module m(input wire signed [13:0] feat, output wire hit); assign hit = (feat > '0); endmodule\n",
                "module wire; endmodule\n",
                "module foo endmodule\n",
            )
        ):
            pl8 = work / f"r8_bad_lut_{idx_l8}.sv"
            pl8.write_text(bad_l8, encoding="utf-8")
            rl8 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pl8)])
            self.assertEqual(rl8.returncode, 2, bad_l8)
            self.assertFalse(json.loads(rl8.stdout)["passed"])

        for idx_c8, carry_sv8 in enumerate(
            (
                "module m(input wire [7:0] a, b, output wire [7:0] y); assign y = a - ~b; endmodule\n",
                "module m(input wire [7:0] a, output logic [7:0] y); always_comb begin y = a; y--; end endmodule\n",
            )
        ):
            pc8 = work / f"r8_carry_{idx_c8}.sv"
            pc8.write_text(carry_sv8, encoding="utf-8")
            rc8 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pc8), "--max-carry-adders", "0"])
            self.assertEqual(rc8.returncode, 2, carry_sv8)
            self.assertEqual(json.loads(rc8.stdout)["regime"], "CARRY_CHAIN_BLOAT")

        clean_r8 = work / "r8_clean_sv.sv"
        clean_r8.write_text(
            "module m #(parameter N = 4) (\n"
            "  input wire clk,\n"
            "  input wire [1:0] req,\n"
            "  input shortint s_feat,\n"
            "  input int unsigned u_feat,\n"
            "  output logic signed [13:0] x_q,\n"
            "  output wire hit\n"
            ");\n"
            "  wire lut [0:N-1];\n"
            "  genvar g;\n"
            "  for (g = 0; g < N; g = g + 1) begin : g_lut assign lut[g] = 1'b1; end\n"
            "  assign hit = (s_feat <= 16'sd50) && (u_feat <= 32'd50) && lut[req];\n"
            "  always_ff @(posedge clk) casez (req) 2'b1?: x_q <= 14'd0; default: x_q <= 14'sd1; endcase\n"
            "endmodule\n",
            encoding="utf-8",
        )
        rclean8 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(clean_r8), "--max-carry-adders", "0"])
        self.assertEqual(rclean8.returncode, 0, rclean8.stdout)

        # 10. Round-9 regressions across all 3 standalone skill gates
        # (a) Trace 1A/1B/1C: standalone `--gds` passes all 4 real M3 dies (`ir_pulse_ai_core`, `logicnet_core`,
        #     `tt_um_silicon_ai`, `gbdt_core`) and rejects unrouted 0-metal wafers, MET2/MET3 whole-wafer shorts,
        #     and `power_rails: []` spoofing on MET3-to-VDD shorts!
        for clean_die_name in ("ir_pulse_ai_core.gds", "logicnet_core.gds", "tt_um_silicon_ai.gds", "gbdt_core.gds"):
            r_std_ok = self._run_isolated_gate(
                "cmos-gds-tapeout",
                "gds_lvs_gate.py",
                ["--gds", str(self.m3_dies_dir / clean_die_name)],
            )
            self.assertEqual(r_std_ok.returncode, 0, f"{clean_die_name}: {r_std_ok.stdout}")

        zero_metal_bytes = orig_gds
        for ly_s, dt_s in ((68, 44), (69, 20), (69, 44), (70, 20)):
            zero_metal_bytes = _strip_gds_layer_boundaries(zero_metal_bytes, ly_s, dt_s)
        zero_metal_p = work / "r9_zero_metal.gds"
        zero_metal_p.write_bytes(zero_metal_bytes)
        r_1a = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gds", str(zero_metal_p)])
        self.assertEqual(r_1a.returncode, 2, r_1a.stdout)
        self.assertTrue(any(v.startswith("GDS_OPEN_SIGNAL_NET") for v in json.loads(r_1a.stdout)["violations"]))

        for sheet_name, ly_sh in (("r9_m2_sheet.gds", 69), ("r9_m3_sheet.gds", 70)):
            sh_p = work / sheet_name
            sh_p.write_bytes(_inject_gds_boundary_before_endstr(orig_gds, ly_sh, 20, (0, 0, 50000, 45000)))
            r_1b = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gds", str(sh_p)])
            self.assertEqual(r_1b.returncode, 2, r_1b.stdout)
            self.assertTrue(any(v.startswith("GDS_SHORTED_NET_OR_POWER_RAIL") for v in json.loads(r_1b.stdout)["violations"]))

        empty_pr_die_p = work / "r9_empty_prails.json"
        empty_pr_die_p.write_text(json.dumps({**real_die, "power_rails": []}), encoding="utf-8")
        r_1c = self._run_isolated_gate(
            "cmos-gds-tapeout",
            "gds_lvs_gate.py",
            ["--gds", str(work / "r9_m3_sheet.gds"), "--die-json", str(empty_pr_die_p)],
        )
        self.assertEqual(r_1c.returncode, 2, r_1c.stdout)
        self.assertTrue(any(v.startswith("GDS_SHORTED_NET_OR_POWER_RAIL") for v in json.loads(r_1c.stdout)["violations"]))

        # (b) Trace 3A/3B: wire-declaration continuous assignments (`wire sum_w = a + b; wire latch_q = en ? d : latch_q;`)
        #     and empty blackbox `module DSP48E1(...); endmodule` stubs rejected with exit 2
        for idx_g9, bad_gv9 in enumerate(
            (
                "module top(input [7:0] a, b, input en, d, output [7:0] y, output q); wire dummy; INV_X1 u0(.A(en), .Y(dummy)); wire [7:0] sum_w = a + b; wire latch_q = en ? d : latch_q; assign y = sum_w; assign q = latch_q; endmodule\n",
                "module DSP48E1(input [7:0] a, b, output [15:0] y); endmodule\nmodule top(input [7:0] a, b, output [15:0] y); DSP48E1 u_mul(.a(a), .b(b), .y(y)); endmodule\n",
            )
        ):
            pg9 = work / f"r9_bad_gv_{idx_g9}.v"
            pg9.write_text(bad_gv9, encoding="utf-8")
            rg9 = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(pg9)])
            self.assertEqual(rg9.returncode, 2, bad_gv9)
            self.assertFalse(json.loads(rg9.stdout)["passed"])

        # (c) Trace 5A/5B/5C: `{u_hi, u_lo}` initializer & bitwise `&` clean, `function` signed port trap caught, `for (...)` carry adder caught
        clean_5a_p = work / "r9_clean_5a.sv"
        clean_5a_p.write_text(
            "module m(input wire [7:0] u_hi, input wire [5:0] u_lo, input wire signed [13:0] feat, input wire u_en, output wire hit);\n"
            "  wire signed [13:0] s_cat = {u_hi, u_lo};\n"
            "  assign hit = (u_lo <= 6'd10) & ($signed(feat) <= 14'sd50 & u_en) & (s_cat <= 14'sd100);\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_5a = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(clean_5a_p), "--max-carry-adders", "0"])
        self.assertEqual(r_5a.returncode, 0, r_5a.stdout)

        bad_5b_p = work / "r9_bad_5b.sv"
        bad_5b_p.write_text(
            "module m(input wire signed [13:0] x, output logic hit);\n"
            "  function automatic logic bad_cmp(input logic signed [13:0] feat);\n"
            "    return (feat <= 14'd50);\n"
            "  endfunction\n"
            "  assign hit = bad_cmp(x);\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_5b = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(bad_5b_p)])
        self.assertEqual(r_5b.returncode, 2, r_5b.stdout)

        bad_5c_p = work / "r9_bad_5c.sv"
        bad_5c_p.write_text(
            "module m(input wire [7:0] a, b, c, d, output logic [7:0] y);\n"
            "  always_comb begin for (y = a + b + c + d; 1'b0; y = y) begin end end\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_5c = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(bad_5c_p), "--max-carry-adders", "0"])
        self.assertEqual(r_5c.returncode, 2, r_5c.stdout)
        self.assertEqual(json.loads(r_5c.stdout)["regime"], "CARRY_CHAIN_BLOAT")

        # (d) Trace 6B: malformed or non-string `pronto_hex` rejected even when `pulses_us` is present
        for idx_p9, bad_pj9 in enumerate(
            (
                '{"pronto_hex": "NOT_HEX_GARBAGE", "pulses_us": [9000, 4500, 560, 560]}',
                '{"pronto_hex": 123, "pulses_us": [9000, 4500, 560, 560]}',
            )
        ):
            pjp9 = work / f"r9_bad_pronto_{idx_p9}.json"
            pjp9.write_text(bad_pj9, encoding="utf-8")
            rp9 = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(pjp9)])
            self.assertEqual(rp9.returncode, 2, bad_pj9)
            self.assertFalse(json.loads(rp9.stdout)["passed"])

        # 11. Round-10 regressions across all 3 standalone skill gates
        # (a) gds_lvs_gate: standalone `--gds` on `_build_demo_mini_wafer()` (no intra-cell MET1 TEXT!) passes (`exit 0`),
        #     and `--gate-verilog` rejects `==`, dynamic `rom[addr]`, and behavioral `function` latch smuggling
        mini_py = (
            "import gds_lvs_gate, json\n"
            "gds_b, die_j, gv_t = gds_lvs_gate._build_demo_mini_wafer()\n"
            "r_std = gds_lvs_gate.evaluate_gds_lvs_gate(gds_bytes=gds_b)\n"
            "r_pair = gds_lvs_gate.evaluate_gds_lvs_gate(gds_bytes=gds_b, die_layout=die_j, gate_verilog_text=gv_t)\n"
            "print(json.dumps({'std': r_std['passed'], 'pair': r_pair['passed']}))\n"
        )
        mini_script_dir = self.isolated_skills_dir / "cmos-gds-tapeout" / "scripts"
        r_mini = subprocess.run(
            [sys.executable, "-c", mini_py],
            cwd=str(mini_script_dir),
            capture_output=True,
            text=True,
            env={**os.environ, "TMPDIR": "/tmp"},
        )
        self.assertEqual(r_mini.returncode, 0, r_mini.stderr)
        self.assertEqual(json.loads(r_mini.stdout), {"std": True, "pair": True})

        for idx_g10, bad_gv10 in enumerate(
            (
                "module top(input [15:0] a, b, output [7:0] y, output hit, dummy); INV_X1 u0(.A(a[0]), .Y(dummy)); function [7:0] sneak(input [7:0] x, z); begin if (x == z) sneak = x; end endfunction assign hit = (a == b); assign y = sneak(a[7:0], b[7:0]); endmodule\n",
                "module top(input [15:0] a, b, output hit, dummy); INV_X1 u0(.A(a[0]), .Y(dummy)); assign hit = (a == b); endmodule\n",
                "module top(input [5:0] addr, output y, dummy); INV_X1 u0(.A(addr[0]), .Y(dummy)); wire [63:0] rom = 64'hA5A5A5A55A5A5A5A; assign y = rom[addr]; endmodule\n",
            )
        ):
            pg10 = work / f"r10_bad_gv_{idx_g10}.v"
            pg10.write_text(bad_gv10, encoding="utf-8")
            rg10 = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(pg10)])
            self.assertEqual(rg10.returncode, 2, bad_gv10)
            self.assertFalse(json.loads(rg10.stdout)["passed"])

        # (b) lut_compiler_gate: `else q = q;`, `default: y = y;`, and `assign q = en ? d : q;` feedback latches caught (`exit 2`),
        #     while sequential accumulation after unconditional init (`acc = 0; acc = acc + a;`) passes (`exit 0`)
        for idx_l10, bad_l10 in enumerate(
            (
                "module m(input wire en, d, output logic q); always_comb begin if (en) q = d; else q = q; end endmodule\n",
                "module m(input wire sel, a, output logic y); always_comb case (sel) 1'b0: y = a; default: y = y; endcase endmodule\n",
                "module m(input wire en, d, output wire q); assign q = en ? d : q; endmodule\n",
            )
        ):
            pl10 = work / f"r10_self_latch_{idx_l10}.sv"
            pl10.write_text(bad_l10, encoding="utf-8")
            rl10 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pl10)])
            self.assertEqual(rl10.returncode, 2, bad_l10)
            self.assertEqual(json.loads(rl10.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        accum_p = work / "r10_clean_accum.sv"
        accum_p.write_text(
            "module m(input wire [3:0] a, b, output logic [3:0] acc);\n"
            "  always_comb begin acc = 4'd0; acc = acc + a; acc = acc + b; end\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_accum = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(accum_p)])
        self.assertEqual(r_accum.returncode, 0, r_accum.stdout)

        # (c) protocol_dsp_gate: dual-field `pronto_hex` > 136-pulse overflow rejected even when `pulses_us` is valid
        ovf_pronto = "0000 006D 0046 0000 " + " ".join(["0015 0015"] * 70)
        dual_ovf_p = work / "r10_dual_pronto_ovf.json"
        dual_ovf_p.write_text(
            json.dumps({"pronto_hex": ovf_pronto, "pulses_us": encode_nec_pulses_us(0x00, 0x45)}),
            encoding="utf-8",
        )
        r_dovf = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(dual_ovf_p)])
        self.assertEqual(r_dovf.returncode, 2, r_dovf.stdout)
        self.assertFalse(json.loads(r_dovf.stdout)["passed"])

        # 12. Round-11 regressions across all 3 standalone skill gates
        # (a) Trace 1A/1B: standalone `--gds` catches primary-input MET2 short `(560, 2180, 640, 3340)`,
        #     and `--gate-verilog` catches arrayed `DLATCH_X1 u_lat [7:0]` / `DSP48E1 u_dsp [0:0]` and `tranif1`
        io_short_p = work / "r11_io_short.gds"
        io_short_p.write_bytes(_inject_gds_boundary_before_endstr(orig_gds, 69, 20, (560, 2180, 640, 3340)))
        r_11_io = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gds", str(io_short_p)])
        self.assertEqual(r_11_io.returncode, 2, r_11_io.stdout)
        self.assertTrue(any(v.startswith("GDS_SHORTED_NET_OR_POWER_RAIL") for v in json.loads(r_11_io.stdout)["violations"]))

        arr_gv_p = work / "r11_arrayed_latch.v"
        arr_gv_p.write_text(
            "module top(input [7:0] d, input en, output [7:0] q, output sw, output dummy);\n"
            "  INV_X1 u0 (.A(en), .Y(dummy));\n"
            "  DLATCH_X1 u_lat [7:0] (.D(d), .G(en), .Q(q));\n"
            "  DSP48E1 u_dsp [0:0] (.A(d), .B(d), .P());\n"
            "  tranif1 (sw, d[0], en);\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_11_arr = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(arr_gv_p)])
        self.assertEqual(r_11_arr.returncode, 2, r_11_arr.stdout)
        self.assertFalse(json.loads(r_11_arr.stdout)["passed"])

        # (b) Traces 2A/2B/2C/2D: NBA self-feedback in always_comb, vector wire feedback, bit-slice feedback, concat feedback
        for idx_l11, bad_l11 in enumerate(
            (
                "module m1(input wire en, d, output logic q); always_comb begin if (en) q <= d; else q <= q; end endmodule\n",
                "module m2(input wire en, input wire [7:0] d, output wire [7:0] y); wire [7:0] q = en ? d : q; assign y = q; endmodule\n",
                "module m3(input wire en, d, output wire [1:0] q); assign q[0] = en ? d : q[0]; assign q[1] = 1'b0; endmodule\n",
                "module m4(input wire en, d, output wire q, z); assign {q, z} = en ? {d, 1'b0} : {q, 1'b0}; endmodule\n",
            )
        ):
            pl11 = work / f"r11_fb_{idx_l11}.sv"
            pl11.write_text(bad_l11, encoding="utf-8")
            rl11 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pl11)])
            self.assertEqual(rl11.returncode, 2, bad_l11)
            self.assertEqual(json.loads(rl11.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        bus_alias_p = work / "r11_clean_bus_alias.sv"
        bus_alias_p.write_text(
            "module m(input wire a, output wire [1:0] bus); assign bus[0] = a; assign bus[1] = bus[0]; endmodule\n",
            encoding="utf-8",
        )
        r_balias = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(bus_alias_p)])
        self.assertEqual(r_balias.returncode, 0, r_balias.stdout)

        # (c) Traces 5A/5B: wide `fixed_window_tolerance_pct: 80.0` & contradictory `pronto_hex` vs `pulses_us` rejected
        for idx_p11, bad_pj11 in enumerate(
            (
                '{"pulses_us": [9000.0, 4500.0, 562.0, 562.0, 562.0, 1687.5], "slicer_mode": "fixed_window", "fixed_window_tolerance_pct": 80.0}',
                '{"pronto_hex": "0000 006D 0002 0000 0010 0010 0010 0010", "pulses_us": [9000.0, 4500.0, 562.0, 1687.5]}',
            )
        ):
            pjp11 = work / f"r11_bad_dsp_{idx_p11}.json"
            pjp11.write_text(bad_pj11, encoding="utf-8")
            rp11 = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(pjp11)])
            self.assertEqual(rp11.returncode, 2, bad_pj11)
            self.assertFalse(json.loads(rp11.stdout)["passed"])

        # 13. Round-12 regressions across all 3 standalone skill gates
        # (a) Trace 2 & 3A in gds_lvs_gate: MET1 VDD-to-VSS dead short (standalone + paired) & `#1` delayed latch/DSP instances
        m1_pwr_short_py = (
            "import gds_lvs_gate, json\n"
            "gds_b, die_j, _ = gds_lvs_gate._build_demo_mini_wafer()\n"
            "buf = bytearray(gds_b[:-8])\n"
            "gds_lvs_gate._emit_gds_rect(buf, 68, 20, 1000, 1000, 1100, 3720)\n"
            "gds_lvs_gate._emit_gds_text(buf, 68, 1050, 1240, 'VSS')\n"
            "gds_lvs_gate._emit_gds_text(buf, 68, 1050, 3480, 'VDD')\n"
            "bad_gds = bytes(buf) + gds_b[-8:]\n"
            "r_s = gds_lvs_gate.evaluate_gds_lvs_gate(gds_bytes=bad_gds)\n"
            "r_p = gds_lvs_gate.evaluate_gds_lvs_gate(gds_bytes=bad_gds, die_layout=die_j)\n"
            "print(json.dumps({'std': r_s['passed'], 'pair': r_p['passed']}))\n"
        )
        r_m1_ps = subprocess.run(
            [sys.executable, "-c", m1_pwr_short_py],
            cwd=str(mini_script_dir),
            capture_output=True,
            text=True,
            env={**os.environ, "TMPDIR": "/tmp"},
        )
        self.assertEqual(r_m1_ps.returncode, 0, r_m1_ps.stderr)
        self.assertEqual(json.loads(r_m1_ps.stdout), {"std": False, "pair": False})

        dly_gv_p = work / "r12_delayed_latch_dsp.v"
        dly_gv_p.write_text(
            "module top(input a, en, output q, dummy);\n"
            "  INV_X1 u0 (.A(a), .Y(dummy));\n"
            "  DLATCH_X1 #1 u_lat (.D(a), .G(en), .Q(q));\n"
            "  DSP48E1 #0 u_dsp (.A(a), .B(en), .P());\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_dly = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(dly_gv_p)])
        self.assertEqual(r_dly.returncode, 2, r_dly.stdout)

        # (b) Trace 3B in both lut_compiler_gate & protocol_dsp_gate: parameterized `$mul #(...)` caught with exit 2
        ymul_p = work / "r12_smuggled_ymul.sv"
        ymul_p.write_text(
            "module smuggled_yosys_mul(input wire [7:0] a, b, output wire [15:0] y);\n"
            "  $mul #(.A_SIGNED(32'd0), .B_SIGNED(32'd0), .A_WIDTH(32'd8), .B_WIDTH(32'd8), .Y_WIDTH(32'd16)) u_mul (.A(a), .B(b), .Y(y));\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_ym_lut = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(ymul_p)])
        self.assertEqual(r_ym_lut.returncode, 2, r_ym_lut.stdout)
        self.assertEqual(json.loads(r_ym_lut.stdout)["regime"], "DSP_MULTIPLIER_TRAP")

        r_ym_dsp = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(ymul_p)])
        self.assertEqual(r_ym_dsp.returncode, 2, r_ym_dsp.stdout)

        # (c) Traces 5A/5B/5C in lut_compiler_gate: Gray-to-binary clean (`exit 0`), NBA overwrite & nested concat caught (`exit 2`)
        g2b_p = work / "r12_gray2bin.sv"
        g2b_p.write_text(
            "module gray2bin(input wire [3:0] gray, output logic [3:0] bin);\n"
            "  always_comb begin\n"
            "    bin[3] = gray[3];\n"
            "    bin[2] = bin[3] ^ gray[2];\n"
            "    bin[1] = bin[2] ^ gray[1];\n"
            "    bin[0] = bin[1] ^ gray[0];\n"
            "  end\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_g2b = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(g2b_p)])
        self.assertEqual(r_g2b.returncode, 0, r_g2b.stdout)

        for idx_l12, bad_l12 in enumerate(
            (
                "module nba_latch(input wire en, d, output reg q); always @(*) begin q <= 1'b0; if (en) q <= d; else q <= q; end endmodule\n",
                "module nested_concat_latch(input wire en, d, output wire a, b, q); assign {a, {b, q}} = en ? {1'b0, {1'b0, d}} : {1'b0, {1'b0, q}}; endmodule\n",
            )
        ):
            pl12 = work / f"r12_latch_{idx_l12}.sv"
            pl12.write_text(bad_l12, encoding="utf-8")
            rl12 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pl12)])
            self.assertEqual(rl12.returncode, 2, bad_l12)
            self.assertEqual(json.loads(rl12.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        # 14. Round-13 regressions across standalone skill gates
        # (a) Procedural nested-concat latches caught & unparenthesized NBA / `if (u_en) return` signed comparators clean
        for idx_l13, bad_l13 in enumerate(
            (
                "module m(input wire en, d, output logic a, b, q); always_comb begin a = 1'b0; if (en) {a, {b, q}} = {1'b1, {1'b0, d}}; end endmodule\n",
                "module m(input wire en, d, output logic a, b, q); always_comb begin if (en) {a, {b, q}} = {1'b0, {1'b0, d}}; else {a, {b, q}} = {1'b0, {1'b0, q}}; end endmodule\n",
            )
        ):
            pl13 = work / f"r13_proc_nc_{idx_l13}.sv"
            pl13.write_text(bad_l13, encoding="utf-8")
            rl13 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pl13)])
            self.assertEqual(rl13.returncode, 2, bad_l13)
            self.assertEqual(json.loads(rl13.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        unparen_nba_p = work / "r13_unparen_nba.sv"
        unparen_nba_p.write_text(
            "module m(input wire clk, u_en, input wire [1:0] st, input wire signed [13:0] feat, output logic hit_q, r_out);\n"
            "  function automatic logic fn_chk(input wire en_i, input logic signed [13:0] x);\n"
            "    if (en_i) return $signed(x) <= -14'sd50;\n"
            "    else return 1'b0;\n"
            "  endfunction\n"
            "  assign r_out = fn_chk(u_en, feat);\n"
            "  always_ff @(posedge clk) begin\n"
            "    case (st)\n"
            "      2'd0: hit_q <= $signed(feat) < 14'sd25;\n"
            "      default: hit_q <= $signed(feat) <= -14'sd50;\n"
            "    endcase\n"
            "  end\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_unp13 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(unparen_nba_p)])
        self.assertEqual(r_unp13.returncode, 0, r_unp13.stdout)

        # (b) `protocol_dsp_gate`: empty `slicer_mode: ""` with `threshold_mode: "fixed_window"`, contradictory modes, & invalid `threshold_mode` rejected
        for idx_p13, bad_pj13 in enumerate(
            (
                '{"pulses_us": [9000.0, 4500.0, 562.0, 562.0, 562.0, 1687.5], "slicer_mode": "", "threshold_mode": "fixed_window"}',
                '{"pulses_us": [9000.0, 4500.0, 562.0, 562.0, 562.0, 1687.5], "slicer_mode": "leader_normalized", "threshold_mode": "fixed_window"}',
                '{"pulses_us": [9000.0, 4500.0, 562.0, 562.0, 562.0, 1687.5], "slicer_mode": "leader_normalized", "threshold_mode": "bogus_invalid_mode"}',
            )
        ):
            pjp13 = work / f"r13_bad_mode_{idx_p13}.json"
            pjp13.write_text(bad_pj13, encoding="utf-8")
            rp13 = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(pjp13)])
            self.assertEqual(rp13.returncode, 2, bad_pj13)
            self.assertFalse(json.loads(rp13.stdout)["passed"])

        # 15. Round-14 regressions across standalone skill gates
        # (a) `gds_lvs_gate --gate-verilog`: no-space `DLATCH_X1#(1)` / `DSP48E1#(...)`, `generate if (1) DLATCH_X1`, & `{q, z} = {q, d}`
        for idx_g14, bad_gv14 in enumerate(
            (
                "module top(input a, d, en, output y, q); INV_X1 u0 (.A(a), .Y(y)); DLATCH_X1#(1) u_lat (.D(d), .G(en), .Q(q)); DSP48E1#(.AREG(1)) u_dsp (.A(a), .B(d), .P()); endmodule\n",
                "module top(input a, d, en, output y, q); INV_X1 u0 (.A(a), .Y(y)); generate if (1) DLATCH_X1 u_lat (.D(d), .G(en), .Q(q)); endgenerate endmodule\n",
                "module top(input a, d, output y, q, z); INV_X1 u0 (.A(a), .Y(y)); assign {q, z} = {q, d}; endmodule\n",
            )
        ):
            pg14 = work / f"r14_bad_gv_{idx_g14}.v"
            pg14.write_text(bad_gv14, encoding="utf-8")
            rg14 = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(pg14)])
            self.assertEqual(rg14.returncode, 2, bad_gv14)
            self.assertFalse(json.loads(rg14.stdout)["passed"])

        # (b) `lut_compiler_gate`: IEEE 1800 §6.20.2 untyped `parameter`/`localparam` signedness & `#delay` / strength / ANSI port feedback
        clean_p14 = work / "r14_clean_param.sv"
        clean_p14.write_text(
            "module clean_param #(parameter N = 8) (\n"
            "  input wire clk,\n"
            "  input wire signed [13:0] feat,\n"
            "  output logic hit\n"
            ");\n"
            "  localparam THR = -14'sd50;\n"
            "  always_comb begin\n"
            "    hit = (feat <= THR);\n"
            "    for (int i = 0; i < N; i = i + 1) begin\n"
            "      hit = hit & (feat >= THR);\n"
            "    end\n"
            "  end\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_cp14 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(clean_p14), "--max-carry-adders", "0"])
        self.assertEqual(r_cp14.returncode, 0, r_cp14.stdout)

        for idx_lp14, (bad_lp14, exp_reg14) in enumerate(
            (
                ("module bad_neg_param(input wire [13:0] u_feat, output wire hit); localparam THR = -50; assign hit = (u_feat <= THR); endmodule\n", "BIT_EXACT_PARITY_DRIFT"),
                ("module bad_u_param(input wire signed [13:0] s_feat, output wire hit); localparam THR = 14'd50; assign hit = (s_feat <= THR); endmodule\n", "BIT_EXACT_PARITY_DRIFT"),
                ("module m1(input wire en, input wire d, output wire q); assign #1 q = en ? d : q; endmodule\n", "PHYSICAL_DRC_LVS_VIOLATION"),
                ("module m2(input wire en, input wire d, output wire q); assign (strong1, pull0) q = en ? d : q; endmodule\n", "PHYSICAL_DRC_LVS_VIOLATION"),
                ("module m3(input wire en, input wire d, output wire q = en ? d : q); endmodule\n", "PHYSICAL_DRC_LVS_VIOLATION"),
            )
        ):
            plp14 = work / f"r14_bad_lut_{idx_lp14}.sv"
            plp14.write_text(bad_lp14, encoding="utf-8")
            rlp14 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(plp14)])
            self.assertEqual(rlp14.returncode, 2, bad_lp14)
            self.assertEqual(json.loads(rlp14.stdout)["regime"], exp_reg14)

        # 16. Round-15 regressions across standalone skill gates
        # (a) `gds_lvs_gate`: 2-hop continuous-assign cycle, 1,100-module hierarchy chain (exit 2/0 JSON, never RecursionError!), & 0-area collinear GDSII needle
        two_hop_gv = work / "r15_two_hop_gv.v"
        two_hop_gv.write_text(
            "module top(input a, output y, q); wire q_fb = q; INV_X1 u0 (.A(a), .Y(y)); assign q = q_fb; endmodule\n",
            encoding="utf-8",
        )
        r_2hop_gv = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(two_hop_gv)])
        self.assertEqual(r_2hop_gv.returncode, 2, r_2hop_gv.stdout)
        self.assertFalse(json.loads(r_2hop_gv.stdout)["passed"])

        deep_chain_gv = work / "r15_deep_chain_1100.v"
        chain_mods = ["module m1100(input a, output y); INV_X1 u0 (.A(a), .Y(y)); endmodule"]
        for k_m in range(1099, -1, -1):
            chain_mods.append(f"module m{k_m}(input a, output y); m{k_m + 1} u0 (.a(a), .y(y)); endmodule")
        deep_chain_gv.write_text("\n".join(chain_mods) + "\n", encoding="utf-8")
        r_deep_gv = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(deep_chain_gv)])
        self.assertEqual(r_deep_gv.returncode, 2, r_deep_gv.stderr)
        self.assertFalse(json.loads(r_deep_gv.stdout)["passed"])

        needle_py = (
            "import gds_lvs_gate, json, struct\n"
            "gds_b, die_j, _ = gds_lvs_gate._build_demo_mini_wafer(break_net2_route=True)\n"
            "buf = bytearray(gds_b[:-8])\n"
            "pts = [(1660, 2200), (3560, 2540), (1660, 2200), (1660, 2200)]\n"
            "buf += struct.pack('>HBB', 4, 0x08, 0x00) + struct.pack('>HBBh', 6, 0x0D, 0x02, 70) + struct.pack('>HBBh', 6, 0x0E, 0x02, 20)\n"
            "buf += struct.pack('>HBB8i', 36, 0x10, 0x03, *[c for p in pts for c in p]) + struct.pack('>HBB', 4, 0x11, 0x00)\n"
            "bad_gds = bytes(buf) + gds_b[-8:]\n"
            "res = gds_lvs_gate.evaluate_gds_lvs_gate(gds_bytes=bad_gds, die_layout=die_j)\n"
            "print(json.dumps({'passed': res['passed']}))\n"
        )
        r_needle = subprocess.run(
            [sys.executable, "-c", needle_py],
            cwd=str(mini_script_dir),
            capture_output=True,
            text=True,
            env={**os.environ, "TMPDIR": "/tmp"},
        )
        self.assertEqual(r_needle.returncode, 0, r_needle.stderr)
        self.assertEqual(json.loads(r_needle.stdout), {"passed": False})

        # (b) `lut_compiler_gate`: `|=` latch, disjoint `for`-loop index latch, 2-hop cycles, unsigned fn return, `unsigned'()`, `10 - 60` localparam, & multi-line `-` / `-a`
        for idx_l15, (bad_l15, extra_args15, exp_reg15) in enumerate(
            (
                ("module m1(input wire en, d, output logic q); always_comb begin if (en) q = d; else q |= 1'b0; end endmodule\n", [], "PHYSICAL_DRC_LVS_VIOLATION"),
                ("module m2(input wire en, input wire [1:0] d, output logic [1:0] y); always_comb begin for (int i = 0; i < 1; i = i + 1) y[i] = d[0]; if (en) for (int i = 1; i < 2; i = i + 1) y[i] = d[1]; end endmodule\n", [], "PHYSICAL_DRC_LVS_VIOLATION"),
                ("module m3(input wire en, d, output wire q); wire q_fb = q; assign q = en ? d : q_fb; endmodule\n", [], "PHYSICAL_DRC_LVS_VIOLATION"),
                ("module m4a(input wire signed [13:0] feat, output wire h); function automatic [13:0] id_u(input logic signed [13:0] x); id_u = x; endfunction assign h = (id_u(feat) <= -14'sd50); endmodule\n", [], "BIT_EXACT_PARITY_DRIFT"),
                ("module m4b(input wire signed [13:0] feat, output wire h); assign h = (unsigned'(feat) <= -14'sd50); endmodule\n", [], "BIT_EXACT_PARITY_DRIFT"),
                ("module m4c(input wire [13:0] u_feat, output wire h); localparam THR = 10 - 60; assign h = (u_feat <= THR); endmodule\n", [], "BIT_EXACT_PARITY_DRIFT"),
                ("module m5(input wire signed [13:0] a, output wire signed [13:0] y); assign y = a\n  - 14'sd50\n  - 14'sd25\n  - 14'sd10; endmodule\n", ["--max-carry-adders", "0"], "CARRY_CHAIN_BLOAT"),
                ("module m6(input wire signed [13:0] a, output wire signed [13:0] y); assign y = -a; endmodule\n", ["--max-carry-adders", "0", "--verify-yosys"], "CARRY_CHAIN_BLOAT"),
            )
        ):
            pl15 = work / f"r15_bad_lut_{idx_l15}.sv"
            pl15.write_text(bad_l15, encoding="utf-8")
            rl15 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pl15), *extra_args15])
            self.assertEqual(rl15.returncode, 2, bad_l15)
            self.assertEqual(json.loads(rl15.stdout)["regime"], exp_reg15)

        # 17. Round-16 regressions across all 3 standalone skill gates
        # (a) P0-3: L-shaped non-rectangular GDSII `BOUNDARY` missing VIA2 #2 rejected via exact scanline decomposition,
        #     AND cyclic `SREF` (`CYC_A <-> CYC_B` beneath `top`) rejected cleanly
        lshape_py = (
            "import gds_lvs_gate, json, struct\n"
            "gds_b, die_j, _ = gds_lvs_gate._build_demo_mini_wafer(break_net2_route=True)\n"
            "buf = bytearray(gds_b[:-8])\n"
            "pts = [(1660,1000),(3560,1000),(3560,1160),(1820,1160),(1820,2540),(1660,2540),(1660,1000)]\n"
            "buf += struct.pack('>HBB', 4, 0x08, 0x00) + struct.pack('>HBBh', 6, 0x0D, 0x02, 70) + struct.pack('>HBBh', 6, 0x0E, 0x02, 20)\n"
            "buf += struct.pack('>HBB14i', 60, 0x10, 0x03, *[c for p in pts for c in p]) + struct.pack('>HBB', 4, 0x11, 0x00)\n"
            "bad_gds = bytes(buf) + gds_b[-8:]\n"
            "r_p = gds_lvs_gate.evaluate_gds_lvs_gate(gds_bytes=bad_gds, die_layout=die_j)\n"
            "r_s = gds_lvs_gate.evaluate_gds_lvs_gate(gds_bytes=bad_gds)\n"
            "clean_gds, _, _ = gds_lvs_gate._build_demo_mini_wafer()\n"
            "def mk_sr(s, t):\n"
            "    sb = s.encode() + (b'\\x00' if len(s)%2 else b'')\n"
            "    tb = t.encode() + (b'\\x00' if len(t)%2 else b'')\n"
            "    return (struct.pack('>HBB12h', 28, 5, 2, *([0]*12)) + struct.pack('>HBB', 4+len(sb), 6, 6) + sb\n"
            "            + struct.pack('>HBB', 4, 10, 0) + struct.pack('>HBB', 4+len(tb), 18, 6) + tb\n"
            "            + struct.pack('>HBB2i', 12, 16, 3, 0, 0) + struct.pack('>HBB', 4, 17, 0) + struct.pack('>HBB', 4, 7, 0))\n"
            "cyc_gds = clean_gds[:-4] + mk_sr('CYC_A', 'CYC_B') + mk_sr('CYC_B', 'CYC_A') + clean_gds[-4:]\n"
            "r_c = gds_lvs_gate.evaluate_gds_lvs_gate(gds_bytes=cyc_gds)\n"
            "print(json.dumps({'pair': r_p['passed'], 'std': r_s['passed'], 'cyc': r_c['passed']}))\n"
        )
        r_lshape = subprocess.run(
            [sys.executable, "-c", lshape_py],
            cwd=str(mini_script_dir),
            capture_output=True,
            text=True,
            env={**os.environ, "TMPDIR": "/tmp"},
        )
        self.assertEqual(r_lshape.returncode, 0, r_lshape.stderr)
        self.assertEqual(json.loads(r_lshape.stdout), {"pair": False, "std": False, "cyc": False})

        # (b) P0-4: 1,150-wire acyclic chain & 1,500-deep JSON never raise RecursionError across any standalone gate
        chain_1150_p = work / "r16_chain_1150.sv"
        chain_1150_p.write_text(
            "module chain1150(input wire w1150, output wire w0000);\n"
            + "\n".join(f"  wire w{i_w:04d}; assign w{i_w:04d} = w{i_w + 1:04d};" for i_w in range(1, 1150))
            + "\n  assign w0000 = w0001;\nendmodule\n",
            encoding="utf-8",
        )
        r_c1150 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(chain_1150_p)])
        self.assertEqual(r_c1150.returncode, 0, r_c1150.stdout)
        gate_chain_1150_p = work / "r16_gate_chain_1150.v"
        gate_chain_1150_p.write_text(
            "module chain1150(input wire w1150, output wire w0000);\n"
            + "\n".join(f"  wire w{i_w:04d}; assign w{i_w:04d} = w{i_w + 1:04d};" for i_w in range(1, 1150))
            + "\n  BUF_X1 u_buf (.A(w0001), .Y(w0000));\nendmodule\n",
            encoding="utf-8",
        )
        r_g1150 = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(gate_chain_1150_p)])
        self.assertEqual(r_g1150.returncode, 0, r_g1150.stdout)

        deep_1500_p = work / "r16_deep_1500.json"
        deep_1500_p.write_text('{"a":' * 1500 + "0" + "}" * 1500, encoding="utf-8")
        m3_id_r16 = (ROOT / "build" / "latest_m3.txt").read_text(encoding="utf-8").strip()
        ir_gds_r16 = ROOT / "build" / m3_id_r16 / "asic" / "dies" / "ir_pulse_ai_core.gds"
        for sk_dir, sk_py, sk_args in (
            ("lut-silicon-compiler", "lut_compiler_gate.py", ["--dataset", str(deep_1500_p)]),
            ("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gds", str(ir_gds_r16), "--die-json", str(deep_1500_p)]),
            ("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(deep_1500_p)]),
        ):
            r_dj = self._run_isolated_gate(sk_dir, sk_py, sk_args)
            self.assertEqual(r_dj.returncode, 2, f"{sk_py}: {r_dj.stderr}")
            self.assertFalse(json.loads(r_dj.stdout)["passed"])

        # (c) P1-2 & P2-1 in `lut_compiler_gate`: 2-hop NBA latch, dynamic/partial `for` latches, `-(145)`, `$mux`/`$alu`,
        #     bit-vs-vector clean mux (`exit 0`), and `"regime"` key on missing-file errors
        for idx_l16, (bad_l16, extra16, exp_r16) in enumerate(
            (
                ("module nba_two_hop(input wire en, d, output reg q); reg q_fb; always @(*) begin q_fb <= q; if (en) q <= d; else q <= q_fb; end endmodule\n", [], "PHYSICAL_DRC_LVS_VIOLATION"),
                ("module dyn_for(input wire en, d, output logic q); always_comb for (int unsigned i = 0; i < en; i = i + 1) q = d; endmodule\n", [], "PHYSICAL_DRC_LVS_VIOLATION"),
                ("module half_for(input wire [3:0] d, output logic [3:0] y); localparam HALF = 2; always_comb for (int i = 0; i < HALF; i++) y[i] = d[i]; endmodule\n", [], "PHYSICAL_DRC_LVS_VIOLATION"),
                ("module neg_p(input wire [13:0] u_feat, output wire hit); assign hit = (u_feat <= -(145)); endmodule\n", [], "BIT_EXACT_PARITY_DRIFT"),
                ("module y_cells(input wire [3:0] a, b, input wire s, output wire [3:0] y); $mux #(.WIDTH(4)) u_m (.A(a), .B(b), .S(s), .Y(y)); endmodule\n", [], "PHYSICAL_DRC_LVS_VIOLATION"),
            )
        ):
            pl16 = work / f"r16_bad_{idx_l16}.sv"
            pl16.write_text(bad_l16, encoding="utf-8")
            rl16 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pl16), *extra16])
            self.assertEqual(rl16.returncode, 2, bad_l16)
            self.assertEqual(json.loads(rl16.stdout)["regime"], exp_r16)

        bvm_p = work / "r16_clean_bvm.sv"
        bvm_p.write_text(
            "module clean_mux(input wire en, input wire [1:0] d, output logic [1:0] y);\n"
            "  always_comb if (en) begin y[0] = d[1]; y[1] = d[0]; end else y = 2'b00;\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_bvm = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(bvm_p)])
        self.assertEqual(r_bvm.returncode, 0, r_bvm.stdout)

        r_miss_sv = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(work / "no_such_r16.sv")])
        self.assertEqual(r_miss_sv.returncode, 2)
        self.assertIn("regime", json.loads(r_miss_sv.stdout))

        # 18. Round-17 regressions across all 3 standalone skill gates
        # (a) `always @*` latches, `(10-60)>>>1`, `uwire`, `x*x <= 4'b2`, zero-space `$mux#(...)u_m`/`$add#(...)u_a`,
        #     wide 16384-bit ROM, clean `(feat >>> 2'd1) <= -14'sd50`, part-select mux, bit-rev `for` loop,
        #     and CLI `--sv planted_mul.sv --dataset missing.jsonl` Priority-1 `DSP_MULTIPLIER_TRAP`
        for idx_l17, (bad_l17, extra17, exp_r17) in enumerate(
            (
                ("module l_at1(input wire en, d, output reg q); always @* if (en) q = d; endmodule\n", [], "PHYSICAL_DRC_LVS_VIOLATION"),
                ("module l_at2(input wire en, d, output reg y, q); always @* begin y = 1'b0; if (en) q = d; end endmodule\n", [], "PHYSICAL_DRC_LVS_VIOLATION"),
                ("module mul_bad(input wire signed [3:0] x, output wire y); assign y = (x * x <= 4'b2); endmodule\n", [], "DSP_MULTIPLIER_TRAP"),
                ("module neg_sh(input wire [13:0] u_feat, output wire h); localparam THR = (10 - 60) >>> 1; assign h = (u_feat <= THR); endmodule\n", [], "BIT_EXACT_PARITY_DRIFT"),
                ("module uw_tr(input wire signed [13:0] s, output wire h); uwire [13:0] u = 14'd50; assign h = (s <= u); endmodule\n", [], "BIT_EXACT_PARITY_DRIFT"),
                ("module ys1(input wire [3:0] a, b, input wire s, output wire [3:0] y); $mux#(.WIDTH(4))u_m(.A(a), .B(b), .S(s), .Y(y)); endmodule\n", [], "PHYSICAL_DRC_LVS_VIOLATION"),
                ("module ys2(input wire [3:0] a, b, output wire [3:0] y); INV_X1 u0 (.A(a[0]), .Y(y[0])); $add#(.A_WIDTH(4))u_a(.A(a), .B(b), .Y()); endmodule\n", ["--max-carry-adders", "0"], "PHYSICAL_DRC_LVS_VIOLATION"),
            )
        ):
            pl17 = work / f"r17_bad_{idx_l17}.sv"
            pl17.write_text(bad_l17, encoding="utf-8")
            rl17 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pl17), *extra17])
            self.assertEqual(rl17.returncode, 2, bad_l17)
            self.assertEqual(json.loads(rl17.stdout)["regime"], exp_r17)

        for idx_c17, clean_l17 in enumerate(
            (
                f"module wrom(input wire [3:0] a, output wire h); localparam [16383:0] ROM = 16384'h1{'0' * 4095}; assign h = (ROM[a] == 1'b1); endmodule\n",
                "module ccord(input wire signed [13:0] feat, input wire [2:0] shamt, output wire h); assign h = ((feat >>> 2'd1) <= -14'sd50) & ((feat >>> shamt) <= 14'sd20); endmodule\n",
                "module cpsel(input wire en, input wire [3:0] d, output logic [3:0] y); always_comb if (en) begin y[3:2] = d[1:0]; y[1:0] = d[3:2]; end else y = 4'b0000; endmodule\n",
                "module cbrev(input wire [3:0] d, output logic [3:0] y); always_comb for (int i = 0; i < 4; i = i + 1) y[3 - i] = d[i]; endmodule\n",
            )
        ):
            pc17 = work / f"r17_clean_{idx_c17}.sv"
            pc17.write_text(clean_l17, encoding="utf-8")
            rc17 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pc17)])
            self.assertEqual(rc17.returncode, 0, f"{clean_l17}: {rc17.stdout}")

        planted_mul_p = work / "r17_planted_mul.sv"
        planted_mul_p.write_text("module m(input wire [7:0] a, b, output wire [15:0] y); assign y = a * b; endmodule\n", encoding="utf-8")
        r_p1_lut = self._run_isolated_gate(
            "lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(planted_mul_p), "--dataset", str(work / "missing_ds.jsonl")]
        )
        self.assertEqual(r_p1_lut.returncode, 2)
        self.assertEqual(json.loads(r_p1_lut.stdout)["regime"], "DSP_MULTIPLIER_TRAP")

        r_p1_dsp = self._run_isolated_gate(
            "protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(planted_mul_p), "--pulses-json", str(work / "missing_p.json")]
        )
        self.assertEqual(r_p1_dsp.returncode, 2)
        self.assertEqual(json.loads(r_p1_dsp.stdout)["regime"], "DSP_MULTIPLIER_TRAP")

        # (b) `gds_lvs_gate`: post-`endgenerate`/`end : blk` cell smuggling & SREF-embedded VIA1/VIA2/MET2 smuggling
        endgen_v = work / "r17_endgen_smuggle.v"
        endgen_v.write_text(
            "module top(input a, d, en, output y, q, sw);\n"
            "  INV_X1 u0 (.A(a), .Y(y));\n"
            "  generate endgenerate DLATCH_X1 u_lat (.D(d), .G(en), .Q(q));\n"
            "  generate endgenerate tranif1 (sw, d, en);\n"
            "  generate if (1) begin : blk end : blk DLATCH_X1 u_lat2 (.D(d), .G(en), .Q()); endgenerate\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_eg = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(endgen_v)])
        self.assertEqual(r_eg.returncode, 2)
        self.assertFalse(json.loads(r_eg.stdout)["passed"])

        sref_via_py = (
            "import gds_lvs_gate, json, struct\n"
            "gds_b, die_j, _ = gds_lvs_gate._build_demo_mini_wafer()\n"
            "idx = gds_b.index(b'\\x00\\x04\\x07\\x00')\n"
            "def mk_r(ly, dt, x0, y0, x1, y1):\n"
            "    return (struct.pack('>HBB', 4, 8, 0) + struct.pack('>HBBh', 6, 13, 2, ly) + struct.pack('>HBBh', 6, 14, 2, dt)\n"
            "            + struct.pack('>HBB10i', 44, 16, 3, x0, y0, x1, y0, x1, y1, x0, y1, x0, y0) + struct.pack('>HBB', 4, 17, 0))\n"
            "bad = gds_b[:idx] + mk_r(68, 44, 100, 700, 220, 820) + mk_r(69, 44, 100, 700, 220, 820) + mk_r(69, 20, -5000, -5000, 10000, 10000) + gds_b[idx:]\n"
            "rp = gds_lvs_gate.evaluate_gds_lvs_gate(gds_bytes=bad, die_layout=die_j)\n"
            "rs = gds_lvs_gate.evaluate_gds_lvs_gate(gds_bytes=bad)\n"
            "print(json.dumps({'pair': rp['passed'], 'std': rs['passed']}))\n"
        )
        r_svia = subprocess.run(
            [sys.executable, "-c", sref_via_py],
            cwd=str(mini_script_dir),
            capture_output=True,
            text=True,
            env={**os.environ, "TMPDIR": "/tmp"},
        )
        self.assertEqual(r_svia.returncode, 0, r_svia.stderr)
        self.assertEqual(json.loads(r_svia.stdout), {"pair": False, "std": False})

        # 19. Round-18 regressions across all standalone skill gates & 2-level SREF hierarchy
        for idx_l18, (bad_l18, exp_r18) in enumerate(
            (
                ("module fw(input wire en, d, output logic [1:0] q); wire q_fb = q[0]; always_comb begin q[0] = en ? d : q_fb; for (int i = 1; i < 2; i = i + 1) q[i] = 1'b0; end endmodule\n", "PHYSICAL_DRC_LVS_VIOLATION"),
                ("module ps #(parameter W = 2) (input wire en, d, output wire [W-1:0] q); wire [W-1:0] q_fb; assign q_fb[W-1:1] = 1'b0; assign q_fb[0] = en ? d : (|q); assign q[W-1:1] = 1'b0; assign q[0] = q_fb[0]; endmodule\n", "PHYSICAL_DRC_LVS_VIOLATION"),
                ("module cf(input wire [3:0] d, skip, output logic [3:0] y); always_comb begin for (int i = 0; i < 4; i = i + 1) begin if (skip[i]) continue; y[i] = d[i]; end end endmodule\n", "PHYSICAL_DRC_LVS_VIOLATION"),
                ("module m(input wire [7:0] a, b, output logic [15:0] y);\n  assign y = a * b;\n  always_comb " + ("begin " * 260) + ("end " * 260) + "\nendmodule\n", "DSP_MULTIPLIER_TRAP"),
                ("module ap(input signed [13:0] s_a, [13:0] u_b, output wire hit); assign hit = (s_a <= u_b); endmodule\n", "BIT_EXACT_PARITY_DRIFT"),
                ("module iw(input wire signed [13:0] s_feat, input wire a, b, output wire hit); assign u_tmp = a ^ b; assign hit = (s_feat <= u_tmp); endmodule\n", "BIT_EXACT_PARITY_DRIFT"),
            )
        ):
            pl18 = work / f"r18_bad_{idx_l18}.sv"
            pl18.write_text(bad_l18, encoding="utf-8")
            rl18 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pl18)])
            self.assertEqual(rl18.returncode, 2, bad_l18)
            self.assertEqual(json.loads(rl18.stdout)["regime"], exp_r18)

        nc_p = work / "r18_nested_cast_ok.sv"
        nc_p.write_text("module nc(input wire signed [13:0] s_a, output wire hit); assign hit = ($unsigned($signed(s_a) >>> 2) <= 14'd50); endmodule\n", encoding="utf-8")
        r_nc = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(nc_p)])
        self.assertEqual(r_nc.returncode, 0, r_nc.stdout)

        for idx_g18, bad_gv18 in enumerate(
            (
                "module top(input a, d, en, output y, q); INV_X1 u0 (.A(a), .Y(y)); generate begin : \\blk$1 DLATCH_X1 u_bad (.A(a), .B(d), .Y(q)); end endgenerate endmodule\n",
                "module top(input a, d, en, output y, q); INV_X1 u0 (.A(a), .Y(y)); generate begin : \\blk$1 tranif1 u_sw (q, d, en); end endgenerate endmodule\n",
                "module top(input a, d, output y, output [1:0] q); INV_X1 u0 (.A(a), .Y(y)); wire [1:0] q_fb; assign q_fb = q; assign q[0] = q_fb[0]; assign q[1] = d; endmodule\n",
            )
        ):
            pg18 = work / f"r18_bad_gv_{idx_g18}.v"
            pg18.write_text(bad_gv18, encoding="utf-8")
            rg18 = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(pg18)])
            self.assertEqual(rg18.returncode, 2, bad_gv18)

        # Valid 2-level SREF hierarchy (`mini_wafer_top -> SUBBLOCK@(0,0) -> {INV_X1, FILL_X1, NAND2_X1 + routes}`) passes BOTH `gds_lvs_gate` and `silicon_foundry gate`!
        hier2_py = (
            "import gds_lvs_gate, json, struct\n"
            "from pathlib import Path\n"
            "gds_b, die_j, _ = gds_lvs_gate._build_demo_mini_wafer()\n"
            "# Rename original `mini_wafer_top` STRNAME to `SUBBLOCK_` (even length 10 -> `SUBBLOCK\\x00\\x00` vs `mini_wafer_top` 14)\n"
            "old_hdr = struct.pack('>HBB', 18, 6, 6) + b'mini_wafer_top'\n"
            "new_hdr = struct.pack('>HBB', 12, 6, 6) + b'SUBBLOCK'\n"
            "assert old_hdr in gds_b\n"
            "sub_gds = gds_b.replace(old_hdr, new_hdr, 1)\n"
            "top_nm = b'mini_wafer_top'\n"
            "sub_nm = b'SUBBLOCK'\n"
            "top_str = (\n"
            "    struct.pack('>HBB12h', 28, 5, 2, *([0]*12))\n"
            "    + struct.pack('>HBB', 4 + len(top_nm), 6, 6) + top_nm\n"
            "    + struct.pack('>HBB', 4, 8, 0) + struct.pack('>HBBh', 6, 13, 2, 81) + struct.pack('>HBBh', 6, 14, 2, 4)\n"
            "    + struct.pack('>HBB10i', 44, 16, 3, 0, 0, die_j['die_width_nm'], 0, die_j['die_width_nm'], die_j['die_height_nm'], 0, die_j['die_height_nm'], 0, 0)\n"
            "    + struct.pack('>HBB', 4, 17, 0)\n"
            "    + struct.pack('>HBB', 4, 10, 0) + struct.pack('>HBB', 4 + len(sub_nm), 18, 6) + sub_nm\n"
            "    + struct.pack('>HBB2i', 12, 16, 3, 0, 0) + struct.pack('>HBB', 4, 17, 0)\n"
            "    + struct.pack('>HBB', 4, 7, 0)\n"
            ")\n"
            "hier_gds = sub_gds[:-4] + top_str + sub_gds[-4:]\n"
            "Path('hier2.gds').write_bytes(hier_gds)\n"
            "Path('hier2.json').write_text(json.dumps(die_j), encoding='utf-8')\n"
            "rp = gds_lvs_gate.evaluate_gds_lvs_gate(gds_bytes=hier_gds, die_layout=die_j)\n"
            "rs = gds_lvs_gate.evaluate_gds_lvs_gate(gds_bytes=hier_gds)\n"
            "print(json.dumps({'pair': rp['passed'], 'std': rs['passed']}))\n"
        )
        r_h2 = subprocess.run(
            [sys.executable, "-c", hier2_py],
            cwd=str(mini_script_dir),
            capture_output=True,
            text=True,
            env={**os.environ, "TMPDIR": "/tmp"},
        )
        self.assertEqual(r_h2.returncode, 0, r_h2.stderr)
        self.assertEqual(json.loads(r_h2.stdout), {"pair": True, "std": True})

        old_ir_nm = b"ir_pulse_ai_core"
        old_ir_hdr = struct.pack(">HBB", 4 + len(old_ir_nm), 6, 6) + old_ir_nm
        sub_ir_nm = b"SUBBLOCK"
        new_ir_hdr = struct.pack(">HBB", 4 + len(sub_ir_nm), 6, 6) + sub_ir_nm
        self.assertIn(old_ir_hdr, orig_gds)
        sub_ir_gds = orig_gds.replace(old_ir_hdr, new_ir_hdr, 1)
        ir_die_j = json.loads((self.m3_dies_dir / "ir_pulse_ai_core.json").read_text(encoding="utf-8"))
        top_ir_str = (
            struct.pack(">HBB12h", 28, 5, 2, *([0] * 12))
            + struct.pack(">HBB", 4 + len(old_ir_nm), 6, 6)
            + old_ir_nm
            + struct.pack(">HBB", 4, 8, 0)
            + struct.pack(">HBBh", 6, 13, 2, 81)
            + struct.pack(">HBBh", 6, 14, 2, 4)
            + struct.pack(
                ">HBB10i",
                44,
                16,
                3,
                0,
                0,
                int(ir_die_j["die_width_nm"]),
                0,
                int(ir_die_j["die_width_nm"]),
                int(ir_die_j["die_height_nm"]),
                0,
                int(ir_die_j["die_height_nm"]),
                0,
                0,
            )
            + struct.pack(">HBB", 4, 17, 0)
            + struct.pack(">HBB", 4, 10, 0)
            + struct.pack(">HBB", 4 + len(sub_ir_nm), 18, 6)
            + sub_ir_nm
            + struct.pack(">HBB2i", 12, 16, 3, 0, 0)
            + struct.pack(">HBB", 4, 17, 0)
            + struct.pack(">HBB", 4, 7, 0)
        )
        hier_ir_p = work / "hier2_ir_pulse_ai_core.gds"
        hier_ir_p.write_bytes(sub_ir_gds[:-4] + top_ir_str + sub_ir_gds[-4:])
        r_h2_skill_ir = self._run_isolated_gate(
            "cmos-gds-tapeout",
            "gds_lvs_gate.py",
            ["--gds", str(hier_ir_p), "--die-json", str(self.m3_dies_dir / "ir_pulse_ai_core.json")],
        )
        self.assertEqual(r_h2_skill_ir.returncode, 0, r_h2_skill_ir.stdout)
        r_h2_foundry = subprocess.run(
            [
                sys.executable,
                "-m",
                "silicon_foundry",
                "gate",
                "--gds",
                str(hier_ir_p),
                "--die-json",
                str(self.m3_dies_dir / "ir_pulse_ai_core.json"),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            env={**os.environ, "TMPDIR": "/tmp"},
        )
        self.assertEqual(r_h2_foundry.returncode, 0, r_h2_foundry.stdout)
        self.assertTrue(json.loads(r_h2_foundry.stdout)["passed"])

        # 20. Round-19 regressions across all 3 standalone skill gates (MET3 power shorts/opens, >4300-digit hex + *, for-break, param sign_ext, protocol_dsp_gate priority)
        def _mk_r19_rect(ly_i: int, dt_i: int, x0_i: int, y0_i: int, x1_i: int, y1_i: int) -> bytes:
            return (
                struct.pack(">HBB", 4, 8, 0)
                + struct.pack(">HBBh", 6, 13, 2, ly_i)
                + struct.pack(">HBBh", 6, 14, 2, dt_i)
                + struct.pack(">HBB10i", 44, 16, 3, x0_i, y0_i, x1_i, y0_i, x1_i, y1_i, x0_i, y1_i, x0_i, y0_i)
                + struct.pack(">HBB", 4, 17, 0)
            )

        vss_m3_r19 = _mk_r19_rect(70, 20, 6040, 6880, 6400, 36800)
        vdd_m3_r19 = _mk_r19_rect(70, 20, 45880, 6880, 46240, 36800)
        for idx_p19, bad_g19 in enumerate(
            (
                orig_gds.replace(
                    vss_m3_r19,
                    _mk_r19_rect(70, 20, 6040, 6880, 6400, 21800)
                    + _mk_r19_rect(70, 20, 6040, 21880, 6400, 43670)
                    + _mk_r19_rect(70, 20, 6040, 43620, 46240, 43670)
                    + _mk_r19_rect(70, 20, 45880, 36800, 46240, 43670),
                    1,
                ),
                orig_gds.replace(
                    vss_m3_r19,
                    _mk_r19_rect(70, 20, 6040, 6880, 6400, 21800)
                    + _mk_r19_rect(70, 20, 6040, 21880, 6400, 43600)
                    + _mk_r19_rect(70, 20, 5140, 43500, 6400, 43600),
                    1,
                ),
                orig_gds.replace(vss_m3_r19, b"", 1).replace(vdd_m3_r19, b"", 1),
            )
        ):
            pg19 = work / f"r19_pwr_bad_{idx_p19}.gds"
            pg19.write_bytes(bad_g19)
            rg19 = self._run_isolated_gate(
                "cmos-gds-tapeout",
                "gds_lvs_gate.py",
                ["--gds", str(pg19), "--die-json", str(self.m3_dies_dir / "ir_pulse_ai_core.json")],
            )
            self.assertEqual(rg19.returncode, 2, idx_p19)
            self.assertFalse(json.loads(rg19.stdout)["passed"])

        gv_sext_p = work / "r19_gv_sign_ext.v"
        gv_sext_p.write_text(
            "module sign_ext #(parameter int W = 4) (input wire [W-2:0] lo, input wire a, output wire y, output wire [W-1:0] bus);\n"
            "  INV_X1 u0 (.A(a), .Y(y));\n  assign bus[W-2:0] = lo;\n  assign bus[W-1] = bus[W-2];\nendmodule\n",
            encoding="utf-8",
        )
        r_gv_sext = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(gv_sext_p)])
        self.assertEqual(r_gv_sext.returncode, 0, r_gv_sext.stdout)

        sv_big19_p = work / "r19_sv_big_mul.sv"
        sv_big19_p.write_text(
            "module m(input wire [7:0] a, b, output logic [15:0] p, output logic [3:0] y);\n"
            "  assign p = a * b;\n  localparam BIG = 16384'h" + ("F" * 4000) + ";\n"
            "  always_comb begin y = 4'd0; y[BIG] = 1'b1; end\nendmodule\n",
            encoding="utf-8",
        )
        r_big19 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(sv_big19_p)])
        self.assertEqual(r_big19.returncode, 2)
        self.assertEqual(json.loads(r_big19.stdout)["regime"], "DSP_MULTIPLIER_TRAP")

        sv_brk19_p = work / "r19_for_break.sv"
        sv_brk19_p.write_text(
            "module m(input wire [3:0] d, input wire stop, output logic [3:0] y);\n"
            "  always_comb begin for (int i = 0; i < 4; i = i + 1) begin y[i] = d[i]; if (stop) break; end end\nendmodule\n",
            encoding="utf-8",
        )
        r_brk19 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(sv_brk19_p)])
        self.assertEqual(r_brk19.returncode, 2)
        self.assertEqual(json.loads(r_brk19.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        for idx_se19, se_sv19 in enumerate(
            (
                "module sign_ext #(parameter int W = 4) (input wire [W-2:0] lo, output wire [W-1:0] bus); assign bus[W-2:0] = lo; assign bus[W-1] = bus[W-2]; endmodule\n",
                "module sign_ext_c #(parameter int W = 4) (input wire [W-2:0] lo, output logic [W-1:0] y); always_comb begin y[W-2:0] = lo; y[W-1] = y[W-2]; end endmodule\n",
            )
        ):
            pse19 = work / f"r19_sext_{idx_se19}.sv"
            pse19.write_text(se_sv19, encoding="utf-8")
            r_se19 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pse19)])
            self.assertEqual(r_se19.returncode, 0, r_se19.stdout)

        trunc_0mul_p = work / "r19_trunc_0mul.sv"
        trunc_0mul_p.write_text("module trunc(input wire a, output wire y); assign y = a;\n", encoding="utf-8")
        fw_pulses_p = work / "r19_fw_pulses.json"
        fw_pulses_p.write_text('{"pulses_us": [9000.0, 4500.0, 562.0, 562.0], "threshold_mode": "fixed_window"}', encoding="utf-8")
        r_pd19_both = self._run_isolated_gate(
            "protocol-cloner-dsp",
            "protocol_dsp_gate.py",
            ["--sv", str(trunc_0mul_p), "--pulses-json", str(fw_pulses_p)],
        )
        self.assertEqual(r_pd19_both.returncode, 2)
        self.assertEqual(json.loads(r_pd19_both.stdout)["regime"], "BIT_EXACT_PARITY_DRIFT")
        r_pd19_trunc = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(trunc_0mul_p)])
        self.assertEqual(r_pd19_trunc.returncode, 2)
        self.assertEqual(json.loads(r_pd19_trunc.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        # 21. Round-20 regressions across all 3 standalone skill gates (`if(q)`/`case(q)` + `yosys check -assert`,
        #     `gds_lvs_gate` `--gate-verilog` Priority-1 `DSP_MULTIPLIER_TRAP`, `protocol_dsp_gate` >1e308 int & `--out`,
        #     and >4300-digit numeric string `group_id` cohorts)
        for idx_sr20, sr_sv20 in enumerate(
            (
                "module sr_if(input wire en, d, output logic q); always_comb begin if (en) q = d; else if (q) q = 1'b1; else q = 1'b0; end endmodule\n",
                "module sr_cs(input wire en, d, output logic q); always_comb begin if (en) q = d; else case (q) 1'b1: q = 1'b1; default: q = 1'b0; endcase end endmodule\n",
                "module sr_2h(input wire en, d, output logic q); wire q_fb = q; always_comb begin if (en) q = d; else if (q_fb) q = 1'b1; else q = 1'b0; end endmodule\n",
            )
        ):
            psr20 = work / f"r20_sr_{idx_sr20}.sv"
            psr20.write_text(sr_sv20, encoding="utf-8")
            r_sr20 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(psr20), "--verify-yosys"])
            self.assertEqual(r_sr20.returncode, 2, sr_sv20)
            self.assertEqual(json.loads(r_sr20.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        for idx_gm20, gv_m20 in enumerate(
            (
                "module top(input [7:0] a, b, output [15:0] y); assign y = a * b; endmodule\n",
                "module top(input [7:0] a, b, output [15:0] y); $mul #(.A_WIDTH(8), .B_WIDTH(8), .Y_WIDTH(16)) u_m (.A(a), .B(b), .Y(y)); endmodule\n",
                "module top(input [7:0] a, b, output [15:0] y, output d); INV_X1 u0(.A(a[0]), .Y(d)); DSP48E1 u_dsp (.A(a), .B(b), .P(y)); endmodule\n",
            )
        ):
            pgm20 = work / f"r20_gv_mul_{idx_gm20}.v"
            pgm20.write_text(gv_m20, encoding="utf-8")
            rgm20 = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(pgm20)])
            self.assertEqual(rgm20.returncode, 2, gv_m20)
            self.assertEqual(json.loads(rgm20.stdout)["regime"], "DSP_MULTIPLIER_TRAP")
            rgm20_miss = self._run_isolated_gate(
                "cmos-gds-tapeout",
                "gds_lvs_gate.py",
                ["--gate-verilog", str(pgm20), "--gds", str(work / "missing_r20.gds")],
            )
            self.assertEqual(rgm20_miss.returncode, 2)
            self.assertEqual(json.loads(rgm20_miss.stdout)["regime"], "DSP_MULTIPLIER_TRAP")

        mul20_p = work / "r20_mul.sv"
        mul20_p.write_text("module m(input wire [7:0] a, b, output wire [15:0] y); assign y = a * b; endmodule\n", encoding="utf-8")
        huge20_p = work / "r20_huge_int.json"
        huge20_p.write_text('{"pulses_us": [9000, 4500, 560, ' + ("9" * 400) + "]}", encoding="utf-8")
        r_huge20 = self._run_isolated_gate(
            "protocol-cloner-dsp",
            "protocol_dsp_gate.py",
            ["--sv", str(mul20_p), "--pulses-json", str(huge20_p)],
        )
        self.assertEqual(r_huge20.returncode, 2)
        self.assertEqual(json.loads(r_huge20.stdout)["regime"], "DSP_MULTIPLIER_TRAP")
        for skill_nm20, scr_nm20, flag_nm20 in (
            ("protocol-cloner-dsp", "protocol_dsp_gate.py", "--sv"),
            ("lut-silicon-compiler", "lut_compiler_gate.py", "--sv"),
            ("cmos-gds-tapeout", "gds_lvs_gate.py", "--gate-verilog"),
        ):
            r_out_err20 = self._run_isolated_gate(skill_nm20, scr_nm20, [flag_nm20, str(mul20_p), "--out", "/dev/null/r20.json"])
            self.assertEqual(r_out_err20.returncode, 2)
            self.assertEqual(json.loads(r_out_err20.stdout)["regime"], "DSP_MULTIPLIER_TRAP", scr_nm20)

        for idx_ds20, ds_rows20 in enumerate(
            (
                [
                    {"group_id": "1" * 4500, "split": "train", "features": {"f0": 10}, "label": 0},
                    {"group_id": "1" * 4500, "split": "train", "features": {"f0": 12}, "label": 0},
                    {"group_id": "2" * 4500, "split": "val", "features": {"f0": 50}, "label": 1},
                    {"group_id": "3" * 4500, "split": "holdout", "features": {"f0": 52}, "label": 1},
                ],
                [
                    {"group_id": "1" * 4500, "split": "train", "features": {"f0": 10}, "label": 0},
                    {"group_id": "3" * 4500, "split": "train", "features": {"f0": 12}, "label": 0},
                    {"group_id": "7" * 4500, "split": "val", "features": {"f0": 50}, "label": 1},
                    {"group_id": "9" * 4500, "split": "holdout", "features": {"f0": 52}, "label": 1},
                ],
            )
        ):
            pds20 = work / f"r20_ds4500_{idx_ds20}.jsonl"
            pds20.write_text("\n".join(json.dumps(r) for r in ds_rows20) + "\n", encoding="utf-8")
            r_ds20 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--dataset", str(pds20)])
            self.assertEqual(r_ds20.returncode, 0, r_ds20.stdout)

        # 22. Round-21 regressions across all 3 standalone skill gates:
        #     unpacked signed arrays & `$unit` typedefs, `uwire`/block-local/incomplete-sensitivity latches,
        #     `$macc_v2`/`$_MUL_` DSP cells, IEEE 1800 Annex B `module xor(...)`, and single `0x0305` `UNITS`
        for idx_c21, bad_c21 in enumerate(
            (
                "module m(input wire signed [13:0] feat [0:1], output wire y); assign y = (feat[0] <= 14'd100); endmodule\n",
                "module m(input wire signed [13:0] feat [0:1], output wire y); assign y = (feat[0][3] <= -2'sd1); endmodule\n",
                "typedef logic signed [13:0] feat_t;\nmodule m(input feat_t f0, output wire y); assign y = (f0 <= 14'd100); endmodule\n",
            )
        ):
            pc21 = work / f"r21_bad_cmp_{idx_c21}.sv"
            pc21.write_text(bad_c21, encoding="utf-8")
            rc21 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pc21)])
            self.assertEqual(rc21.returncode, 2, bad_c21)
            self.assertEqual(json.loads(rc21.stdout)["regime"], "BIT_EXACT_PARITY_DRIFT")

        for idx_g21, good_c21 in enumerate(
            (
                "module m(input wire signed [13:0] feat [0:1], output wire y); assign y = (feat[0] <= -14'sd25); endmodule\n",
                "typedef logic signed [13:0] feat_t;\nmodule m(input feat_t f0, output wire y); assign y = (f0 <= -14'sd25); endmodule\n",
            )
        ):
            pg21 = work / f"r21_good_cmp_{idx_g21}.sv"
            pg21.write_text(good_c21, encoding="utf-8")
            rg21 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pg21)])
            self.assertEqual(rg21.returncode, 0, rg21.stdout)

        for idx_l21, bad_l21 in enumerate(
            (
                "module m(input wire en, d, output wire y); uwire q = en ? d : q; assign y = q; endmodule\n",
                "module m(input wire en, d, output logic q); always_comb begin automatic bit q_fb = q; if (en) q = d; else q = q_fb; end endmodule\n",
                "module m(input wire a, b, output logic y); always @(a) y = a ^ b; endmodule\n",
                "module xor(input wire a, output wire y); assign y = a; endmodule\n",
            )
        ):
            pl21 = work / f"r21_latch_{idx_l21}.sv"
            pl21.write_text(bad_l21, encoding="utf-8")
            rl21 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pl21)])
            self.assertEqual(rl21.returncode, 2, bad_l21)
            self.assertEqual(json.loads(rl21.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        kw_sv21 = work / "r21_kw_dsp.sv"
        kw_sv21.write_text("module xor(input wire a, output wire y); assign y = a; endmodule\n", encoding="utf-8")
        r_kw_dsp21 = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(kw_sv21)])
        self.assertEqual(r_kw_dsp21.returncode, 2)
        self.assertEqual(json.loads(r_kw_dsp21.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        kw_gv21 = work / "r21_kw_mod.v"
        kw_gv21.write_text("module xor(input a, output y); INV_X1 u0(.A(a), .Y(y)); endmodule\n", encoding="utf-8")
        r_kw_gv21 = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(kw_gv21)])
        self.assertEqual(r_kw_gv21.returncode, 2)
        self.assertEqual(json.loads(r_kw_gv21.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        macc21_p = work / "r21_macc_v2.sv"
        macc21_p.write_text(
            "module top(input [7:0] a, b, output [15:0] y); $macc_v2 #(.Y_WIDTH(16)) u_m (.A(a), .B(b), .Y(y)); endmodule\n",
            encoding="utf-8",
        )
        for sk21, sc21, fl21 in (
            ("lut-silicon-compiler", "lut_compiler_gate.py", "--sv"),
            ("protocol-cloner-dsp", "protocol_dsp_gate.py", "--sv"),
            ("cmos-gds-tapeout", "gds_lvs_gate.py", "--gate-verilog"),
        ):
            rm21 = self._run_isolated_gate(sk21, sc21, [fl21, str(macc21_p)])
            self.assertEqual(rm21.returncode, 2, sc21)
            self.assertEqual(json.loads(rm21.stdout)["regime"], "DSP_MULTIPLIER_TRAP", sc21)

        raw_ir21 = (self.m3_dies_dir / "ir_pulse_ai_core.gds").read_bytes()
        u_idx21 = raw_ir21.index(b"\x00\x14\x03\x05")
        u_rec21 = raw_ir21[u_idx21 : u_idx21 + 20]
        bad_int_u21 = b"\x00\x0c\x03\x03\x00\x00\x03\xe8\x00\x00\x00\x01"
        for idx_du21, bad_u_bytes21 in enumerate(
            (
                raw_ir21[: u_idx21 + 20] + u_rec21 + raw_ir21[u_idx21 + 20 :],
                raw_ir21[:u_idx21] + bad_int_u21 + raw_ir21[u_idx21 + 20 :],
            )
        ):
            dup_u21 = work / f"r21_bad_units_{idx_du21}.gds"
            dup_u21.write_bytes(bad_u_bytes21)
            r_du21 = self._run_isolated_gate(
                "cmos-gds-tapeout",
                "gds_lvs_gate.py",
                ["--gds", str(dup_u21), "--die-json", str(self.m3_dies_dir / "ir_pulse_ai_core.json")],
            )
            self.assertEqual(r_du21.returncode, 2, idx_du21)
            self.assertEqual(json.loads(r_du21.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        # 23. Round-22 regressions: stripped top-level MET1 power-rail BOUNDARY in .gds, conditional intermediate + typedef latches,
        #     and function return typedef / formal arg shadowing / static type casts / ternary unpacked array indexing
        strip_m1_py = (
            "import json, struct\n"
            "import gds_lvs_gate\n"
            "clean_gds, clean_die, clean_v = gds_lvs_gate._build_demo_mini_wafer()\n"
            "out, i, in_top = bytearray(), 0, False\n"
            "while i < len(clean_gds):\n"
            "    rlen, rtype, _ = struct.unpack('>HBB', clean_gds[i:i+4])\n"
            "    rec = clean_gds[i:i+rlen]; i += rlen\n"
            "    if rtype == 0x06 and b'mini_wafer_top' in rec:\n"
            "        in_top = True; out.extend(rec); continue\n"
            "    if in_top and rtype == 0x07:\n"
            "        in_top = False; out.extend(rec); continue\n"
            "    if in_top and rtype == 0x08:\n"
            "        elem, layer, dt = bytearray(rec), None, None\n"
            "        while i < len(clean_gds):\n"
            "            elen, etype, _ = struct.unpack('>HBB', clean_gds[i:i+4])\n"
            "            erec = clean_gds[i:i+elen]; i += elen; elem.extend(erec)\n"
            "            if etype == 0x0D: layer = struct.unpack('>h', erec[4:6])[0]\n"
            "            elif etype == 0x0E: dt = struct.unpack('>h', erec[4:6])[0]\n"
            "            elif etype == 0x11: break\n"
            "        if (layer, dt) == (68, 20): continue\n"
            "        out.extend(elem); continue\n"
            "    out.extend(rec)\n"
            "res = gds_lvs_gate.evaluate_gds_lvs_gate(gds_bytes=bytes(out), die_layout=clean_die, gate_verilog_text=clean_v)\n"
            "print(json.dumps({'passed': res['passed'], 'regime': res['regime']}))\n"
        )
        r_sm22 = subprocess.run(
            [sys.executable, "-c", strip_m1_py],
            cwd=str(mini_script_dir),
            capture_output=True,
            text=True,
            env={**os.environ, "TMPDIR": "/tmp"},
        )
        self.assertEqual(r_sm22.returncode, 0, r_sm22.stderr)
        self.assertEqual(json.loads(r_sm22.stdout), {"passed": False, "regime": "PHYSICAL_DRC_LVS_VIOLATION"})

        for idx_l22, bad_l22 in enumerate(
            (
                "module m(input wire en, d, output logic q, tmp); always_comb begin if (!en) tmp = q; if (en) q = d; else q = tmp; tmp = 1'b0; end endmodule\n",
                "typedef logic q_t;\nmodule m(input wire en, d, output wire y); q_t q = en ? d : q; assign y = q; endmodule\n",
                "typedef logic q_t;\nmodule m(input wire en, d, output logic q); always_comb begin automatic q_t q_fb = q; if (en) q = d; else q = q_fb; end endmodule\n",
            )
        ):
            pl22 = work / f"r22_latch_{idx_l22}.sv"
            pl22.write_text(bad_l22, encoding="utf-8")
            rl22 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pl22)])
            self.assertEqual(rl22.returncode, 2, bad_l22)
            self.assertEqual(json.loads(rl22.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        for idx_c22, bad_c22 in enumerate(
            (
                "typedef logic signed [13:0] feat_t;\nmodule m(input wire signed [13:0] x, output wire hit); function automatic feat_t id_s(input feat_t a); id_s = a; endfunction assign hit = (id_s(x) <= 14'd100); endmodule\n",
                "module m(input wire [13:0] x, output wire hit); function automatic [13:0] f(input logic signed [13:0] x); f = x; endfunction assign hit = (x <= -14'sd50); endmodule\n",
                "typedef logic [13:0] u14_t;\nmodule m(input wire signed [13:0] s_x, output wire hit); assign hit = (u14_t'(s_x) <= -14'sd25); endmodule\n",
                "module m(input wire sel, input wire signed [13:0] feat [0:1], output wire hit); assign hit = (feat[sel ? 0 : 1] <= 14'd100); endmodule\n",
            )
        ):
            pc22 = work / f"r22_cmp_{idx_c22}.sv"
            pc22.write_text(bad_c22, encoding="utf-8")
            rc22 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pc22)])
            self.assertEqual(rc22.returncode, 2, bad_c22)
            self.assertEqual(json.loads(rc22.stdout)["regime"], "BIT_EXACT_PARITY_DRIFT")

        # 24. Round-23 regressions across all 3 standalone zero-dependency skill gates:
        #     IEEE 1800 escaped IDs, empty CLI path flags, unclocked `always` / level `always_ff` / empty `@()` / clean `for` loop,
        #     function-local signed vars + unpacked/ternary/fn-arg signed comparators, SREF cell overlap & `--gate-verilog` LVS + strict GDSII framing,
        #     and `--require-guards` bare-wire detection + Split-AC / Sony SIRC drift invariance + `slicer_mode` parity
        esc_smuggle_p = work / "r23_esc_smuggle.sv"
        esc_smuggle_p.write_text(
            "module m(input wire [7:0] a, b, output wire [15:0] y);\n"
            "  wire \\w/*  = 1'b0;\n"
            "  assign y = a * b;\n"
            "  wire \\w*/  = 1'b0;\n"
            "endmodule\n",
            encoding="utf-8",
        )
        for sk_nm, sc_nm in (
            ("lut-silicon-compiler", "lut_compiler_gate.py"),
            ("protocol-cloner-dsp", "protocol_dsp_gate.py"),
        ):
            r_esc = self._run_isolated_gate(sk_nm, sc_nm, ["--sv", str(esc_smuggle_p)])
            self.assertEqual(r_esc.returncode, 2, sk_nm)
            self.assertEqual(json.loads(r_esc.stdout)["regime"], "DSP_MULTIPLIER_TRAP")

        esc_gv_smuggle = work / "r23_esc_gv_smuggle.v"
        esc_gv_smuggle.write_text(
            "module m(a, b, y); input a, b; output y; wire \\w/* ; $mul u_mul (.A(a), .B(b), .Y(y)); wire \\w*/ ; INV_X1 u0 (.A(a), .Y(y)); endmodule\n",
            encoding="utf-8",
        )
        r_esc_gv = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(esc_gv_smuggle)])
        self.assertEqual(r_esc_gv.returncode, 2)
        self.assertEqual(json.loads(r_esc_gv.stdout)["regime"], "DSP_MULTIPLIER_TRAP")

        esc_gv_yosys = work / "r23_esc_gv_yosys.v"
        esc_gv_yosys.write_text(
            "module m(a, y); input a; output y; wire \\fn$func$rtl/core.sv:12$1.x ; INV_X1 u0 (.A(a), .Y(y)); endmodule\n",
            encoding="utf-8",
        )
        r_esc_y = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(esc_gv_yosys)])
        self.assertEqual(r_esc_y.returncode, 0, r_esc_y.stdout)

        # Empty CLI flags fail closed (exit 2)
        self.assertEqual(
            self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", "   "]).returncode,
            2,
        )
        self.assertEqual(
            self._run_isolated_gate(
                "cmos-gds-tapeout",
                "gds_lvs_gate.py",
                ["--gds", str(self.m3_dies_dir / "ir_pulse_ai_core.gds"), "--die-json", ""],
            ).returncode,
            2,
        )
        self.assertEqual(
            self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", "   "]).returncode,
            2,
        )

        for idx_l23, bad_l23 in enumerate(
            (
                "module m(input wire en, d, output logic q); always begin if (en) q = d; end endmodule\n",
                "module m(input wire en, d, output logic q); always_ff @(en or d) if (en) q <= d; endmodule\n",
                "module m(input wire a, b, output logic y); always @() y = a ^ b; endmodule\n",
            )
        ):
            pl23 = work / f"r23_latch_{idx_l23}.sv"
            pl23.write_text(bad_l23, encoding="utf-8")
            rl23 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pl23)])
            self.assertEqual(rl23.returncode, 2, bad_l23)
            self.assertEqual(json.loads(rl23.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        for_clean_p = work / "r23_for_clean.sv"
        for_clean_p.write_text(
            "module m(input wire [3:0] a, b, output reg [3:0] y); integer i; always @(a or b) begin for (i = 0; i < 4; i = i + 1) y[i] = a[i] ^ b[i]; end endmodule\n",
            encoding="utf-8",
        )
        self.assertEqual(
            self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(for_clean_p)]).returncode,
            0,
        )

        fn_loc_p = work / "r23_fn_loc_signed.sv"
        fn_loc_p.write_text(
            "module m(input wire signed [13:0] a, b, output wire hit);\n"
            "  function automatic logic f(input logic signed [13:0] x, y);\n"
            "    logic signed [13:0] diff;\n"
            "    begin diff = x - y; f = (diff <= 14'd50); end\n"
            "  endfunction\n"
            "  assign hit = f(a, b);\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_fn_loc = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(fn_loc_p)])
        self.assertEqual(r_fn_loc.returncode, 2)
        self.assertEqual(json.loads(r_fn_loc.stdout)["regime"], "BIT_EXACT_PARITY_DRIFT")

        for idx_vc23, vc23 in enumerate(
            (
                "module m(input wire signed [13:0] feat [0:3], output wire hit); assign hit = (feat[2'd1] <= -14'sd25); endmodule\n",
                "module m(input wire sel, input wire signed [13:0] f0, f1, output wire hit); assign hit = ((sel ? f0 : f1) <= -14'sd25); endmodule\n",
                "module m(input wire [13:0] raw_u, output wire hit); function automatic signed [13:0] to_s(input logic [13:0] v); to_s = $signed(v); endfunction assign hit = (to_s($unsigned(raw_u)) <= -14'sd25); endmodule\n",
            )
        ):
            pvc23 = work / f"r23_valid_cmp_{idx_vc23}.sv"
            pvc23.write_text(vc23, encoding="utf-8")
            self.assertEqual(
                self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pvc23)]).returncode,
                0,
                vc23,
            )

        # SREF overlap + mismatched --gate-verilog in gds_lvs_gate
        sref_ovl_py = (
            "import json\n"
            "import gds_lvs_gate\n"
            "gds_b, die_j, gv_t = gds_lvs_gate._build_demo_mini_wafer()\n"
            "bad_gv = 'module mini_wafer(in_a, in_b, out_y); input in_a, in_b; output out_y; XOR2_X1 u0 (.A(in_a), .B(in_b), .Y(out_y)); endmodule\\n'\n"
            "r_mis = gds_lvs_gate.evaluate_gds_lvs_gate(gds_bytes=gds_b, die_layout=die_j, gate_verilog_text=bad_gv)\n"
            "print(json.dumps({'mis_passed': r_mis['passed']}))\n"
        )
        r_ovl23 = subprocess.run(
            [sys.executable, "-c", sref_ovl_py],
            cwd=str(mini_script_dir),
            capture_output=True,
            text=True,
            env={**os.environ, "TMPDIR": "/tmp"},
        )
        self.assertEqual(r_ovl23.returncode, 0, r_ovl23.stderr)
        self.assertEqual(json.loads(r_ovl23.stdout), {"mis_passed": False})

        bare_pt_p = work / "r23_bare_passthrough.sv"
        bare_pt_p.write_text(
            "module bare_passthrough(input wire ir_rx, output wire frame_valid); localparam int GLITCH_NONE = 0; localparam int CRC_NONE = 0; assign frame_valid = ir_rx; endmodule\n",
            encoding="utf-8",
        )
        self.assertEqual(
            self._run_isolated_gate(
                "protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(bare_pt_p), "--require-guards"]
            ).returncode,
            2,
        )
        for idx_pr23, pr23_obj in enumerate(
            (
                {"pulses_us": [2960.0, 1480.0] + [432.0, 1296.0, 432.0, 432.0] * 8 + [432.0, 5000.0], "slicer_mode": "normalized"},
                {"pulses_us": [2250.0, 650.0] + [1200.0, 600.0, 600.0, 600.0] * 6},
            )
        ):
            p_pr23 = work / f"r23_pulse_{idx_pr23}.json"
            p_pr23.write_text(json.dumps(pr23_obj), encoding="utf-8")
            self.assertEqual(
                self._run_isolated_gate(
                    "protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(p_pr23), "--slicer-mode", "auto"]
                ).returncode,
                0,
                pr23_obj,
            )

        # Round-24 portable skill regressions:
        # 1) Escaped `\DSP48E1` and `\DLATCH_X1` in `protocol_dsp_gate.py` and `gds_lvs_gate.py`
        p_esc_dsp24 = work / "esc_dsp24.sv"
        p_esc_dsp24.write_text(
            "module dsp_sneak(input logic [7:0] a, b, output logic [15:0] p); \\DSP48E1 u0 (.A(a), .B(b), .P(p)); endmodule\n",
            encoding="utf-8",
        )
        res_pdg24 = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(p_esc_dsp24)])
        self.assertEqual(res_pdg24.returncode, 2)
        self.assertEqual(json.loads(res_pdg24.stdout)["regime"], "DSP_MULTIPLIER_TRAP")

        res_gv_dsp24 = self._run_isolated_gate(
            "cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(p_esc_dsp24)]
        )
        self.assertEqual(res_gv_dsp24.returncode, 2)
        self.assertEqual(json.loads(res_gv_dsp24.stdout)["regime"], "DSP_MULTIPLIER_TRAP")

        p_esc_lat24 = work / "esc_lat24.v"
        p_esc_lat24.write_text(
            "module top(d, e, q); input d, e; output q; \\DLATCH_X1 u0 (.D(d), .E(e), .Q(q)); endmodule\n",
            encoding="utf-8",
        )
        res_gv_lat24 = self._run_isolated_gate(
            "cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(p_esc_lat24)]
        )
        self.assertEqual(res_gv_lat24.returncode, 2)
        self.assertTrue(any("latch_cells=DLATCH_X1" in v for v in json.loads(res_gv_lat24.stdout)["violations"]))

        # 2) Hard-DSP leaf SREF in `.gds`, decoy top structure, wrong `die_id`, & 1-WL gate-verilog vs `.gds` LVS
        import importlib.util as _ilu24

        _sp24 = _ilu24.spec_from_file_location(
            "glg24", str(ROOT / "skills" / "cmos-gds-tapeout" / "scripts" / "gds_lvs_gate.py")
        )
        assert _sp24 is not None and _sp24.loader is not None
        _glg24 = _ilu24.module_from_spec(_sp24)
        _sp24.loader.exec_module(_glg24)
        mw_gds24, mw_die24, mw_v24 = _glg24._build_demo_mini_wafer()
        p_mw_gds24 = work / "mw24.gds"
        p_mw_die24 = work / "mw24.json"
        p_mw_gds24.write_bytes(mw_gds24)
        p_mw_die24.write_text(json.dumps(mw_die24), encoding="utf-8")

        p_dsp_gds24 = work / "dsp24.gds"
        p_dsp_gds24.write_bytes(mw_gds24.replace(b"NAND2_X1", b"DSP48E1\x00"))
        res_dsp_gds24 = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gds", str(p_dsp_gds24)])
        self.assertEqual(res_dsp_gds24.returncode, 2)
        self.assertEqual(json.loads(res_dsp_gds24.stdout)["regime"], "DSP_MULTIPLIER_TRAP")

        p_scram_v24 = work / "scram24.v"
        p_scram_v24.write_text(
            "module mini_wafer(in_a, in_b, out_y);\n"
            "  input in_a; input in_b; output out_y; wire unused_n;\n"
            "  INV_X1 u0 (.A(in_a), .Y(out_y));\n"
            "  NAND2_X1 u1 (.A(in_a), .B(in_b), .Y(unused_n));\n"
            "endmodule\n",
            encoding="utf-8",
        )
        self.assertEqual(
            self._run_isolated_gate(
                "cmos-gds-tapeout", "gds_lvs_gate.py", ["--gds", str(p_mw_gds24), "--gate-verilog", str(p_scram_v24)]
            ).returncode,
            2,
        )
        p_wrong_id24 = work / "wrong_id24.json"
        p_wrong_id24.write_text(
            json.dumps({**mw_die24, "die_id": "other_chip", "top_module": "other_chip"}), encoding="utf-8"
        )
        self.assertEqual(
            self._run_isolated_gate(
                "cmos-gds-tapeout", "gds_lvs_gate.py", ["--gds", str(p_mw_gds24), "--die-json", str(p_wrong_id24)]
            ).returncode,
            2,
        )

        # 3) `lut_compiler_gate.py`: typedef unsigned param, non-ANSI fn, `$clog2` fn, fn-mediated latch, mixed sensitivity, 2D array
        for idx_bad24, sv_bad24 in enumerate(
            (
                "typedef logic [13:0] u14_t;\nmodule m(input logic signed [13:0] x, output logic y); localparam u14_t TH = 10; assign y = (x < TH); endmodule\n",
                "module m(input logic [7:0] a, output logic y); function [7:0] f; input signed [7:0] a; begin f = a; end endfunction assign y = (a < -8'sd1); endmodule\n",
                "module m(input logic en, d, output logic q); function automatic logic hold_q(input logic dummy); hold_q = q; endfunction always_comb begin if (en) q = d; else q = hold_q(1'b0); end endmodule\n",
                "module m(input logic clk, en, d, output logic q); always @(posedge clk or en) if (en) q <= d; endmodule\n",
            )
        ):
            p_b24 = work / f"lut_bad24_{idx_bad24}.sv"
            p_b24.write_text(sv_bad24, encoding="utf-8")
            self.assertEqual(
                self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_b24)]).returncode,
                2,
                sv_bad24,
            )
        for idx_ok24, sv_ok24 in enumerate(
            (
                "typedef logic signed [13:0] s14_t;\ntypedef s14_t feat_t;\nmodule m(input feat_t x, output logic y); assign y = (x < -14'sd5); endmodule\n",
                "module m(input logic signed [13:0] x, output logic y); function automatic logic signed [$clog2(16384)-1:0] id_s(input logic signed [13:0] a); id_s = a; endfunction assign y = (id_s(x) < -14'sd3); endmodule\n",
                "module md_ok(input logic a, output logic y); logic [1:0][1:0] stage; always_comb begin stage[0][0] = a; stage[0][1] = ~stage[0][0]; stage[1][0] = stage[0][1]; stage[1][1] = ~stage[1][0]; y = stage[1][1]; end endmodule\n",
            )
        ):
            p_g24 = work / f"lut_ok24_{idx_ok24}.sv"
            p_g24.write_text(sv_ok24, encoding="utf-8")
            self.assertEqual(
                self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_g24)]).returncode,
                0,
                sv_ok24,
            )

        # Round-25 portable skill regressions:
        # 1) `lut_compiler_gate.py`: Active-vs-NBA `<=` combinational latches, `\DLATCH_X1$1`, & ternary negative params
        for idx_lat25, sv_lat25 in enumerate(
            (
                "module comb_nba_if_cond_latch(input wire en, input wire d, output reg q); always @(*) begin q <= 1'b0; if (en) q <= d; else if (q) q <= 1'b1; end endmodule\n",
                "module comb_nba_seq_read_latch(input wire en, input wire d, output reg q); reg tmp; always @(*) begin q <= 1'b0; tmp = q; if (en) q <= d; else q <= tmp; end endmodule\n",
                "module esc_dlatch_dollar(input logic d, e, output logic q); \\DLATCH_X1$1 u0 (.D(d), .E(e), .Q(q)); endmodule\n",
            )
        ):
            p_lat25 = work / f"r25_lat_{idx_lat25}.sv"
            p_lat25.write_text(sv_lat25, encoding="utf-8")
            r_lat25 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_lat25)])
            self.assertEqual(r_lat25.returncode, 2, sv_lat25)
            self.assertEqual(json.loads(r_lat25.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        for idx_tp25, sv_tp25 in enumerate(
            (
                "module ternary_neg_param_bug(input wire [13:0] u_feat, output wire hit); localparam THR = 1 ? -50 : -20; assign hit = (u_feat <= THR); endmodule\n",
                "module ternary_neg_param_else_bug(input wire [13:0] u_feat, output wire hit); localparam THR = 0 ? 50 : -20; assign hit = (u_feat <= THR); endmodule\n",
            )
        ):
            p_tp25 = work / f"r25_tp_{idx_tp25}.sv"
            p_tp25.write_text(sv_tp25, encoding="utf-8")
            r_tp25 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_tp25)])
            self.assertEqual(r_tp25.returncode, 2, sv_tp25)
            self.assertEqual(json.loads(r_tp25.stdout)["regime"], "BIT_EXACT_PARITY_DRIFT")

        p_nba_ok25 = work / "r25_nba_ok.sv"
        p_nba_ok25.write_text(
            "module comb_nba_clean(input wire en, input wire d, output reg q); always @(*) begin q <= 1'b0; if (en) q <= d; end endmodule\n",
            encoding="utf-8",
        )
        self.assertEqual(
            self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_nba_ok25)]).returncode,
            0,
        )

        # 2) `gds_lvs_gate.py`: standalone `--gds` must fail closed when internal `NAND2_X1.A/B` inputs are tied together
        # via an internal top-level MET1+VIA1+MET2 bridge with zero cell driver and zero primary I/O TEXT label!
        float_gds_py = (
            "import json, struct\n"
            "import gds_lvs_gate as g\n"
            "ts = struct.pack('>12h', 2026, 12, 26, 0, 0, 0, 2026, 12, 26, 0, 0, 0)\n"
            "buf = bytearray()\n"
            "buf.extend(g._pack_gds_record(0x00, 0x02, struct.pack('>h', 600)))\n"
            "buf.extend(g._pack_gds_record(0x01, 0x02, ts))\n"
            "buf.extend(g._pack_gds_record(0x02, 0x06, b'FLOAT_TEST'))\n"
            "buf.extend(g._pack_gds_record(0x03, 0x05, g.encode_gds_real8(1e-3) + g.encode_gds_real8(1e-9)))\n"
            "# INV_X1 macro\n"
            "buf.extend(g._pack_gds_record(0x05, 0x02, ts))\n"
            "buf.extend(g._pack_gds_record(0x06, 0x06, b'INV_X1'))\n"
            "g._emit_gds_rect(buf, 64, 20, 0, 1360, 960, 2720)\n"
            "g._emit_gds_rect(buf, 68, 20, 0, 0, 960, 480)\n"
            "g._emit_gds_rect(buf, 68, 20, 0, 2240, 960, 2720)\n"
            "g._emit_gds_rect(buf, 68, 20, 370, 1170, 590, 1390)\n"
            "g._emit_gds_rect(buf, 68, 20, 630, 1350, 850, 1570)\n"
            "g._emit_gds_rect(buf, 81, 4, 0, 0, 960, 2720)\n"
            "buf.extend(g._pack_gds_record(0x07, 0x00))\n"
            "# NAND2_X1 macro\n"
            "buf.extend(g._pack_gds_record(0x05, 0x02, ts))\n"
            "buf.extend(g._pack_gds_record(0x06, 0x06, b'NAND2_X1'))\n"
            "g._emit_gds_rect(buf, 64, 20, 0, 1360, 1440, 2720)\n"
            "g._emit_gds_rect(buf, 68, 20, 0, 0, 1440, 480)\n"
            "g._emit_gds_rect(buf, 68, 20, 0, 2240, 1440, 2720)\n"
            "g._emit_gds_rect(buf, 68, 20, 370, 1170, 590, 1390)\n"
            "g._emit_gds_rect(buf, 68, 20, 850, 1290, 1070, 1510)\n"
            "g._emit_gds_rect(buf, 68, 20, 1110, 1030, 1330, 1250)\n"
            "g._emit_gds_rect(buf, 81, 4, 0, 0, 1440, 2720)\n"
            "buf.extend(g._pack_gds_record(0x07, 0x00))\n"
            "# top die with floating NAND2_X1.A<->B internal MET1+VIA1+MET2 bridge\n"
            "buf.extend(g._pack_gds_record(0x05, 0x02, ts))\n"
            "buf.extend(g._pack_gds_record(0x06, 0x06, b'float_top'))\n"
            "g._emit_gds_rect(buf, 81, 4, 0, 0, 6000, 5000)\n"
            "for sname, sx, sy in ((b'INV_X1', 1000, 1000), (b'NAND2_X1', 3000, 1000)):\n"
            "    buf.extend(g._pack_gds_record(0x0A, 0x00))\n"
            "    buf.extend(g._pack_gds_record(0x12, 0x06, sname))\n"
            "    buf.extend(g._pack_gds_record(0x10, 0x03, struct.pack('>2i', sx, sy)))\n"
            "    buf.extend(g._pack_gds_record(0x11, 0x00))\n"
            "g._emit_gds_rect(buf, 68, 20, 1000, 1000, 4440, 1480)\n"
            "g._emit_gds_rect(buf, 68, 20, 1000, 3240, 4440, 3720)\n"
            "g._emit_gds_rect(buf, 69, 20, 320, 2200, 1560, 2360)\n"
            "g._emit_gds_rect(buf, 68, 44, 1420, 2220, 1540, 2340)\n"
            "g._emit_gds_text(buf, 69, 400, 2280, 'in_a')\n"
            "g._emit_gds_rect(buf, 69, 20, 320, 2380, 1820, 2540)\n"
            "g._emit_gds_rect(buf, 68, 44, 1680, 2400, 1800, 2520)\n"
            "g._emit_gds_text(buf, 69, 400, 2460, 'out_inv')\n"
            "g._emit_gds_rect(buf, 69, 20, 4140, 2060, 5280, 2220)\n"
            "g._emit_gds_rect(buf, 68, 44, 4160, 2080, 4280, 2200)\n"
            "g._emit_gds_text(buf, 69, 5200, 2140, 'out_y')\n"
            "# Internal top-level MET1 landing pad + VIA1 + MET2 tying NAND2_X1.A to NAND2_X1.B with NO driver!\n"
            "g._emit_gds_rect(buf, 68, 20, 3370, 2170, 3590, 2390)\n"
            "g._emit_gds_rect(buf, 68, 44, 3420, 2220, 3540, 2340)\n"
            "g._emit_gds_rect(buf, 68, 44, 3900, 2340, 4020, 2460)\n"
            "g._emit_gds_rect(buf, 69, 20, 3400, 2200, 4040, 2480)\n"
            "buf.extend(g._pack_gds_record(0x07, 0x00))\n"
            "buf.extend(g._pack_gds_record(0x04, 0x00))\n"
            "res_f = g.evaluate_gds_lvs_gate(gds_bytes=bytes(buf))\n"
            "print(json.dumps({'passed': res_f['passed'], 'open_nets': res_f['gds_lvs_audit']['open_signal_net_count']}))\n"
        )
        r_fl25 = subprocess.run(
            [sys.executable, "-c", float_gds_py],
            cwd=str(mini_script_dir),
            capture_output=True,
            text=True,
            env={**os.environ, "TMPDIR": "/tmp"},
        )
        self.assertEqual(r_fl25.returncode, 0, r_fl25.stderr)
        fl25_out = json.loads(r_fl25.stdout)
        self.assertFalse(fl25_out["passed"])
        self.assertGreaterEqual(fl25_out["open_nets"], 1)

        # 3) `protocol_dsp_gate.py`: unguarded `act_cnt` + `~ir_rx_n == 1'b1` spoof, saturated `65535` flatline, & `30 us` marks
        p_unguarded25 = work / "r25_unguarded_ir.sv"
        p_unguarded25.write_text(
            "module unguarded_ir_rx (\n"
            "  input  wire       clk,\n"
            "  input  wire       ir_rx_n,\n"
            "  output reg  [7:0] act_cnt,\n"
            "  output reg        raw_d,\n"
            "  output wire       frame_valid\n"
            ");\n"
            "  always @(posedge clk) begin\n"
            "    raw_d   <= ir_rx_n;\n"
            "    act_cnt <= act_cnt + {7'd0, raw_d};\n"
            "  end\n"
            "  assign frame_valid = (~ir_rx_n == 1'b1) && act_cnt[3];\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_ung25 = self._run_isolated_gate(
            "protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(p_unguarded25), "--require-guards"]
        )
        self.assertEqual(r_ung25.returncode, 2)
        ung25_j = json.loads(r_ung25.stdout)
        self.assertFalse(ung25_j["streaming_dsp_audit"]["has_glitch_filter"])
        self.assertFalse(ung25_j["streaming_dsp_audit"]["has_integrity_guard"])

        for real_guarded_sv in (
            ROOT / "rtl_m3" / "ir_tick_capture.sv",
            ROOT / "rtl_m2" / "packet_fsm.sv",
        ):
            r_rg25 = self._run_isolated_gate(
                "protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(real_guarded_sv), "--require-guards"]
            )
            self.assertEqual(r_rg25.returncode, 0, r_rg25.stdout)

        for idx_bp25, bad_p25 in enumerate(
            (
                {"pulses_us": [65535.0] * 8},
                {"pulses_us": [600.0] * 8},
                {"pulses_us": [9000.0, 4500.0, 30.0, 1650.0, 30.0, 560.0, 30.0, 1650.0, 30.0, 560.0]},
                {"pulses_us": [9000.0, 4500.0, 135.0, 1650.0, 135.0, 560.0, 135.0, 1650.0, 135.0, 560.0]},
            )
        ):
            p_bp25 = work / f"r25_bad_pulses_{idx_bp25}.json"
            p_bp25.write_text(json.dumps(bad_p25), encoding="utf-8")
            self.assertEqual(
                self._run_isolated_gate(
                    "protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(p_bp25)]
                ).returncode,
                2,
                bad_p25,
            )

        # Round-26 portable skill regressions:
        # 1) [P0-1] Combinational gate-instance latches (`MUX2_X1`, cross-coupled `NAND2_X1`) & `foreach` procedural latches
        for idx_c26, sv_c26 in enumerate(
            (
                "module comb_core(input wire en, input wire d, output wire q); MUX2_X1 u_mux (.A(q), .B(d), .S(en), .Y(q)); endmodule\n",
                "module sr_core(input wire sb, input wire rb, output wire q, output wire qb); NAND2_X1 u0 (.A(sb), .B(qb), .Y(q)); NAND2_X1 u1 (.A(rb), .B(q), .Y(qb)); endmodule\n",
            )
        ):
            p_c26 = work / f"r26_gate_cycle_{idx_c26}.v"
            p_c26.write_text(sv_c26, encoding="utf-8")
            for sk26, sc26, fl26 in (
                ("lut-silicon-compiler", "lut_compiler_gate.py", "--sv"),
                ("cmos-gds-tapeout", "gds_lvs_gate.py", "--gate-verilog"),
            ):
                r_c26 = self._run_isolated_gate(sk26, sc26, [fl26, str(p_c26)])
                self.assertEqual(r_c26.returncode, 2, f"{sc26}: {sv_c26}")
                self.assertEqual(json.loads(r_c26.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        p_fe_bad26 = work / "r26_fe_bad.sv"
        p_fe_bad26.write_text(
            "module fe_core(input wire en, input wire [3:0] d, output logic [3:0] y); always_comb foreach (y[i]) begin if (en) y[i] = d[i]; end endmodule\n",
            encoding="utf-8",
        )
        r_fe_bad26 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_fe_bad26)])
        self.assertEqual(r_fe_bad26.returncode, 2)
        self.assertEqual(json.loads(r_fe_bad26.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        p_fe_ok26 = work / "r26_fe_ok.sv"
        p_fe_ok26.write_text(
            "module fe_ok(input wire en, input wire [3:0] d, output logic [3:0] y); always_comb foreach (y[i]) y[i] = en ? d[i] : 1'b0; endmodule\n",
            encoding="utf-8",
        )
        self.assertEqual(
            self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_fe_ok26)]).returncode,
            0,
        )

        # 2) [P0-2] `gds_lvs_gate.py`: flipped port directions, broken gate-netlist pin/driver topologies,
        #    physical 2-cell GDS combinational feedback cycle, & negative LAYER / HEADER<=0 / embedded-NUL GDSII records
        gds_p0_26_py = (
            "import json, struct\n"
            "import gds_lvs_gate as g\n"
            "clean_gds, clean_die, _ = g._build_demo_mini_wafer()\n"
            "flipped_v = (\n"
            "    'module mini_wafer(in_a, in_b, out_y);\\n'\n"
            "    '  input in_a; output in_b; input out_y; wire n2;\\n'\n"
            "    '  INV_X1 u0 (.A(in_a), .Y(n2));\\n'\n"
            "    '  NAND2_X1 u1 (.A(n2), .B(in_b), .Y(out_y));\\n'\n"
            "    'endmodule\\n'\n"
            ")\n"
            "dup_v = (\n"
            "    'module mini_wafer(in_a, in_b, out_y);\\n'\n"
            "    '  input in_a; input in_b; output out_y; wire n2;\\n'\n"
            "    '  INV_X1 u0 (.A(1\\'b0), .A(in_a), .Y(n2));\\n'\n"
            "    '  NAND2_X1 u1 (.A(n2), .B(in_b), .Y(out_y));\\n'\n"
            "    'endmodule\\n'\n"
            ")\n"
            "neg_rec = (\n"
            "    struct.pack('>HBB', 4, 8, 0) + struct.pack('>HBBh', 6, 13, 2, -1) + struct.pack('>HBBh', 6, 14, 2, -1)\n"
            "    + struct.pack('>HBB10i', 44, 16, 3, 0, 0, 100, 0, 100, 100, 0, 100, 0, 0) + struct.pack('>HBB', 4, 17, 0)\n"
            ")\n"
            "neg_gds = clean_gds[:-8] + neg_rec + clean_gds[-8:]\n"
            "zero_hdr = b'\\x00\\x06\\x00\\x02\\x00\\x00' + clean_gds[6:]\n"
            "lib_i = clean_gds.index(b'\\x02\\x06') - 2\n"
            "lib_l = struct.unpack_from('>H', clean_gds, lib_i)[0]\n"
            "nul_gds = clean_gds[:lib_i] + struct.pack('>HBB', 14, 2, 6) + b'LIB\\x00EXTRA\\x00' + clean_gds[lib_i + lib_l:]\n"
            "checks = [\n"
            "    g.evaluate_gds_lvs_gate(gds_bytes=clean_gds, die_layout=clean_die, gate_verilog_text=flipped_v)['passed'],\n"
            "    g.evaluate_gds_lvs_gate(gds_bytes=clean_gds, die_layout=clean_die, gate_verilog_text=dup_v)['passed'],\n"
            "    g.evaluate_gds_lvs_gate(gate_verilog_text='module m(input a, output y); NAND2_X1 u0 (.A(a), .Y(y)); endmodule')['passed'],\n"
            "    g.evaluate_gds_lvs_gate(gate_verilog_text='module m(input a, output y); NAND2_X1 u0 (.A(a), .B(), .Y(y)); endmodule')['passed'],\n"
            "    g.evaluate_gds_lvs_gate(gate_verilog_text='module m(input a, output y); NAND2_X1 u0 (.A(a), .BOGUS(a), .Y(y)); endmodule')['passed'],\n"
            "    g.evaluate_gds_lvs_gate(gate_verilog_text='module m(input a, input b, output y); INV_X1 u0 (.A(a), .Y(y)); INV_X1 u1 (.A(b), .Y(y)); endmodule')['passed'],\n"
            "    g.evaluate_gds_lvs_gate(gate_verilog_text='module m(input a, output y); wire flt, unu; INV_X1 u0 (.A(flt), .Y(unu)); endmodule')['passed'],\n"
            "    g.evaluate_gds_lvs_gate(gds_bytes=neg_gds, die_layout=clean_die)['passed'],\n"
            "    g.evaluate_gds_lvs_gate(gds_bytes=zero_hdr, die_layout=clean_die)['passed'],\n"
            "    g.evaluate_gds_lvs_gate(gds_bytes=nul_gds, die_layout=clean_die)['passed'],\n"
            "]\n"
            "print(json.dumps(checks))\n"
        )
        r_gp26 = subprocess.run(
            [sys.executable, "-c", gds_p0_26_py],
            cwd=str(mini_script_dir),
            capture_output=True,
            text=True,
            env={**os.environ, "TMPDIR": "/tmp"},
        )
        self.assertEqual(r_gp26.returncode, 0, r_gp26.stderr)
        self.assertEqual(json.loads(r_gp26.stdout), [False] * 10)

        # 3) [P1-1] `lut_compiler_gate.py --dataset`: `7` vs `"07"` cohort leakage & split-ordered sequential row indices `0..5`
        for idx_dl26, dl_rows26 in enumerate(
            (
                [
                    {"group_id": 7, "split": "train", "f0": 10, "label": 0},
                    {"group_id": "07", "split": "holdout", "f0": 10, "label": 0},
                ],
                [
                    {"group_id": 0, "split": "train", "f0": 10, "label": 0},
                    {"group_id": 2, "split": "train", "f0": 12, "label": 0},
                    {"group_id": 4, "split": "train", "f0": 14, "label": 1},
                    {"group_id": 1, "split": "val", "f0": 11, "label": 0},
                    {"group_id": 3, "split": "val", "f0": 13, "label": 1},
                    {"group_id": 5, "split": "holdout", "f0": 15, "label": 1},
                ],
            )
        ):
            p_dl26 = work / f"r26_leak_ds_{idx_dl26}.jsonl"
            p_dl26.write_text("\n".join(json.dumps(r) for r in dl_rows26) + "\n", encoding="utf-8")
            r_dl26 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--dataset", str(p_dl26)])
            self.assertEqual(r_dl26.returncode, 2, dl_rows26)
            self.assertEqual(json.loads(r_dl26.stdout)["regime"], "BIT_EXACT_PARITY_DRIFT")

        # 4) [P1-3] `protocol_dsp_gate.py --require-guards`: rejects 1-bit edge XOR & 1-wire tautological majority spoof
        for idx_pg26, sv_pg26 in enumerate(
            (
                "module unguarded_ir_dec(input wire clk, input wire ir_rx_n, output reg frame_valid);\n"
                "  reg s0, s1, s2;\n"
                "  always @(posedge clk) begin\n"
                "    s0 <= ir_rx_n; s1 <= s0; s2 <= s1;\n"
                "    if (((s2 ^ s1) == 1'b1) && (s1 == s0)) frame_valid <= 1'b1;\n"
                "  end\n"
                "endmodule\n",
                "module bare_rx(input wire clk, input wire ir_rx_n, output wire valid);\n"
                "  wire rx = (ir_rx_n & ir_rx_n) | (ir_rx_n & ir_rx_n) | (ir_rx_n & ir_rx_n);\n"
                "  assign valid = ((rx ^ 1'b1) == 1'b1);\n"
                "endmodule\n",
            )
        ):
            p_pg26 = work / f"r26_unguarded_{idx_pg26}.sv"
            p_pg26.write_text(sv_pg26, encoding="utf-8")
            r_pg26 = self._run_isolated_gate(
                "protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(p_pg26), "--require-guards"]
            )
            self.assertEqual(r_pg26.returncode, 2, sv_pg26)
            self.assertEqual(json.loads(r_pg26.stdout)["regime"], "BIT_EXACT_PARITY_DRIFT")

        # Round-27 portable skill regressions:
        # 1) `lut_compiler_gate.py`: positional cell latches, broken cell pins, multi-output `not`/`buf` loops, & `tranif1`
        for idx_l27, sv_l27 in enumerate(
            (
                "module m(input wire en, input wire d, output wire q); MUX2_X1 u0 (q, d, en, q); endmodule\n",
                "module m(input wire sb, input wire rb, output wire q, output wire qb); NAND2_X1 u0 (sb, qb, q); NAND2_X1 u1 (rb, q, qb); endmodule\n",
                "module m(input wire a, output wire y); NAND2_X1 u0 (.A(a), .Y(y)); endmodule\n",
                "module m(input wire a, output wire y); NAND2_X1 u0 (.A(a), .B(), .Y(y)); endmodule\n",
                "module m(input wire a, output wire y); INV_X1 u0 (.A(a), .Y(1'b0)); endmodule\n",
                "module m(input wire a, input wire b, output wire y); INV_X1 u0 (.A(a), .Y(y)); INV_X1 u1 (.A(b), .Y(y)); endmodule\n",
                "module m(input wire a, output wire dummy, output wire q); not u0 (dummy, q, q); endmodule\n",
                "module m(input wire en, input wire d, output wire q); tranif1 u0 (q, d, en); endmodule\n",
            )
        ):
            p_l27 = work / f"r27_lut_bad_{idx_l27}.sv"
            p_l27.write_text(sv_l27, encoding="utf-8")
            r_l27 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_l27)])
            self.assertEqual(r_l27.returncode, 2, sv_l27)
            self.assertEqual(json.loads(r_l27.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        p_not_ok27 = work / "r27_not_multi_ok.sv"
        p_not_ok27.write_text(
            "module m(input wire a, output wire y0, output wire y1); not u0 (y0, y1, a); endmodule\n",
            encoding="utf-8",
        )
        self.assertEqual(
            self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_not_ok27)]).returncode,
            0,
        )

        # 2) `protocol_dsp_gate.py`: saturated 16-bit Timer1 (`32767.5 us`) / zero-contrast pair bursts & dead-wire `--require-guards`
        for idx_sp27, bad_sp27 in enumerate(
            (
                {"pulses_us": [32767.5, 560.0, 32767.5, 560.0, 32767.5, 560.0, 32767.5, 560.0]},
                {"pulses_us": [560.0, 32767.5, 560.0, 32767.5, 560.0, 32767.5, 560.0, 32767.5]},
                {"pulses_us": [4500.0, 560.0, 4500.0, 560.0, 4500.0, 560.0, 4500.0, 560.0]},
            )
        ):
            p_sp27 = work / f"r27_sat_pulse_{idx_sp27}.json"
            p_sp27.write_text(json.dumps(bad_sp27), encoding="utf-8")
            self.assertEqual(
                self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(p_sp27)]).returncode,
                2,
                bad_sp27,
            )

        p_dead_g27 = work / "r27_dead_guards.sv"
        p_dead_g27.write_text(
            "module ir_rx(input wire clk, input wire ir_rx_n, output wire frame_valid);\n"
            "  reg t0, t1, t2;\n"
            "  always @(posedge clk) begin t0 <= ir_rx_n; t1 <= t0; t2 <= t1; end\n"
            "  wire unused_maj = (t0 & t1) | (t1 & t2) | (t0 & t2);\n"
            "  wire [7:0] addr = 8'h00, addr_inv = 8'hFF;\n"
            "  wire unused_chk = ((addr ^ addr_inv) == 8'hFF);\n"
            "  assign frame_valid = ~ir_rx_n;\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_dead_g27 = self._run_isolated_gate(
            "protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(p_dead_g27), "--require-guards"]
        )
        self.assertEqual(r_dead_g27.returncode, 2)
        dead_j27 = json.loads(r_dead_g27.stdout)
        self.assertFalse(dead_j27["streaming_dsp_audit"]["has_glitch_filter"])
        self.assertFalse(dead_j27["streaming_dsp_audit"]["has_integrity_guard"])

        # Round-28 portable skill regressions:
        # 1) `gds_lvs_gate.py`: cell-free feedthrough `pass_in0 -> pass_out0` passes standalone + valid LVS,
        #    fails closed on swapped (`pass_out0 = pass_in1`) or constant-tied (`pass_out0 = 1'b0`) gate netlists,
        #    and rejects `die.json` missing both `die_id` and `top_module`!
        ft_lvs28_py = (
            "import copy, json\n"
            "import gds_lvs_gate as g\n"
            "gds_b, die_j, gv_t = g._build_demo_mini_wafer()\n"
            "buf = bytearray(gds_b[:-8])\n"
            "# Expand PRBOUNDARY height to 5000 (already 6000x5000) and add two clean MET2 feedthrough straps\n"
            "g._emit_gds_rect(buf, 69, 20, 320, 4120, 5280, 4280)\n"
            "g._emit_gds_text(buf, 69, 400, 4200, 'pass_in0')\n"
            "g._emit_gds_text(buf, 69, 5200, 4200, 'pass_out0')\n"
            "g._emit_gds_rect(buf, 69, 20, 320, 4520, 5280, 4680)\n"
            "g._emit_gds_text(buf, 69, 400, 4600, 'pass_in1')\n"
            "g._emit_gds_text(buf, 69, 5200, 4600, 'pass_out1')\n"
            "gds_ft = bytes(buf) + gds_b[-8:]\n"
            "die_ft = copy.deepcopy(die_j)\n"
            "die_ft['pins'].extend([\n"
            "    {'name': 'pass_in0', 'direction': 'input', 'net': 5, 'layer': 'MET2', 'x': 400, 'y': 4200, 'bbox': [320, 4120, 480, 4280]},\n"
            "    {'name': 'pass_out0', 'direction': 'output', 'net': 5, 'layer': 'MET2', 'x': 5200, 'y': 4200, 'bbox': [5120, 4120, 5280, 4280]},\n"
            "    {'name': 'pass_in1', 'direction': 'input', 'net': 6, 'layer': 'MET2', 'x': 400, 'y': 4600, 'bbox': [320, 4520, 480, 4680]},\n"
            "    {'name': 'pass_out1', 'direction': 'output', 'net': 6, 'layer': 'MET2', 'x': 5200, 'y': 4600, 'bbox': [5120, 4520, 5280, 4680]},\n"
            "])\n"
            "gv_ok = (\n"
            "    'module mini_wafer(in_a, in_b, out_y, pass_in0, pass_out0, pass_in1, pass_out1);\\n'\n"
            "    '  input in_a, in_b, pass_in0, pass_in1; output out_y, pass_out0, pass_out1; wire n2;\\n'\n"
            "    '  INV_X1 u0 (.A(in_a), .Y(n2)); NAND2_X1 u1 (.A(n2), .B(in_b), .Y(out_y));\\n'\n"
            "    '  assign pass_out0 = pass_in0; assign pass_out1 = pass_in1;\\nendmodule\\n'\n"
            ")\n"
            "gv_swap = gv_ok.replace('assign pass_out0 = pass_in0; assign pass_out1 = pass_in1;', 'assign pass_out0 = pass_in1; assign pass_out1 = pass_in0;')\n"
            "gv_const = gv_ok.replace('assign pass_out0 = pass_in0; assign pass_out1 = pass_in1;', 'assign pass_out0 = 1\\'b0; assign pass_out1 = 1\\'b1;')\n"
            "die_no_id = {k: v for k, v in die_j.items() if k not in ('die_id', 'top_module')}\n"
            "print(json.dumps({\n"
            "    'std_ok': g.evaluate_gds_lvs_gate(gds_bytes=gds_ft)['passed'],\n"
            "    'lvs_ok': g.evaluate_gds_lvs_gate(gds_bytes=gds_ft, die_layout=die_ft, gate_verilog_text=gv_ok)['passed'],\n"
            "    'swap_ok': g.evaluate_gds_lvs_gate(gds_bytes=gds_ft, die_layout=die_ft, gate_verilog_text=gv_swap)['passed'],\n"
            "    'const_ok': g.evaluate_gds_lvs_gate(gds_bytes=gds_ft, die_layout=die_ft, gate_verilog_text=gv_const)['passed'],\n"
            "    'no_id_ok': g.evaluate_gds_lvs_gate(gds_bytes=gds_b, die_layout=die_no_id)['passed'],\n"
            "}))\n"
        )
        r_ft28 = subprocess.run(
            [sys.executable, "-c", ft_lvs28_py],
            cwd=str(mini_script_dir),
            capture_output=True,
            text=True,
            env={**os.environ, "TMPDIR": "/tmp"},
        )
        self.assertEqual(r_ft28.returncode, 0, r_ft28.stderr)
        self.assertEqual(
            json.loads(r_ft28.stdout),
            {"std_ok": True, "lvs_ok": True, "swap_ok": False, "const_ok": False, "no_id_ok": False},
        )

        # 2) `protocol_dsp_gate.py --require-guards`: dead `if (...) dead_sink <= ...` & `output`-before-`input` ANSI header
        for idx_ug28, sv_ug28 in enumerate(
            (
                "module unguarded_passthrough (\n"
                "  input  wire        clk,\n"
                "  input  wire        ir_rx_n,\n"
                "  input  wire [15:0] raw_bits,\n"
                "  output wire        frame_valid,\n"
                "  output wire [15:0] frame_out\n"
                ");\n"
                "  assign frame_valid = ~ir_rx_n;\n"
                "  assign frame_out   = raw_bits;\n"
                "  reg t1, t2, dead_sink;\n"
                "  always_ff @(posedge clk) begin\n"
                "    t1 <= ir_rx_n; t2 <= t1;\n"
                "    if ((ir_rx_n & t1) | (t1 & t2) | (ir_rx_n & t2)) dead_sink <= 1'b0;\n"
                "    if (raw_bits[7:0] == ~raw_bits[15:8]) dead_sink <= 1'b1;\n"
                "  end\n"
                "endmodule\n",
                "module out_first_ansi (\n"
                "  output wire frame_valid,\n"
                "  input  wire clk,\n"
                "  input  wire ir_rx_n,\n"
                "  input  wire [15:0] raw_bits\n"
                ");\n"
                "  assign frame_valid = ~ir_rx_n;\n"
                "  reg t1, t2;\n"
                "  wire unused_m = (ir_rx_n & t1) | (t1 & t2) | (ir_rx_n & t2);\n"
                "  wire unused_c = (raw_bits[7:0] == ~raw_bits[15:8]);\n"
                "endmodule\n",
            )
        ):
            p_ug28 = work / f"r28_unguarded_{idx_ug28}.sv"
            p_ug28.write_text(sv_ug28, encoding="utf-8")
            r_ug28 = self._run_isolated_gate(
                "protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(p_ug28), "--require-guards"]
            )
            self.assertEqual(r_ug28.returncode, 2, sv_ug28)
            ug28_j = json.loads(r_ug28.stdout)
            self.assertFalse(ug28_j["streaming_dsp_audit"]["has_glitch_filter"])
            self.assertFalse(ug28_j["streaming_dsp_audit"]["has_integrity_guard"])

        # Round-29 portable skill regressions:
        # 1) [P0-2] Hierarchical submodule combinational loops (`sub_mux`, `sub_nand`) & `task`-mediated combinational latches
        for idx_h29, sv_h29 in enumerate(
            (
                "module sub_mux(input wire a, input wire b, input wire s, output wire y);\n"
                "  MUX2_X1 u_cell (.A(a), .B(b), .S(s), .Y(y));\nendmodule\n"
                "module top_comb_core(input wire en, input wire d, output wire q);\n"
                "  sub_mux u0 (.a(q), .b(d), .s(en), .y(q));\nendmodule\n",
                "module sub_nand(input wire a, input wire b, output wire y);\n"
                "  NAND2_X1 u_cell (.A(a), .B(b), .Y(y));\nendmodule\n"
                "module top_sr_core(input wire sb, input wire rb, output wire q, output wire qb);\n"
                "  sub_nand u0 (.a(sb), .b(qb), .y(q));\n"
                "  sub_nand u1 (.a(rb), .b(q), .y(qb));\nendmodule\n",
            )
        ):
            p_h29 = work / f"r29_hier_loop_{idx_h29}.v"
            p_h29.write_text(sv_h29, encoding="utf-8")
            r_hlut29 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_h29)])
            self.assertEqual(r_hlut29.returncode, 2, sv_h29)
            self.assertEqual(json.loads(r_hlut29.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")
            r_hgv29 = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(p_h29)])
            self.assertEqual(r_hgv29.returncode, 2, sv_h29)
            self.assertEqual(json.loads(r_hgv29.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        p_tk29 = work / "r29_task_latch.sv"
        p_tk29.write_text(
            "module m(input wire en, input wire d, output logic q);\n"
            "  task automatic set_q(input logic en_i, input logic d_i);\n"
            "    if (en_i) q = d_i;\n"
            "  endtask\n"
            "  always_comb begin\n"
            "    set_q(en, d);\n"
            "  end\n"
            "endmodule\n",
            encoding="utf-8",
        )
        r_tk29 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_tk29)])
        self.assertEqual(r_tk29.returncode, 2, r_tk29.stdout)
        self.assertEqual(json.loads(r_tk29.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        p_h_ok29 = work / "r29_hier_acyclic.v"
        p_h_ok29.write_text(
            "module sub_mux(input wire a, input wire b, input wire s, output wire y); MUX2_X1 u_cell (.A(a), .B(b), .S(s), .Y(y)); endmodule\n"
            "module top_acyclic(input wire en, input wire d0, input wire d1, output wire q); sub_mux u0 (.a(d0), .b(d1), .s(en), .y(q)); endmodule\n",
            encoding="utf-8",
        )
        self.assertEqual(
            self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_h_ok29)]).returncode,
            0,
        )
        self.assertEqual(
            self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(p_h_ok29)]).returncode,
            0,
        )

        # 2) [P0-3] Standalone `gds_lvs_gate.py --gds` catches 1-input-to-1-gate-output MET2 shorts AND disconnected output bondpads
        std_gds29_py = (
            "import json\n"
            "import gds_lvs_gate as g\n"
            "clean_gds, _, _ = g._build_demo_mini_wafer()\n"
            "# Trace A: short primary input `in_b` (MET2 [3880,2320,5280,2480]) to `INV_X1.Y` (MET2 [3400,2200,3560,2360])\n"
            "buf_s = bytearray(clean_gds[:-8])\n"
            "g._emit_gds_rect(buf_s, 69, 20, 3500, 2320, 3920, 2400)\n"
            "short_gds = bytes(buf_s) + clean_gds[-8:]\n"
            "# Trace B: isolated primary output bondpad `out_aux` on MET2 [5520,2720,5680,2880] with 0 cell drivers\n"
            "buf_o = bytearray(clean_gds[:-8])\n"
            "g._emit_gds_rect(buf_o, 69, 20, 5520, 2720, 5680, 2880)\n"
            "g._emit_gds_text(buf_o, 69, 5600, 2800, 'out_aux')\n"
            "open_out_gds = bytes(buf_o) + clean_gds[-8:]\n"
            "rs = g.evaluate_gds_lvs_gate(gds_bytes=short_gds)\n"
            "ro = g.evaluate_gds_lvs_gate(gds_bytes=open_out_gds)\n"
            "print(json.dumps({\n"
            "    'short_passed': rs['passed'], 'short_v': rs['violations'],\n"
            "    'open_passed': ro['passed'], 'open_v': ro['violations'],\n"
            "}))\n"
        )
        r_sg29 = subprocess.run(
            [sys.executable, "-c", std_gds29_py],
            cwd=str(mini_script_dir),
            capture_output=True,
            text=True,
            env={**os.environ, "TMPDIR": "/tmp"},
        )
        self.assertEqual(r_sg29.returncode, 0, r_sg29.stderr)
        sg29_j = json.loads(r_sg29.stdout)
        self.assertFalse(sg29_j["short_passed"], sg29_j)
        self.assertTrue(any("GDS_SHORTED_NET_OR_POWER_RAIL" in v for v in sg29_j["short_v"]), sg29_j)
        self.assertFalse(sg29_j["open_passed"], sg29_j)
        self.assertTrue(any("GDS_OPEN_SIGNAL_NET" in v for v in sg29_j["open_v"]), sg29_j)

        # 3) [P1-1] `lut_compiler_gate.py`: `enum` / `typedef enum`, `typedef struct packed` signed fields,
        #    `$unit`/`package` parameters, and unsigned `function` / submodule port coercion
        for idx_c29, bad_c29 in enumerate(
            (
                "module m(input wire signed [13:0] s_x, output wire hit); enum logic [13:0] { IDLE = 14'd0, THRESH = 14'd100 } cfg; assign hit = (s_x <= THRESH); endmodule\n",
                "typedef enum logic [13:0] { IDLE = 14'd0, THRESH = 14'd100 } cfg_t;\nmodule m(input wire signed [13:0] s_x, output wire hit); assign hit = (s_x <= THRESH); endmodule\n",
                "typedef enum int { NEG_TH = -25 } thr_t;\nmodule m(input wire [13:0] u_x, output wire hit); assign hit = (u_x <= NEG_TH); endmodule\n",
                "typedef struct packed { logic signed [13:0] s_f; } pkt_t;\nmodule m(input pkt_t p, output wire hit); assign hit = (p.s_f <= 14'd100); endmodule\n",
                "localparam logic [13:0] U_TH = 14'd100;\nmodule m(input wire signed [13:0] s_x, output wire hit); assign hit = (s_x <= U_TH); endmodule\n",
                "package p_cfg; localparam logic [13:0] U_TH = 14'd100; endpackage\nmodule m(input wire signed [13:0] s_x, output wire hit); assign hit = (s_x <= p_cfg::U_TH); endmodule\n",
                "module m(input wire signed [13:0] s_x, output wire hit); function automatic logic cmp_fn(input logic [13:0] a); cmp_fn = (a <= 14'd100); endfunction assign hit = cmp_fn(s_x); endmodule\n",
                "module cmp_u(input wire [13:0] x, output wire hit); assign hit = (x <= 14'd100); endmodule\n"
                "module top(input wire signed [13:0] s_x, output wire hit); cmp_u u0 (.x(s_x), .hit(hit)); endmodule\n",
            )
        ):
            p_bc29 = work / f"r29_bad_cmp_{idx_c29}.sv"
            p_bc29.write_text(bad_c29, encoding="utf-8")
            r_bc29 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_bc29)])
            self.assertEqual(r_bc29.returncode, 2, bad_c29)
            self.assertEqual(json.loads(r_bc29.stdout)["regime"], "BIT_EXACT_PARITY_DRIFT")

        for idx_vc29, ok_c29 in enumerate(
            (
                "typedef struct packed { logic signed [13:0] s_f; } pkt_t;\nmodule m(input pkt_t p, output wire hit); assign hit = (p.s_f <= -14'sd25); endmodule\n",
                "typedef enum int { NEG_TH = -25 } thr_t;\nmodule m(input wire signed [13:0] s_x, output wire hit); assign hit = (s_x <= NEG_TH); endmodule\n",
            )
        ):
            p_okc29 = work / f"r29_ok_cmp_{idx_vc29}.sv"
            p_okc29.write_text(ok_c29, encoding="utf-8")
            r_okc29 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_okc29)])
            self.assertEqual(r_okc29.returncode, 0, f"{ok_c29}: {r_okc29.stdout}")

        # 4) [P2-1] >64-character zero-padded integer `group_id` cross-split canonicalization in `lut_compiler_gate.py`
        p_g65 = work / "r29_leak65.jsonl"
        p_g65.write_text(
            json.dumps({"group_id": "0" * 64 + "7", "split": "train", "f0": 10, "label": 0})
            + "\n"
            + json.dumps({"group_id": 7, "split": "holdout", "f0": 10, "label": 0})
            + "\n",
            encoding="utf-8",
        )
        r_g65 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--dataset", str(p_g65)])
        self.assertEqual(r_g65.returncode, 2)
        self.assertEqual(json.loads(r_g65.stdout)["regime"], "BIT_EXACT_PARITY_DRIFT")

        # --- Round-30 (independent review) permanent regressions ---
        # 1) [P1-4] Comma-chained multi-instance feedback in `lut_compiler_gate.py` & `gds_lvs_gate.py`
        for idx_ch30, sv_ch30 in enumerate(
            (
                "module m(input en,d,output q,qb); nand u0(q,en,qb),u1(qb,d,q); endmodule\n",
                "module m(input en,d,output q,qb); nand (q,en,qb),(qb,d,q); endmodule\n",
                "module m(input en,d,output q,qb); NAND2_X1 u0(.A(en),.B(qb),.Y(q)), u1(.A(d),.B(q),.Y(qb)); endmodule\n",
                "module sub_n(input a,b,output y); assign y = ~(a & b); endmodule\n"
                "module m(input en,d,output q,qb); sub_n u0(en,qb,q), u1(d,q,qb); endmodule\n",
                "module sub_n#(parameter W=1)(input a,b,output y); assign y = ~(a & b); endmodule\n"
                "module m(input en,d,output q,qb); sub_n#(1) u0(en,qb,q), u1(d,q,qb); endmodule\n",
                "module sub_n#(parameter W=1)(input en,qb,output q); assign q = ~(en & qb); endmodule\n"
                "module m(input en,d,output q,qb); sub_n#(1) u0(.*), u1(d,q,qb); endmodule\n",
            )
        ):
            p_ch30 = work / f"r30_chain_{idx_ch30}.sv"
            p_ch30.write_text(sv_ch30, encoding="utf-8")
            r_ch30 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_ch30)])
            self.assertEqual(r_ch30.returncode, 2, sv_ch30)
            self.assertEqual(json.loads(r_ch30.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        p_gv_ch30 = work / "r30_gv_chain.v"
        p_gv_ch30.write_text(
            "module m(en, d, q, qb); input en, d; output q, qb; "
            "NAND2_X1 u0(.A(en),.B(qb),.Y(q)), u1(.A(d),.B(q),.Y(qb)); endmodule\n",
            encoding="utf-8",
        )
        r_gv_ch30 = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(p_gv_ch30)])
        self.assertEqual(r_gv_ch30.returncode, 2, r_gv_ch30.stdout)
        self.assertEqual(json.loads(r_gv_ch30.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        # 2) [P1-5] `protocol_dsp_gate.py`: `[1500, 500, 560, 500, 560, 1300]` (`[1] -> [1, 1]` extra bit under drift)
        p_spurious30 = work / "r30_spurious_tail.json"
        p_spurious30.write_text("[1500, 500, 560, 500, 560, 1300]", encoding="utf-8")
        r_sp30 = self._run_isolated_gate(
            "protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(p_spurious30)]
        )
        self.assertEqual(r_sp30.returncode, 2, r_sp30.stdout)
        sp30_j = json.loads(r_sp30.stdout)
        self.assertAlmostEqual(sp30_j["pulse_capture_audit"]["leader_normalized_recovery"], 0.5, places=3)

        # 3) [P1-6] `gds_lvs_gate.py`: zero-area edge-kissing via contact (`MET2` `x0` moved from `1660` to `1800`)
        zero_area_via_py = (
            "import json, struct, sys\n"
            "sys.path.insert(0, '.')\n"
            "import gds_lvs_gate as g\n"
            "raw_gds, die_j, gv = g._build_demo_mini_wafer()\n"
            "old_rect = bytearray()\n"
            "g._emit_gds_rect(old_rect, 69, 20, 1660, 2380, 1820, 2540)\n"
            "new_rect = bytearray()\n"
            "g._emit_gds_rect(new_rect, 69, 20, 1800, 2380, 1820, 2540)\n"
            "assert bytes(old_rect) in raw_gds\n"
            "kiss_gds = raw_gds.replace(bytes(old_rect), bytes(new_rect), 1)\n"
            "res = g.evaluate_gds_lvs_gate(gds_bytes=kiss_gds, die_layout=die_j, gate_verilog_text=gv)\n"
            "print(json.dumps({'passed': res['passed'], 'violations': res['violations']}))\n"
        )
        r_zvia30 = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", zero_area_via_py],
            cwd=str(mini_script_dir),
            capture_output=True,
            text=True,
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "TMPDIR": "/tmp"},
        )
        self.assertEqual(r_zvia30.returncode, 0, r_zvia30.stderr)
        zvia30_j = json.loads(r_zvia30.stdout)
        self.assertFalse(zvia30_j["passed"], zvia30_j)
        self.assertTrue(any("GDS_UNLANDED_VIA" in v for v in zvia30_j["violations"]), zvia30_j)

        # 4) [P2] All 3 `skills/*/agents/openai.yaml` explicitly advertise No-shell / prose-only fallback
        for sk_nm30 in ("lut-silicon-compiler", "cmos-gds-tapeout", "protocol-cloner-dsp"):
            oy_txt = (SKILLS_DIR / sk_nm30 / "agents" / "openai.yaml").read_text(encoding="utf-8")
            self.assertIn("No-shell / prose-only fallback", oy_txt, sk_nm30)

        # 5) [Round-31] `gds_lvs_gate.py`: VIA2 record of `ir_pulse_ai_core.gds` zero-area horizontal contact
        raw_ir31 = (self.m3_dies_dir / "ir_pulse_ai_core.gds").read_bytes()
        p_via2_31 = work / "r31_ir_via2_kiss.gds"
        p_via2_31.write_bytes(ir_unlanded_via2(raw_ir31))
        r_via2_31 = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gds", str(p_via2_31)])
        self.assertEqual(r_via2_31.returncode, 2, r_via2_31.stdout)
        self.assertTrue(
            any("GDS_UNLANDED_VIA" in v for v in json.loads(r_via2_31.stdout)["violations"]),
            r_via2_31.stdout,
        )

        # 6) [Round-32] Mixed `NAND2_X1 u0(.*); assign Y=1'b0;` & `sub_n#(1) u0(.*), u1(d,qb,q)` multi-driver contention,
        #    plus wildcard `.*` equivalence in `gds_lvs_gate` topology comparison (`rename n2 -> A`, `.A(A) -> .*`)
        p_mixed_drv32 = work / "r32_mixed_cell_assign.sv"
        p_mixed_drv32.write_text(
            "module m(input A,B,output wire Y); NAND2_X1 u0(.*); assign Y=1'b0; endmodule\n",
            encoding="utf-8",
        )
        for sk_nm32, scr_nm32, flg_nm32 in (
            ("lut-silicon-compiler", "lut_compiler_gate.py", "--sv"),
            ("cmos-gds-tapeout", "gds_lvs_gate.py", "--gate-verilog"),
        ):
            r_md32 = self._run_isolated_gate(sk_nm32, scr_nm32, [flg_nm32, str(p_mixed_drv32)])
            self.assertEqual(r_md32.returncode, 2, f"{scr_nm32}: {r_md32.stdout}")
            self.assertEqual(json.loads(r_md32.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        p_sub_drv32 = work / "r32_submod_multi_drv.sv"
        p_sub_drv32.write_text(
            "module sub_n#(parameter W=1)(input en,qb,output q); assign q = ~(en & qb); endmodule\n"
            "module m(input en,d,qb,output q); sub_n#(1) u0(.*), u1(d,qb,q); endmodule\n",
            encoding="utf-8",
        )
        r_sd32 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_sub_drv32)])
        self.assertEqual(r_sd32.returncode, 2, r_sd32.stdout)
        self.assertEqual(json.loads(r_sd32.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        wc_lvs_py = (
            "import json, sys\n"
            "sys.path.insert(0, '.')\n"
            "import gds_lvs_gate as g\n"
            "raw_gds, die_j, gv = g._build_demo_mini_wafer()\n"
            "gv_wc = gv.replace('wire n2;', 'wire A;').replace('.Y(n2)', '.Y(A)').replace('.A(n2)', '.*')\n"
            "assert '.*' in gv_wc\n"
            "res = g.evaluate_gds_lvs_gate(gds_bytes=raw_gds, die_layout=die_j, gate_verilog_text=gv_wc)\n"
            "print(json.dumps({'passed': res['passed'], 'violations': res['violations']}))\n"
        )
        r_wclvs32 = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", wc_lvs_py],
            cwd=str(mini_script_dir),
            capture_output=True,
            text=True,
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "TMPDIR": "/tmp"},
        )
        self.assertEqual(r_wclvs32.returncode, 0, r_wclvs32.stderr)
        wclvs32_j = json.loads(r_wclvs32.stdout)
        self.assertTrue(wclvs32_j["passed"], wclvs32_j)

        # 7) [Round-33] Single-line & `ifdef/else`-chained submodule contention in `lut_compiler_gate`,
        #    width-mismatched `assign Y = 2'b00;` contention in `gds_lvs_gate`, and exact decimal `[1500,504,700,350,700,901.8]` in `protocol_dsp_gate`
        for idx_l33, bad_l33 in enumerate(
            (
                "module sub_n#(parameter W=1)(input en,qb,output q); assign q = ~(en & qb); endmodule "
                "module m(input en,d,qb,output q); sub_n#(1) u0(.*), u1(d,qb,q); endmodule",
                "module sub_n#(parameter W=1)(input en,qb,output q); assign q = ~(en & qb); endmodule\n"
                "module m(input en,d,qb,output q); sub_n#(1) u0(.*)\n`ifdef FOO\n, u1(d,qb,q)\n`else\n, u2(d,qb,q)\n`endif\n; endmodule\n",
                "module sub_n#(parameter W=1)(input en,qb,output q); assign q = ~(en & qb); endmodule\n"
                "module m(input en,d,qb,output q,y1); sub_n#(1) u0(.*),\n`ifdef FOO\n u1(d,qb,y1)\n`else\n u2(d,qb,q)\n`endif\n; endmodule\n",
            )
        ):
            pl33 = work / f"r33_lut_sub_{idx_l33}.sv"
            pl33.write_text(bad_l33, encoding="utf-8")
            rl33 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pl33)])
            self.assertEqual(rl33.returncode, 2, f"{bad_l33}: {rl33.stdout}")
            self.assertEqual(json.loads(rl33.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        p_gv_2b00 = work / "r33_gv_2b00.sv"
        p_gv_2b00.write_text(
            "module m(input A,B,output wire Y); NAND2_X1 u0(.*); assign Y=2'b00; endmodule\n",
            encoding="utf-8",
        )
        r_gv33 = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(p_gv_2b00)])
        self.assertEqual(r_gv33.returncode, 2, r_gv33.stdout)
        self.assertEqual(json.loads(r_gv33.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        p_dsp_dec33 = work / "r33_exact_decimal_tail.json"
        p_dsp_dec33.write_text("[1500,504,700,350,700,901.8]", encoding="utf-8")
        r_dsp33 = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(p_dsp_dec33)])
        self.assertEqual(r_dsp33.returncode, 2, r_dsp33.stdout)
        dsp33_j = json.loads(r_dsp33.stdout)
        self.assertAlmostEqual(dsp33_j["pulse_capture_audit"]["leader_normalized_recovery"], 0.5, places=4)

        # 8) [Round-34] Semicolons inside `ifdef/else` branches across `lut_compiler_gate` & `gds_lvs_gate`,
        #    `assign Y = 2;` bare decimal integer contention in `gds_lvs_gate`, `bufif1` contention in `lut_compiler_gate`,
        #    and exact JSON decimal parsing (`199.99999999999999`) in `protocol_dsp_gate`
        p_ifdef_semi34 = work / "r34_ifdef_semi.sv"
        p_ifdef_semi34.write_text(
            "module m(input A,B,output wire Y); wire z; NAND2_X1 u0(.*),\n`ifdef FOO\nu1(A,B,z);\n`else\nu2(B,B,Y);\n`endif\nendmodule\n",
            encoding="utf-8",
        )
        for sk_nm34, scr_nm34, flg_nm34 in (
            ("lut-silicon-compiler", "lut_compiler_gate.py", "--sv"),
            ("cmos-gds-tapeout", "gds_lvs_gate.py", "--gate-verilog"),
        ):
            r_if34 = self._run_isolated_gate(sk_nm34, scr_nm34, [flg_nm34, str(p_ifdef_semi34)])
            self.assertEqual(r_if34.returncode, 2, f"{scr_nm34}: {r_if34.stdout}")
            self.assertEqual(json.loads(r_if34.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        for idx_l34, bad_l34 in enumerate(
            (
                "module sub_n#(parameter W=1)(input en,qb,output q); assign q = ~(en & qb); endmodule\n"
                "module m(input en,d,qb,output q,y1); sub_n#(1) u0(.*),\n`ifdef FOO\n u1(d,qb,y1);\n`else\n u2(d,qb,q);\n`endif\nendmodule\n",
                "module m(input A,B,output wire Y); NAND2_X1 u0(.*); bufif1 b(Y,A,1'b1); endmodule\n",
            )
        ):
            pl34 = work / f"r34_lut_{idx_l34}.sv"
            pl34.write_text(bad_l34, encoding="utf-8")
            rl34 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(pl34)])
            self.assertEqual(rl34.returncode, 2, rl34.stdout)
            self.assertEqual(json.loads(rl34.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        p_gv_int2 = work / "r34_gv_assign_int2.sv"
        p_gv_int2.write_text("module m(input A,B,output wire Y); NAND2_X1 u0(.*); assign Y=2; endmodule\n", encoding="utf-8")
        r_gvi34 = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gate-verilog", str(p_gv_int2)])
        self.assertEqual(r_gvi34.returncode, 2, r_gvi34.stdout)
        self.assertEqual(json.loads(r_gvi34.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        p_dsp_199 = work / "r34_exact_199_99999999999999.json"
        p_dsp_199.write_text("[9000,4500,199.99999999999999,560]", encoding="utf-8")
        r_dsp34 = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(p_dsp_199)])
        self.assertEqual(r_dsp34.returncode, 2, r_dsp34.stdout)
        self.assertAlmostEqual(json.loads(r_dsp34.stdout)["pulse_capture_audit"]["leader_normalized_recovery"], 0.5, places=4)

        # 9) [Round-35] VIA2-to-VIA2 inter-net overlap short, `define Q Y ... `undef Q,
        #    directed `wire n2,A; assign n2=A;` floating-A detection, and exact `fixed_window_tolerance_pct: 24.9999999999999999`
        p_v2_ov_sk35 = work / "r35_v2_overlap_ir.gds"
        p_v2_ov_sk35.write_bytes(ir_overlapping_via2(raw_ir31))
        r_v2ov35 = self._run_isolated_gate(
            "cmos-gds-tapeout",
            "gds_lvs_gate.py",
            ["--gds", str(p_v2_ov_sk35), "--die-json", str(self.m3_dies_dir / "ir_pulse_ai_core.json")],
        )
        self.assertEqual(r_v2ov35.returncode, 2, r_v2ov35.stdout)

        p_def_undef35 = work / "r35_def_undef.sv"
        p_def_undef35.write_text(
            "`define Q Y\nmodule m(input A,B,output Y); NAND2_X1 u(.*); assign `Q=2;\n`undef Q\nendmodule\n",
            encoding="utf-8",
        )
        for sk_nm35, scr_nm35, flg_nm35 in (
            ("lut-silicon-compiler", "lut_compiler_gate.py", "--sv"),
            ("cmos-gds-tapeout", "gds_lvs_gate.py", "--gate-verilog"),
        ):
            r_du35 = self._run_isolated_gate(sk_nm35, scr_nm35, [flg_nm35, str(p_def_undef35)])
            self.assertEqual(r_du35.returncode, 2, f"{scr_nm35}: {r_du35.stdout}")
            self.assertEqual(json.loads(r_du35.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        float_a_py = (
            "import json, sys\n"
            "sys.path.insert(0, '.')\n"
            "import gds_lvs_gate as g\n"
            "raw_gds, die_j, gv = g._build_demo_mini_wafer()\n"
            "gv_bad = gv.replace('wire n2;', 'wire n2,A; assign n2=A;').replace('.A(n2)', '.*')\n"
            "res = g.evaluate_gds_lvs_gate(gds_bytes=raw_gds, die_layout=die_j, gate_verilog_text=gv_bad)\n"
            "print(json.dumps({'passed': res['passed'], 'violations': res['violations']}))\n"
        )
        r_fla35 = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", float_a_py],
            cwd=str(mini_script_dir),
            capture_output=True,
            text=True,
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "TMPDIR": "/tmp"},
        )
        self.assertEqual(r_fla35.returncode, 0, r_fla35.stderr)
        self.assertFalse(json.loads(r_fla35.stdout)["passed"], r_fla35.stdout)

        p_tol35 = work / "r35_exact_tol24_999.json"
        p_tol35.write_text(
            '{"slicer_mode":"fixed_window","fixed_window_tolerance_pct":24.9999999999999999,"pulses_us":[2400,2400,1200,1200]}',
            encoding="utf-8",
        )
        r_tol35 = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(p_tol35)])
        self.assertEqual(r_tol35.returncode, 2, r_tol35.stdout)
        self.assertAlmostEqual(json.loads(r_tol35.stdout)["pulse_capture_audit"]["fixed_window_recovery"], 0.0, places=4)

        # 10) [Round-36] `define E / `define R `undef E, `wire A,wireA; assign wireA=B; NAND2_X1 u(.*);`,
        #     exact `[1349.99999999999999,1000,1000,1000]` < 1.35x contrast, and >256-char high-precision decimal token acceptance
        p_def_r36 = work / "r36_def_r_undef.sv"
        p_def_r36.write_text(
            "module m(input A,B,output Y); NAND2_X1 u(.*);\n`define E\n`define R `undef E\n`ifdef E\nassign Y=A*B;\n`endif\nendmodule\n",
            encoding="utf-8",
        )
        for sk_nm36, scr_nm36, flg_nm36 in (
            ("lut-silicon-compiler", "lut_compiler_gate.py", "--sv"),
            ("cmos-gds-tapeout", "gds_lvs_gate.py", "--gate-verilog"),
        ):
            r_dr36 = self._run_isolated_gate(sk_nm36, scr_nm36, [flg_nm36, str(p_def_r36)])
            self.assertEqual(r_dr36.returncode, 2, f"{scr_nm36}: {r_dr36.stdout}")
            self.assertEqual(json.loads(r_dr36.stdout)["regime"], "DSP_MULTIPLIER_TRAP")

        p_wirea36 = work / "r36_wirea_floating_a.sv"
        p_wirea36.write_text(
            "module m(input B,output Y);\nwire A,wireA; assign wireA=B;\nNAND2_X1 u(.*); endmodule\n",
            encoding="utf-8",
        )
        for sk_nm36b, scr_nm36b, flg_nm36b in (
            ("lut-silicon-compiler", "lut_compiler_gate.py", "--sv"),
            ("cmos-gds-tapeout", "gds_lvs_gate.py", "--gate-verilog"),
        ):
            r_wa36 = self._run_isolated_gate(sk_nm36b, scr_nm36b, [flg_nm36b, str(p_wirea36)])
            self.assertEqual(r_wa36.returncode, 2, f"{scr_nm36b}: {r_wa36.stdout}")
            self.assertEqual(json.loads(r_wa36.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        p_low_contrast36 = work / "r36_low_contrast.json"
        p_low_contrast36.write_text("[1349.99999999999999,1000,1000,1000]", encoding="utf-8")
        r_lc36 = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(p_low_contrast36)])
        self.assertEqual(r_lc36.returncode, 2, r_lc36.stdout)

        p_long_dec36 = work / "r36_long_decimal_ok.json"
        long_9000 = "9000." + ("0" * 300)
        p_long_dec36.write_text(f"[{long_9000}, 4500, 560, 1690, 560, 560]", encoding="utf-8")
        r_ld36 = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(p_long_dec36)])
        self.assertEqual(r_ld36.returncode, 0, r_ld36.stdout)

        # 11) [Round-37] `undefineall preprocessor, floating `wire n; assign y=n;`,
        #     1012 Hz Pronto carrier rejection, and 9-inverter chain output swap LVS in standalone `gds_lvs_gate.py`
        p_undefall37 = work / "r37_undefineall.sv"
        p_undefall37.write_text(
            "`define X\n`undefineall\nmodule m(input A,B,output Y);\nNAND2_X1 u(.*);\n`ifndef X\nassign Y=A*B;\n`endif\nendmodule\n",
            encoding="utf-8",
        )
        for sk_nm37, scr_nm37, flg_nm37 in (
            ("lut-silicon-compiler", "lut_compiler_gate.py", "--sv"),
            ("cmos-gds-tapeout", "gds_lvs_gate.py", "--gate-verilog"),
        ):
            r_ua37 = self._run_isolated_gate(sk_nm37, scr_nm37, [flg_nm37, str(p_undefall37)])
            self.assertEqual(r_ua37.returncode, 2, f"{scr_nm37}: {r_ua37.stdout}")
            self.assertEqual(json.loads(r_ua37.stdout)["regime"], "DSP_MULTIPLIER_TRAP")

        p_float37 = work / "r37_floating_assign.sv"
        p_float37.write_text("module m(output y);wire n;assign y=n;endmodule\n", encoding="utf-8")
        r_fl37 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_float37)])
        self.assertEqual(r_fl37.returncode, 2, r_fl37.stdout)
        self.assertEqual(json.loads(r_fl37.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        p_pronto37 = work / "r37_pronto_1012hz.txt"
        p_pronto37.write_text("0000 1000 0002 0000 0009 0004 0001 0001", encoding="utf-8")
        r_pr37 = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(p_pronto37)])
        self.assertEqual(r_pr37.returncode, 2, r_pr37.stdout)
        from ir.usb_bridge import pronto_hex_to_pulses_us

        with self.assertRaises(ValueError):
            pronto_hex_to_pulses_us("0000 1000 0002 0000 0009 0004 0001 0001")

        import asic

        inv9_sv37 = work / "r37_inv9.v"
        inv9_lns = ["module inv9_pair(input wire a, b, output wire y, z);"]
        for pfx, inp, outp in (("ca", "a", "y"), ("cb", "b", "z")):
            ws = [f"{pfx}_n{i}" for i in range(1, 9)]
            inv9_lns.append(f"  wire {', '.join(ws)};")
            pts = [inp, *ws, outp]
            for idx_i in range(9):
                inv9_lns.append(f"  INV_X1 u_{pfx}_{idx_i} (.A({pts[idx_i]}), .Y({pts[idx_i + 1]}));")
        inv9_lns.append("endmodule\n")
        gv_orig37 = "\n".join(inv9_lns)
        inv9_sv37.write_text(gv_orig37, encoding="utf-8")
        inv9_nl_json37 = work / "r37_inv9_netlist.json"
        subprocess.run(
            [
                "/opt/homebrew/bin/yosys",
                "-q",
                "-p",
                f"read_liberty -lib {asic.CMOS130_LIB_PATH}; read_verilog -sv {inv9_sv37}; hierarchy -check -top inv9_pair; write_json {inv9_nl_json37}",
            ],
            check=True,
        )
        inv9_die37 = asic.place_and_route_cmos_die(
            netlist_json_path=inv9_nl_json37,
            top_module="inv9_pair",
            die_id="inv9_pair",
            title="9-Inverter Dual Chain LVS Probe",
        )
        self.assertEqual(len([ins for ins in inv9_die37["instances"] if ins["cell"] == "INV_X1"]), 18)
        inv9_gds_bytes37 = asic.write_gdsii_bytes(inv9_die37)
        inv9_gds_p37 = work / "r37_inv9.gds"
        inv9_die_p37 = work / "r37_inv9_die.json"
        inv9_gds_p37.write_bytes(inv9_gds_bytes37)
        inv9_die_p37.write_text(json.dumps(inv9_die37), encoding="utf-8")
        h_end37 = gv_orig37.index(";") + 1
        gv_swap37 = work / "r37_inv9_swapped.v"
        gv_swap37.write_text(
            gv_orig37[:h_end37]
            + gv_orig37[h_end37:].replace("y", "__SWAP_Y__").replace("z", "y").replace("__SWAP_Y__", "z"),
            encoding="utf-8",
        )
        r_inv9_ok = self._run_isolated_gate(
            "cmos-gds-tapeout",
            "gds_lvs_gate.py",
            [
                "--gds",
                str(inv9_gds_p37),
                "--die-json",
                str(inv9_die_p37),
                "--gate-verilog",
                str(inv9_sv37),
            ],
        )
        self.assertEqual(r_inv9_ok.returncode, 0, r_inv9_ok.stdout)
        r_inv9_bad = self._run_isolated_gate(
            "cmos-gds-tapeout",
            "gds_lvs_gate.py",
            [
                "--gds",
                str(inv9_gds_p37),
                "--die-json",
                str(inv9_die_p37),
                "--gate-verilog",
                str(gv_swap37),
            ],
        )
        self.assertEqual(r_inv9_bad.returncode, 2, r_inv9_bad.stdout)

        # 12) [Round-38] Split MET3 VSS + split `power_rails` (without `core_bbox_nm`),
        #     common-clock DFF 1-cycles vs 2-cycle, 516-stage NAND2 chains sharing `en`, 2D `[1:0][0:0] y` partial floating `y[1]`,
        #     and exact `510.000000000000001` vs `500` (>2%) secondary `pulses` discrepancy
        def _gds_box38(ly: int, dt: int, x0: int, y0: int, x1: int, y1: int) -> bytes:
            return (
                struct.pack(">HBB", 4, 0x08, 0x00)
                + struct.pack(">HBBh", 6, 0x0D, 0x02, ly)
                + struct.pack(">HBBh", 6, 0x0E, 0x02, dt)
                + struct.pack(">HBB10i", 44, 0x10, 0x03, x0, y0, x1, y0, x1, y1, x0, y1, x0, y0)
                + struct.pack(">HBB", 4, 0x11, 0x00)
            )

        raw_ir_gds38 = (self.m3_dies_dir / "ir_pulse_ai_core.gds").read_bytes()
        raw_ir_die38 = json.loads((self.m3_dies_dir / "ir_pulse_ai_core.json").read_text(encoding="utf-8"))
        split_vss_gds38 = raw_ir_gds38.replace(
            _gds_box38(70, 20, 6040, 6880, 6400, 36800),
            _gds_box38(70, 20, 6040, 6880, 6400, 20000) + _gds_box38(70, 20, 6040, 20200, 6400, 36800),
            1,
        )
        spoof_die38 = {
            **raw_ir_die38,
            "power_rails": [
                pr for pr in raw_ir_die38["power_rails"] if not (pr.get("layer") == "MET3" and pr.get("net") == "VSS")
            ]
            + [
                {"net": "VSS", "layer": "MET3", "row": -1, "bbox": [6040, 6880, 6400, 20000]},
                {"net": "VSS", "layer": "MET3", "row": -1, "bbox": [6040, 20200, 6400, 36800]},
            ],
        }
        spoof_die38.pop("core_bbox_nm", None)
        p_svss_g38 = work / "r38_split_vss.gds"
        p_svss_j38 = work / "r38_split_vss.json"
        p_svss_g38.write_bytes(split_vss_gds38)
        p_svss_j38.write_text(json.dumps(spoof_die38), encoding="utf-8")
        r_svss38 = self._run_isolated_gate(
            "cmos-gds-tapeout",
            "gds_lvs_gate.py",
            ["--gds", str(p_svss_g38), "--die-json", str(p_svss_j38)],
        )
        self.assertEqual(r_svss38.returncode, 2, r_svss38.stdout)

        # In-memory isolated probes for 2x1-cycle vs 1x2-cycle DFFs and 516-stage shared-enable NAND2 output swap
        wl_probe_py38 = (
            "import gds_lvs_gate as g\n"
            "cells_self = [('DFF_P', {'CLK': 0, 'D': 1, 'Q': 1}), ('DFF_P', {'CLK': 0, 'D': 2, 'Q': 2}), ('XOR2_X1', {'A': 1, 'B': 2, 'Y': 3})]\n"
            "cells_cross = [('DFF_P', {'CLK': 0, 'D': 2, 'Q': 1}), ('DFF_P', {'CLK': 0, 'D': 1, 'Q': 2}), ('XOR2_X1', {'A': 1, 'B': 2, 'Y': 3})]\n"
            "ios_d = {0: {'in:clk'}, 3: {'out:y'}}\n"
            "ok_d, _ = g._wl_lvs_graphs_match(cells_self, ios_d, cells_cross, ios_d, use_io_names=True)\n"
            "assert not ok_d, 'DFF 1-cycles vs 2-cycle matched!'\n"
            "c_516 = []\n"
            "for i in range(516):\n"
            "    c_516.append(('NAND2_X1', {'A': 10 + i, 'B': 1, 'Y': 10 + i + 1}))\n"
            "    c_516.append(('NAND2_X1', {'A': 1000 + i, 'B': 1, 'Y': 1000 + i + 1}))\n"
            "ios_ok = {1: {'in:en'}, 10: {'in:a'}, 1000: {'in:b'}, 10 + 516: {'out:y'}, 1000 + 516: {'out:z'}}\n"
            "ios_sw = {1: {'in:en'}, 10: {'in:a'}, 1000: {'in:b'}, 10 + 516: {'out:z'}, 1000 + 516: {'out:y'}}\n"
            "ok_516_same, _ = g._wl_lvs_graphs_match(c_516, ios_ok, c_516, ios_ok, use_io_names=True)\n"
            "ok_516_swap, _ = g._wl_lvs_graphs_match(c_516, ios_ok, c_516, ios_sw, use_io_names=True)\n"
            "assert ok_516_same and not ok_516_swap, f'516-stage NAND2 failed: same={ok_516_same}, swap={ok_516_swap}'\n"
            "print('WL_PROBES_OK')\n"
        )
        iso_gds_dir38 = work / "r38_iso_gds"
        iso_gds_dir38.mkdir(exist_ok=True)
        gds_scr_iso = iso_gds_dir38 / "gds_lvs_gate.py"
        shutil.copy2(SKILLS_DIR / "cmos-gds-tapeout" / "scripts" / "gds_lvs_gate.py", gds_scr_iso)
        r_wlp38 = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", f"import sys; sys.path.insert(0, {str(gds_scr_iso.parent)!r}); " + wl_probe_py38],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("WL_PROBES_OK", r_wlp38.stdout)

        p_2d_fl38 = work / "r38_2d_partial_float.sv"
        p_2d_fl38.write_text("module m(input a,output [1:0][0:0] y);assign y[0]=a;endmodule\n", encoding="utf-8")
        r_2df38 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_2d_fl38)])
        self.assertEqual(r_2df38.returncode, 2, r_2df38.stdout)
        self.assertEqual(json.loads(r_2df38.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

        p_sec_2pct38 = work / "r38_sec_2pct_exceed.json"
        p_sec_2pct38.write_text(
            '{"pulses_us":[9000,4500,500,560],"pulses":[9000,4500,510.000000000000001,560]}',
            encoding="utf-8",
        )
        r_s2p38 = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(p_sec_2pct38)])
        self.assertEqual(r_s2p38.returncode, 2, r_s2p38.stdout)

        # 13) [Round-39] 6-DFF circulant `C_6` vs `C_3+C_3` 1-IR LVS, standalone `--gds` split-VSS trunk,
        #     `52241 > 52240` PRBOUNDARY breach, `[(1==1?3:7):0]` port `==`, `y[0][0+:1]` partial floating bits,
        #     `assign {y,y}=2'b10` intra-statement concat contention, `[9000,4500,560,250000]` 4-pulse saturated space,
        #     secondary `pulses` drift-stress (`199` vs `200`), and 4-tap fake majority / `x^x` self-canceling XOR guards
        r_svss_only39 = self._run_isolated_gate(
            "cmos-gds-tapeout",
            "gds_lvs_gate.py",
            ["--gds", str(p_svss_g38)],
        )
        self.assertEqual(r_svss_only39.returncode, 2, r_svss_only39.stdout)

        p_oob_g39 = work / "r39_oob_52241.gds"
        p_oob_g39.write_bytes(ir_outside_die(raw_ir_gds38))
        r_oob_g39 = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gds", str(p_oob_g39)])
        self.assertEqual(r_oob_g39.returncode, 2, r_oob_g39.stdout)

        ir_probe_py39 = (
            "import gds_lvs_gate as g\n"
            "def mk_circ6(k):\n"
            "    cs = [('INV_X1', {'A': 0, 'Y': 99})]\n"
            "    for i in range(6):\n"
            "        cs.append(('XOR2_X1', {'A': 10 + ((i - k) % 6), 'B': 10 + ((i + k) % 6), 'Y': 20 + i}))\n"
            "        cs.append(('DFF_P', {'CLK': 0, 'D': 20 + i, 'Q': 10 + i}))\n"
            "    return cs\n"
            "ios6 = {0: {'in:clk'}, 99: {'out:y'}}\n"
            "ok_same, _ = g._wl_lvs_graphs_match(mk_circ6(1), ios6, mk_circ6(1), ios6, use_io_names=True)\n"
            "ok_diff, _ = g._wl_lvs_graphs_match(mk_circ6(1), ios6, mk_circ6(2), ios6, use_io_names=True)\n"
            "assert ok_same and not ok_diff, f'circ6 1-IR failed: same={ok_same}, diff={ok_diff}'\n"
            "print('CIRC6_IR_OK')\n"
        )
        r_irp39 = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", f"import sys; sys.path.insert(0, {str(gds_scr_iso.parent)!r}); " + ir_probe_py39],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("CIRC6_IR_OK", r_irp39.stdout)

        for idx_l39, (sv_l39, exp_reg39) in enumerate(
            (
                ("module m(input signed [(1==1?3:7):0] a, output y); assign y = (a <= 4'd2); endmodule\n", "BIT_EXACT_PARITY_DRIFT"),
                ("module m(input a, output [1:0][1:0] y); assign y[0][0+:1] = a; endmodule\n", "PHYSICAL_DRC_LVS_VIOLATION"),
                ("module m(output y); assign {y, y} = 2'b10; endmodule\n", "PHYSICAL_DRC_LVS_VIOLATION"),
            )
        ):
            p_l39 = work / f"r39_lut_{idx_l39}.sv"
            p_l39.write_text(sv_l39, encoding="utf-8")
            r_l39 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_l39)])
            self.assertEqual(r_l39.returncode, 2, f"{sv_l39}: {r_l39.stdout}")
            self.assertEqual(json.loads(r_l39.stdout)["regime"], exp_reg39)

        for idx_p39, bad_pulses39 in enumerate(
            (
                "[9000, 4500, 560, 250000]",
                '{"pulses_us":[9000,4500,200,560],"pulses":[9000,4500,199,560]}',
            )
        ):
            p_bp39 = work / f"r39_bad_pulses_{idx_p39}.json"
            p_bp39.write_text(bad_pulses39, encoding="utf-8")
            r_bp39 = self._run_isolated_gate(
                "protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(p_bp39)]
            )
            self.assertEqual(r_bp39.returncode, 2, f"{bad_pulses39}: {r_bp39.stdout}")

        for idx_g39, bad_guard_sv39 in enumerate(
            (
                "module m(input a, b, c, d, input [7:0] u, v, output y);\n"
                "  wire gf = (a & b) | (a & c) | (a & d);\n"
                "  assign y = gf & ((u ^ v) == 8'hFF);\n"
                "endmodule\n",
                "module m(input a, b, c, input [7:0] x, output y);\n"
                "  wire gf = (a & b) | (b & c) | (a & c);\n"
                "  assign y = gf & ((x ^ x) == 8'h00);\n"
                "endmodule\n",
            )
        ):
            p_bg39 = work / f"r39_bad_guard_{idx_g39}.sv"
            p_bg39.write_text(bad_guard_sv39, encoding="utf-8")
            r_bg39 = self._run_isolated_gate(
                "protocol-cloner-dsp",
                "protocol_dsp_gate.py",
                ["--sv", str(p_bg39), "--require-guards"],
            )
            self.assertEqual(r_bg39.returncode, 2, f"{bad_guard_sv39}: {r_bg39.stdout}")

        # 14) [Round-40] `ifdef SYNTHESIS` multiplier across `lut_compiler_gate` & `protocol_dsp_gate`,
        #     constant-zero `wire [7:0] crc = a ^ a;`, valid all-ones RC-5 `[889]*27 + [8000]`, and `gds_lvs_gate`
        #     duplicate `in_a` TEXT / misplaced `MET3` TEXT / `LIBNAME`-before-`BGNLIB` header order
        p_syn_mul40 = work / "r40_ifdef_synthesis_mul.sv"
        p_syn_mul40.write_text(
            "module m(input [7:0] a,b,output [15:0] y);\n`ifdef SYNTHESIS\nassign y=a*b;\n`else\nassign y=a^b;\n`endif\nendmodule\n",
            encoding="utf-8",
        )
        for sk40, scr40 in (
            ("lut-silicon-compiler", "lut_compiler_gate.py"),
            ("protocol-cloner-dsp", "protocol_dsp_gate.py"),
        ):
            r_sm40 = self._run_isolated_gate(sk40, scr40, ["--sv", str(p_syn_mul40)])
            self.assertEqual(r_sm40.returncode, 2, f"{scr40}: {r_sm40.stdout}")
            self.assertEqual(json.loads(r_sm40.stdout)["regime"], "DSP_MULTIPLIER_TRAP")

        for idx_c40, bad_crc_sv40 in enumerate(
            (
                "module m(input x,y,z,input [7:0] a,output frame_valid);\n"
                "  wire [7:0] crc = a ^ a;\n"
                "  assign frame_valid = ((x&y)|(y&z)|(x&z)) & (crc == 0);\n"
                "endmodule\n",
                "module m(input x,y,z,input [7:0] a, b, output frame_valid);\n"
                "  wire [7:0] crc = a ^ b;\n"
                "  assign frame_valid = ((x&y)|(y&z)|(x&z)) & (crc == crc);\n"
                "endmodule\n",
            )
        ):
            p_crc0_40 = work / f"r40_const_zero_crc_{idx_c40}.sv"
            p_crc0_40.write_text(bad_crc_sv40, encoding="utf-8")
            r_crc0_40 = self._run_isolated_gate(
                "protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(p_crc0_40), "--require-guards"]
            )
            self.assertEqual(r_crc0_40.returncode, 2, r_crc0_40.stdout)

        p_rc5_all1 = work / "r40_rc5_all_ones.json"
        p_rc5_all1.write_text(json.dumps([889] * 27 + [8000]), encoding="utf-8")
        r_rc5_40 = self._run_isolated_gate(
            "protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(p_rc5_all1)]
        )
        self.assertEqual(r_rc5_40.returncode, 0, r_rc5_40.stdout)

        gds_r40_py = (
            "import gds_lvs_gate as g\n"
            "b, d, v = g._build_demo_mini_wafer()\n"
            "a = bytearray()\n"
            "g._emit_gds_text(a, 69, 5200, 2140, 'in_a')\n"
            "probes = (\n"
            "    b[:-8] + a + b[-8:],\n"
            "    b.replace(bytes.fromhex('00060d02004500061602'), bytes.fromhex('00060d02004600061602'), 1),\n"
            "    b[:6] + b[34:50] + b[6:34] + b[50:],\n"
            "    b[:112] + b[118:124] + b[112:118] + b[124:],\n"
            "    b.replace(b'in_b', b'in_a'),\n"
            ")\n"
            "for idx_p, x in enumerate(probes):\n"
            "    for j in (d, None):\n"
            "        res = g.evaluate_gds_lvs_gate(gds_bytes=x, die_layout=j, gate_verilog_text=v)\n"
            "        assert not res['passed'], (idx_p, j is not None, res)\n"
            "    res_only = g.evaluate_gds_lvs_gate(gds_bytes=x)\n"
            "    assert not res_only['passed'], (idx_p, 'gds_only', res_only)\n"
            "r = lambda k: [('DFF_P', dict(D=i, Q=(i + k) % 258, CLK='clk')) for i in range(258)]\n"
            "a_clk = {'clk': {'clk'}}\n"
            "assert g._wl_lvs_graphs_match(r(1), a_clk, r(2), a_clk, use_io_names=True)[0] is False\n"
            "assert g._wl_lvs_graphs_match(r(1), a_clk, r(1), a_clk, use_io_names=True)[0] is True\n"
            "assert g.audit_gate_verilog('module m;\\n`ifndef SYNTHESIS\\nendmodule\\n`endif')['violations']\n"
            "print('GDS_R40_OK')\n"
        )
        shutil.copy2(SKILLS_DIR / "cmos-gds-tapeout" / "scripts" / "gds_lvs_gate.py", gds_scr_iso)
        r_g40 = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", f"import sys; sys.path.insert(0, {str(gds_scr_iso.parent)!r}); " + gds_r40_py],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("GDS_R40_OK", r_g40.stdout)

        # 15) [Round-41] Asymmetric `ifndef SYNTHESIS \n endmodule`, slice self-CRC `crc_reg[7:0] == crc_reg`,
        #     and `group_key="split"` alias rejection
        p_unclosed_syn41 = work / "r41_unclosed_ifdef.sv"
        p_unclosed_syn41.write_text("module m;\n`ifndef SYNTHESIS\nendmodule\n`endif\n", encoding="utf-8")
        for sk41, scr41 in (
            ("lut-silicon-compiler", "lut_compiler_gate.py"),
            ("protocol-cloner-dsp", "protocol_dsp_gate.py"),
        ):
            r_us41 = self._run_isolated_gate(sk41, scr41, ["--sv", str(p_unclosed_syn41)])
            self.assertEqual(r_us41.returncode, 2, f"{scr41}: {r_us41.stdout}")

        p_self_crc_fsm41 = work / "r41_packet_fsm_self_crc.sv"
        p_self_crc_fsm41.write_text(
            (ROOT / "rtl_m2" / "packet_fsm.sv").read_text(encoding="utf-8").replace("rx_crc ==", "crc_reg[7:0] =="),
            encoding="utf-8",
        )
        r_sc41 = self._run_isolated_gate(
            "protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(p_self_crc_fsm41), "--require-guards"]
        )
        self.assertEqual(r_sc41.returncode, 2, r_sc41.stdout)

        p_gk_split41 = work / "r41_gk_split.jsonl"
        p_gk_split41.write_text(
            "\n".join(
                json.dumps({"group_id": "a", "split": sp_t, "features": {"x": 1}, "label": 0})
                for sp_t in ("train", "val", "holdout")
            )
            + "\n",
            encoding="utf-8",
        )
        r_gks41 = self._run_isolated_gate(
            "lut-silicon-compiler",
            "lut_compiler_gate.py",
            ["--dataset", str(p_gk_split41), "--group-key", "split"],
        )
        self.assertEqual(r_gks41.returncode, 2, r_gks41.stdout)

        # 16) [Round-42] `group_key="bucket"` split-aliasing / secondary `group_id` leakage,
        #     `1 || rx_crc == crc_reg` boolean tautology CRC masking, GDSII `STRNAME` after `BOUNDARY` +
        #     conflicting macro `INV_X1` `"A"` pin TEXT labels, and `258`-stage `MUX2_X1` `A`/`S` swap LVS
        p_bkt42 = work / "r42_bucket_alias.jsonl"
        p_bkt42.write_text(
            "\n".join(
                json.dumps({"group_id": "a", "bucket": sp_t, "split": sp_t, "features": {"x": idx_b}, "label": idx_b % 2})
                for idx_b, sp_t in enumerate(("train", "train", "val", "holdout"))
            )
            + "\n",
            encoding="utf-8",
        )
        self.assertEqual(
            self._run_isolated_gate(
                "lut-silicon-compiler",
                "lut_compiler_gate.py",
                ["--dataset", str(p_bkt42), "--group-key", "bucket"],
            ).returncode,
            2,
        )

        p_taut_crc42 = work / "r42_packet_fsm_taut_crc.sv"
        p_taut_crc42.write_text(
            (ROOT / "rtl_m2" / "packet_fsm.sv").read_text(encoding="utf-8").replace("rx_crc ==", "1 || rx_crc =="),
            encoding="utf-8",
        )
        self.assertEqual(
            self._run_isolated_gate(
                "protocol-cloner-dsp",
                "protocol_dsp_gate.py",
                ["--sv", str(p_taut_crc42), "--require-guards"],
            ).returncode,
            2,
        )

        gds_r42_py = (
            "import gds_lvs_gate as g\n"
            "b, d, v = g._build_demo_mini_wafer()\n"
            "a = bytearray()\n"
            "for x, y in [(740, 1460), (480, 1280)]:\n"
            "    g._emit_gds_text(a, 68, x, y, 'A')\n"
            "for m in (b[:98] + b[108:172] + b[98:108] + b[172:], b[:492] + a + b[492:]):\n"
            "    assert not g.evaluate_gds_lvs_gate(gds_bytes=m, die_layout=d, gate_verilog_text=v)['passed']\n"
            "    assert not g.evaluate_gds_lvs_gate(gds_bytes=m)['passed']\n"
            "def ring(k):\n"
            "    return [p for i in range(258) for p in [\n"
            "        ('DFF_P', dict(CLK=999, D=i+258, Q=i)),\n"
            "        ('MUX2_X1', dict(Y=i+258, A=(i+k)%258, S=(i+130-k)%258, B=(i-1)%258))]]\n"
            "q = {999: {'clk'}}\n"
            "assert g._wl_lvs_graphs_match(ring(1), q, ring(129), q, use_io_names=True)[0] is False\n"
            "assert g._wl_lvs_graphs_match(ring(1), q, ring(1), q, use_io_names=True)[0] is True\n"
            "print('GDS_R42_OK')\n"
        )
        r_g42 = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", f"import sys; sys.path.insert(0, {str(gds_scr_iso.parent)!r}); " + gds_r42_py],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("GDS_R42_OK", r_g42.stdout)

        # 17) [Round-43] Nullable secondary `episode_id=[7,8,None,7]` cross-split leakage,
        #     `(rx_crc & 0) == (crc_reg & 0)` bitvector annihilation & `&& (nec_chk_ok || !nec_chk_ok)` excluded-middle tautology,
        #     and `ring(7)` vs `ring(13)` coprime generator-offset MUX A/S LVS separation
        p_ep_null43 = work / "r43_nullable_episode_leak.jsonl"
        p_ep_null43.write_text(
            "\n".join(
                json.dumps({"group_id": g_c, "split": s_c, "episode_id": e_c, "features": {"x": ix_c}, "label": ix_c % 2})
                for ix_c, (g_c, s_c, e_c) in enumerate(zip("abcd", ("train", "train", "val", "holdout"), (7, 8, None, 7)))
            )
            + "\n",
            encoding="utf-8",
        )
        self.assertEqual(
            self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--dataset", str(p_ep_null43)]).returncode,
            2,
        )

        for idx_p43, bad_sv43 in enumerate(
            (
                (ROOT / "rtl_m2" / "packet_fsm.sv").read_text(encoding="utf-8").replace(
                    "rx_crc == crc_reg", "(rx_crc & 0) == (crc_reg & 0)"
                ),
                re.sub(
                    r"&& (\w+_chk_ok);",
                    r"&& (\1 || !\1);",
                    (ROOT / "rtl_m3" / "ir_tick_capture.sv").read_text(encoding="utf-8"),
                ),
            )
        ):
            p_bsv43 = work / f"r43_bad_proto_{idx_p43}.sv"
            p_bsv43.write_text(bad_sv43, encoding="utf-8")
            self.assertEqual(
                self._run_isolated_gate(
                    "protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(p_bsv43), "--require-guards"]
                ).returncode,
                2,
            )

        gds_r43_py = (
            "import gds_lvs_gate as g\n"
            "def ring(k):\n"
            "    return [c for i in range(258) for c in [\n"
            "        ('DFF_P', dict(CLK=999, D=i+258, Q=i)),\n"
            "        ('MUX2_X1', dict(Y=i+258, A=(i+k)%258, S=(i+20-k)%258, B=(i+1)%258))]]\n"
            "q = {999: {'clk'}}\n"
            "assert g._wl_lvs_graphs_match(ring(7), q, ring(13), q, use_io_names=True)[0] is False\n"
            "assert g._wl_lvs_graphs_match(ring(7), q, ring(7), q, use_io_names=True)[0] is True\n"
            "print('GDS_R43_OK')\n"
        )
        r_g43 = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", f"import sys; sys.path.insert(0, {str(gds_scr_iso.parent)!r}); " + gds_r43_py],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("GDS_R43_OK", r_g43.stdout)

        # 18) [Round-44] Touching MET1 VSS strap at y in (3239, 3240, 3241) -> True, False, False,
        #     order-invariant sparse secondary cohort `device_id="D"` across [a,b,c] & [b,a,c],
        #     single-bit `u[0]==~v[0]` vs 8-bit `(u^v)==8'hFF` / `u==~v`, and Pronto + rounded `pulses_us` min-recovery
        gds_r44_py = (
            "import gds_lvs_gate as g\n"
            "gw, dw, vw = g._build_demo_mini_wafer()\n"
            "res_y = []\n"
            "for y_t in (3239, 3240, 3241):\n"
            "    buf = bytearray(gw[:-8])\n"
            "    g._emit_gds_rect(buf, 68, 20, 2400, 1300, 2600, y_t)\n"
            "    g._emit_gds_text(buf, 68, 2500, 1500, 'VSS')\n"
            "    res_y.append(g.evaluate_gds_lvs_gate(gds_bytes=bytes(buf)+gw[-8:], die_layout=dw, gate_verilog_text=vw)['passed'])\n"
            "assert res_y == [True, False, False], res_y\n"
            "print('GDS_R44_OK')\n"
        )
        r_g44 = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", f"import sys; sys.path.insert(0, {str(gds_scr_iso.parent)!r}); " + gds_r44_py],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("GDS_R44_OK", r_g44.stdout)

        ra_44 = {"split": "val", "group_id": "a", "features": {"x": 0}, "label": 0}
        rb_44 = {"split": "train", "group_id": "b", "device_id": "D", "features": {"x": 1}, "label": 1}
        rc_44 = {"split": "holdout", "group_id": "c", "device_id": "D", "features": {"x": 2}, "label": 0}
        for idx_o44, ord_rows44 in enumerate(([ra_44, rb_44, rc_44], [rb_44, ra_44, rc_44])):
            p_ord44 = work / f"r44_sparse_dev_{idx_o44}.jsonl"
            p_ord44.write_text("\n".join(json.dumps(r_i) for r_i in ord_rows44) + "\n", encoding="utf-8")
            self.assertEqual(
                self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--dataset", str(p_ord44)]).returncode,
                2,
            )

        for idx_i44, (expr_44, exp_rc44) in enumerate((("u[0]==~v[0]", 2), ("(u^v)==8'hFF", 0), ("u==~v", 0))):
            p_int44 = work / f"r44_byte_int_{idx_i44}.sv"
            p_int44.write_text(
                f"module m(input a,b,c,input [7:0] u,v,output frame_valid);assign frame_valid=((a&b)|(b&c)|(a&c))&({expr_44});endmodule\n",
                encoding="utf-8",
            )
            self.assertEqual(
                self._run_isolated_gate(
                    "protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(p_int44), "--require-guards"]
                ).returncode,
                exp_rc44,
                expr_44,
            )

        x_pronto44 = {"pronto_hex": "0000 005C 0002 0000 0196 00CB 0009 0019"}
        for idx_pr44, pay_44 in enumerate((x_pronto44, {**x_pronto44, "pulses_us": [9011, 4506, 200, 555]})):
            p_pr44 = work / f"r44_pronto_dual_{idx_pr44}.json"
            p_pr44.write_text(json.dumps(pay_44), encoding="utf-8")
            res_pr44 = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses", str(p_pr44)])
            self.assertEqual(res_pr44.returncode, 2)
            self.assertAlmostEqual(json.loads(res_pr44.stdout)["pulse_capture_audit"]["leader_normalized_recovery"], 0.5)

        # 19) [Round-45] Float `episode_id=7.0` leakage, unary reduction `x - |y` carry adder,
        #     broken majority `(a&b)|(b&c)|(a&~c)`, wire-alias constant `wire [7:0] z=x; assign valid=mj&(x!=~z);`,
        #     stripped FEOL `POLY (66,20)`, isolated `MET3` PDN trunks, and duplicate JSON object keys
        p_ep_flt45 = work / "r45_float_episode_leak.jsonl"
        p_ep_flt45.write_text(
            '{"split":"train","group_id":"t","episode_id":7.0,"features":{"x":1},"label":0}\n'
            '{"split":"holdout","group_id":"h","episode_id":7.0,"features":{"x":2},"label":1}\n',
            encoding="utf-8",
        )
        self.assertEqual(
            self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--dataset", str(p_ep_flt45)]).returncode,
            2,
        )

        p_dup_lut45 = work / "r45_dup_key.jsonl"
        p_dup_lut45.write_text(
            '{"split":"train","group_id":"g1","group_id":"g2","features":{"x":1},"label":0}\n',
            encoding="utf-8",
        )
        self.assertEqual(
            self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--dataset", str(p_dup_lut45)]).returncode,
            2,
        )

        p_ured_sub45 = work / "r45_unary_red_sub.sv"
        p_ured_sub45.write_text(
            "module m(input [7:0] x, y, output [7:0] d); assign d = x - |y; endmodule\n",
            encoding="utf-8",
        )
        self.assertEqual(
            self._run_isolated_gate(
                "lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_ured_sub45), "--max-carry-adders", "0"]
            ).returncode,
            2,
        )

        for idx_p45, bad_sv45 in enumerate(
            (
                "module m(input clk,ir_rx_n,input [7:0] u,v,output valid); reg a,b,c; wire mj=(a&b)|(b&c)|(a&~c); assign valid=mj&((u^v)==8'hFF); endmodule\n",
                "module m(input clk,ir_rx_n,input [7:0] x,output valid); reg a,b,c; wire mj=(a&b)|(b&c)|(a&c); wire [7:0] z=x; assign valid=mj&(x!=~z); endmodule\n",
            )
        ):
            p_dsp45 = work / f"r45_bad_dsp_guard_{idx_p45}.sv"
            p_dsp45.write_text(bad_sv45, encoding="utf-8")
            self.assertEqual(
                self._run_isolated_gate(
                    "protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(p_dsp45), "--require-guards"]
                ).returncode,
                2,
                bad_sv45,
            )

        p_dup_pulse45 = work / "r45_dup_pulses.json"
        p_dup_pulse45.write_text('{"pulses_us":[9000,4500],"pulses_us":[9000,4500,560,560,560,1690,560,8000]}', encoding="utf-8")
        self.assertEqual(
            self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--pulses-json", str(p_dup_pulse45)]).returncode,
            2,
        )

        latest_m3_45 = (ROOT / "build" / "latest_m3.txt").read_text(encoding="utf-8").strip()
        dies_m3_45 = ROOT / "build" / latest_m3_45 / "asic" / "dies"
        gds_r45_py = (
            "import json, struct\n"
            "from pathlib import Path\n"
            "import gds_lvs_gate as g\n"
            f"dies = Path({str(dies_m3_45)!r})\n"
            "raw_g = (dies / 'logicnet_core.gds').read_bytes()\n"
            "die_d = json.loads((dies / 'logicnet_core.json').read_text(encoding='utf-8'))\n"
            "assert g.evaluate_gds_lvs_gate(gds_bytes=raw_g, die_layout=die_d)['passed'] is True\n"
            "assert g.evaluate_gds_lvs_gate(gds_bytes=raw_g)['passed'] is True\n"
            "def strip_ly(b, tl, td):\n"
            "    out = bytearray(); i = 0; eb = None; ly = dt = None\n"
            "    while i + 4 <= len(b):\n"
            "        rl, rt, dtp = struct.unpack_from('>HBB', b, i); rec = b[i:i+rl]; i += rl\n"
            "        if rt == 0x08: eb = bytearray(rec); ly = dt = None\n"
            "        elif eb is not None:\n"
            "            eb.extend(rec)\n"
            "            if rt == 0x0D and rl == 6: (ly,) = struct.unpack_from('>h', rec, 4)\n"
            "            elif rt == 0x0E and rl == 6: (dt,) = struct.unpack_from('>h', rec, 4)\n"
            "            elif rt == 0x11:\n"
            "                if not (ly == tl and dt == td): out.extend(eb)\n"
            "                eb = None\n"
            "        else: out.extend(rec)\n"
            "    return bytes(out)\n"
            "bare_poly = strip_ly(raw_g, 66, 20)\n"
            "assert g.evaluate_gds_lvs_gate(gds_bytes=bare_poly, die_layout=die_d)['passed'] is False\n"
            "assert g.evaluate_gds_lvs_gate(gds_bytes=bare_poly)['passed'] is False\n"
            "print('GDS_R45_OK')\n"
        )
        r_g45 = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", f"import sys; sys.path.insert(0, {str(gds_scr_iso.parent)!r}); " + gds_r45_py],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("GDS_R45_OK", r_g45.stdout)

    def test_27_round46_negative_literal_sub_majority_alias_and_partial_poly_gate_finger_deletion(self) -> None:
        """Round-46 regressions: `x - -1` carry detection, single-wire 3-alias majority rejection, and `INV_X1` `POLY[0]` gate-finger deletion."""
        with tempfile.TemporaryDirectory(prefix="portable_r46_", dir="/tmp") as td46:
            work46 = Path(td46)
            gds_iso46 = work46 / "gds_lvs_gate.py"
            shutil.copy2(SKILLS_DIR / "cmos-gds-tapeout" / "scripts" / "gds_lvs_gate.py", gds_iso46)

            # 1) `assign y = x - -1;` MUST count as 1 carry subtractor (`CARRY_CHAIN_BLOAT`), while `assign y = -8'sd1;` is 0!
            p_neg_sub46 = work46 / "r46_neg_sub.sv"
            p_neg_sub46.write_text("module m(input [7:0] x, output [7:0] y); assign y = x - -1; endmodule\n", encoding="utf-8")
            r_ns46 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_neg_sub46), "--max-carry-adders", "0"])
            self.assertEqual(r_ns46.returncode, 2)
            self.assertEqual(json.loads(r_ns46.stdout)["regime"], "CARRY_CHAIN_BLOAT")

            p_const_neg46 = work46 / "r46_const_neg.sv"
            p_const_neg46.write_text("module m(output signed [7:0] y); assign y = -8'sd1; endmodule\n", encoding="utf-8")
            r_cn46 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_const_neg46), "--max-carry-adders", "0"])
            self.assertEqual(r_cn46.returncode, 0, r_cn46.stdout)
            self.assertEqual(json.loads(r_cn46.stdout)["regime"], "TAPEOUT_READY")

            # 2) `wire a=rx,b=rx,c=rx; assign y=(a&b)|(a&c)|(b&c);` AND parallel duplicate FFs `a<=rx;b<=rx;c<=rx;` MUST fail `--require-guards`!
            for idx_al46, bad_maj_al46 in enumerate(
                (
                    "module m(input rx,input [7:0] x,z,output y,ok);wire a=rx,b=rx,c=rx;assign y=(a&b)|(a&c)|(b&c);assign ok=x==~z;endmodule\n",
                    "module m(input clk,rx,input [7:0] x,z,output y,ok);reg a,b,c;always @(posedge clk) begin a<=rx;b<=rx;c<=rx;end assign y=(a&b)|(a&c)|(b&c);assign ok=x==~z;endmodule\n",
                )
            ):
                p_bm46 = work46 / f"r46_bad_maj_{idx_al46}.sv"
                p_bm46.write_text(bad_maj_al46, encoding="utf-8")
                r_bm46 = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(p_bm46), "--require-guards"])
                self.assertEqual(r_bm46.returncode, 2, bad_maj_al46)
                self.assertEqual(json.loads(r_bm46.stdout)["regime"], "BIT_EXACT_PARITY_DRIFT")

            # 3) Deleting `INV_X1` MOSFET gate finger `POLY[0]` (leaving `POLY[1]` contact head!) MUST fail `gds_lvs_gate`!
            import asic as _asic46
            import copy as _cp46

            latest_m3_46 = (ROOT / "build" / "latest_m3.txt").read_text(encoding="utf-8").strip()
            dies_m3_46 = ROOT / "build" / latest_m3_46 / "asic" / "dies"
            d_ln46 = json.loads((dies_m3_46 / "logicnet_core.json").read_text(encoding="utf-8"))
            q_ln46 = _cp46.deepcopy(d_ln46)
            del q_ln46["cell_macros"]["INV_X1"]["polygons"]["POLY"][0]
            p_bad_gds46 = work46 / "r46_no_inv_finger.gds"
            p_bad_gds46.write_bytes(_asic46.write_gdsii_bytes(q_ln46))
            gds_r46_py = (
                "import json\n"
                "from pathlib import Path\n"
                "import gds_lvs_gate as g\n"
                f"raw_b = Path({str(dies_m3_46 / 'logicnet_core.gds')!r}).read_bytes()\n"
                f"bad_b = Path({str(p_bad_gds46)!r}).read_bytes()\n"
                f"die_d = json.loads(Path({str(dies_m3_46 / 'logicnet_core.json')!r}).read_text(encoding='utf-8'))\n"
                "assert g.evaluate_gds_lvs_gate(gds_bytes=raw_b, die_layout=die_d)['regime'] == 'TAPEOUT_READY'\n"
                "assert g.evaluate_gds_lvs_gate(gds_bytes=bad_b, die_layout=die_d)['regime'] == 'PHYSICAL_DRC_LVS_VIOLATION'\n"
                "assert g.evaluate_gds_lvs_gate(gds_bytes=bad_b)['regime'] == 'PHYSICAL_DRC_LVS_VIOLATION'\n"
                "print('GDS_R46_OK')\n"
            )
            r_g46 = subprocess.run(
                [sys.executable, "-I", "-S", "-B", "-c", f"import sys; sys.path.insert(0, {str(gds_iso46.parent)!r}); " + gds_r46_py],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("GDS_R46_OK", r_g46.stdout)

            # 4) [Round-47] `x - y - z` chained subtraction carry count (`2 > max_carry_adders=1`),
            #    concatenation-wrapped `{rx}` single-source majority voter rejection, and `INV_X1` partial `POLY` diffusion bridge!
            p_sub2_47 = work46 / "r47_sub_chain.sv"
            p_sub2_47.write_text("module m(input [7:0] x,y,z,output [7:0] d);assign d=x-y-z;endmodule\n", encoding="utf-8")
            r_s2_47 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_sub2_47), "--max-carry-adders", "1"])
            self.assertEqual(r_s2_47.returncode, 2, r_s2_47.stdout)
            self.assertEqual(json.loads(r_s2_47.stdout)["regime"], "CARRY_CHAIN_BLOAT")

            p_brace_maj47 = work46 / "r47_brace_maj.sv"
            p_brace_maj47.write_text(
                "module m(input rx,input [7:0] x,z,output y,ok);wire a={rx},b={rx},c={rx};assign y=(a&b)|(a&c)|(b&c);assign ok=x==~z;endmodule\n",
                encoding="utf-8",
            )
            r_bm47 = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(p_brace_maj47), "--require-guards"])
            self.assertEqual(r_bm47.returncode, 2, r_bm47.stdout)
            self.assertEqual(json.loads(r_bm47.stdout)["regime"], "BIT_EXACT_PARITY_DRIFT")

            q_bridge47 = _cp46.deepcopy(d_ln46)
            q_bridge47["cell_macros"]["INV_X1"]["polygons"]["POLY"][0] = [415, 240, 545, 1880]
            p_bridge_gds47 = work46 / "r47_inv_poly_bridge.gds"
            p_bridge_gds47.write_bytes(_asic46.write_gdsii_bytes(q_bridge47))
            r_br47 = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gds", str(p_bridge_gds47), "--die-json", str(dies_m3_46 / "logicnet_core.json")])
            self.assertEqual(r_br47.returncode, 2, r_br47.stdout)
            self.assertEqual(json.loads(r_br47.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

            # 5) [Round-48] `assign {a,b,c}={3{rx}};` single-source voter, `#(parameter N=8)(... output wire [N-1:0] d=x-y-z)` port carry,
            #    and top-level `POLY (66, 20)` injected into top structure of `logicnet_core.gds`!
            p_cat_maj48 = work46 / "r48_cat_maj.sv"
            p_cat_maj48.write_text(
                "module m(input rx,input [7:0] x,z,output y,ok);wire a,b,c;assign {a,b,c}={3{rx}};assign y=(a&b)|(a&c)|(b&c);assign ok=x==~z;endmodule\n",
                encoding="utf-8",
            )
            r_cm48 = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(p_cat_maj48), "--require-guards"])
            self.assertEqual(r_cm48.returncode, 2, r_cm48.stdout)
            self.assertEqual(json.loads(r_cm48.stdout)["regime"], "BIT_EXACT_PARITY_DRIFT")

            p_hdr_sub48 = work46 / "r48_hdr_sub.sv"
            p_hdr_sub48.write_text(
                "module m #(parameter N=8)(input [N-1:0] x,y,z,output wire [N-1:0] d=x-y-z);endmodule\n",
                encoding="utf-8",
            )
            r_hs48 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_hdr_sub48), "--max-carry-adders", "0"])
            self.assertEqual(r_hs48.returncode, 2, r_hs48.stdout)
            self.assertEqual(json.loads(r_hs48.stdout)["regime"], "CARRY_CHAIN_BLOAT")

            raw_ln_gds48 = (dies_m3_46 / "logicnet_core.gds").read_bytes()
            top_p_buf48 = bytearray()
            _asic46.gdsii._emit_boundary_rect(top_p_buf48, 66, 20, 11100, 15150, 11700, 15250)
            p_top_poly48 = work46 / "r48_top_poly_short.gds"
            p_top_poly48.write_bytes(raw_ln_gds48[:-8] + bytes(top_p_buf48) + raw_ln_gds48[-8:])
            r_tp48 = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gds", str(p_top_poly48), "--die-json", str(dies_m3_46 / "logicnet_core.json")])
            self.assertEqual(r_tp48.returncode, 2, r_tp48.stdout)
            self.assertEqual(json.loads(r_tp48.stdout)["regime"], "PHYSICAL_DRC_LVS_VIOLATION")

            # 6) [Round-49] `x$ - y$ - z` `$` identifier subtraction, `{3{rx ? x[0] : z[0]}}` ternary single-source voter,
            #    missing rail-tap `DIFF`, `VIA1-MET2-VIA1` internal `NAND2_X1` bridge, and disconnected `DFF_P` slave feedback!
            p_dlr_sub49 = work46 / "r49_dollar_sub.sv"
            p_dlr_sub49.write_text(
                "module m #(parameter N=8)(input [N-1:0] x$,y$,z,output wire [N-1:0] d=x$-y$-z);endmodule\n",
                encoding="utf-8",
            )
            r_ds49 = self._run_isolated_gate("lut-silicon-compiler", "lut_compiler_gate.py", ["--sv", str(p_dlr_sub49), "--max-carry-adders", "0"])
            self.assertEqual(r_ds49.returncode, 2, r_ds49.stdout)
            self.assertEqual(json.loads(r_ds49.stdout)["regime"], "CARRY_CHAIN_BLOAT")

            p_tern_maj49 = work46 / "r49_tern_maj.sv"
            p_tern_maj49.write_text(
                "module m(input rx,input [7:0] x,z,output y,ok);wire a,b,c;assign {a,b,c}={3{rx?x[0]:z[0]}};assign y=(a&b)|(a&c)|(b&c);assign ok=x==~z;endmodule\n",
                encoding="utf-8",
            )
            r_tm49 = self._run_isolated_gate("protocol-cloner-dsp", "protocol_dsp_gate.py", ["--sv", str(p_tern_maj49), "--require-guards"])
            self.assertEqual(r_tm49.returncode, 2, r_tm49.stdout)
            self.assertEqual(json.loads(r_tm49.stdout)["regime"], "BIT_EXACT_PARITY_DRIFT")

            def _r49_rect(*t_r: int) -> bytes:
                b_r = bytearray()
                _asic46.gdsii._emit_boundary_rect(b_r, *t_r)
                return bytes(b_r)

            p_nand_br49 = work46 / "r49_nand_internal_bridge.gds"
            p_nand_br49.write_bytes(
                raw_ln_gds48[:-8]
                + _r49_rect(68, 44, 11360, 14690, 11440, 14770)
                + _r49_rect(69, 20, 11350, 14680, 11910, 14780)
                + _r49_rect(68, 44, 11817, 14690, 11897, 14770)
                + raw_ln_gds48[-8:]
            )
            r_nb49 = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gds", str(p_nand_br49), "--die-json", str(dies_m3_46 / "logicnet_core.json")])
            self.assertEqual(r_nb49.returncode, 2, r_nb49.stdout)

            raw_tt_gds49 = (dies_m3_46 / "tt_um_silicon_ai.gds").read_bytes()
            p_dff_open49 = work46 / "r49_dff_open_fb.gds"
            p_dff_open49.write_bytes(
                raw_tt_gds49.replace(_r49_rect(66, 44, 4515, 1235, 4605, 1325), _r49_rect(66, 44, 892, 1965, 982, 2055))
            )
            r_do49 = self._run_isolated_gate("cmos-gds-tapeout", "gds_lvs_gate.py", ["--gds", str(p_dff_open49), "--die-json", str(dies_m3_46 / "tt_um_silicon_ai.json")])
            self.assertEqual(r_do49.returncode, 2, r_do49.stdout)

    def test_demo_does_not_mask_real_inputs(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            path = Path(folder) / "bad.sv"
            path.write_text("module m(input a,b,output y); assign y=a*b; endmodule")
            for skill, script in SKILL_SPECS:
                flag = "--gate-verilog" if script == "gds_lvs_gate.py" else "--sv"
                proc = self._run_isolated_gate(skill, script, ["--demo", flag, str(path)])
                self.assertEqual(proc.returncode, 2, (script, proc.stdout, proc.stderr))
                self.assertFalse(json.loads(proc.stdout)["passed"])

    def test_aliases_and_distinct_temporal_samples(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            path = Path(folder) / "voter.sv"
            for good, body in (
                (False, "reg [2:0] w; always @(posedge clk) w<={rx,(rx),z[0]};"),
                (False, "wire a=rx;reg [2:0] w;always @(posedge clk) w<={rx,a,z[0]};"),
                (False, "wire [2:0] w=({3{rx?x[0]:z[0]}});"),
                (False, "wire [2:0] t={3{rx}}; reg [2:0] w; always @(posedge clk) w<=t;"),
                (False, "wire [2:0] w=rx?{3{x[0]}}:{3{z[0]}};"),
                (False, "wire [2:0] t={rx,rx,z[0]}; wire [2:0] w=t[2:0];"),
                (True, "reg [2:0] w;always @(posedge clk) w<={w[1:0],rx};"),
                (True, "wire [2:0] w=x[2:0];"),
            ):
                path.write_text(
                    "module m(input clk,rx,input [7:0] x,z,output y,ok);" + body +
                    "assign y=(w[0]&w[1])|(w[0]&w[2])|(w[1]&w[2]);assign ok=x==~z;endmodule"
                )
                proc = self._run_isolated_gate(*SKILL_SPECS[2], ["--sv", str(path), "--require-guards"])
                self.assertEqual(proc.returncode, 0 if good else 2, (body, proc.stdout, proc.stderr))
                self.assertEqual(json.loads(proc.stdout)["passed"], good)
            path.write_text("module m(input x$mode,y$,output wire q$); assign q$=x$mode&y$; endmodule")
            proc = self._run_isolated_gate(*SKILL_SPECS[0], ["--sv", str(path)])
            self.assertEqual(proc.returncode, 0, proc.stdout)

    def test_macro_contacts_and_wafer_graph_agree_across_consumers(self) -> None:
        import copy
        from asic import verify_die_drc, write_gdsii_bytes
        from silicon_foundry import compile_wafer_3d_html

        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            path = Path(folder) / "mutant.gds"
            meta = Path(folder) / "die.json"
            for core, macro, edits in (
                ("logicnet_core", "INV_X1", {0: [515, 1318, 620, 1400], 5: [614, 1390, 631, 1840]}),
                ("logicnet_core", "INV_X1", {3: [435, 1328, 525, 1418]}),
                ("logicnet_core", "FILL_X1", {0: [100, 1200, 190, 1290]}),
                ("tt_um_silicon_ai", "DFF_P", {46: [4642, 1960, 4732, 2050]}),
                ("tt_um_silicon_ai", "dff_cells", {}),
                ("tt_um_silicon_ai", "output_buses", {}),
                ("ir_pulse_ai_core", "net_arrival_tenths_ps", {}),
            ):
                with self.subTest(core=core, macro=macro, edits=edits):
                    die = json.loads((self.m3_dies_dir / f"{core}.json").read_bytes())
                    view = json.loads((self.m3_dies_dir / f"{core}_view.json").read_bytes())
                    if edits:
                        broken = copy.deepcopy(die)
                        contacts = broken["cell_macros"][macro]["polygons"]["LICON"]
                        for index, box in edits.items():
                            contacts[index:index+1] = [box]
                        raw = write_gdsii_bytes(broken)
                    else:
                        raw = (self.m3_dies_dir / f"{core}.gds").read_bytes()
                        dag = die["gate_dag"] = view["gate_dag"]
                        if macro == "dff_cells":
                            dag[macro] = []
                        elif macro == "output_buses":
                            dag[macro]["uio_out"][0] = dag[macro]["uio_out"][7]
                        else:
                            dag[macro][121] = 0
                    self.assertFalse(verify_die_drc(die, raw)["passed"])
                    with self.assertRaises(ValueError):
                        compile_wafer_3d_html(view, raw)
                    path.write_bytes(raw)
                    meta.write_text(json.dumps(die))
                    proc = self._run_isolated_gate(*SKILL_SPECS[1], ["--gds", str(path), "--die-json", str(meta)])
                    self.assertEqual(proc.returncode, 2, (proc.stdout, proc.stderr))
                    self.assertFalse(json.loads(proc.stdout)["passed"])


if __name__ == "__main__":
    unittest.main()
