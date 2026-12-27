"""Comprehensive Hardware-in-the-Loop Tests for `asic/` (130 nm CMOS, P&R, STA, GDSII & Tiny Tapeout)."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile
import unittest

from asic import (
    CELL_LIBRARY,
    CMOS130_CELLS_SV_PATH,
    CMOS130_LIB_PATH,
    DIE_LAYOUT_SCHEMA,
    GDS_DBU_METERS,
    GDS_USER_UNIT,
    MAX_DIE_JSON_BYTES,
    ROW_HEIGHT_NM,
    SITE_WIDTH_NM,
    StaCellNode,
    StaNetNode,
    TT_TILE_HEIGHT_NM,
    TT_TILE_WIDTH_NM,
    build_full_asic_flow,
    decode_gds_real8,
    emit_tiny_tapeout_tile,
    encode_gds_real8,
    read_gdsii_summary,
    run_sta,
    verify_die_drc,
    verify_gate_level_vvp,
    write_gdsii_bytes,
)

ROOT = Path(__file__).resolve().parents[2]
MAIN_REPO_BUILD = ROOT / "build"

DECISION_CORE_INPUT_PORTS: tuple[str, ...] = (
    "f0_env",
    "f1_env_rel",
    "f2_manch_delta",
    "f3_env_mad",
    "f4_dphi_rel",
    "f5_dphi_mad",
    "f6_psk_cos",
    "f7_psk_sin",
    "raw_dphi_sum16",
    "raw_psk_cos",
    "raw_psk_sin",
)


def _locate_m2_compiled_cores() -> tuple[Path, Path]:
    """Locate read-only compiled M2 `logicnet_core.sv` and `gbdt_core.sv`."""
    for bdir in (ROOT / "build", MAIN_REPO_BUILD):
        latest = bdir / "latest_m2.txt"
        if latest.is_file():
            run_name = latest.read_text(encoding="utf-8").strip()
            rtl_src = bdir / run_name / "rtl_src"
            ln_sv = rtl_src / "logicnet_core.sv"
            gb_sv = rtl_src / "gbdt_core.sv"
            if ln_sv.is_file() and gb_sv.is_file():
                return ln_sv, gb_sv
    raise FileNotFoundError("Could not locate compiled M2 logicnet_core.sv and gbdt_core.sv")


def _build_decision_core_vectors(count: int = 576, seed: int = 20261225) -> list[dict[str, int]]:
    """Generate >= 512 boundary, threshold-straddling, and random 14-bit signed feature vectors."""
    rng = random.Random(seed)
    thresholds = (
        -8192,
        -512,
        -168,
        -127,
        -126,
        -125,
        -110,
        -106,
        -41,
        -40,
        -39,
        -30,
        -28,
        -27,
        -26,
        -8,
        -4,
        -3,
        -2,
        -1,
        0,
        1,
        29,
        30,
        31,
        35,
        52,
        53,
        60,
        64,
        82,
        96,
        98,
        99,
        110,
        115,
        145,
        158,
        166,
        173,
        180,
        210,
        220,
        247,
        266,
        302,
        308,
        415,
        416,
        1024,
        8191,
    )
    vectors: list[dict[str, int]] = []

    # 1. Deterministic corner sweeps (all-zero, rail min, rail max, threshold sweeps)
    for idx, tval in enumerate(thresholds):
        vec = {pname: int(thresholds[(idx + k * 3) % len(thresholds)]) for k, pname in enumerate(DECISION_CORE_INPUT_PORTS)}
        vec["locked_mod"] = idx % 6
        vectors.append(vec)

    # 2. Random multi-feature stimulus across full 14-bit signed range & realistic DSP range
    while len(vectors) < count:
        wide = (len(vectors) % 5 == 0)
        lo, hi = (-8192, 8191) if wide else (-480, 620)
        vec = {
            pname: (rng.choice(thresholds) if rng.random() < 0.35 else rng.randint(lo, hi))
            for pname in DECISION_CORE_INPUT_PORTS
        }
        vec["locked_mod"] = rng.randint(0, 5)
        vectors.append(vec)

    return vectors


class TestCmos130AsicFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.logicnet_sv, cls.gbdt_sv = _locate_m2_compiled_cores()
        cls.core_vectors = _build_decision_core_vectors(count=576, seed=20261225)
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="test_asic_m3_", dir="/tmp")
        cls.work_dir = Path(cls._tmpdir.name)

        cls.logicnet_res = build_full_asic_flow(
            sv_paths=cls.logicnet_sv,
            top_module="decision_core",
            die_id="logicnet_core",
            title="Compiled K=6 LUT-LogicNet Decision Core (130 nm CMOS)",
            out_dir=cls.work_dir / "dies",
            vectors=cls.core_vectors,
        )
        cls.gbdt_res = build_full_asic_flow(
            sv_paths=cls.gbdt_sv,
            top_module="decision_core",
            die_id="gbdt_core",
            title="Compiled Oblivious GBDT Ensemble Core (130 nm CMOS)",
            out_dir=cls.work_dir / "dies",
            vectors=cls.core_vectors,
        )
        cls.tt_res = emit_tiny_tapeout_tile(
            logicnet_sv_path=cls.logicnet_sv,
            out_dir=cls.work_dir / "tiny_tapeout",
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_01_cell_library_geometries_and_gds_real8_encoding(self) -> None:
        self.assertTrue(CMOS130_LIB_PATH.is_file())
        self.assertTrue(CMOS130_CELLS_SV_PATH.is_file())

        expected_cells = {
            "BUF_X1": (3, 4),
            "INV_X1": (2, 2),
            "NAND2_X1": (3, 4),
            "NOR2_X1": (3, 4),
            "NAND3_X1": (4, 6),
            "NOR3_X1": (4, 6),
            "AOI21_X1": (4, 6),
            "OAI21_X1": (4, 6),
            "AOI22_X1": (5, 8),
            "OAI22_X1": (5, 8),
            "XOR2_X1": (6, 10),
            "MUX2_X1": (5, 8),
            "DFF_P": (10, 20),
            "TIEHI_X1": (2, 2),
            "TIELO_X1": (2, 2),
            "FILL_X1": (1, 0),
        }
        self.assertEqual(set(CELL_LIBRARY.keys()), set(expected_cells.keys()))
        for cname, (sites, mosfets) in expected_cells.items():
            macro = CELL_LIBRARY[cname]
            self.assertEqual(macro.sites, sites, cname)
            self.assertEqual(macro.width_nm, sites * SITE_WIDTH_NM, cname)
            self.assertEqual(macro.height_nm, ROW_HEIGHT_NM, cname)
            self.assertEqual(macro.mosfet_count, mosfets, cname)
            self.assertEqual(macro.pmos_count + macro.nmos_count, mosfets, cname)
            self.assertEqual(macro.poly_fingers, mosfets // 2, cname)
            # Every cell has continuous NWELL + top VDD & bottom VSS MET1 rails
            self.assertGreaterEqual(len(macro.polygons["NWELL"]), 1, cname)
            self.assertGreaterEqual(len(macro.polygons["MET1"]), 2, cname)
            if mosfets > 0:
                self.assertGreaterEqual(len(macro.polygons["DIFF"]), 2, cname)
                self.assertGreaterEqual(len(macro.polygons["POLY"]), mosfets // 2, cname)
                self.assertGreaterEqual(len(macro.polygons["LICON"]), 4, cname)

        # IBM excess-64 base-16 REAL8 exact round-trip checks
        for val in (0.0, 1.0, -1.0, GDS_USER_UNIT, GDS_DBU_METERS, 130e-9, -3.141592653589793):
            raw8 = encode_gds_real8(val)
            self.assertEqual(len(raw8), 8)
            dec = decode_gds_real8(raw8)
            if val == 0.0:
                self.assertEqual(dec, 0.0)
            else:
                self.assertAlmostEqual(dec / val, 1.0, places=13)

    def test_02_logicnet_cmos130_synthesis_vvp_mutant_gds_and_drc(self) -> None:
        res = self.logicnet_res
        self.assertEqual(res["synthesis"]["unmapped_cell_count"], 0)
        self.assertGreaterEqual(res["parity"]["vectors_tested"], 512)
        self.assertEqual(res["parity"]["mismatches"], 0)
        self.assertTrue(res["parity"]["passed"])
        self.assertTrue(res["drc"]["passed"])
        self.assertEqual(res["drc"]["violation_count"], 0)
        self.assertLess(res["json_byte_size"], MAX_DIE_JSON_BYTES)

        layout = res["layout"]
        self.assertEqual(layout["schema"], DIE_LAYOUT_SCHEMA)
        self.assertGreater(layout["stats"]["transistor_count"], 800)
        self.assertGreater(layout["critical_path"]["critical_path_ps"], 100.0)
        self.assertGreater(layout["critical_path"]["fmax_mhz"], 100.0)
        self.assertGreater(len(layout["critical_path"]["critical_cell_ids"]), 2)
        self.assertEqual(layout["stats"]["unrouted_multipin_net_count"], 0)
        self.assertGreaterEqual(layout["stats"]["row_utilization_pct"], 65.0)
        self.assertLessEqual(layout["stats"]["row_utilization_pct"], 78.0)

        # Every placed cell has semantic group + output cone provenance
        self.assertGreaterEqual(len(layout["cones"]), 4)
        for inst in layout["instances"]:
            self.assertTrue(inst["group"])
            self.assertGreaterEqual(len(inst["cones"]), 1)

        # GDSII binary round-trip verification from disk
        gds_bytes = Path(res["paths"]["die_gds"]).read_bytes()
        gds_summary = read_gdsii_summary(gds_bytes)
        self.assertAlmostEqual(gds_summary["user_unit"], 1e-3, places=15)
        self.assertAlmostEqual(gds_summary["dbu_meters"], 1e-9, places=21)
        self.assertEqual(gds_summary["top_structures"], ["logicnet_core"])
        self.assertEqual(
            gds_summary["total_srefs"],
            layout["stats"]["active_cell_count"] + layout["stats"]["filler_cell_count"],
        )

        # Planted 1-gate CMOS netlist fault MUST be caught by verify_gate_level_vvp
        mutant_parity = verify_gate_level_vvp(
            rtl_sv_paths=self.logicnet_sv,
            gate_v_path=res["paths"]["gate_verilog"],
            top_module="decision_core",
            vectors=self.core_vectors[:128],
            inject_fault=True,
        )
        self.assertFalse(mutant_parity["passed"])
        self.assertGreater(mutant_parity["mismatches"], 0)
        self.assertIsNotNone(mutant_parity["first_mismatch"])

    def test_03_gbdt_cmos130_synthesis_and_logicnet_silicon_advantage(self) -> None:
        gb = self.gbdt_res
        ln = self.logicnet_res

        self.assertEqual(gb["synthesis"]["unmapped_cell_count"], 0)
        self.assertGreaterEqual(gb["parity"]["vectors_tested"], 512)
        self.assertEqual(gb["parity"]["mismatches"], 0)
        self.assertTrue(gb["drc"]["passed"])
        self.assertEqual(gb["drc"]["violation_count"], 0)
        self.assertLess(gb["json_byte_size"], MAX_DIE_JSON_BYTES)

        # Verify JSON round-trip -> write_gdsii_bytes -> verify_die_drc passes cleanly
        reloaded_gb_layout = json.loads(Path(gb["paths"]["die_json"]).read_text(encoding="utf-8"))
        roundtrip_gds = write_gdsii_bytes(reloaded_gb_layout)
        rt_drc = verify_die_drc(reloaded_gb_layout, roundtrip_gds)
        self.assertTrue(rt_drc["passed"], rt_drc["violations"])

        # Assert LUT-LogicNet uses dramatically fewer CMOS transistors & um^2 silicon area than GBDT
        self.assertLess(
            ln["stats"]["transistor_count"] * 4,
            gb["stats"]["transistor_count"],
        )
        self.assertLess(
            ln["stats"]["active_cell_area_um2"] * 4.0,
            gb["stats"]["active_cell_area_um2"],
        )
        self.assertLess(
            ln["stats"]["die_area_um2"] * 4.0,
            gb["stats"]["die_area_um2"],
        )

    def test_04_tiny_tapeout_160x100um_tile_shuttle_package(self) -> None:
        tt = self.tt_res
        self.assertTrue(Path(tt["tt_verilog_path"]).is_file())
        self.assertTrue(Path(tt["info_yaml_path"]).is_file())
        self.assertTrue(Path(tt["paths"]["die_gds"]).is_file())
        self.assertLess(tt["json_byte_size"], MAX_DIE_JSON_BYTES)

        self.assertEqual(tt["synthesis"]["unmapped_cell_count"], 0)
        self.assertEqual(tt["parity"]["mismatches"], 0)
        self.assertGreaterEqual(tt["parity"]["vectors_tested"], 512)
        self.assertTrue(tt["drc"]["passed"], tt["drc"]["violations"])

        layout = tt["layout"]
        self.assertEqual(layout["die_width_nm"], TT_TILE_WIDTH_NM)
        self.assertEqual(layout["die_height_nm"], TT_TILE_HEIGHT_NM)
        self.assertLessEqual(layout["stats"]["dff_count"], 40)
        self.assertGreaterEqual(layout["stats"]["dff_count"], 20)
        self.assertLess(layout["stats"]["die_utilization_pct"], 55.0)
        self.assertEqual(layout["stats"]["die_area_um2"], 16000.0)

        info_text = Path(tt["info_yaml_path"]).read_text(encoding="utf-8")
        self.assertIn("tt_um_silicon_ai", info_text)
        self.assertIn('tiles: "1x1"', info_text)

    def test_05_negative_drc_catches_planted_overlap_oob_and_rail_gap(self) -> None:
        base_layout = copy.deepcopy(self.logicnet_res["layout"])
        self.assertGreaterEqual(len(base_layout["instances"]), 2)

        # Negative test A: Planted cell overlap (move cell 1 directly onto cell 0's (x, y))
        overlap_layout = copy.deepcopy(base_layout)
        overlap_layout["instances"][1]["x"] = overlap_layout["instances"][0]["x"]
        overlap_layout["instances"][1]["y"] = overlap_layout["instances"][0]["y"]
        overlap_gds = write_gdsii_bytes(overlap_layout)
        overlap_drc = verify_die_drc(overlap_layout, overlap_gds)
        self.assertFalse(overlap_drc["passed"])
        self.assertGreater(overlap_drc["checks"]["cell_overlap_count"], 0)

        # Negative test B: Planted out-of-bounds cell (push cell past die_width_nm)
        oob_layout = copy.deepcopy(base_layout)
        oob_layout["instances"][0]["x"] = int(oob_layout["die_width_nm"]) + 480
        oob_gds = write_gdsii_bytes(oob_layout)
        oob_drc = verify_die_drc(oob_layout, oob_gds)
        self.assertFalse(oob_drc["passed"])
        self.assertGreater(oob_drc["checks"]["out_of_bounds_cell_count"], 0)

        # Negative test C: Planted filler rail gap (delete a single FILL_X1 span from a row)
        if base_layout["filler_spans"]:
            gap_layout = copy.deepcopy(base_layout)
            gap_layout["filler_spans"].pop(0)
            gap_gds = write_gdsii_bytes(gap_layout)
            gap_drc = verify_die_drc(gap_layout, gap_gds)
            self.assertFalse(gap_drc["passed"])
            self.assertGreater(gap_drc["checks"]["rail_gap_count"], 0)
            self.assertLess(gap_drc["checks"]["rail_coverage_pct"], 100.0)

        # Negative test D: Completely emptied filler_spans still resolves true top die (never FILL_X1)
        empty_fill_layout = copy.deepcopy(base_layout)
        empty_fill_layout["filler_spans"] = []
        empty_fill_layout["instances"][1]["x"] = empty_fill_layout["instances"][0]["x"]
        empty_fill_layout["instances"][1]["y"] = empty_fill_layout["instances"][0]["y"]
        empty_fill_gds = write_gdsii_bytes(empty_fill_layout)
        empty_fill_drc = verify_die_drc(empty_fill_layout, empty_fill_gds)
        self.assertFalse(empty_fill_drc["passed"])
        self.assertGreater(empty_fill_drc["checks"]["cell_overlap_count"], 0)
        self.assertGreater(empty_fill_drc["checks"]["rail_gap_count"], 0)

        # Negative test E: Raw GDSII via stripping (unmodified die_layout vs stripped gds_bytes) MUST fail raw-GDS LVS
        via_stripped_for_gds = copy.deepcopy(base_layout)
        for r_mut in via_stripped_for_gds["routes"]:
            if isinstance(r_mut, list) and len(r_mut) == 8:
                r_mut[6] = []
                r_mut[7] = []
        stripped_gds = write_gdsii_bytes(via_stripped_for_gds)
        stripped_drc = verify_die_drc(base_layout, stripped_gds)
        self.assertFalse(stripped_drc["passed"])
        self.assertGreater(stripped_drc["checks"]["gds_open_net_count"], 0)

        # Negative test F: Dropping 1 sink VIA1 on a >=3-pin net MUST fail raw-GDS terminal connectivity
        open_sink_layout = copy.deepcopy(base_layout)
        dropped_one = False
        for r_mut in open_sink_layout["routes"]:
            if isinstance(r_mut, list) and len(r_mut) == 8 and len(r_mut[6]) >= 6:
                r_mut[6] = r_mut[6][:-2]
                r_mut[3] = max(0, int(r_mut[3]) - 1)
                dropped_one = True
                break
        self.assertTrue(dropped_one)
        open_sink_gds = write_gdsii_bytes(open_sink_layout)
        open_sink_drc = verify_die_drc(open_sink_layout, open_sink_gds)
        self.assertFalse(open_sink_drc["passed"])
        self.assertGreater(open_sink_drc["checks"]["gds_open_net_count"], 0)

    def test_07_adversarial_redteam_regressions(self) -> None:
        adv_dir = self.work_dir / "adversarial"
        adv_dir.mkdir(parents=True, exist_ok=True)

        # 1. 4-bit DFF_P register bank (multi-site 10-site macro 1D row bin-packing + registered fault kill)
        reg4_sv = adv_dir / "reg4.sv"
        reg4_sv.write_text(
            "module reg4 (input wire clk, input wire [3:0] d, output reg [3:0] q);\n"
            "  always @(posedge clk) q <= d;\n"
            "endmodule\n",
            encoding="utf-8",
        )
        reg4_vecs = [{"d": 0}, {"d": 5}, {"d": 10}, {"d": 15}, {"d": 3}]
        reg4_flow = build_full_asic_flow(
            sv_paths=reg4_sv,
            top_module="reg4",
            die_id="reg4",
            title="4-Bit Register Bank",
            out_dir=adv_dir / "reg4_out",
            vectors=reg4_vecs,
            clock_port="clk",
        )
        self.assertTrue(reg4_flow["drc"]["passed"])
        self.assertEqual(reg4_flow["parity"]["mismatches"], 0)
        reg4_mut = verify_gate_level_vvp(
            rtl_sv_paths=reg4_sv,
            gate_v_path=reg4_flow["paths"]["gate_verilog"],
            top_module="reg4",
            vectors=reg4_vecs,
            clock_port="clk",
            inject_fault=True,
        )
        self.assertFalse(reg4_mut["passed"])
        self.assertGreater(reg4_mut["mismatches"], 0)

        # 2. 2-stage unreset pipeline with hierarchical escaped wire + fault injection
        pipe2_sv = adv_dir / "pipe2.sv"
        pipe2_sv.write_text(
            "module pipe_stage (input wire clk, input wire [3:0] a, output reg [3:0] w);\n"
            "  always @(posedge clk) w <= ~a;\n"
            "endmodule\n"
            "module pipe2 (input wire clk, input wire [3:0] d, output reg [3:0] q);\n"
            "  wire [3:0] mid;\n"
            "  pipe_stage u_sub (.clk(clk), .a(d), .w(mid));\n"
            "  always @(posedge clk) q <= mid;\n"
            "endmodule\n",
            encoding="utf-8",
        )
        pipe2_vecs = [{"d": 1}, {"d": 6}, {"d": 9}, {"d": 12}, {"d": 15}]
        pipe2_flow = build_full_asic_flow(
            sv_paths=pipe2_sv,
            top_module="pipe2",
            die_id="pipe2",
            title="2-Stage Unreset Pipeline",
            out_dir=adv_dir / "pipe2_out",
            vectors=pipe2_vecs,
            clock_port="clk",
        )
        self.assertTrue(pipe2_flow["drc"]["passed"])
        self.assertEqual(pipe2_flow["parity"]["mismatches"], 0)
        pipe2_mut = verify_gate_level_vvp(
            rtl_sv_paths=pipe2_sv,
            gate_v_path=pipe2_flow["paths"]["gate_verilog"],
            top_module="pipe2",
            vectors=pipe2_vecs,
            clock_port="clk",
            inject_fault=True,
        )
        self.assertFalse(pipe2_mut["passed"])
        self.assertGreater(pipe2_mut["mismatches"], 0)

        # 3. 18-input / 17-output compact 2-row die overflowing both Left & Right onto Bottom MET3 pads
        crowd_sv = adv_dir / "pin_crowd.sv"
        crowd_sv.write_text(
            "module pin_crowd (input wire [17:0] a, output wire [16:0] y);\n"
            "  assign y = a[16:0] ^ {17{a[17]}};\n"
            "endmodule\n",
            encoding="utf-8",
        )
        crowd_vecs = [{"a": (i * 7919) & 0x3FFFF} for i in range(32)]
        crowd_flow = build_full_asic_flow(
            sv_paths=crowd_sv,
            top_module="pin_crowd",
            die_id="pin_crowd",
            title="High-Pin-Density 2-Row Die",
            out_dir=adv_dir / "crowd_out",
            vectors=crowd_vecs,
        )
        self.assertTrue(crowd_flow["drc"]["passed"], crowd_flow["drc"]["violations"])
        self.assertEqual(crowd_flow["drc"]["checks"]["pin_overlap_count"], 0)

        # 4. Parallel co-critical STA DAG branches both report exact 0.0 ps slack
        sta_cells = [
            StaCellNode(cell_id="inv_a", cell_type="INV_X1", input_nets={"A": 1}, output_net=3),
            StaCellNode(cell_id="inv_b", cell_type="INV_X1", input_nets={"A": 2}, output_net=4),
            StaCellNode(cell_id="nand_out", cell_type="NAND2_X1", input_nets={"A": 3, "B": 4}, output_net=5),
        ]
        sta_nets = {
            1: StaNetNode(1, None, "in_a", [("inv_a", "A")], [], 2.0),
            2: StaNetNode(2, None, "in_b", [("inv_b", "A")], [], 2.0),
            3: StaNetNode(3, "inv_a", None, [("nand_out", "A")], [], 4.0),
            4: StaNetNode(4, "inv_b", None, [("nand_out", "B")], [], 4.0),
            5: StaNetNode(5, "nand_out", None, [], ["out_y"], 3.0),
        }
        sta_res = run_sta(sta_cells, sta_nets)
        self.assertEqual(sta_res["cell_slack_ps"]["inv_a"], 0.0)
        self.assertEqual(sta_res["cell_slack_ps"]["inv_b"], 0.0)
        self.assertEqual(sta_res["cell_slack_ps"]["nand_out"], 0.0)

    def test_06_zero_escape_hatches_and_strict_cmos_domain_hygiene(self) -> None:
        # 1. Forbidden non-silicon token scan across all files under asic/ and tests/asic/
        # Build pattern dynamically so the test file itself stays 100% free of banned words.
        banned_stems = (
            "ro" + "bot",
            "du" + "ck",
            "mo" + "tor",
            "ser" + "vo",
            "jo" + "int",
            "ac" + "tuat",
            "kine" + "matic",
        )
        banned_re = re.compile(r"\b(?:" + "|".join(s + r"\w*" for s in banned_stems) + r")\b", re.IGNORECASE)

        scanned_files = 0
        hits: list[str] = []
        for folder in (ROOT / "asic", ROOT / "tests" / "asic"):
            for p in sorted(folder.rglob("*")):
                if not p.is_file() or "__pycache__" in p.parts or p.suffix in (".pyc", ".gds"):
                    continue
                scanned_files += 1
                text = p.read_text(encoding="utf-8")
                for line_no, line in enumerate(text.splitlines(), start=1):
                    m = banned_re.search(line)
                    if m:
                        hits.append(f"{p.relative_to(ROOT)}:{line_no}:{m.group(0)}")

        self.assertGreaterEqual(scanned_files, 9)
        self.assertEqual(hits, [], f"Forbidden domain terms found: {hits}")

        # Always run the bundled audit. An explicit external scanner can check a chosen Git base too.
        from compiler import scan_escape_hatches

        files = [f for root in (ROOT / "asic", ROOT / "tests" / "asic") for f in root.rglob("*.py")]
        self.assertEqual(scan_escape_hatches(files), [])
        if scanner := os.environ.get("SILICON_BREAKER_SCRIPT"):
            proc = subprocess.run(
                [
                    "python3",
                    scanner,
                    "scan",
                    "--base",
                    os.environ.get("SILICON_BREAKER_BASE", "HEAD"),
                    "--include-untracked",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"breaker.py scan reported escape-hatch findings:\n{proc.stdout}\n{proc.stderr}",
            )

    def test_07_raw_gds_feol_poly_met1_vdd_vss_jumper_and_3d_pdn_continuity(self) -> None:
        from asic.drc import verify_die_drc
        from asic.gdsii import _emit_boundary_rect, write_gdsii_bytes
        import struct

        latest_m3 = (ROOT / "build" / "latest_m3.txt").read_text(encoding="utf-8").strip()
        dies_dir = ROOT / "build" / latest_m3 / "asic" / "dies"
        die_layout = json.loads((dies_dir / "logicnet_core.json").read_text(encoding="utf-8"))
        clean_gds = (dies_dir / "logicnet_core.gds").read_bytes()

        clean_drc = verify_die_drc(die_layout, clean_gds)
        self.assertTrue(clean_drc["passed"], clean_drc["violations"])
        self.assertEqual(clean_drc["checks"]["gds_open_net_count"], 0)
        self.assertEqual(clean_drc["checks"]["gds_shorted_net_count"], 0)

        # 1) Raw-GDS MET1 VDD-to-VSS jumper inside core MUST fail `verify_die_drc`
        b_jmp = bytearray(clean_gds[:-8])
        _emit_boundary_rect(b_jmp, 68, 20, 8280, 10720, 8440, 11500)
        b_jmp.extend(clean_gds[-8:])
        jmp_drc = verify_die_drc(die_layout, bytes(b_jmp))
        self.assertFalse(jmp_drc["passed"])
        self.assertGreater(jmp_drc["checks"]["gds_shorted_net_count"], 0)

        # Helper to strip all BOUNDARY elements of a target (layer, datatype) from raw GDSII bytes
        def _strip_gds_layer(raw_b: bytes, tgt_ly: int, tgt_dt: int) -> bytes:
            out_b = bytearray()
            i = 0
            n = len(raw_b)
            el_buf: bytearray | None = None
            el_ly: int | None = None
            el_dt: int | None = None
            while i + 4 <= n:
                rlen, rtype, dtype = struct.unpack_from(">HBB", raw_b, i)
                rec = raw_b[i : i + rlen]
                i += rlen
                if rtype == 0x08:
                    el_buf = bytearray(rec)
                    el_ly = el_dt = None
                elif el_buf is not None:
                    el_buf.extend(rec)
                    if rtype == 0x0D and rlen == 6:
                        (el_ly,) = struct.unpack_from(">h", rec, 4)
                    elif rtype == 0x0E and rlen == 6:
                        (el_dt,) = struct.unpack_from(">h", rec, 4)
                    elif rtype == 0x11:
                        if not (el_ly == tgt_ly and el_dt == tgt_dt):
                            out_b.extend(el_buf)
                        el_buf = None
                else:
                    out_b.extend(rec)
            return bytes(out_b)

        # 2) Stripping FEOL POLY (66, 20) from raw GDSII MUST fail `verify_die_drc`
        no_poly_gds = _strip_gds_layer(clean_gds, 66, 20)
        no_poly_drc = verify_die_drc(die_layout, no_poly_gds)
        self.assertFalse(no_poly_drc["passed"])

        # 3) Omitting 3D VIA1/MET2/VIA2 power-via stitch stacks (isolating MET3 trunks from MET1 row rails) MUST fail
        unstitched_die = dict(die_layout)
        unstitched_die["power_rails"] = [
            pr for pr in die_layout["power_rails"] if pr.get("layer") in ("MET1", "MET3")
        ]
        unstitched_gds = write_gdsii_bytes(unstitched_die)
        unstitched_drc = verify_die_drc(unstitched_die, unstitched_gds)
        self.assertFalse(unstitched_drc["passed"])
        self.assertGreater(unstitched_drc["checks"]["gds_open_net_count"], 0)

        # 4) [Round-46] 100% of placed active-cell LICON contacts (including INV_X1 drain contacts) MUST touch MET1,
        #    and deleting a single MOSFET gate finger (`INV_X1` `POLY[0]`) MUST fail `verify_die_drc`!
        import copy as _copy46
        from typing import Any
        from asic.cell_geometries import GDS_LAYERS
        from asic.gdsii import parse_gdsii_structures

        parsed_clean = parse_gdsii_structures(clean_gds)["structures"]
        top_nm46 = next(k for k in parsed_clean if k not in {sr["sname"] for st in parsed_clean.values() for sr in st["srefs"]})

        def _sref_boxes(sr_rec: dict[str, Any], lname: str) -> list[list[int]]:
            lp_t = GDS_LAYERS[lname]
            return [
                [b["bbox"][0] + sr_rec["x"], b["bbox"][1] + sr_rec["y"], b["bbox"][2] + sr_rec["x"], b["bbox"][3] + sr_rec["y"]]
                for b in parsed_clean[sr_rec["sname"]]["boundaries"]
                if (b["layer"], b["datatype"]) == lp_t
            ]

        all_refs46 = parsed_clean[top_nm46]["srefs"]
        all_licons46 = [c for r in all_refs46 if r["sname"] != "FILL_X1" for c in _sref_boxes(r, "LICON")]
        all_m1_46 = [
            b
            for r in [*all_refs46, {"sname": top_nm46, "x": 0, "y": 0}]
            for b in _sref_boxes(r, "MET1")
        ]
        self.assertGreater(len(all_licons46), 0)
        for lc_box in all_licons46:
            self.assertTrue(
                any(
                    max(lc_box[0], mb[0]) < min(lc_box[2], mb[2]) and max(lc_box[1], mb[1]) < min(lc_box[3], mb[3])
                    for mb in all_m1_46
                ),
                f"Unlanded LICON {lc_box} missing MET1 overlap",
            )

        q46 = _copy46.deepcopy(die_layout)
        inv_macro_k = next((k for k in q46["cell_macros"] if k != "FILL_X1" and q46["cell_macros"][k]["polygons"]["POLY"]), None)
        self.assertIsNotNone(inv_macro_k)
        assert inv_macro_k is not None
        del q46["cell_macros"][inv_macro_k]["polygons"]["POLY"][0]
        bad_finger_gds = write_gdsii_bytes(q46)
        self.assertFalse(verify_die_drc(die_layout, bad_finger_gds)["passed"])
        self.assertFalse(verify_die_drc(q46, clean_gds)["passed"])
        self.assertFalse(verify_die_drc(q46, bad_finger_gds)["passed"])

        # 5) [Round-47] Every active CMOS cell in CELL_LIBRARY MUST pass full 2D-polygon switch-level MOSFET truth-table
        #    simulation (`0` floating NAND2/NOR2 outputs, `0` VDD-VSS shorts), and shifting INV_X1 `POLY[0]` to leave
        #    an un-gated diffusion bridge (`[415, 240, 545, 1880]`) MUST fail `verify_die_drc`!
        from asic.cell_geometries import audit_cmos_cell_switch_level

        for cname47, mac47 in CELL_LIBRARY.items():
            if mac47.is_filler:
                continue
            errs47 = audit_cmos_cell_switch_level(
                cname47,
                mac47.polygons,
                {pn: (ps.x_nm, ps.y_nm) for pn, ps in mac47.pins.items()},
                mac47.pmos_count,
                mac47.nmos_count,
            )
            self.assertEqual(errs47, [], f"{cname47} failed switch-level truth-table LVS: {errs47}")

        if "INV_X1" in die_layout["cell_macros"]:
            q47 = _copy46.deepcopy(die_layout)
            q47["cell_macros"]["INV_X1"]["polygons"]["POLY"][0] = [415, 240, 545, 1880]
            bridge_gds47 = write_gdsii_bytes(q47)
            self.assertFalse(verify_die_drc(die_layout, bridge_gds47)["passed"])
            self.assertFalse(verify_die_drc(q47, clean_gds)["passed"])

        # 6) [Round-48] Injecting a top-level FEOL `POLY (66, 20)` or `LICON (66, 44)` polygon into top die structure MUST fail DRC!
        from asic.gdsii import _emit_boundary_rect

        top_poly_rec = bytearray()
        _emit_boundary_rect(top_poly_rec, 66, 20, 100, 100, 400, 200)
        bad_top_poly_gds = clean_gds[:-8] + bytes(top_poly_rec) + clean_gds[-8:]
        self.assertFalse(verify_die_drc(die_layout, bad_top_poly_gds)["passed"])

        # 7) [Round-49] Removing ohmic rail-tap `DIFF` islands or dropping a `VIA1` onto an internal non-pin `MET1` node MUST fail DRC!
        if "INV_X1" in die_layout["cell_macros"]:
            q49 = _copy46.deepcopy(die_layout)
            q49["cell_macros"]["INV_X1"]["polygons"]["DIFF"] = [[105, y - 9, 855, y + 349] for y in (1740, 640)]
            self.assertFalse(verify_die_drc(die_layout, write_gdsii_bytes(q49))["passed"])


if __name__ == "__main__":
    unittest.main()
