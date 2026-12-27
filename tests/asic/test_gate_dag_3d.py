"""Bit-exact parity & timing tests for Milestone 4 topological 130 nm CMOS gate-DAG (`asic/gate_dag.py`)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from asic import (
    CMOS130_CELLS_SV_PATH,
    GATE_DAG_SCHEMA,
    build_live_gate_dag,
    build_tiny_tapeout_stimulus_vectors,
    evaluate_gate_dag_python,
)
from run_m3 import _build_ir_decision_vectors, _build_sdr_decision_vectors

ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = ROOT / "build"


def _active_m3_dies_dir() -> Path:
    m3_name = (BUILD_DIR / "latest_m3.txt").read_text(encoding="utf-8").strip()
    return (BUILD_DIR / m3_name / "asic" / "dies").resolve()


class TestCmosGateDag3D(unittest.TestCase):
    def _assert_combinational_vvp_parity(self, die_id: str, vectors: list[dict[str, int]]) -> None:
        dies_dir = _active_m3_dies_dir()
        layout = json.loads((dies_dir / f"{die_id}.json").read_text(encoding="utf-8"))
        dag = build_live_gate_dag(layout)
        self.assertEqual(dag["schema"], GATE_DAG_SCHEMA)
        self.assertEqual(len(dag["cells"]), len(layout["instances"]))
        self.assertEqual(len(dag["topo"]), len(layout["instances"]))

        gate_v = dies_dir / f"{die_id}.cmos_gates.v"
        top = layout["top_module"]
        in_buses = sorted(dag["input_buses"].items())
        out_buses = sorted(dag["output_buses"].items())

        decls = [
            f"reg [{len(bits) - 1}:0] {name};" if len(bits) > 1 else f"reg {name};"
            for name, bits in in_buses
        ]
        decls += [
            f"wire [{len(bits) - 1}:0] {name};" if len(bits) > 1 else f"wire {name};"
            for name, bits in out_buses
        ]
        conns = ", ".join(f".{name}({name})" for name, _ in in_buses + out_buses)
        fmt = " ".join("%0d" for _ in out_buses)
        args = ", ".join(name for name, _ in out_buses)

        stim_lines: list[str] = []
        for vec in vectors:
            assigns = " ".join(
                f"{name} = {len(bits)}'d{int(vec.get(name, 0)) & ((1 << len(bits)) - 1)};"
                for name, bits in in_buses
            )
            stim_lines.append(f'{assigns} #1; $display("VEC {fmt}", {args});')

        tb = (
            "`timescale 1ns/1ps\nmodule tb;\n"
            + "\n".join(decls)
            + f"\n{top} dut({conns});\ninitial begin\n"
            + "\n".join(stim_lines)
            + "\n$finish;\nend\nendmodule\n"
        )

        with tempfile.TemporaryDirectory() as td:
            tb_path = Path(td) / "tb.sv"
            vvp_path = Path(td) / "sim.vvp"
            tb_path.write_text(tb, encoding="utf-8")
            subprocess.run(
                [
                    "/opt/homebrew/bin/iverilog",
                    "-g2012",
                    "-o",
                    str(vvp_path),
                    str(CMOS130_CELLS_SV_PATH),
                    str(gate_v),
                    str(tb_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            out_lines = [
                ln[4:].strip()
                for ln in subprocess.run(
                    ["/opt/homebrew/bin/vvp", str(vvp_path)],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.splitlines()
                if ln.startswith("VEC ")
            ]

        self.assertEqual(len(out_lines), len(vectors))
        for idx, (vec, line) in enumerate(zip(vectors, out_lines)):
            got = evaluate_gate_dag_python(dag, vec)["outputs"]
            exp_vals = [int(tok) for tok in line.split()]
            for (oname, _), ev in zip(out_buses, exp_vals):
                self.assertEqual(
                    got[oname],
                    ev,
                    f"{die_id} vector {idx} output {oname} mismatch: got {got[oname]} != vvp {ev}",
                )

    def test_01_combinational_dies_zero_vvp_mismatches(self) -> None:
        sdr_vecs = _build_sdr_decision_vectors(96)
        ir_vecs = _build_ir_decision_vectors(96)
        self._assert_combinational_vvp_parity("logicnet_core", sdr_vecs)
        self._assert_combinational_vvp_parity("gbdt_core", sdr_vecs)
        self._assert_combinational_vvp_parity("ir_pulse_ai_core", ir_vecs)

    def test_02_sequential_tiny_tapeout_dff_zero_vvp_mismatches(self) -> None:
        dies_dir = _active_m3_dies_dir()
        layout = json.loads((dies_dir / "tt_um_silicon_ai.json").read_text(encoding="utf-8"))
        dag = build_live_gate_dag(layout)
        self.assertGreaterEqual(len(dag["dff_cells"]), 30)

        tt_vecs = build_tiny_tapeout_stimulus_vectors()[:160]
        gate_v = dies_dir / "tt_um_silicon_ai.cmos_gates.v"
        top = layout["top_module"]
        in_buses = sorted(dag["input_buses"].items())
        out_buses = sorted(dag["output_buses"].items())

        decls = [
            f"reg [{len(bits) - 1}:0] {name};" if len(bits) > 1 else f"reg {name};"
            for name, bits in in_buses
        ]
        decls += [
            f"wire [{len(bits) - 1}:0] {name};" if len(bits) > 1 else f"wire {name};"
            for name, bits in out_buses
        ]
        conns = ", ".join(f".{name}({name})" for name, _ in in_buses + out_buses)
        fmt = " ".join("%0d" for _ in out_buses)
        args = ", ".join(name for name, _ in out_buses)

        stim_lines = [
            "clk = 1'b0; rst_n = 1'b0; ena = 1'b1; ui_in = 8'd0; uio_in = 8'd0; "
            "#2; clk = 1'b1; #2; clk = 1'b0; rst_n = 1'b1; #2;"
        ]
        for vec in tt_vecs:
            assigns = " ".join(
                f"{name} = {len(bits)}'d{int(vec.get(name, 1 if name in ('ena', 'rst_n') else 0)) & ((1 << len(bits)) - 1)};"
                for name, bits in in_buses
                if name != "clk"
            )
            stim_lines.append(f'{assigns} #2; clk = 1\'b1; #2; clk = 1\'b0; #1; $display("VEC {fmt}", {args});')

        tb = (
            "`timescale 1ns/1ps\nmodule tb;\n"
            + "\n".join(decls)
            + f"\n{top} dut({conns});\ninitial begin\n"
            + "\n".join(stim_lines)
            + "\n$finish;\nend\nendmodule\n"
        )

        with tempfile.TemporaryDirectory() as td:
            tb_path = Path(td) / "tb_tt.sv"
            vvp_path = Path(td) / "sim_tt.vvp"
            tb_path.write_text(tb, encoding="utf-8")
            subprocess.run(
                [
                    "/opt/homebrew/bin/iverilog",
                    "-g2012",
                    "-o",
                    str(vvp_path),
                    str(CMOS130_CELLS_SV_PATH),
                    str(gate_v),
                    str(tb_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            out_lines = [
                ln[4:].strip()
                for ln in subprocess.run(
                    ["/opt/homebrew/bin/vvp", str(vvp_path)],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.splitlines()
                if ln.startswith("VEC ")
            ]

        st = evaluate_gate_dag_python(
            dag,
            {"rst_n": 0, "ena": 1, "ui_in": 0, "uio_in": 0},
            None,
            clock_edge=True,
        )
        dff_q = st["dff_q"]

        self.assertEqual(len(out_lines), len(tt_vecs))
        for idx, (vec, line) in enumerate(zip(tt_vecs, out_lines)):
            stim = dict(vec)
            stim.setdefault("ena", 1)
            stim.setdefault("rst_n", 1)
            st = evaluate_gate_dag_python(dag, stim, dff_q, clock_edge=True)
            dff_q = st["dff_q"]
            exp_vals = [int(tok) for tok in line.split()]
            for (oname, _), ev in zip(out_buses, exp_vals):
                self.assertEqual(
                    st["outputs"][oname],
                    ev,
                    f"tt_um_silicon_ai cycle {idx} output {oname} mismatch: {st['outputs'][oname]} != {ev}",
                )

    def test_03_sta_arrival_consistency(self) -> None:
        dies_dir = _active_m3_dies_dir()
        for die_id, min_ps, max_ps in (
            ("logicnet_core", 1500.0, 2600.0),
            ("ir_pulse_ai_core", 1000.0, 2000.0),
            ("tt_um_silicon_ai", 1800.0, 3200.0),
            ("gbdt_core", 8000.0, 14000.0),
        ):
            layout = json.loads((dies_dir / f"{die_id}.json").read_text(encoding="utf-8"))
            dag = build_live_gate_dag(layout)
            max_cell_ps = max(row[6] for row in dag["cells"]) / 10.0
            self.assertGreaterEqual(max_cell_ps, min_ps)
            self.assertLessEqual(max_cell_ps, max_ps)

    def test_04_unconnected_negative_one_pin_guard(self) -> None:
        dag = {
            "max_net_id": 1,
            "input_buses": {"other": [1]},
            "output_buses": {"y": [0]},
            "dff_cells": [],
            "cells": [[2, 0, -1, -1, -1, -1, 100, 46]],
            "topo": [0],
            "net_arrival_tenths_ps": [100, 0],
        }
        res = evaluate_gate_dag_python(dag, {"other": 1})
        self.assertEqual(res["outputs"]["y"], 0)


if __name__ == "__main__":
    unittest.main()
