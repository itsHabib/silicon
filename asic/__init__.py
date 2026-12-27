"""Silicon Lab Milestone 3 — 130 nm Open-CMOS Standard-Cell ASIC, Placer/Router, STA & GDSII Suite."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from .cell_geometries import (
    CELL_LIBRARY,
    CellMacro,
    DBU_PER_UM,
    GDS_LAYERS,
    GDS_LAYER_BY_PAIR,
    PinSpec,
    RAIL_HEIGHT_NM,
    ROW_HEIGHT_NM,
    SITE_WIDTH_NM,
    SYNTH_CELL_NAMES,
    audit_cmos_cell_switch_level,
)
from .drc import verify_die_drc
from .gate_dag import (
    CELL_TO_OP_AND_PINS,
    GATE_DAG_SCHEMA,
    OP_NAMES,
    build_live_gate_dag,
    evaluate_gate_dag_python,
)
from .gdsii import (
    GDS_DBU_METERS,
    GDS_USER_UNIT,
    decode_gds_real8,
    encode_gds_real8,
    parse_gdsii_structures,
    read_gdsii_summary,
    write_gdsii_bytes,
)
from .place_route import (
    DIE_LAYOUT_SCHEMA,
    expand_route_record,
    place_and_route_cmos_die,
)
from .sta import StaCellNode, StaNetNode, run_sta
from .synth_cmos import (
    CMOS130_CELLS_SV_PATH,
    CMOS130_LIB_PATH,
    inject_gate_fault_verilog,
    synthesize_to_cmos130,
    verify_gate_level_vvp,
)
from .tiny_tapeout import (
    TT_TILE_HEIGHT_NM,
    TT_TILE_WIDTH_NM,
    TT_TOP_MODULE,
    build_tiny_tapeout_stimulus_vectors,
    crc8_0x07,
    emit_tiny_tapeout_tile,
    render_tiny_tapeout_info_yaml,
    render_tt_um_silicon_ai_verilog,
)

MAX_DIE_JSON_BYTES: int = 1_650_000


def build_full_asic_flow(
    sv_paths: str | Path | Sequence[str | Path],
    top_module: str,
    die_id: str,
    title: str,
    out_dir: str | Path,
    vectors: Sequence[dict[str, int]],
    *,
    clock_port: str | None = None,
    reset_port: str | None = None,
    reset_active_low: bool = False,
    parameters: dict[str, int | str] | None = None,
    die_width_nm: int | None = None,
    die_height_nm: int | None = None,
    cone_rules: Sequence[tuple[str, str]] | dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run end-to-end 130 nm CMOS synthesis, gate-level `vvp` parity, P&R, STA, `.gds` & DRC."""
    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    synth = synthesize_to_cmos130(
        sv_paths=sv_paths,
        top_module=top_module,
        out_dir=target_dir,
        parameters=parameters,
        file_prefix=die_id,
    )

    gate_v_path = Path(synth["gate_verilog_path"])
    netlist_json_path = Path(synth["netlist_json_path"])

    parity = verify_gate_level_vvp(
        rtl_sv_paths=sv_paths,
        gate_v_path=gate_v_path,
        top_module=top_module,
        vectors=vectors,
        clock_port=clock_port,
        reset_port=reset_port,
        reset_active_low=reset_active_low,
        parameters=parameters,
    )
    if not parity["passed"] or parity["mismatches"] != 0:
        raise RuntimeError(
            f"Gate-level vvp equivalence failed for {die_id} ({parity['mismatches']} mismatches): "
            f"{parity['first_mismatch']}"
        )

    die_layout = place_and_route_cmos_die(
        netlist_json_path=netlist_json_path,
        top_module=top_module,
        die_id=die_id,
        title=title,
        die_width_nm=die_width_nm,
        die_height_nm=die_height_nm,
        cone_rules=cone_rules,
    )

    gds_bytes = write_gdsii_bytes(die_layout)
    drc = verify_die_drc(die_layout, gds_bytes)
    if not drc["passed"]:
        raise RuntimeError(
            f"Physical CMOS GDSII DRC failed for {die_id} ({drc['violation_count']} violations): "
            f"{drc['violations']}"
        )

    die_layout["verification"] = {
        "gate_vvp_passed": True,
        "gate_vvp_vectors": parity["vectors_tested"],
        "gate_vvp_mismatches": 0,
        "drc_passed": True,
        "drc_violation_count": 0,
        "drc_checks": drc["checks"],
    }

    die_json_path = target_dir / f"{die_id}.json"
    die_gds_path = target_dir / f"{die_id}.gds"

    serialized_json = json.dumps(die_layout, separators=(",", ":"))
    json_byte_len = len(serialized_json.encode("utf-8"))

    die_json_path.write_text(serialized_json, encoding="utf-8")
    die_gds_path.write_bytes(gds_bytes)

    return {
        "die_id": die_id,
        "title": title,
        "top_module": top_module,
        "paths": {
            "die_json": str(die_json_path),
            "die_gds": str(die_gds_path),
            "gate_verilog": str(gate_v_path),
            "yosys_netlist_json": str(netlist_json_path),
        },
        "json_byte_size": json_byte_len,
        "gds_byte_size": len(gds_bytes),
        "synthesis": synth,
        "parity": parity,
        "sta": die_layout["critical_path"],
        "stats": die_layout["stats"],
        "drc": drc,
        "layout": die_layout,
    }


__all__ = [
    "CELL_LIBRARY",
    "CELL_TO_OP_AND_PINS",
    "CMOS130_CELLS_SV_PATH",
    "CMOS130_LIB_PATH",
    "CellMacro",
    "DBU_PER_UM",
    "DIE_LAYOUT_SCHEMA",
    "GATE_DAG_SCHEMA",
    "GDS_DBU_METERS",
    "GDS_LAYERS",
    "GDS_LAYER_BY_PAIR",
    "GDS_USER_UNIT",
    "MAX_DIE_JSON_BYTES",
    "OP_NAMES",
    "PinSpec",
    "RAIL_HEIGHT_NM",
    "ROW_HEIGHT_NM",
    "SITE_WIDTH_NM",
    "SYNTH_CELL_NAMES",
    "StaCellNode",
    "StaNetNode",
    "TT_TILE_HEIGHT_NM",
    "TT_TILE_WIDTH_NM",
    "TT_TOP_MODULE",
    "audit_cmos_cell_switch_level",
    "build_full_asic_flow",
    "build_live_gate_dag",
    "build_tiny_tapeout_stimulus_vectors",
    "crc8_0x07",
    "decode_gds_real8",
    "emit_tiny_tapeout_tile",
    "encode_gds_real8",
    "evaluate_gate_dag_python",
    "expand_route_record",
    "inject_gate_fault_verilog",
    "parse_gdsii_structures",
    "place_and_route_cmos_die",
    "read_gdsii_summary",
    "render_tiny_tapeout_info_yaml",
    "render_tt_um_silicon_ai_verilog",
    "run_sta",
    "synthesize_to_cmos130",
    "verify_die_drc",
    "verify_gate_level_vvp",
    "write_gdsii_bytes",
]
