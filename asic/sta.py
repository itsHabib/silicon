"""Static Timing Analysis (STA) & Switching Energy Estimator for 130 nm Open-CMOS Dies.

Computes topological DAG arrival times across combinational cones (primary inputs & `DFF_P.Q`
to `DFF_P.D` & primary outputs), accounting for cell intrinsic delay, fanout pin capacitance,
and routed Manhattan wire capacitance (`0.2 fF/um`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .cell_geometries import CELL_LIBRARY

DEFAULT_WIRE_CAP_FF_PER_UM: float = 0.2
DEFAULT_OUTPUT_LOAD_FF: float = 2.0
DEFAULT_SETUP_MARGIN_PS: float = 38.0
DEFAULT_VDD_VOLTS: float = 1.8
DEFAULT_ACTIVITY_FACTOR: float = 0.25


@dataclass(frozen=True)
class StaCellNode:
    cell_id: str
    cell_type: str
    input_nets: dict[str, int]  # pin_name -> net_id
    output_net: int | None


@dataclass(frozen=True)
class StaNetNode:
    net_id: int
    driver_cell_id: str | None
    driver_input_pin: str | None
    sink_pins: list[tuple[str, str]]  # (cell_id, pin_name)
    primary_output_sinks: list[str]
    wirelength_um: float


def run_sta(
    cells: list[StaCellNode],
    nets: dict[int, StaNetNode],
    *,
    wire_cap_ff_per_um: float = DEFAULT_WIRE_CAP_FF_PER_UM,
    output_pin_load_ff: float = DEFAULT_OUTPUT_LOAD_FF,
    setup_margin_ps: float = DEFAULT_SETUP_MARGIN_PS,
    vdd_volts: float = DEFAULT_VDD_VOLTS,
    activity_factor: float = DEFAULT_ACTIVITY_FACTOR,
) -> dict[str, Any]:
    """Compute pin-to-pin arrival times, slack, critical path, Fmax, and switching energy."""
    cell_by_id: dict[str, StaCellNode] = {c.cell_id: c for c in cells}

    # 1. Compute total capacitive load (fF) per net
    net_cap_ff: dict[int, float] = {}
    for nid, net in nets.items():
        pin_cap = 0.0
        for sink_cid, sink_pin in net.sink_pins:
            scell = cell_by_id.get(sink_cid)
            if scell is not None:
                macro = CELL_LIBRARY[scell.cell_type]
                pspec = macro.pins.get(sink_pin)
                if pspec is not None:
                    pin_cap += pspec.cap_ff
        out_cap = len(net.primary_output_sinks) * output_pin_load_ff
        wire_cap = max(0.0, net.wirelength_um) * wire_cap_ff_per_um
        net_cap_ff[nid] = pin_cap + out_cap + wire_cap

    # 2. Compute cell stage delays & switching energy
    cell_stage_delay_ps: dict[str, float] = {}
    total_energy_fj: float = 0.0

    for c in cells:
        macro = CELL_LIBRARY[c.cell_type]
        load_ff = net_cap_ff.get(c.output_net, 0.0) if c.output_net is not None else 0.0
        if macro.is_tie or macro.is_filler:
            cell_stage_delay_ps[c.cell_id] = 0.0
            total_energy_fj += macro.toggle_energy_fj * 0.05
        else:
            cell_stage_delay_ps[c.cell_id] = macro.intrinsic_ps + macro.drive_ps_per_ff * load_ff
            alpha = 0.50 if macro.is_sequential else activity_factor
            wire_energy_fj = 0.5 * load_ff * (vdd_volts ** 2) * alpha
            total_energy_fj += macro.toggle_energy_fj * alpha + wire_energy_fj

    # 3. Topological DAG arrival propagation across combinational cells
    # Sequential DFF_P.Q outputs act as timing startpoints (arrival = clk_to_q + drive * load),
    # and DFF_P.D inputs act as timing endpoints (+ setup_ps).
    net_arrival_ps: dict[int, float] = {}
    net_pred_cell: dict[int, str | None] = {}
    cell_arrival_ps: dict[str, float] = {}
    cell_pred_net: dict[str, int | None] = {}

    # Seed primary input nets and tie/DFF_P outputs
    comb_cells: list[StaCellNode] = []
    for nid, net in nets.items():
        if net.driver_cell_id is None:
            net_arrival_ps[nid] = 0.0
            net_pred_cell[nid] = None

    for c in cells:
        macro = CELL_LIBRARY[c.cell_type]
        if macro.is_filler:
            cell_arrival_ps[c.cell_id] = 0.0
            cell_pred_net[c.cell_id] = None
        elif macro.is_tie:
            cell_arrival_ps[c.cell_id] = 0.0
            cell_pred_net[c.cell_id] = None
            if c.output_net is not None:
                net_arrival_ps[c.output_net] = 0.0
                net_pred_cell[c.output_net] = c.cell_id
        elif macro.is_sequential:
            arr = cell_stage_delay_ps[c.cell_id]
            cell_arrival_ps[c.cell_id] = arr
            cell_pred_net[c.cell_id] = None
            if c.output_net is not None:
                net_arrival_ps[c.output_net] = arr
                net_pred_cell[c.output_net] = c.cell_id
        else:
            comb_cells.append(c)

    # Kahn's topological sort on combinational gates
    comb_ids = {c.cell_id for c in comb_cells}
    pending_deps: dict[str, int] = {}
    dependents: dict[int, list[str]] = {}
    for c in comb_cells:
        unresolved = 0
        for in_nid in c.input_nets.values():
            if in_nid not in net_arrival_ps:
                drv = nets.get(in_nid)
                if drv is not None and drv.driver_cell_id in comb_ids:
                    unresolved += 1
                    dependents.setdefault(in_nid, []).append(c.cell_id)
                else:
                    net_arrival_ps[in_nid] = 0.0
                    net_pred_cell[in_nid] = None
        pending_deps[c.cell_id] = unresolved

    ready: list[str] = sorted(cid for cid, cnt in pending_deps.items() if cnt == 0)
    processed: set[str] = set()
    topo_order: list[str] = []

    while ready or len(processed) < len(comb_cells):
        if not ready:
            # Defensive fallback if an algebraic cycle ever existed in an arbitrary netlist
            fallback = min(cid for cid in comb_ids if cid not in processed)
            ready.append(fallback)
        cid = ready.pop(0)
        if cid in processed:
            continue
        processed.add(cid)
        topo_order.append(cid)
        cnode = cell_by_id[cid]

        best_in_arr = 0.0
        best_in_net: int | None = None
        for _, in_nid in sorted(cnode.input_nets.items()):
            arr = net_arrival_ps.get(in_nid, 0.0)
            if best_in_net is None or arr > best_in_arr:
                best_in_arr = arr
                best_in_net = in_nid

        out_arr = best_in_arr + cell_stage_delay_ps[cid]
        cell_arrival_ps[cid] = out_arr
        cell_pred_net[cid] = best_in_net

        if cnode.output_net is not None:
            onid = cnode.output_net
            net_arrival_ps[onid] = out_arr
            net_pred_cell[onid] = cid
            for dep_cid in dependents.get(onid, ()):
                if dep_cid not in processed:
                    pending_deps[dep_cid] = max(0, pending_deps[dep_cid] - 1)
                    if pending_deps[dep_cid] == 0:
                        ready.append(dep_cid)

    # 4. Evaluate timing endpoints (DFF_P.D inputs and primary outputs)
    best_endpoint_delay_ps = 0.0
    best_endpoint_net: int | None = None
    best_endpoint_label = "none"
    best_endpoint_is_reg = False

    for c in cells:
        macro = CELL_LIBRARY[c.cell_type]
        if macro.is_sequential:
            d_nid = c.input_nets.get("D")
            if d_nid is not None:
                d_arr = net_arrival_ps.get(d_nid, 0.0) + macro.setup_ps
                if d_arr > best_endpoint_delay_ps:
                    best_endpoint_delay_ps = d_arr
                    best_endpoint_net = d_nid
                    best_endpoint_label = f"{c.cell_id}.D"
                    best_endpoint_is_reg = True

    for nid, net in sorted(nets.items()):
        if net.primary_output_sinks:
            arr = net_arrival_ps.get(nid, 0.0)
            if arr > best_endpoint_delay_ps:
                best_endpoint_delay_ps = arr
                best_endpoint_net = nid
                best_endpoint_label = net.primary_output_sinks[0]
                best_endpoint_is_reg = False

    # Reconstruct ordered critical path from startpoint -> endpoint
    crit_cells_rev: list[str] = []
    crit_nets_rev: list[int] = []
    visited_nets: set[int] = set()
    cur_net = best_endpoint_net
    while cur_net is not None and cur_net not in visited_nets:
        visited_nets.add(cur_net)
        crit_nets_rev.append(cur_net)
        drv_cid = net_pred_cell.get(cur_net)
        if drv_cid is None:
            break
        crit_cells_rev.append(drv_cid)
        cur_net = cell_pred_net.get(drv_cid)

    critical_cell_ids = list(reversed(crit_cells_rev))
    critical_net_ids = list(reversed(crit_nets_rev))

    critical_path_ps = round(best_endpoint_delay_ps, 2)
    effective_period_ps = (
        best_endpoint_delay_ps
        if best_endpoint_is_reg
        else (best_endpoint_delay_ps + setup_margin_ps)
    )
    fmax_mhz = round(1_000_000.0 / max(1.0, effective_period_ps), 2)

    # 5. Backward required-time propagation across DAG for exact per-cell & co-critical branch slack
    horizon_ps = best_endpoint_delay_ps
    net_required_ps: dict[int, float] = {}
    for nid, net in nets.items():
        if net.primary_output_sinks:
            net_required_ps[nid] = min(net_required_ps.get(nid, horizon_ps), horizon_ps)
    for c in cells:
        macro = CELL_LIBRARY[c.cell_type]
        if macro.is_sequential:
            d_nid = c.input_nets.get("D")
            if d_nid is not None:
                req_d = horizon_ps - macro.setup_ps
                net_required_ps[d_nid] = min(net_required_ps.get(d_nid, horizon_ps), req_d)

    cell_slack_ps: dict[str, float] = {}
    for cid in reversed(topo_order):
        cnode = cell_by_id[cid]
        out_req = (
            net_required_ps.get(cnode.output_net, horizon_ps)
            if cnode.output_net is not None
            else horizon_ps
        )
        arr = cell_arrival_ps.get(cid, 0.0)
        cell_slack_ps[cid] = round(max(0.0, out_req - arr), 2)
        in_req = out_req - cell_stage_delay_ps[cid]
        for in_nid in cnode.input_nets.values():
            prev_req = net_required_ps.get(in_nid)
            if prev_req is None or in_req < prev_req:
                net_required_ps[in_nid] = in_req

    for c in cells:
        if c.cell_id in cell_slack_ps:
            continue
        macro = CELL_LIBRARY[c.cell_type]
        if macro.is_sequential:
            out_req = (
                net_required_ps.get(c.output_net, horizon_ps)
                if c.output_net is not None
                else horizon_ps
            )
            cell_slack_ps[c.cell_id] = round(max(0.0, out_req - cell_arrival_ps.get(c.cell_id, 0.0)), 2)
        else:
            cell_slack_ps[c.cell_id] = round(effective_period_ps, 2)

    for cid in critical_cell_ids:
        cell_slack_ps[cid] = 0.0

    return {
        "critical_path_ps": critical_path_ps,
        "effective_period_ps": round(effective_period_ps, 2),
        "setup_margin_ps": round(setup_margin_ps, 2),
        "fmax_mhz": fmax_mhz,
        "estimated_energy_pj": round(total_energy_fj / 1000.0, 4),
        "endpoint": best_endpoint_label,
        "endpoint_is_register": best_endpoint_is_reg,
        "logic_depth": len(critical_cell_ids),
        "critical_cell_ids": critical_cell_ids,
        "critical_net_ids": critical_net_ids,
        "cell_arrival_ps": {k: round(v, 2) for k, v in cell_arrival_ps.items()},
        "cell_slack_ps": cell_slack_ps,
    }
