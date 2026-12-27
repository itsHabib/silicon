"""Wirelength-Aware Standard-Cell Row Placer, Multi-Layer Manhattan Router & Cone Tracer.

Transforms Yosys post-synthesis `cmos130` JSON netlists into physical `130 nm` CMOS silicon
die layouts (`schema: "silicon-lab-m3/cmos130-die-v1"`) complete with:
  - Backward/landmark signal cone & functional group provenance (`group`, `cones`)
  - Topological + 2D barycenter wirelength-minimizing row placement (`480 nm` site, `2720 nm` row)
  - 100% `FILL_X1` row-continuity filler insertion (`0` gaps in `NWELL` and `VDD`/`VSS` `MET1` rails)
  - Multi-layer Manhattan `MET2` (horizontal) + `MET3` (vertical) + `VIA1`/`VIA2` track routing
  - DAG Static Timing Analysis (`critical_path_ps`, `fmax_mhz`, `estimated_energy_pj`)
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
import heapq
import json
import math
from pathlib import Path
import re
from typing import Any, Sequence

from .cell_geometries import (
    CELL_LIBRARY,
    GDS_LAYERS,
    RAIL_HEIGHT_NM,
    RAIL_SETBACK_NM,
    ROW_HEIGHT_NM,
    SITE_WIDTH_NM,
)
from .sta import StaCellNode, StaNetNode, run_sta

DIE_LAYOUT_SCHEMA = "silicon-lab-m3/cmos130-die-v1"
WIRE_HALF_WIDTH_NM = 40
VIA_HALF_SIZE_NM = 40
ROUTE_UNIT_NM = 20  # All grid, pin, and track coordinates are exact integer multiples of 20 nm

_NEURON_LANDMARK_RE = re.compile(r"(?:^|[.\\])(h(?:1[0-9]|[0-9]))$")
_SENSOR_WIRE_RE = re.compile(r"(?:^|[.\\])(?:s(?:1[0-5]|[0-9])|cmp_(?:[0-9]+)|cmp_mask)$")
_ADDER_WIRE_RE = re.compile(r"(?:^|[.\\])(?:sum_|score_)")
_LUT_OUT_WIRE_RE = re.compile(r"(?:^|[.\\])(?:lut_|t(?:1[0-9]|[0-9])_)")
_IR_WIRE_RE = re.compile(r"(?:^|[.\\])(?:ir_|clone|mark_|space_|leader_|carrier_|pulse_)")
_CRC_WIRE_RE = re.compile(r"(?:^|[.\\])(?:crc)")


@dataclass
class _ParsedCell:
    cid: str
    raw_name: str
    cell_type: str
    in_pins: dict[str, int]  # pin_name -> net_id
    out_pins: dict[str, int]  # pin_name -> net_id
    group: str = "control_mux"
    cones: list[str] = field(default_factory=list)
    level: int = 0
    row: int = 0
    site: int = 0
    x_nm: int = 0
    y_nm: int = 0


@dataclass
class _ParsedPin:
    name: str
    port: str
    bit_index: int
    direction: str  # "input" or "output"
    net_id: int
    side: str = "left"
    layer: str = "MET2"
    x_nm: int = 0
    y_nm: int = 0
    bbox: list[int] = field(default_factory=list)


@dataclass
class _ParsedNet:
    net_id: int
    names: list[str] = field(default_factory=list)
    driver_cell: tuple[str, str] | None = None  # (cid, pin_name)
    driver_io: str | None = None  # boundary input pin name
    cell_sinks: list[tuple[str, str]] = field(default_factory=list)
    io_sinks: list[str] = field(default_factory=list)
    group: str = "control_mux"
    cones: list[str] = field(default_factory=list)


def _snap10(val: int | float) -> int:
    return int(round(val / float(ROUTE_UNIT_NM))) * ROUTE_UNIT_NM


def _parse_yosys_netlist(
    netlist_json_path: Path,
    top_module: str,
) -> tuple[list[_ParsedCell], list[_ParsedPin], dict[int, _ParsedNet]]:
    data = json.loads(netlist_json_path.read_text(encoding="utf-8"))
    modules = data.get("modules", {})
    if top_module not in modules:
        raise ValueError(f"Top module {top_module!r} not found in {netlist_json_path}")
    mod = modules[top_module]

    raw_ports: dict[str, dict[str, Any]] = mod.get("ports", {})
    raw_cells: dict[str, dict[str, Any]] = mod.get("cells", {})
    raw_netnames: dict[str, dict[str, Any]] = mod.get("netnames", {})

    # Find highest integer bit ID used by Yosys so we can allocate tie nets for any raw "0"/"1" bits
    max_nid = 2
    for pinfo in raw_ports.values():
        for b in pinfo.get("bits", ()):
            if isinstance(b, int) and b > max_nid:
                max_nid = b
    for cinfo in raw_cells.values():
        for bits in cinfo.get("connections", {}).values():
            for b in bits:
                if isinstance(b, int) and b > max_nid:
                    max_nid = b

    next_nid = max_nid + 1
    nets: dict[int, _ParsedNet] = {}

    def get_net(nid: int) -> _ParsedNet:
        n = nets.get(nid)
        if n is None:
            n = _ParsedNet(net_id=nid)
            nets[nid] = n
        return n

    # Attach human-readable public wire names
    for wname, winfo in raw_netnames.items():
        if int(winfo.get("hide_name", 0)) != 0 or wname.startswith("$"):
            continue
        clean_w = wname.lstrip("\\")
        bits = winfo.get("bits", ())
        for idx, b in enumerate(bits):
            if isinstance(b, int):
                tag = clean_w if len(bits) == 1 else f"{clean_w}[{idx}]"
                get_net(b).names.append(tag)

    # Constant tie cell allocator (caps fanout at 12 sinks per physical TIEHI_X1 / TIELO_X1 cell)
    tie_cells: list[_ParsedCell] = []
    tie_state: dict[str, tuple[int, int]] = {}  # const_val -> (net_id, fanout_used)

    def alloc_const_bit(cval: str) -> int:
        nonlocal next_nid
        ctype = "TIEHI_X1" if cval == "1" else "TIELO_X1"
        cur = tie_state.get(cval)
        if cur is None or cur[1] >= 12:
            nid = next_nid
            next_nid += 1
            tcid = f"u_tie_{cval}_{len(tie_cells)}"
            tcell = _ParsedCell(
                cid=tcid,
                raw_name=tcid,
                cell_type=ctype,
                in_pins={},
                out_pins={"Y": nid},
                group="tie_constants",
            )
            tie_cells.append(tcell)
            get_net(nid).driver_cell = (tcid, "Y")
            tie_state[cval] = (nid, 1)
            return nid
        nid, used = cur
        tie_state[cval] = (nid, used + 1)
        return nid

    def resolve_bit(b: int | str) -> int:
        if isinstance(b, int):
            return b
        sval = str(b)
        if sval in ("0", "1"):
            return alloc_const_bit(sval)
        return alloc_const_bit("0")

    # Parse primary I/O ports
    pins: list[_ParsedPin] = []
    for pname in sorted(raw_ports.keys()):
        pinfo = raw_ports[pname]
        direction = str(pinfo.get("direction", "input"))
        if direction not in ("input", "output"):
            direction = "input"
        bits = pinfo.get("bits", ())
        clean_p = pname.lstrip("\\")
        for bit_idx, b in enumerate(bits):
            pin_label = clean_p if len(bits) == 1 else f"{clean_p}[{bit_idx}]"
            if direction == "input" and not isinstance(b, int):
                nid = next_nid
                next_nid += 1
            else:
                nid = resolve_bit(b)
            pin_obj = _ParsedPin(
                name=pin_label,
                port=clean_p,
                bit_index=bit_idx,
                direction=direction,
                net_id=nid,
            )
            pins.append(pin_obj)
            net = get_net(nid)
            if direction == "input":
                if net.driver_io is None and net.driver_cell is None:
                    net.driver_io = pin_label
            else:
                net.io_sinks.append(pin_label)

    # Parse synthesized CMOS standard cells
    cells: list[_ParsedCell] = []
    for idx, raw_cname in enumerate(sorted(raw_cells.keys())):
        cinfo = raw_cells[raw_cname]
        ctype = str(cinfo.get("type", ""))
        if ctype not in CELL_LIBRARY:
            raise RuntimeError(f"Unsupported cell type {ctype!r} in {netlist_json_path}")
        macro = CELL_LIBRARY[ctype]
        conns: dict[str, list[int | str]] = cinfo.get("connections", {})
        in_pins: dict[str, int] = {}
        out_pins: dict[str, int] = {}
        cid = str(idx)
        for pin_name, bit_list in conns.items():
            if not bit_list:
                continue
            pspec = macro.pins.get(pin_name)
            pdir = pspec.direction if pspec is not None else str(
                cinfo.get("port_directions", {}).get(pin_name, "input")
            )
            if pdir == "output":
                if not isinstance(bit_list[0], int):
                    nid = next_nid
                    next_nid += 1
                else:
                    nid = int(bit_list[0])
                out_pins[pin_name] = nid
                get_net(nid).driver_cell = (cid, pin_name)
            else:
                nid = resolve_bit(bit_list[0])
                in_pins[pin_name] = nid
                get_net(nid).cell_sinks.append((cid, pin_name))

        cells.append(
            _ParsedCell(
                cid=cid,
                raw_name=raw_cname.lstrip("\\"),
                cell_type=ctype,
                in_pins=in_pins,
                out_pins=out_pins,
            )
        )

    cells.extend(tie_cells)
    return cells, pins, nets


def _assign_cones_and_groups(
    cells: list[_ParsedCell],
    pins: list[_ParsedPin],
    nets: dict[int, _ParsedNet],
    cone_rules: Sequence[tuple[str, str]] | dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Trace backward signal cones from primary outputs & landmarks and classify functional groups."""
    cell_by_id = {c.cid: c for c in cells}

    # Normalize custom cone_rules -> list of (compiled_regex, group_name)
    compiled_rules: list[tuple[re.Pattern[str], str]] = []
    if isinstance(cone_rules, dict):
        for pat, grp in cone_rules.items():
            compiled_rules.append((re.compile(str(pat)), str(grp)))
    elif cone_rules is not None:
        for pat, grp in cone_rules:
            compiled_rules.append((re.compile(str(pat)), str(grp)))

    # Group output pins by logical port name (e.g., "mod_vote", "bit_b1", "uo_out")
    out_port_to_nets: dict[str, set[int]] = {}
    for p in pins:
        if p.direction == "output":
            out_port_to_nets.setdefault(p.port, set()).add(p.net_id)
            # If single packed 8-bit Tiny Tapeout output `uo_out`, also expose bit-level functional cones
            if p.port == "uo_out" and p.bit_index <= 7:
                tt_sub_names = {
                    0: "mod_vote",
                    1: "mod_vote",
                    2: "mod_vote",
                    3: "bit_b0",
                    4: "bit_b1",
                    5: "ood_vote",
                    6: "crc_ok",
                    7: "pkt_valid",
                }
                sub = tt_sub_names.get(p.bit_index)
                if sub:
                    out_port_to_nets.setdefault(sub, set()).add(p.net_id)

    # Identify tap-only primary output ports (like `cmp_mask`) vs decision boundary ports (`mod_vote`).
    # Include internal modulation tournament nets (`score_mod_*`, `sum_mod_*`, `best_*`) so ABC mux
    # sharing across `active_mod` does not bleed modulation adder trees into `bit_b0`/`bit_b1` cones.
    mod_vote_nets = set(out_port_to_nets.get("mod_vote", ()))
    if "mod_vote" in out_port_to_nets:
        for nid, net in nets.items():
            for wname in net.names:
                if re.search(r"(?:^|[.\\])(?:score_mod_|sum_mod_|best_[sm]\d)", wname):
                    mod_vote_nets.add(nid)
                    out_port_to_nets["mod_vote"].add(nid)

    cell_cones: dict[str, set[str]] = {c.cid: set() for c in cells}
    net_cones: dict[int, set[str]] = {nid: set() for nid in nets}

    for cone_name, seed_nets in sorted(out_port_to_nets.items()):
        queue = list(seed_nets)
        visited_nets = set(seed_nets)
        while queue:
            nid = queue.pop(0)
            net_cones.setdefault(nid, set()).add(cone_name)
            net = nets.get(nid)
            if net is None or net.driver_cell is None:
                continue
            if cone_name != "mod_vote" and cone_name != "uo_out" and nid in mod_vote_nets:
                continue
            drv_cid, _ = net.driver_cell
            cell = cell_by_id.get(drv_cid)
            if cell is None:
                continue
            cell_cones[drv_cid].add(cone_name)
            macro = CELL_LIBRARY[cell.cell_type]
            # Trace across combinational gates; also step 1 hop across DFF_P.D if staging register
            for in_pin_name, in_nid in cell.in_pins.items():
                if macro.is_sequential and in_pin_name == "CLK":
                    continue
                if in_nid not in visited_nets:
                    visited_nets.add(in_nid)
                    queue.append(in_nid)

    # Detect named internal landmarks (e.g., hidden neurons h0..h11, sensor bank s0..s15 / cmp_*)
    sensor_nets: set[int] = set(out_port_to_nets.get("cmp_mask", ()))
    hidden_landmarks: dict[str, set[int]] = {}
    adder_seed_nets: set[int] = set()
    lut_out_seed_nets: set[int] = set()
    ir_seed_nets: set[int] = set()
    crc_seed_nets: set[int] = set()

    for nid, net in nets.items():
        for wname in net.names:
            if _SENSOR_WIRE_RE.search(wname):
                sensor_nets.add(nid)
            hm = _NEURON_LANDMARK_RE.search(wname)
            if hm:
                hidden_landmarks.setdefault(f"neuron_{hm.group(1)}", set()).add(nid)
            if _ADDER_WIRE_RE.search(wname):
                adder_seed_nets.add(nid)
            if _LUT_OUT_WIRE_RE.search(wname):
                lut_out_seed_nets.add(nid)
            if _IR_WIRE_RE.search(wname):
                ir_seed_nets.add(nid)
            if _CRC_WIRE_RE.search(wname):
                crc_seed_nets.add(nid)

    def trace_combinational_fanin(seeds: set[int], stop_nets: set[int] | None = None) -> set[str]:
        hit_cells: set[str] = set()
        q = list(seeds)
        seen = set(seeds)
        while q:
            nid = q.pop(0)
            if stop_nets and nid in stop_nets and nid not in seeds:
                continue
            net = nets.get(nid)
            if net is None or net.driver_cell is None:
                continue
            drv_cid, _ = net.driver_cell
            c = cell_by_id.get(drv_cid)
            if c is None or CELL_LIBRARY[c.cell_type].is_sequential:
                continue
            hit_cells.add(drv_cid)
            for in_nid in c.in_pins.values():
                if in_nid not in seen:
                    seen.add(in_nid)
                    q.append(in_nid)
        return hit_cells

    sensor_cells = trace_combinational_fanin(sensor_nets)
    hidden_cells: set[str] = set()
    for ntag, nseeds in sorted(hidden_landmarks.items()):
        sub_cells = trace_combinational_fanin(nseeds, stop_nets=sensor_nets) - sensor_cells
        hidden_cells.update(sub_cells)
        for cid in sub_cells:
            cell_cones[cid].add(ntag)
            for onid in cell_by_id[cid].out_pins.values():
                net_cones.setdefault(onid, set()).add(ntag)

    lut_rom_cells = trace_combinational_fanin(lut_out_seed_nets, stop_nets=sensor_nets | set().union(*hidden_landmarks.values()) if hidden_landmarks else sensor_nets) - sensor_cells - hidden_cells
    adder_cells = trace_combinational_fanin(adder_seed_nets, stop_nets=lut_out_seed_nets | sensor_nets) - sensor_cells - lut_rom_cells

    # Compute combinational topological depth per cell for fallback layered grouping
    in_net_driven_by_pi = {p.net_id for p in pins if p.direction == "input"}
    max_level = 1
    memo_lvl: dict[str, int] = {}

    def get_level(cid: str, stack: set[str]) -> int:
        if cid in memo_lvl:
            return memo_lvl[cid]
        if cid in stack:
            return 0
        c = cell_by_id[cid]
        macro = CELL_LIBRARY[c.cell_type]
        if macro.is_tie or macro.is_sequential:
            memo_lvl[cid] = 0
            return 0
        best = 0
        stack.add(cid)
        for in_nid in c.in_pins.values():
            if in_nid in in_net_driven_by_pi:
                best = max(best, 1)
            else:
                net = nets.get(in_nid)
                if net is not None and net.driver_cell is not None:
                    best = max(best, get_level(net.driver_cell[0], stack) + 1)
        stack.remove(cid)
        memo_lvl[cid] = best
        return best

    for c in cells:
        c.level = get_level(c.cid, set())
        if c.level > max_level:
            max_level = c.level

    has_xor_adders = sum(1 for c in cells if c.cell_type == "XOR2_X1") >= 25

    for c in cells:
        macro = CELL_LIBRARY[c.cell_type]
        out_names: list[str] = [c.raw_name]
        for onid in c.out_pins.values():
            out_names.extend(nets[onid].names)
        joined_names = " ".join(out_names)

        # 1. Explicit caller cone_rules override
        matched_rule: str | None = None
        for rx, rgrp in compiled_rules:
            if rx.search(joined_names):
                matched_rule = rgrp
                break

        if matched_rule is not None:
            grp = matched_rule
        elif macro.is_tie:
            grp = "tie"
        elif macro.is_sequential:
            if _IR_WIRE_RE.search(joined_names):
                grp = "ir_cloner"
            elif _CRC_WIRE_RE.search(joined_names) or "crc_ok" in cell_cones[c.cid]:
                grp = "crc"
            else:
                grp = "reg"
        elif c.cid in sensor_cells:
            grp = "cmp"
        elif c.cid in hidden_cells:
            grp = "hlut6"
        elif c.cid in adder_cells or (has_xor_adders and c.cell_type == "XOR2_X1" and c.level > 2):
            grp = "add"
        elif c.cid in lut_rom_cells:
            grp = "olut6"
        elif _IR_WIRE_RE.search(joined_names) or any(onid in ir_seed_nets for onid in c.out_pins.values()):
            grp = "ir_cloner"
        elif _CRC_WIRE_RE.search(joined_names) or "crc_ok" in cell_cones[c.cid]:
            grp = "crc"
        else:
            # Topological layer classification when ABC merged internal LUT boundaries
            frac = c.level / float(max(1, max_level))
            if not has_xor_adders:
                if frac <= 0.34:
                    grp = "hlut6"
                elif frac <= 0.82:
                    grp = "olut6"
                else:
                    grp = "mux"
            else:
                if frac <= 0.30:
                    grp = "olut6"
                elif frac <= 0.84:
                    grp = "add"
                else:
                    grp = "mux"

        c.group = grp
        if not cell_cones[c.cid]:
            cell_cones[c.cid].add("internal_support")
        c.cones = sorted(cell_cones[c.cid])

    # Assign group and cones to every net from its driving cell or sink cells
    for nid, net in nets.items():
        if net.driver_cell is not None:
            dc = cell_by_id[net.driver_cell[0]]
            net.group = dc.group
            if not net_cones.get(nid):
                net_cones[nid] = set(dc.cones)
        elif net.cell_sinks:
            first_sink = cell_by_id[net.cell_sinks[0][0]]
            net.group = first_sink.group
            if not net_cones.get(nid):
                for scid, _ in net.cell_sinks:
                    net_cones.setdefault(nid, set()).update(cell_by_id[scid].cones)
        else:
            net.group = "io_interface"
        net.cones = sorted(net_cones.get(nid) or {"io_interface"})

    # Build summarized cones catalog for 1-click 3D viewer isolation
    all_cone_ids = sorted({cn for c in cells for cn in c.cones})
    cone_summaries: list[dict[str, Any]] = []
    for cid_name in all_cone_ids:
        members = [c for c in cells if cid_name in c.cones]
        mosfets = sum(CELL_LIBRARY[c.cell_type].mosfet_count for c in members)
        pmos = sum(CELL_LIBRARY[c.cell_type].pmos_count for c in members)
        nmos = sum(CELL_LIBRARY[c.cell_type].nmos_count for c in members)
        area_nm2 = sum(CELL_LIBRARY[c.cell_type].area_nm2 for c in members)
        member_nets = sum(1 for n in nets.values() if cid_name in n.cones and (len(n.cell_sinks) + len(n.io_sinks) >= 1))
        category = "neuron" if cid_name.startswith("neuron_") else "output_cone"
        cone_summaries.append(
            {
                "id": cid_name,
                "label": cid_name,
                "category": category,
                "cell_count": len(members),
                "pmos_count": pmos,
                "nmos_count": nmos,
                "transistor_count": mosfets,
                "area_um2": round(area_nm2 / 1_000_000.0, 4),
                "net_count": member_nets,
            }
        )
    return cone_summaries


def _can_pack_rows(cell_site_widths: Sequence[int], sites_per_row: int, n_rows: int) -> bool:
    """Verify 1D First-Fit-Decreasing multi-site macro packability into `n_rows x sites_per_row`."""
    if n_rows < 1 or sites_per_row < 1:
        return not cell_site_widths
    used = [0] * n_rows
    for w in sorted((int(s) for s in cell_site_widths), reverse=True):
        if w > sites_per_row:
            return False
        placed = False
        for r in range(n_rows):
            if used[r] + w <= sites_per_row:
                used[r] += w
                placed = True
                break
        if not placed:
            return False
    return True


def _choose_die_grid(
    cell_site_widths: Sequence[int],
    die_width_nm: int | None,
    die_height_nm: int | None,
    *,
    pin_count: int = 0,
) -> tuple[int, int, int, int, int, int]:
    """Return `(die_w, die_h, core_x0, core_y0, sites_per_row, n_rows)`."""
    active_sites = sum(int(s) for s in cell_site_widths)
    max_cell_sites = max((int(s) for s in cell_site_widths), default=1)
    min_margin_x = 1920
    min_margin_y = 2400

    if die_width_nm is not None and die_height_nm is not None:
        die_w = _snap10(int(die_width_nm))
        die_h = _snap10(int(die_height_nm))
        avail_w = die_w - 2 * min_margin_x
        avail_h = die_h - 2 * min_margin_y
        sites_per_row = avail_w // SITE_WIDTH_NM
        n_rows = avail_h // ROW_HEIGHT_NM
        if (
            sites_per_row < max_cell_sites
            or n_rows < 1
            or sites_per_row * n_rows < active_sites
            or not _can_pack_rows(cell_site_widths, sites_per_row, n_rows)
        ):
            raise ValueError(
                f"Active cells ({active_sites} sites, max_macro={max_cell_sites}) exceed fixed die "
                f"row-packing capacity {die_w}x{die_h} nm ({n_rows}x{sites_per_row} sites)"
            )
        core_w = sites_per_row * SITE_WIDTH_NM
        core_h = n_rows * ROW_HEIGHT_NM
        core_x0 = _snap10((die_w - core_w) // 2)
        core_y0 = _snap10((die_h - core_h) // 2)
        return die_w, die_h, core_x0, core_y0, sites_per_row, n_rows

    # Auto-size core to ~70% row utilization (65%..78%) on compact cores, and ~50% on >=1000-cell 2M dies
    # so abundant FILL_X1 feedthrough channels eliminate 2-layer routing congestion!
    n_cells = len(cell_site_widths)
    target_util = 0.50 if n_cells >= 1000 else 0.70
    util_lo, util_hi = (0.47, 0.55) if n_cells >= 1000 else (0.67, 0.76)
    target_total_sites = max(max_cell_sites * 2, int(math.ceil(max(1, active_sites) / target_util)))
    aspect_wh = 0.48 if n_cells >= 1000 else 1.35
    target_core_area = target_total_sites * SITE_WIDTH_NM * ROW_HEIGHT_NM
    est_core_w = math.sqrt(aspect_wh * target_core_area)
    sites_per_row = max(max_cell_sites + 4, int(round(est_core_w / SITE_WIDTH_NM)))
    n_rows = max(2, int(math.ceil(target_total_sites / sites_per_row)))

    # Ensure 1D multi-site macro packability and fine-tune utilization into [util_lo, util_hi]
    while sites_per_row * n_rows < active_sites or not _can_pack_rows(cell_site_widths, sites_per_row, n_rows):
        sites_per_row += 1
    if active_sites >= 20:
        util = active_sites / float(sites_per_row * n_rows)
        while util < util_lo and sites_per_row > max_cell_sites + 2:
            if (sites_per_row - 1) * n_rows >= active_sites and _can_pack_rows(
                cell_site_widths, sites_per_row - 1, n_rows
            ):
                sites_per_row -= 1
                util = active_sites / float(sites_per_row * n_rows)
            else:
                break
        while util > util_hi or not _can_pack_rows(cell_site_widths, sites_per_row, n_rows):
            sites_per_row += 1
            util = active_sites / float(sites_per_row * n_rows)

    n_cells = len(cell_site_widths)
    pins_per_side = (max(0, int(pin_count)) + 3) // 4
    pin_halo = max(0, (pins_per_side - 12) * 160)
    cell_halo = (n_cells // 280) * 1800
    extra_halo = max(pin_halo, cell_halo)
    margin_x = 3000 + extra_halo
    margin_y = 3200 + extra_halo
    core_w = sites_per_row * SITE_WIDTH_NM
    core_h = n_rows * ROW_HEIGHT_NM
    die_w = int(die_width_nm) if die_width_nm is not None else (core_w + 2 * margin_x)
    die_h = int(die_height_nm) if die_height_nm is not None else (core_h + 2 * margin_y)
    die_w = _snap10(max(die_w, core_w + 2 * min_margin_x))
    die_h = _snap10(max(die_h, core_h + 2 * min_margin_y))
    core_x0 = _snap10((die_w - core_w) // 2)
    core_y0 = _snap10((die_h - core_h) // 2)
    return die_w, die_h, core_x0, core_y0, sites_per_row, n_rows


def _place_boundary_pins(
    pins: list[_ParsedPin],
    die_w: int,
    die_h: int,
) -> None:
    """Place primary input/output pins around the 4 die edges with guaranteed zero pad overlap."""
    inputs = [p for p in pins if p.direction == "input"]
    outputs = [p for p in pins if p.direction == "output"]

    def distribute_vertical(plist: list[_ParsedPin], side: str) -> None:
        if not plist:
            return
        n = len(plist)
        y_lo = 1600
        y_hi = max(y_lo + 320, die_h - 1600)
        pitch = (y_hi - y_lo) / float(n)
        half_h = max(40, min(140, _snap10(int(pitch * 0.35))))
        for idx, p in enumerate(plist):
            cy = _snap10(y_lo + (idx + 0.5) * pitch)
            p.side = side
            p.layer = "MET2"
            if side == "left":
                p.bbox = [80, cy - half_h, 1120, cy + half_h]
                p.x_nm = 600
                p.y_nm = cy
            else:
                p.bbox = [die_w - 1120, cy - half_h, die_w - 80, cy + half_h]
                p.x_nm = die_w - 600
                p.y_nm = cy

    def distribute_horizontal(plist: list[_ParsedPin], side: str) -> None:
        if not plist:
            return
        n = len(plist)
        x_lo = 1800
        x_hi = max(x_lo + 320, die_w - 1800)
        pitch = (x_hi - x_lo) / float(n)
        half_w = max(40, min(140, _snap10(int(pitch * 0.35))))
        for idx, p in enumerate(plist):
            cx = _snap10(x_lo + (idx + 0.5) * pitch)
            p.side = side
            p.layer = "MET3"
            if side == "bottom":
                p.bbox = [cx - half_w, 80, cx + half_w, 1120]
                p.x_nm = cx
                p.y_nm = 600
            else:
                p.bbox = [cx - half_w, die_h - 1120, cx + half_w, die_h - 80]
                p.x_nm = cx
                p.y_nm = die_h - 600

    # Balance pins evenly across all 4 perimeter sides (~25% per side) so no single perimeter channel congests
    total_pins = len(inputs) + len(outputs)
    if total_pins <= 24:
        distribute_vertical(inputs, "left")
        distribute_vertical(outputs, "right")
        return

    quarter = max(8, (total_pins + 3) // 4)
    left_cap = min(len(inputs), quarter)
    left_pins = inputs[:left_cap]
    rem_in = inputs[left_cap:]

    top_cap = min(len(rem_in), quarter)
    top_pins = list(rem_in[:top_cap])
    rem_in = rem_in[top_cap:]

    bot_cap = min(len(rem_in), quarter)
    bottom_pins = list(rem_in[:bot_cap])
    rem_in = rem_in[bot_cap:]

    right_pins: list[_ParsedPin] = list(rem_in)
    if len(right_pins) + len(outputs) <= quarter + 6:
        right_pins.extend(outputs)
    else:
        fit_r = max(0, quarter + 4 - len(right_pins))
        right_pins.extend(outputs[:fit_r])
        bottom_pins.extend(outputs[fit_r:])

    distribute_vertical(left_pins, "left")
    distribute_vertical(right_pins, "right")
    distribute_horizontal(top_pins, "top")
    distribute_horizontal(bottom_pins, "bottom")


def _place_cells_wirelength_aware(
    cells: list[_ParsedCell],
    pins: list[_ParsedPin],
    nets: dict[int, _ParsedNet],
    *,
    core_x0: int,
    core_y0: int,
    sites_per_row: int,
    n_rows: int,
) -> list[dict[str, int]]:
    """Order & pack cells into rows using topological X + 2D barycenter refinement, then fill with FILL_X1."""
    core_w = sites_per_row * SITE_WIDTH_NM
    core_h = n_rows * ROW_HEIGHT_NM
    pin_by_name = {p.name: p for p in pins}

    group_stage_rank = {
        "reg": 0,
        "cmp": 1,
        "hlut6": 2,
        "olut6": 3,
        "ir_cloner": 3,
        "add": 4,
        "crc": 4,
        "mux": 5,
        "tie": 2,
    }

    max_lvl = max((c.level for c in cells), default=1) or 1
    cone_list = sorted({c.cones[0] for c in cells if c.cones})
    cone_y_anchor = {
        cn: core_y0 + ((idx + 0.5) / max(1, len(cone_list))) * core_h
        for idx, cn in enumerate(cone_list)
    }

    # Initial continuous target (x, y) from topological signal flow (left -> right) and cone Y band
    target_x: dict[str, float] = {}
    target_y: dict[str, float] = {}
    for c in cells:
        stage_bias = group_stage_rank.get(c.group, 3) / 6.0
        lvl_frac = 0.65 * (c.level / float(max_lvl)) + 0.35 * stage_bias
        target_x[c.cid] = core_x0 + max(0.04, min(0.96, lvl_frac)) * core_w
        primary_cone = c.cones[0] if c.cones else ""
        target_y[c.cid] = cone_y_anchor.get(primary_cone, core_y0 + 0.5 * core_h)

    # 4 iterations of 2D barycenter net-centroid relaxation anchored by perimeter I/O pins
    cell_by_id = {c.cid: c for c in cells}
    cell_nets: dict[str, list[int]] = {c.cid: [] for c in cells}
    for c in cells:
        seen_n: set[int] = set()
        for nid in list(c.in_pins.values()) + list(c.out_pins.values()):
            if nid not in seen_n:
                seen_n.add(nid)
                cell_nets[c.cid].append(nid)

    for it in range(4):
        net_cx: dict[int, float] = {}
        net_cy: dict[int, float] = {}
        for nid, net in nets.items():
            xs: list[float] = []
            ys: list[float] = []
            if net.driver_io is not None and net.driver_io in pin_by_name:
                p = pin_by_name[net.driver_io]
                xs.append(float(p.x_nm))
                ys.append(float(p.y_nm))
            elif net.driver_cell is not None:
                dcid = net.driver_cell[0]
                xs.append(target_x[dcid])
                ys.append(target_y[dcid])

            # Cap high-fanout nets (like clk/rst) so global broadcast nets don't collapse layout to center
            if len(net.cell_sinks) <= 24:
                for scid, _ in net.cell_sinks:
                    xs.append(target_x[scid])
                    ys.append(target_y[scid])
            for io_s in net.io_sinks:
                if io_s in pin_by_name:
                    p = pin_by_name[io_s]
                    xs.append(float(p.x_nm))
                    ys.append(float(p.y_nm))
            if xs:
                net_cx[nid] = sum(xs) / len(xs)
                net_cy[nid] = sum(ys) / len(ys)

        blend = 0.62 if it < 2 else 0.72
        for c in cells:
            nids = [n for n in cell_nets[c.cid] if n in net_cx]
            if not nids:
                continue
            bx = sum(net_cx[n] for n in nids) / len(nids)
            by = sum(net_cy[n] for n in nids) / len(nids)
            target_x[c.cid] = (1.0 - blend) * target_x[c.cid] + blend * bx
            target_y[c.cid] = (1.0 - blend) * target_y[c.cid] + blend * by

    # Legalize cells into `n_rows` discrete standard-cell rows without overflow
    row_buckets: list[list[_ParsedCell]] = [[] for _ in range(n_rows)]
    row_used_sites: list[int] = [0] * n_rows

    # Assign cells sorted by Y target (and largest width first on ties) to nearest row with free sites
    y_sorted_cells = sorted(
        cells,
        key=lambda c: (target_y[c.cid], -CELL_LIBRARY[c.cell_type].sites, c.cid),
    )
    total_active_sites = sum(CELL_LIBRARY[c.cell_type].sites for c in cells)
    total_cap_sites = n_rows * sites_per_row
    # Soft per-row cap distributes cells evenly across active region when die is spacious (e.g. Tiny Tapeout)
    soft_row_cap = min(
        sites_per_row,
        max(
            max((CELL_LIBRARY[c.cell_type].sites for c in cells), default=1) + 4,
            int(math.ceil((total_active_sites / float(n_rows)) * 1.09)),
        ),
    )
    if total_active_sites / float(max(1, total_cap_sites)) < 0.45:
        # On low-utilization fixed shuttle tiles (e.g. Tiny Tapeout 160x100 um), cluster active cells
        # cleanly in central rows at ~68% local row density for short wirelength & crisp visual die core!
        active_row_span = max(4, min(n_rows, int(math.ceil(total_active_sites / (sites_per_row * 0.68)))))
        r_start = (n_rows - active_row_span) // 2
        r_end = r_start + active_row_span - 1
        soft_row_cap = min(sites_per_row, int(math.ceil(sites_per_row * 0.76)))
    else:
        r_start = 0
        r_end = n_rows - 1

    def try_assign_rows(ordered_cells: list[_ParsedCell]) -> tuple[list[list[_ParsedCell]], list[int]] | None:
        buckets: list[list[_ParsedCell]] = [[] for _ in range(n_rows)]
        used = [0] * n_rows
        for c in ordered_cells:
            csites = CELL_LIBRARY[c.cell_type].sites
            ideal_r = int(round((target_y[c.cid] - core_y0) / float(ROW_HEIGHT_NM)))
            ideal_r = max(r_start, min(r_end, ideal_r))

            chosen_r: int | None = None
            for delta in range(n_rows):
                for cand in (ideal_r + delta, ideal_r - delta):
                    if r_start <= cand <= r_end and used[cand] + csites <= soft_row_cap:
                        chosen_r = cand
                        break
                if chosen_r is not None:
                    break
            if chosen_r is None:
                for delta in range(n_rows):
                    for cand in (ideal_r + delta, ideal_r - delta):
                        if 0 <= cand < n_rows and used[cand] + csites <= sites_per_row:
                            chosen_r = cand
                            break
                    if chosen_r is not None:
                        break
            if chosen_r is None:
                return None
            buckets[chosen_r].append(c)
            used[chosen_r] += csites
        return buckets, used

    assigned = try_assign_rows(y_sorted_cells)
    if assigned is None:
        # Fallback to First-Fit-Decreasing order (guaranteed to pack whenever _can_pack_rows holds)
        ffd_cells = sorted(
            cells,
            key=lambda c: (-CELL_LIBRARY[c.cell_type].sites, target_y[c.cid], c.cid),
        )
        assigned = try_assign_rows(ffd_cells)
    if assigned is None:
        raise RuntimeError("Row legalization failed: insufficient row capacity for cell placement")
    row_buckets, row_used_sites = assigned

    # Within each row, sort cells left-to-right by target_x and snap to exact 480 nm site positions,
    # distributing spare sites cleanly or centering while filling 100% of empty sites with FILL_X1!
    filler_spans: list[dict[str, int]] = []
    for r in range(n_rows):
        rcells = sorted(row_buckets[r], key=lambda c: (target_x[c.cid], c.level, c.cid))
        y_row = core_y0 + r * ROW_HEIGHT_NM
        if not rcells:
            filler_spans.append(
                {
                    "row": r,
                    "site": 0,
                    "sites": sites_per_row,
                    "x": core_x0,
                    "y": y_row,
                    "w": sites_per_row * SITE_WIDTH_NM,
                }
            )
            continue

        used = row_used_sites[r]
        spare = sites_per_row - used
        # Distribute spare FILL_X1 sites uniformly across inter-cell gaps while preserving target_x order
        # so EVERY cell has an immediate vertical MET3 feedthrough channel right beside it!
        desired_sites: list[int] = []
        cursor = 0
        cum_used = 0
        rem_used = used
        n_rc = len(rcells)
        for idx_c, c in enumerate(rcells):
            csites = CELL_LIBRARY[c.cell_type].sites
            max_start = sites_per_row - rem_used
            even_gap = int(round(((idx_c + 0.5) * spare) / float(n_rc)))
            even_site = cum_used + even_gap
            want_bary = int(round((target_x[c.cid] - core_x0) / float(SITE_WIDTH_NM)))
            want = int(round(0.82 * even_site + 0.18 * want_bary))
            min_start = cursor + (1 if (idx_c > 0 and spare >= n_rc and cursor + 1 <= max_start) else 0)
            s_pos = max(min_start, min(max_start, want))
            desired_sites.append(s_pos)
            cursor = s_pos + csites
            cum_used += csites
            rem_used -= csites

        # Emit placed cell coordinates & contiguous FILL_X1 spans for every gap
        fill_cursor = 0
        for c, s_pos in zip(rcells, desired_sites):
            if s_pos > fill_cursor:
                gap = s_pos - fill_cursor
                filler_spans.append(
                    {
                        "row": r,
                        "site": fill_cursor,
                        "sites": gap,
                        "x": core_x0 + fill_cursor * SITE_WIDTH_NM,
                        "y": y_row,
                        "w": gap * SITE_WIDTH_NM,
                    }
                )
            csites = CELL_LIBRARY[c.cell_type].sites
            c.row = r
            c.site = s_pos
            c.x_nm = core_x0 + s_pos * SITE_WIDTH_NM
            c.y_nm = y_row
            fill_cursor = s_pos + csites

        if fill_cursor < sites_per_row:
            gap = sites_per_row - fill_cursor
            filler_spans.append(
                {
                    "row": r,
                    "site": fill_cursor,
                    "sites": gap,
                    "x": core_x0 + fill_cursor * SITE_WIDTH_NM,
                    "y": y_row,
                    "w": gap * SITE_WIDTH_NM,
                }
            )
        assert spare == sum(
            sp["sites"] for sp in filler_spans if sp["row"] == r
        ), f"Row {r} filler site count mismatch"

    return filler_spans


class _PlaneOccupancy:
    """Fast dual-axis 1D-binned 2D rectangle collision index (`O(1)` horiz & vert span queries)."""

    def __init__(self, *, die_w: int, die_h: int, bin_axis: str = "y", bin_nm: int = 800) -> None:
        self.die_w = die_w
        self.die_h = die_h
        self.use_y = bin_axis == "y"
        self.bin_nm = bin_nm
        self.y_bins: dict[int, list[tuple[int, int, int, int, int]]] = {}
        self.x_bins: dict[int, list[tuple[int, int, int, int, int]]] = {}

    def is_free(
        self,
        owner: int,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        clearance: int = 10,
    ) -> bool:
        if x0 < 40 or y0 < 40 or x1 > self.die_w - 40 or y1 > self.die_h - 40:
            return False
        qx0 = x0 - clearance
        qy0 = y0 - clearance
        qx1 = x1 + clearance
        qy1 = y1 + clearance
        if (qy1 - qy0) <= (qx1 - qx0):
            bins = self.y_bins
            b_lo = qy0 // self.bin_nm
            b_hi = qy1 // self.bin_nm
        else:
            bins = self.x_bins
            b_lo = qx0 // self.bin_nm
            b_hi = qx1 // self.bin_nm
        for b in range(b_lo, b_hi + 1):
            bucket = bins.get(b)
            if not bucket:
                continue
            for rx0, ry0, rx1, ry1, r_owner in bucket:
                if r_owner != owner and qx0 < rx1 and qx1 > rx0 and qy0 < ry1 and qy1 > ry0:
                    return False
        return True

    def add(self, owner: int, x0: int, y0: int, x1: int, y1: int) -> None:
        rec = (x0, y0, x1, y1, owner)
        for by in range(y0 // self.bin_nm, y1 // self.bin_nm + 1):
            self.y_bins.setdefault(by, []).append(rec)
        for bx in range(x0 // self.bin_nm, x1 // self.bin_nm + 1):
            self.x_bins.setdefault(bx, []).append(rec)

    def free_span_horiz(
        self,
        owner: int,
        y: int,
        x_seed: int,
        half_w: int = WIRE_HALF_WIDTH_NM,
        clearance: int = 10,
    ) -> tuple[int, int] | None:
        """Return maximal free horizontal centerline span `(x_min, x_max)` at `y` containing `x_seed`."""
        if y - half_w < 40 or y + half_w > self.die_h - 40:
            return None
        lo_edge = 40
        hi_edge = self.die_w - 40
        seed_lo = x_seed - half_w
        seed_hi = x_seed + half_w
        if seed_lo < lo_edge or seed_hi > hi_edge:
            return None
        qy0 = y - half_w - clearance
        qy1 = y + half_w + clearance
        b_lo = qy0 // self.bin_nm
        b_hi = qy1 // self.bin_nm
        for b in range(b_lo, b_hi + 1):
            bucket = self.y_bins.get(b)
            if not bucket:
                continue
            for rx0, ry0, rx1, ry1, r_owner in bucket:
                if r_owner == owner or ry1 <= qy0 or ry0 >= qy1:
                    continue
                obs_lo = rx0 - clearance
                obs_hi = rx1 + clearance
                if seed_lo < obs_hi and seed_hi > obs_lo:
                    return None
                if obs_hi <= seed_lo:
                    if obs_hi > lo_edge:
                        lo_edge = obs_hi
                else:
                    if obs_lo < hi_edge:
                        hi_edge = obs_lo
        x_min = ((lo_edge + half_w + ROUTE_UNIT_NM - 1) // ROUTE_UNIT_NM) * ROUTE_UNIT_NM
        x_max = ((hi_edge - half_w) // ROUTE_UNIT_NM) * ROUTE_UNIT_NM
        if x_min <= x_seed <= x_max:
            return (x_min, x_max)
        return None

    def free_span_vert(
        self,
        owner: int,
        x: int,
        y_seed: int,
        half_w: int = WIRE_HALF_WIDTH_NM,
        clearance: int = 10,
    ) -> tuple[int, int] | None:
        """Return maximal free vertical centerline span `(y_min, y_max)` at `x` containing `y_seed`."""
        if x - half_w < 40 or x + half_w > self.die_w - 40:
            return None
        lo_edge = 40
        hi_edge = self.die_h - 40
        seed_lo = y_seed - half_w
        seed_hi = y_seed + half_w
        if seed_lo < lo_edge or seed_hi > hi_edge:
            return None
        qx0 = x - half_w - clearance
        qx1 = x + half_w + clearance
        b_lo = qx0 // self.bin_nm
        b_hi = qx1 // self.bin_nm
        for b in range(b_lo, b_hi + 1):
            bucket = self.x_bins.get(b)
            if not bucket:
                continue
            for rx0, ry0, rx1, ry1, r_owner in bucket:
                if r_owner == owner or rx1 <= qx0 or rx0 >= qx1:
                    continue
                obs_lo = ry0 - clearance
                obs_hi = ry1 + clearance
                if seed_lo < obs_hi and seed_hi > obs_lo:
                    return None
                if obs_hi <= seed_lo:
                    if obs_hi > lo_edge:
                        lo_edge = obs_hi
                else:
                    if obs_lo < hi_edge:
                        hi_edge = obs_lo
        y_min = ((lo_edge + half_w + ROUTE_UNIT_NM - 1) // ROUTE_UNIT_NM) * ROUTE_UNIT_NM
        y_max = ((hi_edge - half_w) // ROUTE_UNIT_NM) * ROUTE_UNIT_NM
        if y_min <= y_seed <= y_max:
            return (y_min, y_max)
        return None


def _route_manhattan_nets(
    cells: list[_ParsedCell],
    pins: list[_ParsedPin],
    nets: dict[int, _ParsedNet],
    *,
    die_w: int,
    die_h: int,
    core_x0: int,
    core_y0: int,
    sites_per_row: int,
    n_rows: int,
    power_rails: list[dict[str, Any]],
    groups_index: dict[str, int],
    cones_index: dict[str, int],
) -> tuple[list[list[Any]], dict[int, int], dict[int, float], int, float]:
    """Conflict-free 3D LVS-exact Manhattan router on MET2 (horizontal) + MET3 (vertical) + VIA1/VIA2."""
    cell_by_id = {c.cid: c for c in cells}
    pin_by_name = {p.name: p for p in pins}

    m2_plane = _PlaneOccupancy(die_w=die_w, die_h=die_h, bin_axis="y", bin_nm=200)
    m3_plane = _PlaneOccupancy(die_w=die_w, die_h=die_h, bin_axis="x", bin_nm=200)

    # 1. Pre-register MET3 power ring trunks, MET2 power-tap landing pads & all perimeter MET2/MET3 I/O pin pads
    for idx_pr, pr in enumerate(power_rails):
        if str(pr.get("layer")) == "MET3":
            bx = pr["bbox"]
            m3_plane.add(-100 - idx_pr, int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3]))
        elif str(pr.get("layer")) == "MET2":
            bx = pr["bbox"]
            m2_plane.add(-100 - idx_pr, int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3]))

    for p in pins:
        bx = p.bbox
        if p.layer == "MET2":
            m2_plane.add(p.net_id, int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3]))
        elif p.layer == "MET3":
            m3_plane.add(p.net_id, int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3]))

    # 2. Pre-reserve every cell pin's VIA1 + MET2 landing pad AND half-row vertical MET3 escape chimney
    # so foreign MET3 trunks NEVER cap an unrouted pin above and below!
    unconn_seq = -10_000
    for c in cells:
        mac = CELL_LIBRARY[c.cell_type]
        ry_c = c.y_nm
        for pname, pspec in mac.pins.items():
            px = c.x_nm + pspec.x_nm
            py = c.y_nm + pspec.y_nm
            owner_nid = c.in_pins.get(pname, c.out_pins.get(pname))
            if owner_nid is None:
                unconn_seq -= 1
                owner_nid = unconn_seq
            m2_plane.add(owner_nid, px - VIA_HALF_SIZE_NM, py - VIA_HALF_SIZE_NM, px + VIA_HALF_SIZE_NM, py + VIA_HALF_SIZE_NM)
            if pspec.y_nm <= 1360:
                m3_plane.add(owner_nid, px - VIA_HALF_SIZE_NM, ry_c + 120, px + VIA_HALF_SIZE_NM, py + VIA_HALF_SIZE_NM)
            else:
                m3_plane.add(owner_nid, px - VIA_HALF_SIZE_NM, py - VIA_HALF_SIZE_NM, px + VIA_HALF_SIZE_NM, ry_c + 2580)

    # Precompute pin-chimney-free horizontal MET3 row-seam tracks (2 tracks at every row boundary!)
    m3h_seam_pool: list[int] = []
    for r in range(n_rows + 1):
        ry_s = core_y0 + r * ROW_HEIGHT_NM
        for s_off in (-80, 40):
            ys_m3 = _snap10(ry_s + s_off)
            if 120 <= ys_m3 <= die_h - 120:
                m3h_seam_pool.append(ys_m3)
    m3h_seam_pool = sorted(set(m3h_seam_pool))

    # Build candidate horizontal MET2 highway tracks (22 intra-row tracks/row at 100 nm pitch + top/bottom perimeter channels)
    core_y1 = core_y0 + n_rows * ROW_HEIGHT_NM
    core_x1 = core_x0 + sites_per_row * SITE_WIDTH_NM
    m2_track_pool: list[int] = []
    row_m2_tracks_outside_in: dict[int, list[int]] = {}
    row_escape_shelves: dict[int, tuple[int, int]] = {}
    # Top & bottom routing channels (120 nm pitch)
    for y_c in range(140, max(140, core_y0 - 100), 120):
        m2_track_pool.append(_snap10(y_c))
    for r in range(n_rows):
        ry = core_y0 + r * ROW_HEIGHT_NM
        row_escape_shelves[r] = (_snap10(ry + 1040), _snap10(ry + 1680))
        r_tracks: list[int] = []
        for off in (
            60, 2660, 160, 2560, 260, 2460, 360, 2360, 460, 2260,
            560, 2160, 660, 2060, 760, 1960, 860, 1860, 960, 1760, 1040, 1680,
        ):
            y_t = _snap10(ry + off)
            if 120 <= y_t <= die_h - 120:
                m2_track_pool.append(y_t)
                r_tracks.append(y_t)
        row_m2_tracks_outside_in[r] = r_tracks
    for y_c in range(_snap10(core_y1 + 120), die_h - 100, 120):
        m2_track_pool.append(_snap10(y_c))
    m2_track_pool = sorted(set(m2_track_pool))
    m2_track_set = set(m2_track_pool)

    # Build candidate vertical MET3 trunk columns aligned to core_x0 + 60*k (hits every inter-cell & inter-pin feedthrough!)
    m3_col_pool_set: set[int] = set()
    x_start = core_x0 % 60
    for x_c in range(x_start, die_w - 140, 60):
        xs = _snap10(x_c)
        if 160 <= xs <= die_w - 160:
            m3_col_pool_set.add(xs)
    m3_col_pool = sorted(m3_col_pool_set)

    def cone_bitmask(cone_names: list[str]) -> int:
        mask = 0
        for cn in cone_names:
            idx = cones_index.get(cn)
            if idx is not None and idx < 52:
                mask |= 1 << idx
        return mask

    routes: list[list[Any]] = []
    net_to_route_idx: dict[int, int] = {}
    net_wl_um: dict[int, float] = {}
    total_vias = 0
    total_wl_nm = 0

    # Route shorter / tighter-span nets first so short local connections lock clean local tracks
    net_order: list[tuple[int, int, list[tuple[int, int, str]]]] = []
    for nid in sorted(nets.keys()):
        net = nets[nid]
        terms: list[tuple[int, int, str]] = []
        if net.driver_io is not None and net.driver_io in pin_by_name:
            p = pin_by_name[net.driver_io]
            terms.append((p.x_nm, p.y_nm, p.layer))
        elif net.driver_cell is not None:
            dc = cell_by_id[net.driver_cell[0]]
            pspec = CELL_LIBRARY[dc.cell_type].pins[net.driver_cell[1]]
            terms.append((dc.x_nm + pspec.x_nm, dc.y_nm + pspec.y_nm, "MET1"))
        for scid, spin in net.cell_sinks:
            sc = cell_by_id[scid]
            pspec = CELL_LIBRARY[sc.cell_type].pins[spin]
            terms.append((sc.x_nm + pspec.x_nm, sc.y_nm + pspec.y_nm, "MET1"))
        for io_name in net.io_sinks:
            if io_name in pin_by_name:
                p = pin_by_name[io_name]
                terms.append((p.x_nm, p.y_nm, p.layer))
        # Deduplicate identical terminal tuples if a cell ties two inputs to the same pin
        terms = list(dict.fromkeys(terms))
        if len(terms) < 2:
            net_wl_um[nid] = 0.0
            continue
        xs_t = [t[0] for t in terms]
        ys_t = [t[1] for t in terms]
        hpwl = (max(xs_t) - min(xs_t)) + (max(ys_t) - min(ys_t))
        net_order.append((hpwl, nid, terms))

    # Route high-fanout global/broadcast trunks first, then tight local nets
    net_order.sort(key=lambda item: (len(item[2]) < 6, -len(item[2]), item[0], item[1]))

    jog_offsets = [0]
    for step_nm in range(20, 3200, 20):
        jog_offsets.append(step_nm)
        jog_offsets.append(-step_nm)

    for _hpwl, nid, terms in net_order:
        net = nets[nid]
        g_idx = groups_index.get(net.group, 0)
        cmask = cone_bitmask(net.cones)
        gc_packed = (cmask << 4) | (g_idx & 0xF)

        m2_segs: list[tuple[int, int, int]] = []
        m3_segs: list[tuple[int, int, int]] = []
        v1_pts: list[tuple[int, int]] = []
        v2_pts: list[tuple[int, int]] = []
        wl_nm = 0

        def add_m2(y: int, xa: int, xb: int) -> None:
            nonlocal wl_nm
            lx, hx = min(xa, xb), max(xa, xb)
            m2_segs.append((y, lx, hx))
            m2_plane.add(nid, lx - WIRE_HALF_WIDTH_NM, y - WIRE_HALF_WIDTH_NM, hx + WIRE_HALF_WIDTH_NM, y + WIRE_HALF_WIDTH_NM)
            wl_nm += hx - lx

        def add_m2_vert(x: int, ya: int, yb: int) -> None:
            nonlocal wl_nm
            ly, hy = min(ya, yb), max(ya, yb)
            m2_segs.append((-x, ly, hy))
            m2_plane.add(nid, x - WIRE_HALF_WIDTH_NM, ly - WIRE_HALF_WIDTH_NM, x + WIRE_HALF_WIDTH_NM, hy + WIRE_HALF_WIDTH_NM)
            wl_nm += hy - ly

        def add_m3(x: int, ya: int, yb: int) -> None:
            nonlocal wl_nm
            ly, hy = min(ya, yb), max(ya, yb)
            m3_segs.append((x, ly, hy))
            m3_plane.add(nid, x - WIRE_HALF_WIDTH_NM, ly - WIRE_HALF_WIDTH_NM, x + WIRE_HALF_WIDTH_NM, hy + WIRE_HALF_WIDTH_NM)
            wl_nm += hy - ly

        def add_m3_horiz(y: int, xa: int, xb: int) -> None:
            nonlocal wl_nm
            lx, hx = min(xa, xb), max(xa, xb)
            m3_segs.append((-y, lx, hx))
            m3_plane.add(nid, lx - WIRE_HALF_WIDTH_NM, y - WIRE_HALF_WIDTH_NM, hx + WIRE_HALF_WIDTH_NM, y + WIRE_HALF_WIDTH_NM)
            wl_nm += hx - lx

        def add_v2(vx: int, vy: int) -> None:
            v2_pts.append((vx, vy))
            m2_plane.add(nid, vx - VIA_HALF_SIZE_NM, vy - VIA_HALF_SIZE_NM, vx + VIA_HALF_SIZE_NM, vy + VIA_HALF_SIZE_NM)
            m3_plane.add(nid, vx - VIA_HALF_SIZE_NM, vy - VIA_HALF_SIZE_NM, vx + VIA_HALF_SIZE_NM, vy + VIA_HALF_SIZE_NM)
            # Always emit explicit MET2 + MET3 landing pads at every VIA2 site for 100% 3D LVS closure
            m2_segs.append((vy, vx, vx))
            m3_segs.append((vx, vy, vy))

        def can_via2(vx: int, vy: int) -> bool:
            return (
                m2_plane.is_free(nid, vx - VIA_HALF_SIZE_NM, vy - VIA_HALF_SIZE_NM, vx + VIA_HALF_SIZE_NM, vy + VIA_HALF_SIZE_NM)
                and m3_plane.is_free(nid, vx - VIA_HALF_SIZE_NM, vy - VIA_HALF_SIZE_NM, vx + VIA_HALF_SIZE_NM, vy + VIA_HALF_SIZE_NM)
            )

        # Step A: Every MET1 cell pin ALWAYS gets its VIA1 + explicit MET2 landing pad at (tx, ty)
        for tx, ty, tlayer in terms:
            if tlayer == "MET1":
                v1_pts.append((tx, ty))
                m2_segs.append((ty, tx, tx))

        committed_m2: list[tuple[int, int, int]] = []  # (y, lx, hx)
        committed_m3: list[tuple[int, int, int]] = []  # (x, ly, hy)
        committed_m3h: list[tuple[int, int, int]] = []  # (y, lx, hx)

        def record_m2(y: int, xa: int, xb: int) -> None:
            lx, hx = min(xa, xb), max(xa, xb)
            add_m2(y, lx, hx)
            committed_m2.append((y, lx, hx))

        def record_m3(x: int, ya: int, yb: int) -> None:
            ly, hy = min(ya, yb), max(ya, yb)
            add_m3(x, ly, hy)
            committed_m3.append((x, ly, hy))

        def record_m3_horiz(y: int, xa: int, xb: int) -> None:
            lx, hx = min(xa, xb), max(xa, xb)
            add_m3_horiz(y, lx, hx)
            committed_m3h.append((y, lx, hx))

        def run_hook(hook: Any) -> None:
            if not hook:
                return
            kind = hook[0]
            if kind == "V2":
                add_v2(hook[1], hook[2])
            elif kind == "M2_VERT":
                _, hx_v, hy0, hy1 = hook
                if hy0 != hy1:
                    add_m2_vert(hx_v, min(hy0, hy1), max(hy0, hy1))
            elif kind == "M2_VERT_V2":
                _, hx_v, hy0, hy1 = hook
                if hy0 != hy1:
                    add_m2_vert(hx_v, min(hy0, hy1), max(hy0, hy1))
                add_v2(hx_v, hy1)
            elif kind == "M2_JOG_V2":
                _, htx, hty, hys, hxc = hook
                if hys != hty:
                    add_m2_vert(htx, min(hty, hys), max(hty, hys))
                if hxc != htx:
                    record_m2(hys, htx, hxc)
                add_v2(hxc, hys)
            elif kind == "CHAIN_M3_TO_M2":
                _, sub_hook, hxc, hy0, hyt = hook
                run_hook(sub_hook)
                if hyt != hy0:
                    record_m3(hxc, hy0, hyt)
                add_v2(hxc, hyt)
            elif kind == "CHAIN_M2_TO_M3":
                _, sub_hook, hy0, hx0, hxc = hook
                run_hook(sub_hook)
                if hxc != hx0:
                    record_m2(hy0, hx0, hxc)
                add_v2(hxc, hy0)

        def add_local_m3_jog_probes(
            probes: list[tuple[str, int, int, int, int, int, Any]],
            tx: int,
            ty: int,
            ys: int,
            sp_h: tuple[int, int],
            max_jogs: int = 6,
        ) -> None:
            """Launch 1-hop vertical M3 probes strided by 120 nm outward from `tx` inside `sp_h`."""
            added = 0
            for off in range(120, 2600, 120):
                for xc_esc in (tx + off, tx - off):
                    if not (sp_h[0] <= xc_esc <= sp_h[1]):
                        continue
                    if not can_via2(xc_esc, ys):
                        continue
                    sp_ve = m3_plane.free_span_vert(nid, xc_esc, ys)
                    if sp_ve is None or (sp_ve[1] - sp_ve[0]) < 240:
                        continue
                    probes.append(("M3", xc_esc, ys, ys, sp_ve[0], sp_ve[1], ("M2_JOG_V2", tx, ty, ys, xc_esc)))
                    added += 1
                    if added >= max_jogs:
                        return

        def build_terminal_probes(tx: int, ty: int, tlayer: str) -> list[tuple[str, int, int, int, int, int, Any]]:
            """Build initial Mikami-Tabuchi line probes `(layer, fixed, entry_lo, entry_hi, span_lo, span_hi, hook)`."""
            probes: list[tuple[str, int, int, int, int, int, Any]] = []
            if tlayer == "MET3":
                sp_v = m3_plane.free_span_vert(nid, tx, ty)
                if sp_v is not None:
                    probes.append(("M3", tx, ty, ty, sp_v[0], sp_v[1], None))
                sp_3h_io = m3_plane.free_span_horiz(nid, ty, tx)
                if sp_3h_io is not None:
                    probes.append(("M3H", ty, tx, tx, sp_3h_io[0], sp_3h_io[1], None))
                if can_via2(tx, ty):
                    sp_h = m2_plane.free_span_horiz(nid, ty, tx)
                    if sp_h is not None:
                        probes.append(("M2", ty, tx, tx, sp_h[0], sp_h[1], ("V2", tx, ty)))
                return probes

            if tlayer == "MET2":
                sp_h = m2_plane.free_span_horiz(nid, ty, tx)
                if sp_h is not None:
                    probes.append(("M2", ty, tx, tx, sp_h[0], sp_h[1], None))
                if can_via2(tx, ty):
                    sp_v = m3_plane.free_span_vert(nid, tx, ty)
                    if sp_v is not None:
                        probes.append(("M3", tx, ty, ty, sp_v[0], sp_v[1], ("V2", tx, ty)))
                if sp_h is not None:
                    add_local_m3_jog_probes(probes, tx, ty, ty, sp_h, max_jogs=4)
                return probes

            # MET1 standard-cell pin:
            # 1. Guaranteed VIA2 -> vertical MET3 + horizontal MET3 seam/direct probes
            if can_via2(tx, ty):
                sp_v = m3_plane.free_span_vert(nid, tx, ty)
                if sp_v is not None:
                    probes.append(("M3", tx, ty, ty, sp_v[0], sp_v[1], ("V2", tx, ty)))
                sp_3h0 = m3_plane.free_span_horiz(nid, ty, tx)
                if sp_3h0 is not None and (sp_3h0[1] - sp_3h0[0]) >= 160:
                    probes.append(("M3H", ty, tx, tx, sp_3h0[0], sp_3h0[1], ("V2", tx, ty)))
            # 2. Direct horizontal MET2 probe at y = ty + strided local M3 escape jogs
            sp_h0 = m2_plane.free_span_horiz(nid, ty, tx)
            if sp_h0 is not None:
                probes.append(("M2", ty, tx, tx, sp_h0[0], sp_h0[1], None))
                add_local_m3_jog_probes(probes, tx, ty, ty, sp_h0, max_jogs=6)
            return probes

        # Order terminals nearest-neighbor starting from driver (terms[0]) so Steiner branches stay compact
        connected_terms: list[tuple[int, int, str]] = [terms[0]]
        remaining_terms: list[tuple[int, int, str]] = list(terms[1:])
        net_extra_cols = sorted({t[0] for t in terms if 180 <= t[0] <= die_w - 180})
        all_cand_cols = sorted(set(m3_col_pool) | set(net_extra_cols))

        while remaining_terms:
            # Pick remaining terminal closest to already-connected terminals
            best_idx = min(
                range(len(remaining_terms)),
                key=lambda i: min(
                    abs(remaining_terms[i][0] - ct[0]) + abs(remaining_terms[i][1] - ct[1])
                    for ct in connected_terms
                ),
            )
            dst_tx, dst_ty, dst_layer = remaining_terms.pop(best_idx)
            base_targ_probes = build_terminal_probes(dst_tx, dst_ty, dst_layer)
            if not base_targ_probes:
                raise RuntimeError(f"Blocked target terminal ({dst_tx}, {dst_ty}, {dst_layer}) on net {nid}")

            # Expand target probes by 1 hop onto wide M2 tracks & tall M3 trunks (meet-in-the-middle!)
            targ_probes = list(base_targ_probes)
            src_ref_x, src_ref_y, _ = min(
                connected_terms,
                key=lambda ct: abs(ct[0] - dst_tx) + abs(ct[1] - dst_ty),
            )
            for b_tl, b_tfix, b_telo, _b_tehi, b_tslo, b_tshi, b_thook in base_targ_probes[:4]:
                if b_tl == "M3":
                    tb_lo = bisect.bisect_left(m2_track_pool, b_tslo)
                    tb_hi = bisect.bisect_right(m2_track_pool, b_tshi)
                    added_t2 = 0
                    for yt_t in sorted(m2_track_pool[tb_lo:tb_hi], key=lambda yv: abs(yv - src_ref_y)):
                        if not can_via2(b_tfix, yt_t):
                            continue
                        sp_ht = m2_plane.free_span_horiz(nid, yt_t, b_tfix)
                        if sp_ht is None or (sp_ht[1] - sp_ht[0]) < 480:
                            continue
                        targ_probes.append(
                            ("M2", yt_t, b_tfix, b_tfix, sp_ht[0], sp_ht[1], ("CHAIN_M3_TO_M2", b_thook, b_tfix, b_telo, yt_t))
                        )
                        added_t2 += 1
                        if added_t2 >= 5:
                            break
                elif b_tl == "M2":
                    cb_lo = bisect.bisect_left(all_cand_cols, b_tslo)
                    cb_hi = bisect.bisect_right(all_cand_cols, b_tshi)
                    cand_tcols = all_cand_cols[cb_lo:cb_hi]
                    # Pick up to 3 near src_ref_x + up to 2 wide/perimeter columns
                    if len(cand_tcols) > 10:
                        step_tc = max(1, len(cand_tcols) // 6)
                        sub_tc = list(
                            dict.fromkeys(
                                sorted(cand_tcols, key=lambda xv: abs(xv - src_ref_x))[:8]
                                + [cand_tcols[i] for i in range(0, len(cand_tcols), step_tc)]
                            )
                        )
                    else:
                        sub_tc = list(cand_tcols)
                    added_t3 = 0
                    for xc_t in sub_tc:
                        if not can_via2(xc_t, b_tfix):
                            continue
                        sp_vt = m3_plane.free_span_vert(nid, xc_t, b_tfix)
                        if sp_vt is None or (sp_vt[1] - sp_vt[0]) < 1200:
                            continue
                        targ_probes.append(
                            ("M3", xc_t, b_tfix, b_tfix, sp_vt[0], sp_vt[1], ("CHAIN_M2_TO_M3", b_thook, b_tfix, b_telo, xc_t))
                        )
                        added_t3 += 1
                        if added_t3 >= 5:
                            break

            # Seed BFS wavefront with existing committed Steiner tree segments + connected terminals' launch probes
            # Node tuple: (layer, fixed, entry_lo, entry_hi, span_lo, span_hi, parent_idx, hook)
            bfs_nodes: list[tuple[str, int, int, int, int, int, int, Any]] = []
            visited_m2: set[tuple[int, int]] = set()   # (y, span_lo)
            visited_m3: set[tuple[int, int]] = set()   # (x, span_lo)
            visited_m3h: set[tuple[int, int]] = set()  # (y, span_lo)

            for ym, lxm, hxm in committed_m2:
                sp = m2_plane.free_span_horiz(nid, ym, lxm)
                if sp is not None and sp[1] >= hxm:
                    key = (ym, sp[0])
                    if key not in visited_m2:
                        visited_m2.add(key)
                        bfs_nodes.append(("M2", ym, lxm, hxm, sp[0], sp[1], -1, None))

            for xm, lym, hym in committed_m3:
                sp = m3_plane.free_span_vert(nid, xm, lym)
                if sp is not None and sp[1] >= hym:
                    key = (xm, sp[0])
                    if key not in visited_m3:
                        visited_m3.add(key)
                        bfs_nodes.append(("M3", xm, lym, hym, sp[0], sp[1], -1, None))

            for ym, lxm, hxm in committed_m3h:
                sp = m3_plane.free_span_horiz(nid, ym, lxm)
                if sp is not None and sp[1] >= hxm:
                    key = (ym, sp[0])
                    if key not in visited_m3h:
                        visited_m3h.add(key)
                        bfs_nodes.append(("M3H", ym, lxm, hxm, sp[0], sp[1], -1, None))

            seed_terms = (
                sorted(connected_terms, key=lambda ct: abs(ct[0] - dst_tx) + abs(ct[1] - dst_ty))[:6]
                if len(connected_terms) > 6
                else connected_terms
            )
            for ctx, cty, clayer in seed_terms:
                for pl, pfix, pelo, pehi, pslo, pshi, phook in build_terminal_probes(ctx, cty, clayer):
                    if pl == "M2":
                        key = (pfix, pslo)
                        if key not in visited_m2:
                            visited_m2.add(key)
                            bfs_nodes.append((pl, pfix, pelo, pehi, pslo, pshi, -1, phook))
                    elif pl == "M3H":
                        key = (pfix, pslo)
                        if key not in visited_m3h:
                            visited_m3h.add(key)
                            bfs_nodes.append((pl, pfix, pelo, pehi, pslo, pshi, -1, phook))
                    else:
                        key = (pfix, pslo)
                        if key not in visited_m3:
                            visited_m3.add(key)
                            bfs_nodes.append((pl, pfix, pelo, pehi, pslo, pshi, -1, phook))

            if not bfs_nodes:
                raise RuntimeError(f"Blocked source tree on net {nid}")

            def try_intersect_target(node_idx: int) -> tuple[int, int, int, bool] | None:
                """Check if `bfs_nodes[node_idx]` connects directly to any probe in `targ_probes`.
                Returns `(targ_idx, hit_x, hit_y, need_turn_via2)` when connected!
                """
                nl, nfix, nelo, nehi, nslo, nshi, _, _ = bfs_nodes[node_idx]
                best_hit: tuple[int, int, int, int, bool] | None = None  # (cost, t_idx, hx, hy, via2)
                for t_idx, (tl, tfix, telo, tehi, tslo, tshi, _) in enumerate(targ_probes):
                    if nl == tl:
                        if nfix == tfix and nslo <= telo <= nshi:
                            if nl in ("M2", "M3H"):
                                hx, hy = telo, nfix
                                cost = 0 if nelo <= hx <= nehi else min(abs(hx - nelo), abs(hx - nehi))
                            else:
                                hx, hy = nfix, telo
                                cost = 0 if nelo <= hy <= nehi else min(abs(hy - nelo), abs(hy - nehi))
                            if best_hit is None or cost < best_hit[0]:
                                best_hit = (cost, t_idx, hx, hy, False)
                    elif nl == "M2" and tl == "M3":
                        hx, hy = tfix, nfix
                        if nslo <= hx <= nshi and tslo <= hy <= tshi and can_via2(hx, hy):
                            cost = (0 if nelo <= hx <= nehi else min(abs(hx - nelo), abs(hx - nehi))) + abs(hy - telo) + 200
                            if best_hit is None or cost < best_hit[0]:
                                best_hit = (cost, t_idx, hx, hy, True)
                    elif nl == "M3" and tl == "M2":
                        hx, hy = nfix, tfix
                        if tslo <= hx <= tshi and nslo <= hy <= nshi and can_via2(hx, hy):
                            cost = (0 if nelo <= hy <= nehi else min(abs(hy - nelo), abs(hy - nehi))) + abs(hx - telo) + 200
                            if best_hit is None or cost < best_hit[0]:
                                best_hit = (cost, t_idx, hx, hy, True)
                    elif nl == "M3H" and tl == "M3":
                        hx, hy = tfix, nfix
                        if nslo <= hx <= nshi and tslo <= hy <= tshi:
                            cost = (0 if nelo <= hx <= nehi else min(abs(hx - nelo), abs(hx - nehi))) + abs(hy - telo)
                            if best_hit is None or cost < best_hit[0]:
                                best_hit = (cost, t_idx, hx, hy, False)
                    elif nl == "M3" and tl == "M3H":
                        hx, hy = nfix, tfix
                        if tslo <= hx <= tshi and nslo <= hy <= nshi:
                            cost = (0 if nelo <= hy <= nehi else min(abs(hy - nelo), abs(hy - nehi))) + abs(hx - telo)
                            if best_hit is None or cost < best_hit[0]:
                                best_hit = (cost, t_idx, hx, hy, False)
                    elif nl == "M3H" and tl == "M2":
                        if nfix == tfix and nslo <= telo <= nshi and can_via2(telo, nfix):
                            hx, hy = telo, nfix
                            cost = (0 if nelo <= hx <= nehi else min(abs(hx - nelo), abs(hx - nehi))) + 200
                            if best_hit is None or cost < best_hit[0]:
                                best_hit = (cost, t_idx, hx, hy, True)
                    elif nl == "M2" and tl == "M3H":
                        if nfix == tfix and tslo <= nelo <= tshi and can_via2(nelo, nfix):
                            hx, hy = nelo, nfix
                            cost = abs(hx - telo) + 200
                            if best_hit is None or cost < best_hit[0]:
                                best_hit = (cost, t_idx, hx, hy, True)
                if best_hit is None:
                    return None
                return (best_hit[1], best_hit[2], best_hit[3], best_hit[4])

            # A* priority-queue line-probe expansion ordered by (wirelength_so_far + Manhattan_heuristic + bend_penalty)
            found_solution: tuple[int, int, int, int, bool] | None = None  # (leaf_idx, targ_idx, hx, hy, via2)
            best_solution_cost = 1_000_000_000
            pq: list[tuple[int, int, int]] = []  # (f_score, g_cost, node_idx)

            def node_heuristic(nl_k: str, nfix_k: int, nslo_k: int, nshi_k: int) -> int:
                if nl_k in ("M2", "M3H"):
                    dx_h = 0 if nslo_k <= dst_tx <= nshi_k else min(abs(dst_tx - nslo_k), abs(dst_tx - nshi_k))
                    return abs(nfix_k - dst_ty) + dx_h
                dy_h = 0 if nslo_k <= dst_ty <= nshi_k else min(abs(dst_ty - nslo_k), abs(dst_ty - nshi_k))
                return abs(nfix_k - dst_tx) + dy_h

            for init_idx in range(len(bfs_nodes)):
                nl0, nfix0, _nel0, _neh0, nslo0, nshi0, _, _ = bfs_nodes[init_idx]
                hit0 = try_intersect_target(init_idx)
                if hit0 is not None:
                    c0 = abs(nfix0 - (dst_ty if nl0 in ("M2", "M3H") else dst_tx))
                    if c0 < best_solution_cost:
                        best_solution_cost = c0
                        found_solution = (init_idx, hit0[0], hit0[1], hit0[2], hit0[3])
                heapq.heappush(pq, (2 * node_heuristic(nl0, nfix0, nslo0, nshi0), 0, init_idx))

            def select_candidates(
                sorted_slice: list[int],
                target_val: int,
                close_k: int = 14,
                stride_k: int = 14,
                include_perim_x: bool = False,
            ) -> list[int]:
                n_sl = len(sorted_slice)
                if n_sl <= close_k + stride_k:
                    return sorted(sorted_slice, key=lambda v: abs(v - target_val))
                idx = bisect.bisect_left(sorted_slice, target_val)
                lo_i = max(0, idx - close_k // 2)
                hi_i = min(n_sl, lo_i + close_k)
                lo_i = max(0, hi_i - close_k)
                near = sorted(sorted_slice[lo_i:hi_i], key=lambda v: abs(v - target_val))
                near_set = set(near)
                perim: list[int] = []
                if include_perim_x:
                    # Sample 3 left-perimeter & 3 right-perimeter full-height M3 superhighways!
                    left_p = [v for v in sorted_slice[:48] if v < core_x0 - 800]
                    right_p = [v for v in sorted_slice[-48:] if v > core_x1 + 800]
                    if left_p:
                        perim.extend(left_p[:: max(1, len(left_p) // 3)][:3])
                    if right_p:
                        perim.extend(right_p[:: max(1, len(right_p) // 3)][:3])
                perim_set = set(perim)
                step = max(1, n_sl // stride_k)
                far = perim + sorted(
                    (
                        sorted_slice[i]
                        for i in range(0, n_sl, step)
                        if sorted_slice[i] not in near_set and sorted_slice[i] not in perim_set
                    ),
                    key=lambda v: abs(v - target_val),
                )
                out: list[int] = []
                for k_i in range(max(len(near), len(far))):
                    if k_i < len(near):
                        out.append(near[k_i])
                    if k_i < len(far):
                        out.append(far[k_i])
                return out

            while pq and found_solution is None and len(bfs_nodes) < 12000:
                _f_cur, g_cur, cur_idx = heapq.heappop(pq)
                nl, nfix, nelo, nehi, nslo, nshi, _pidx, _nhook = bfs_nodes[cur_idx]

                if nl == "M3":
                    t_lo = bisect.bisect_left(m2_track_pool, nslo)
                    t_hi = bisect.bisect_right(m2_track_pool, nshi)
                    raw_tracks = m2_track_pool[t_lo:t_hi]
                    in_range_tracks = select_candidates(raw_tracks, dst_ty, close_k=28, stride_k=10)
                    m2_added = 0
                    for pass_tracks in (in_range_tracks, raw_tracks):
                        for yt in pass_tracks:
                            if not can_via2(nfix, yt):
                                continue
                            sp_h = m2_plane.free_span_horiz(nid, yt, nfix)
                            if sp_h is None:
                                continue
                            key = (yt, sp_h[0])
                            if key in visited_m2:
                                continue
                            visited_m2.add(key)
                            new_idx = len(bfs_nodes)
                            bfs_nodes.append(("M2", yt, nfix, nfix, sp_h[0], sp_h[1], cur_idx, None))
                            m2_added += 1
                            hit = try_intersect_target(new_idx)
                            if hit is not None:
                                found_solution = (new_idx, hit[0], hit[1], hit[2], hit[3])
                                break
                            step_g = (0 if nelo <= yt <= nehi else min(abs(yt - nelo), abs(yt - nehi))) + 280
                            new_g = g_cur + step_g
                            h_val = node_heuristic("M2", yt, sp_h[0], sp_h[1])
                            heapq.heappush(pq, (new_g + 2 * h_val, new_g, new_idx))
                            if m2_added >= 16:
                                break
                        if found_solution is not None or m2_added > 0 or pass_tracks is raw_tracks:
                            break

                    # Same-layer horizontal MET3 jog escape along chimney-free row seams & target Y band!
                    if found_solution is None:
                        s_lo = bisect.bisect_left(m3h_seam_pool, nslo)
                        s_hi = bisect.bisect_right(m3h_seam_pool, nshi)
                        seams_near = sorted(m3h_seam_pool[s_lo:s_hi], key=lambda yv: abs(yv - dst_ty))[:6]
                        targ_ys = [
                            _snap10(v)
                            for tl_p, _tf_p, te_p, _teh_p, tsl_p, tsh_p, _ in targ_probes
                            if tl_p == "M3"
                            for v in (te_p, tsl_p + 40, tsh_p - 40, (tsl_p + tsh_p) // 2)
                            if nslo <= _snap10(v) <= nshi
                        ]
                        extra_ys = (
                            [nelo, nslo + 40, nshi - 40]
                            if m2_added < 6
                            else []
                        )
                        cand_yjs = sorted(
                            {_snap10(v) for v in (*targ_ys, *seams_near, *extra_ys) if nslo <= _snap10(v) <= nshi},
                            key=lambda yv: abs(yv - dst_ty),
                        )[:8]
                        for yj in cand_yjs:
                            sp_3h = m3_plane.free_span_horiz(nid, yj, nfix)
                            if sp_3h is None or (sp_3h[1] - sp_3h[0]) < 160:
                                continue
                            key3 = (yj, sp_3h[0])
                            if key3 in visited_m3h:
                                continue
                            visited_m3h.add(key3)
                            new_idx = len(bfs_nodes)
                            bfs_nodes.append(("M3H", yj, nfix, nfix, sp_3h[0], sp_3h[1], cur_idx, None))
                            hit = try_intersect_target(new_idx)
                            if hit is not None:
                                found_solution = (new_idx, hit[0], hit[1], hit[2], hit[3])
                                break
                            step_g = (0 if nelo <= yj <= nehi else min(abs(yj - nelo), abs(yj - nehi))) + 640
                            new_g = g_cur + step_g
                            h_val = node_heuristic("M3H", yj, sp_3h[0], sp_3h[1])
                            heapq.heappush(pq, (new_g + 2 * h_val, new_g, new_idx))
                elif nl == "M3H":
                    if nshi - nslo <= 2400:
                        raw_xcs = list(range(nslo, nshi + 1, 20))
                        cand_xcs = sorted(raw_xcs, key=lambda xc: abs(xc - dst_tx))
                    else:
                        c_lo = bisect.bisect_left(all_cand_cols, nslo)
                        c_hi = bisect.bisect_right(all_cand_cols, nshi)
                        raw_xcs = all_cand_cols[c_lo:c_hi]
                        cand_xcs = select_candidates(
                            raw_xcs, dst_tx, close_k=16, stride_k=14, include_perim_x=(abs(dst_ty - nfix) > 5400)
                        )
                    m3_added = 0
                    for pass_xcs in (cand_xcs, raw_xcs):
                        for xc in pass_xcs:
                            sp_v = m3_plane.free_span_vert(nid, xc, nfix)
                            if sp_v is None:
                                continue
                            key = (xc, sp_v[0])
                            if key in visited_m3:
                                continue
                            visited_m3.add(key)
                            new_idx = len(bfs_nodes)
                            bfs_nodes.append(("M3", xc, nfix, nfix, sp_v[0], sp_v[1], cur_idx, None))
                            m3_added += 1
                            hit = try_intersect_target(new_idx)
                            if hit is not None:
                                found_solution = (new_idx, hit[0], hit[1], hit[2], hit[3])
                                break
                            step_g = (0 if nelo <= xc <= nehi else min(abs(xc - nelo), abs(xc - nehi))) + 320
                            new_g = g_cur + step_g
                            h_val = node_heuristic("M3", xc, sp_v[0], sp_v[1])
                            heapq.heappush(pq, (new_g + 2 * h_val, new_g, new_idx))
                            if m3_added >= 18:
                                break
                        if found_solution is not None or m3_added > 0 or pass_xcs is raw_xcs:
                            break
                else:
                    if nshi - nslo <= 2400:
                        raw_xcs = list(range(nslo, nshi + 1, 20))
                        cand_xcs = sorted(raw_xcs, key=lambda xc: abs(xc - dst_tx))
                    else:
                        c_lo = bisect.bisect_left(all_cand_cols, nslo)
                        c_hi = bisect.bisect_right(all_cand_cols, nshi)
                        raw_xcs = all_cand_cols[c_lo:c_hi]
                        cand_xcs = select_candidates(
                            raw_xcs, dst_tx, close_k=16, stride_k=14, include_perim_x=(abs(dst_ty - nfix) > 5400)
                        )
                    m3_added = 0
                    for pass_xcs in (cand_xcs, raw_xcs):
                        for xc in pass_xcs:
                            if not can_via2(xc, nfix):
                                continue
                            sp_v = m3_plane.free_span_vert(nid, xc, nfix)
                            if sp_v is None:
                                continue
                            key = (xc, sp_v[0])
                            if key in visited_m3:
                                continue
                            visited_m3.add(key)
                            new_idx = len(bfs_nodes)
                            bfs_nodes.append(("M3", xc, nfix, nfix, sp_v[0], sp_v[1], cur_idx, None))
                            m3_added += 1
                            hit = try_intersect_target(new_idx)
                            if hit is not None:
                                found_solution = (new_idx, hit[0], hit[1], hit[2], hit[3])
                                break
                            step_g = (0 if nelo <= xc <= nehi else min(abs(xc - nelo), abs(xc - nehi))) + 280
                            new_g = g_cur + step_g
                            h_val = node_heuristic("M3", xc, sp_v[0], sp_v[1])
                            heapq.heappush(pq, (new_g + 2 * h_val, new_g, new_idx))
                            if m3_added >= 18:
                                break
                        if found_solution is not None or m3_added > 0 or pass_xcs is raw_xcs:
                            break

            if found_solution is None:
                raise RuntimeError(
                    f"Line-probe BFS exhausted without path to ({dst_tx}, {dst_ty}, {dst_layer}) on net {nid} "
                    f"(bfs_nodes={len(bfs_nodes)}, src0={bfs_nodes[:2]}, targ={targ_probes[:3]})"
                )

            leaf_idx, targ_idx, hit_x, hit_y, turn_v2 = found_solution
            tl, tfix, telo, _tehi, _tslo, _tshi, thook = targ_probes[targ_idx]

            # 1. Commit target probe segment + hook + intersection VIA2
            run_hook(thook)
            if tl == "M2":
                if hit_x != telo:
                    record_m2(tfix, hit_x, telo)
            elif tl == "M3H":
                if hit_x != telo:
                    record_m3_horiz(tfix, hit_x, telo)
            else:
                if hit_y != telo:
                    record_m3(tfix, hit_y, telo)
            if turn_v2:
                add_v2(hit_x, hit_y)

            # 2. Backtrack and commit chain leaf_idx -> ... -> root
            walk_idx = leaf_idx
            exit_x, exit_y = hit_x, hit_y
            while walk_idx >= 0:
                wl_layer, wfix, welo, wehi, _wslo, _wshi, wpidx, whook = bfs_nodes[walk_idx]
                if wl_layer == "M2":
                    if exit_x < welo:
                        record_m2(wfix, exit_x, welo)
                    elif exit_x > wehi:
                        record_m2(wfix, wehi, exit_x)
                    if wpidx >= 0:
                        add_v2(welo, wfix)
                        exit_x, exit_y = welo, wfix
                    else:
                        run_hook(whook)
                elif wl_layer == "M3H":
                    if exit_x < welo:
                        record_m3_horiz(wfix, exit_x, welo)
                    elif exit_x > wehi:
                        record_m3_horiz(wfix, wehi, exit_x)
                    if wpidx >= 0:
                        exit_x, exit_y = welo, wfix
                    else:
                        run_hook(whook)
                else:
                    if exit_y < welo:
                        record_m3(wfix, exit_y, welo)
                    elif exit_y > wehi:
                        record_m3(wfix, wehi, exit_y)
                    if wpidx >= 0:
                        if bfs_nodes[wpidx][0] == "M2":
                            add_v2(wfix, welo)
                        exit_x, exit_y = wfix, welo
                    else:
                        run_hook(whook)
                walk_idx = wpidx

            connected_terms.append((dst_tx, dst_ty, dst_layer))

        if not m2_segs and not m3_segs:
            tx0, ty0, _ = terms[0]
            add_m2(ty0, tx0, tx0)

        def _merge_collinear(segs_in: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
            by_axis: dict[int, list[tuple[int, int]]] = {}
            for fix_c, a_c, b_c in segs_in:
                by_axis.setdefault(fix_c, []).append((min(a_c, b_c), max(a_c, b_c)))
            merged_out: list[tuple[int, int, int]] = []
            for fix_c, ivs in by_axis.items():
                ivs.sort()
                cur_lo, cur_hi = ivs[0]
                for n_lo, n_hi in ivs[1:]:
                    if n_lo <= cur_hi:
                        if n_hi > cur_hi:
                            cur_hi = n_hi
                    else:
                        merged_out.append((fix_c, cur_lo, cur_hi))
                        cur_lo, cur_hi = n_lo, n_hi
                merged_out.append((fix_c, cur_lo, cur_hi))
            return merged_out

        m2_uniq = _merge_collinear(m2_segs)
        m3_uniq = _merge_collinear(m3_segs)
        v1_uniq = list(dict.fromkeys(v1_pts))
        v2_uniq = list(dict.fromkeys(v2_pts))
        via_cnt = len(v1_uniq) + len(v2_uniq)
        wl_um = round(max(0.16, wl_nm / 1000.0), 3)

        net_wl_um[nid] = wl_um
        total_vias += via_cnt
        total_wl_nm += max(160, wl_nm)

        m2_flat: list[int] = []
        for y, xa, xb in m2_uniq:
            m2_flat.extend((y // ROUTE_UNIT_NM, xa // ROUTE_UNIT_NM, xb // ROUTE_UNIT_NM))
        m3_flat: list[int] = []
        for x, ya, yb in m3_uniq:
            m3_flat.extend((x // ROUTE_UNIT_NM, ya // ROUTE_UNIT_NM, yb // ROUTE_UNIT_NM))
        v1_flat: list[int] = []
        for vx, vy in v1_uniq:
            v1_flat.extend((vx // ROUTE_UNIT_NM, vy // ROUTE_UNIT_NM))
        v2_flat: list[int] = []
        for vx, vy in v2_uniq:
            v2_flat.extend((vx // ROUTE_UNIT_NM, vy // ROUTE_UNIT_NM))
        routes.append([nid, gc_packed, round(wl_um, 2), via_cnt, m2_flat, m3_flat, v1_flat, v2_flat])
        net_to_route_idx[nid] = len(routes) - 1

    return routes, net_to_route_idx, net_wl_um, total_vias, round(total_wl_nm / 1000.0, 3)


def expand_route_record(
    route: list[Any] | dict[str, Any],
    die_layout: dict[str, Any],
    route_index: int = 0,
) -> dict[str, Any]:
    """Decode a compact route entry from `die_layout['routes']` into full nm rectangles & labels."""
    unit = int(die_layout.get("route_unit_nm", ROUTE_UNIT_NM))
    groups = die_layout.get("groups", ["mux"])
    cone_ids = die_layout.get("cone_ids", [])

    if isinstance(route, dict):
        return route

    # Single-row dense horizontal multi-pin bus: [gc_packed, ym2, xa, xb] (len == 4)
    if len(route) == 4:
        gc_packed, ym2_u, xa_u, xb_u = route
        g_idx = int(gc_packed) & 0xF
        cmask = int(gc_packed) >> 4
        grp = groups[g_idx] if 0 <= g_idx < len(groups) else "mux"
        cones = [cid for i, cid in enumerate(cone_ids) if (cmask >> i) & 1]
        y = int(ym2_u) * unit
        lx, hx = min(int(xa_u), int(xb_u)) * unit, max(int(xa_u), int(xb_u)) * unit
        m2_boxes = [[lx - WIRE_HALF_WIDTH_NM, y - WIRE_HALF_WIDTH_NM, hx + WIRE_HALF_WIDTH_NM, y + WIRE_HALF_WIDTH_NM]]
        v1_pts_h = [(lx, y)] + ([(hx, y)] if hx != lx else [])
        v1_boxes = [[vx - VIA_HALF_SIZE_NM, vy - VIA_HALF_SIZE_NM, vx + VIA_HALF_SIZE_NM, vy + VIA_HALF_SIZE_NM] for vx, vy in v1_pts_h]
        wl_nm = max(160, hx - lx)
        return {
            "net": int(route_index),
            "group": grp,
            "cones": cones,
            "wirelength_um": round(wl_nm / 1000.0, 3),
            "via_count": len(v1_boxes),
            "met2_boxes": m2_boxes,
            "met3_boxes": [],
            "via1_boxes": v1_boxes,
            "via2_boxes": [],
        }

    # Multi-row dense Steiner cross: [gc_packed, ym2, xa, xb, xm3, ya, yb] (len == 7, route[6] >= 0)
    if len(route) == 7 and isinstance(route[6], int) and int(route[6]) >= 0:
        gc_packed, ym2_u, xa_u, xb_u, xm3_u, ya_u, yb_u = route
        g_idx = int(gc_packed) & 0xF
        cmask = int(gc_packed) >> 4
        grp = groups[g_idx] if 0 <= g_idx < len(groups) else "mux"
        cones = [cid for i, cid in enumerate(cone_ids) if (cmask >> i) & 1]

        y = int(ym2_u) * unit
        lx, hx = min(int(xa_u), int(xb_u)) * unit, max(int(xa_u), int(xb_u)) * unit
        x = int(xm3_u) * unit
        ly, hy = min(int(ya_u), int(yb_u)) * unit, max(int(ya_u), int(yb_u)) * unit

        m2_boxes = [[lx - WIRE_HALF_WIDTH_NM, y - WIRE_HALF_WIDTH_NM, hx + WIRE_HALF_WIDTH_NM, y + WIRE_HALF_WIDTH_NM]]
        m3_boxes = [[x - WIRE_HALF_WIDTH_NM, ly - WIRE_HALF_WIDTH_NM, x + WIRE_HALF_WIDTH_NM, hy + WIRE_HALF_WIDTH_NM]] if hy > ly else []
        v1_pts_b = [(lx, y)] + ([(hx, y)] if hx != lx else [])
        v2_pts_b = [(x, y)] if (hy > ly and lx <= x <= hx and ly <= y <= hy) else []
        v1_boxes = [[vx - VIA_HALF_SIZE_NM, vy - VIA_HALF_SIZE_NM, vx + VIA_HALF_SIZE_NM, vy + VIA_HALF_SIZE_NM] for vx, vy in v1_pts_b]
        v2_boxes = [[vx - VIA_HALF_SIZE_NM, vy - VIA_HALF_SIZE_NM, vx + VIA_HALF_SIZE_NM, vy + VIA_HALF_SIZE_NM] for vx, vy in v2_pts_b]
        wl_nm = max(160, (hx - lx) + (hy - ly))
        return {
            "net": int(route_index),
            "group": grp,
            "cones": cones,
            "wirelength_um": round(wl_nm / 1000.0, 3),
            "via_count": len(v1_boxes) + len(v2_boxes),
            "met2_boxes": m2_boxes,
            "met3_boxes": m3_boxes,
            "via1_boxes": v1_boxes,
            "via2_boxes": v2_boxes,
        }

    # Format A: 5-int (uyt==uy0, flags=3), 6-int (flags=3), or 7-int (route[6] < 0 => -(flags+1))
    if len(route) in (5, 6, 7) and isinstance(route[4], int):
        gc_packed, ux0, uy0, ux1, uy1 = route[:5]
        uyt = uy0 if len(route) == 5 else route[5]
        fl = 3 if len(route) in (5, 6) else (-int(route[6]) - 1)
        g_idx = int(gc_packed) & 0xF
        cmask = int(gc_packed) >> 4
        x0, y0 = int(ux0) * unit, int(uy0) * unit
        x1, y1 = int(ux1) * unit, int(uy1) * unit
        y_t = int(uyt) * unit

        grp = groups[g_idx] if 0 <= g_idx < len(groups) else "mux"
        cones = [cid for i, cid in enumerate(cone_ids) if (cmask >> i) & 1]

        lo_x, hi_x = min(x0, x1), max(x0, x1)
        m2_boxes = [
            [lo_x - WIRE_HALF_WIDTH_NM, y_t - WIRE_HALF_WIDTH_NM, hi_x + WIRE_HALF_WIDTH_NM, y_t + WIRE_HALF_WIDTH_NM]
        ]
        m3_boxes = []
        v1_pts: list[tuple[int, int]] = []
        v2_pts: list[tuple[int, int]] = []

        if fl & 1:
            v1_pts.append((x0, y0))
        if fl & 2:
            v1_pts.append((x1, y1))

        if y0 != y_t:
            ylo, yhi = min(y0, y_t), max(y0, y_t)
            m3_boxes.append([x0 - WIRE_HALF_WIDTH_NM, ylo - WIRE_HALF_WIDTH_NM, x0 + WIRE_HALF_WIDTH_NM, yhi + WIRE_HALF_WIDTH_NM])
            if not (fl & 4):
                v2_pts.append((x0, y0))
            v2_pts.append((x0, y_t))
        elif fl & 4:
            v2_pts.append((x0, y_t))

        if y1 != y_t:
            ylo, yhi = min(y1, y_t), max(y1, y_t)
            m3_boxes.append([x1 - WIRE_HALF_WIDTH_NM, ylo - WIRE_HALF_WIDTH_NM, x1 + WIRE_HALF_WIDTH_NM, yhi + WIRE_HALF_WIDTH_NM])
            if not (fl & 8):
                v2_pts.append((x1, y1))
            v2_pts.append((x1, y_t))
        elif fl & 8:
            v2_pts.append((x1, y_t))

        v1_uniq = list(dict.fromkeys(v1_pts))
        v2_uniq = list(dict.fromkeys(v2_pts))
        v1_boxes = [[vx - VIA_HALF_SIZE_NM, vy - VIA_HALF_SIZE_NM, vx + VIA_HALF_SIZE_NM, vy + VIA_HALF_SIZE_NM] for vx, vy in v1_uniq]
        v2_boxes = [[vx - VIA_HALF_SIZE_NM, vy - VIA_HALF_SIZE_NM, vx + VIA_HALF_SIZE_NM, vy + VIA_HALF_SIZE_NM] for vx, vy in v2_uniq]
        wl_nm = max(160, abs(x1 - x0) + abs(y0 - y_t) + abs(y1 - y_t))
        return {
            "net": int(route_index),
            "group": grp,
            "cones": cones,
            "wirelength_um": round(wl_nm / 1000.0, 3),
            "via_count": len(v1_boxes) + len(v2_boxes),
            "met2_boxes": m2_boxes,
            "met3_boxes": m3_boxes,
            "via1_boxes": v1_boxes,
            "via2_boxes": v2_boxes,
        }

    nid, gc_packed, wl_um, via_cnt, m2_flat, m3_flat, v1_flat, v2_flat = route
    reconstruct_vias = False

    g_idx = int(gc_packed) & 0xF
    cmask = int(gc_packed) >> 4
    grp = groups[g_idx] if 0 <= g_idx < len(groups) else "control_mux"
    cones = [cid for i, cid in enumerate(cone_ids) if (cmask >> i) & 1]

    m2_segs_nm: list[tuple[int, int, int]] = []
    m2_boxes = []
    for i in range(0, len(m2_flat), 3):
        raw_a = int(m2_flat[i])
        b0 = int(m2_flat[i + 1]) * unit
        b1 = int(m2_flat[i + 2]) * unit
        lo, hi = min(b0, b1), max(b0, b1)
        if raw_a < 0:
            x = (-raw_a) * unit
            m2_boxes.append([x - WIRE_HALF_WIDTH_NM, lo - WIRE_HALF_WIDTH_NM, x + WIRE_HALF_WIDTH_NM, hi + WIRE_HALF_WIDTH_NM])
        else:
            y = raw_a * unit
            m2_segs_nm.append((y, lo, hi))
            m2_boxes.append([lo - WIRE_HALF_WIDTH_NM, y - WIRE_HALF_WIDTH_NM, hi + WIRE_HALF_WIDTH_NM, y + WIRE_HALF_WIDTH_NM])

    m3_segs_nm: list[tuple[int, int, int]] = []
    m3_boxes = []
    for i in range(0, len(m3_flat), 3):
        raw_a = int(m3_flat[i])
        b0 = int(m3_flat[i + 1]) * unit
        b1 = int(m3_flat[i + 2]) * unit
        lo, hi = min(b0, b1), max(b0, b1)
        if raw_a < 0:
            y = (-raw_a) * unit
            m3_boxes.append([lo - WIRE_HALF_WIDTH_NM, y - WIRE_HALF_WIDTH_NM, hi + WIRE_HALF_WIDTH_NM, y + WIRE_HALF_WIDTH_NM])
        else:
            x = raw_a * unit
            m3_segs_nm.append((x, lo, hi))
            m3_boxes.append([x - WIRE_HALF_WIDTH_NM, lo - WIRE_HALF_WIDTH_NM, x + WIRE_HALF_WIDTH_NM, hi + WIRE_HALF_WIDTH_NM])

    if reconstruct_vias:
        v1_r: list[tuple[int, int]] = []
        v2_r: list[tuple[int, int]] = []
        for y, lx, hx in m2_segs_nm:
            v1_r.append((lx, y))
            if hx != lx:
                v1_r.append((hx, y))
            for x, ly, hy in m3_segs_nm:
                if lx <= x <= hx and ly <= y <= hy:
                    v2_r.append((x, y))
        v1_boxes = [[vx - VIA_HALF_SIZE_NM, vy - VIA_HALF_SIZE_NM, vx + VIA_HALF_SIZE_NM, vy + VIA_HALF_SIZE_NM] for vx, vy in dict.fromkeys(v1_r)]
        v2_boxes = [[vx - VIA_HALF_SIZE_NM, vy - VIA_HALF_SIZE_NM, vx + VIA_HALF_SIZE_NM, vy + VIA_HALF_SIZE_NM] for vx, vy in dict.fromkeys(v2_r)]
    else:
        v1_boxes = []
        for i in range(0, len(v1_flat), 2):
            vx = int(v1_flat[i]) * unit
            vy = int(v1_flat[i + 1]) * unit
            v1_boxes.append([vx - VIA_HALF_SIZE_NM, vy - VIA_HALF_SIZE_NM, vx + VIA_HALF_SIZE_NM, vy + VIA_HALF_SIZE_NM])

        v2_boxes = []
        for i in range(0, len(v2_flat), 2):
            vx = int(v2_flat[i]) * unit
            vy = int(v2_flat[i + 1]) * unit
            v2_boxes.append([vx - VIA_HALF_SIZE_NM, vy - VIA_HALF_SIZE_NM, vx + VIA_HALF_SIZE_NM, vy + VIA_HALF_SIZE_NM])

    return {
        "net": int(nid),
        "group": grp,
        "cones": cones,
        "wirelength_um": float(wl_um),
        "via_count": int(via_cnt),
        "met2_boxes": m2_boxes,
        "met3_boxes": m3_boxes,
        "via1_boxes": v1_boxes,
        "via2_boxes": v2_boxes,
    }


def _build_power_rails(
    core_x0: int,
    core_y0: int,
    sites_per_row: int,
    n_rows: int,
) -> list[dict[str, Any]]:
    """Generate row VDD/VSS MET1 rail records + left/right vertical MET3 supply distribution rings."""
    core_x1 = core_x0 + sites_per_row * SITE_WIDTH_NM
    core_y1 = core_y0 + n_rows * ROW_HEIGHT_NM
    vss_lx = max(1240, core_x0 - 640)
    vdd_rx = core_x1 + 320
    cx_vss = vss_lx + 180
    cx_vdd = vdd_rx + 180
    rails: list[dict[str, Any]] = []

    for r in range(n_rows):
        yr = core_y0 + r * ROW_HEIGHT_NM
        rails.append(
            {
                "net": "VSS",
                "layer": "MET1",
                "row": r,
                "bbox": [vss_lx, yr + RAIL_SETBACK_NM, core_x1, yr + RAIL_HEIGHT_NM],
            }
        )
        rails.append(
            {
                "net": "VDD",
                "layer": "MET1",
                "row": r,
                "bbox": [core_x0, yr + ROW_HEIGHT_NM - RAIL_HEIGHT_NM, vdd_rx + 360, yr + ROW_HEIGHT_NM - RAIL_SETBACK_NM],
            }
        )

    # Vertical MET3 power ring trunks flanking the standard-cell row array
    rails.append({"net": "VSS", "layer": "MET3", "row": -1, "bbox": [vss_lx, core_y0, vss_lx + 360, core_y1]})
    rails.append({"net": "VDD", "layer": "MET3", "row": -1, "bbox": [vdd_rx, core_y0, vdd_rx + 360, core_y1]})

    # Per-row 3D power-via stitch stacks (MET3 <-> VIA2 <-> MET2 <-> VIA1 <-> MET1)
    for r in range(n_rows):
        yr = core_y0 + r * ROW_HEIGHT_NM
        cy_vss = yr + 260
        cy_vdd = yr + ROW_HEIGHT_NM - 260
        vss_tap_bx = [cx_vss - VIA_HALF_SIZE_NM, cy_vss - VIA_HALF_SIZE_NM, cx_vss + VIA_HALF_SIZE_NM, cy_vss + VIA_HALF_SIZE_NM]
        vdd_tap_bx = [cx_vdd - VIA_HALF_SIZE_NM, cy_vdd - VIA_HALF_SIZE_NM, cx_vdd + VIA_HALF_SIZE_NM, cy_vdd + VIA_HALF_SIZE_NM]
        for tap_ly in ("VIA1", "MET2", "VIA2"):
            rails.append({"net": "VSS", "layer": tap_ly, "row": r, "bbox": list(vss_tap_bx)})
            rails.append({"net": "VDD", "layer": tap_ly, "row": r, "bbox": list(vdd_tap_bx)})
    return rails


def place_and_route_cmos_die(
    netlist_json_path: str | Path,
    top_module: str,
    die_id: str,
    title: str,
    *,
    die_width_nm: int | None = None,
    die_height_nm: int | None = None,
    cone_rules: Sequence[tuple[str, str]] | dict[str, str] | None = None,
) -> dict[str, Any]:
    """Place, route, cone-trace, and run STA on a post-synthesis `cmos130` JSON netlist."""
    json_path = Path(netlist_json_path).resolve()
    if not json_path.is_file():
        raise FileNotFoundError(f"Synthesized netlist JSON not found: {json_path}")

    cells, pins, nets = _parse_yosys_netlist(json_path, top_module)
    cone_summaries = _assign_cones_and_groups(cells, pins, nets, cone_rules=cone_rules)

    cell_site_widths = [CELL_LIBRARY[c.cell_type].sites for c in cells]
    active_sites = sum(cell_site_widths)
    die_w, die_h, core_x0, core_y0, sites_per_row, n_rows = _choose_die_grid(
        cell_site_widths,
        die_width_nm,
        die_height_nm,
        pin_count=len(pins),
    )
    core_x1 = core_x0 + sites_per_row * SITE_WIDTH_NM
    core_y1 = core_y0 + n_rows * ROW_HEIGHT_NM

    _place_boundary_pins(pins, die_w, die_h)
    filler_spans = _place_cells_wirelength_aware(
        cells,
        pins,
        nets,
        core_x0=core_x0,
        core_y0=core_y0,
        sites_per_row=sites_per_row,
        n_rows=n_rows,
    )

    groups_sorted = sorted({c.group for c in cells} | {n.group for n in nets.values()})
    groups_index = {g: idx for idx, g in enumerate(groups_sorted)}
    cone_id_list = [cs["id"] for cs in cone_summaries]
    for n in nets.values():
        for cn in n.cones:
            if cn not in cone_id_list:
                cone_id_list.append(cn)
    cones_index = {cn: idx for idx, cn in enumerate(cone_id_list)}

    power_rails = _build_power_rails(core_x0, core_y0, sites_per_row, n_rows)
    routes, net_to_route_idx, net_wl_um, total_vias, total_wl_um = _route_manhattan_nets(
        cells,
        pins,
        nets,
        die_w=die_w,
        die_h=die_h,
        core_x0=core_x0,
        core_y0=core_y0,
        sites_per_row=sites_per_row,
        n_rows=n_rows,
        power_rails=power_rails,
        groups_index=groups_index,
        cones_index=cones_index,
    )

    # Run Static Timing Analysis with exact routed Manhattan wirelengths
    sta_cells = [
        StaCellNode(
            cell_id=c.cid,
            cell_type=c.cell_type,
            input_nets=dict(c.in_pins),
            output_net=next(iter(c.out_pins.values()), None),
        )
        for c in cells
    ]
    sta_nets = {
        nid: StaNetNode(
            net_id=nid,
            driver_cell_id=net.driver_cell[0] if net.driver_cell is not None else None,
            driver_input_pin=net.driver_io,
            sink_pins=list(net.cell_sinks),
            primary_output_sinks=list(net.io_sinks),
            wirelength_um=net_wl_um.get(nid, 0.0),
        )
        for nid, net in nets.items()
    }
    sta_full = run_sta(sta_cells, sta_nets)

    # Attach worst slack (ps) to each cone summary
    slack_map: dict[str, float] = sta_full["cell_slack_ps"]
    for cs in cone_summaries:
        cid_name = cs["id"]
        slacks = [slack_map[c.cid] for c in cells if cid_name in c.cones and c.cid in slack_map]
        cs["min_slack_ps"] = round(min(slacks), 2) if slacks else 0.0

    # Gather statistics & per-used-cell-type macro definitions
    filler_cell_count = sum(int(sp["sites"]) for sp in filler_spans)
    cell_counts: dict[str, int] = {}
    pmos_total = 0
    nmos_total = 0
    mosfet_total = 0
    active_area_nm2 = 0
    dff_count = 0
    tie_count = 0

    for c in cells:
        cell_counts[c.cell_type] = cell_counts.get(c.cell_type, 0) + 1
        m = CELL_LIBRARY[c.cell_type]
        pmos_total += m.pmos_count
        nmos_total += m.nmos_count
        mosfet_total += m.mosfet_count
        active_area_nm2 += m.area_nm2
        if m.is_sequential:
            dff_count += 1
        if m.is_tie:
            tie_count += 1
    if filler_cell_count > 0:
        cell_counts["FILL_X1"] = filler_cell_count

    used_macro_names = sorted(cell_counts.keys())
    cell_macros = {mname: CELL_LIBRARY[mname].to_json_macro() for mname in used_macro_names}

    multipin_net_count = sum(
        1
        for n in nets.values()
        if (1 if (n.driver_cell is not None or n.driver_io is not None) else 0)
        + len(n.cell_sinks)
        + len(n.io_sinks)
        >= 2
    )

    total_row_sites = n_rows * sites_per_row
    die_area_nm2 = die_w * die_h
    core_area_nm2 = (core_x1 - core_x0) * (core_y1 - core_y0)

    # Compact instance serialization (keeps full readable keys; uses concise cone list on ultra-dense dies)
    dense_instances = len(cells) > 1400
    instances_json: list[dict[str, Any]] = []
    for c in cells:
        c_cones = c.cones[:1] if (dense_instances and len(c.cones) > 1) else c.cones
        inst_id: int | str = int(c.cid) if c.cid.isdigit() else c.cid
        instances_json.append(
            {
                "id": inst_id,
                "cell": c.cell_type,
                "x": c.x_nm,
                "y": c.y_nm,
                "group": c.group,
                "cones": c_cones,
                "nets": {**c.in_pins, **c.out_pins},
            }
        )

    pins_json = [
        {
            "name": p.name,
            "direction": p.direction,
            "net": p.net_id,
            "side": p.side,
            "layer": p.layer,
            "x": p.x_nm,
            "y": p.y_nm,
            "bbox": p.bbox,
        }
        for p in pins
    ]

    crit_cell_ids = [
        int(cid) if str(cid).isdigit() else cid for cid in sta_full["critical_cell_ids"]
    ]
    crit_route_indices = [
        net_to_route_idx[nid] for nid in sta_full["critical_net_ids"] if nid in net_to_route_idx
    ]
    critical_path = {
        "critical_path_ps": sta_full["critical_path_ps"],
        "effective_period_ps": sta_full["effective_period_ps"],
        "setup_margin_ps": sta_full["setup_margin_ps"],
        "fmax_mhz": sta_full["fmax_mhz"],
        "estimated_energy_pj": sta_full["estimated_energy_pj"],
        "endpoint": sta_full["endpoint"],
        "endpoint_is_register": sta_full["endpoint_is_register"],
        "logic_depth": sta_full["logic_depth"],
        "critical_cell_ids": crit_cell_ids,
        "critical_net_ids": sta_full["critical_net_ids"],
        "critical_route_indices": crit_route_indices,
    }

    stats = {
        "active_cell_count": len(cells),
        "filler_cell_count": filler_cell_count,
        "total_placed_cells": len(cells) + filler_cell_count,
        "dff_count": dff_count,
        "comb_cell_count": len(cells) - dff_count - tie_count,
        "tie_cell_count": tie_count,
        "cell_counts": dict(sorted(cell_counts.items())),
        "pmos_count": pmos_total,
        "nmos_count": nmos_total,
        "transistor_count": mosfet_total,
        "active_sites": active_sites,
        "total_row_sites": total_row_sites,
        "row_utilization_pct": round(100.0 * active_sites / float(max(1, total_row_sites)), 2),
        "die_utilization_pct": round(100.0 * active_area_nm2 / float(max(1, die_area_nm2)), 2),
        "active_cell_area_um2": round(active_area_nm2 / 1_000_000.0, 4),
        "core_area_um2": round(core_area_nm2 / 1_000_000.0, 4),
        "die_area_um2": round(die_area_nm2 / 1_000_000.0, 4),
        "io_pin_count": len(pins),
        "net_count": len(nets),
        "multipin_net_count": multipin_net_count,
        "routed_net_count": len(routes),
        "unrouted_multipin_net_count": max(0, multipin_net_count - len(routes)),
        "total_wirelength_um": total_wl_um,
        "total_via_count": total_vias,
        "critical_path_ps": sta_full["critical_path_ps"],
        "fmax_mhz": sta_full["fmax_mhz"],
        "estimated_energy_pj": sta_full["estimated_energy_pj"],
    }

    return {
        "schema": DIE_LAYOUT_SCHEMA,
        "die_id": die_id,
        "title": title,
        "top_module": top_module,
        "die_width_nm": die_w,
        "die_height_nm": die_h,
        "row_height_nm": ROW_HEIGHT_NM,
        "site_width_nm": SITE_WIDTH_NM,
        "core_bbox_nm": [core_x0, core_y0, core_x1, core_y1],
        "n_rows": n_rows,
        "sites_per_row": sites_per_row,
        "gds_layers": {k: list(v) for k, v in GDS_LAYERS.items()},
        "groups": groups_sorted,
        "cone_ids": cone_id_list,
        "route_unit_nm": ROUTE_UNIT_NM,
        "route_fields": [
            "net",
            "group_idx",
            "cone_mask",
            "wirelength_um",
            "via_count",
            "met2_y_x0_x1",
            "met3_x_y0_y1",
            "via1_x_y",
            "via2_x_y",
        ],
        "stats": stats,
        "cell_macros": cell_macros,
        "instances": instances_json,
        "filler_spans": filler_spans,
        "power_rails": power_rails,
        "pins": pins_json,
        "routes": routes,
        "cones": cone_summaries,
        "critical_path": critical_path,
    }
