"""Independent Binary `GDSII` & Physical CMOS Wafer Design-Rule Checker (`asic/drc.py`).

Parses `gds_bytes` independently from raw bytes and mechanically verifies:
  1. Exact IEEE/Calma `REAL8` `UNITS` (`1e-3` user unit, `1e-9` meter database unit)
  2. `0` undefined `SREF` structure references
  3. `0` active/filler standard-cell bounding-box overlaps across all rows (2D AABB sweep)
  4. `100%` cells & routed metal rectangles strictly inside `(0, 0, die_width_nm, die_height_nm)`
  5. `100%` row site rail coverage (`0` gaps in `VDD`/`VSS` `MET1` & `NWELL` continuity)
  6. `0` unrouted multi-pin nets
"""

from __future__ import annotations

from typing import Any

from .cell_geometries import (
    CELL_LIBRARY,
    GDS_LAYERS,
    RAIL_HEIGHT_NM,
    RAIL_SETBACK_NM,
    ROW_HEIGHT_NM,
    SITE_WIDTH_NM,
    audit_cmos_cell_switch_level,
)
from .gdsii import GDS_DBU_METERS, GDS_USER_UNIT, parse_gdsii_structures
from .place_route import expand_route_record
from .gate_dag import _gate_dag_error


def _rect_union_area_2d(rects: list[list[int]]) -> int:
    """Exact 2D scanline union area of axis-aligned `[x0, y0, x1, y1]` integer rectangles."""
    clean_r: list[tuple[int, int, int, int]] = []
    xs_set: set[int] = set()
    for r in rects:
        if len(r) == 4:
            x0, y0, x1, y1 = int(r[0]), int(r[1]), int(r[2]), int(r[3])
            if x0 < x1 and y0 < y1:
                clean_r.append((x0, y0, x1, y1))
                xs_set.add(x0)
                xs_set.add(x1)
    if not clean_r:
        return 0
    xs = sorted(xs_set)
    area = 0
    for i in range(len(xs) - 1):
        xa, xb = xs[i], xs[i + 1]
        ys = sorted((y0, y1) for x0, y0, x1, y1 in clean_r if x0 <= xa and x1 >= xb)
        cy0 = cy1 = -(10**18)
        h_cov = 0
        for y0, y1 in ys:
            if y0 > cy1:
                if cy1 > cy0:
                    h_cov += cy1 - cy0
                cy0, cy1 = y0, y1
            elif y1 > cy1:
                cy1 = y1
        if cy1 > cy0:
            h_cov += cy1 - cy0
        area += (xb - xa) * h_cov
    return area


def _audit_active_cmos_macro_feol(
    sname: str,
    poly_by_layer: dict[str, list[list[int]]],
    *,
    row_h: int = ROW_HEIGHT_NM,
    rail_h: int = RAIL_HEIGHT_NM,
) -> list[str]:
    """Verify 2D-polygon MOSFET channels (`>=50 nm` gate endcaps), LICON->MET1/FEOL landings, and full switch-level truth table."""
    mac = CELL_LIBRARY.get(sname)
    if mac is None:
        return []
    return audit_cmos_cell_switch_level(
        sname,
        poly_by_layer,
        {pname: (ps.x_nm, ps.y_nm) for pname, ps in mac.pins.items()},
        mac.pmos_count,
        mac.nmos_count,
        row_h=row_h,
        rail_h=rail_h,
    )


def _macro_dimensions_from_gds(struct_data: dict[str, Any], *, is_filler: bool = False) -> tuple[int, int, bool]:
    """Extract `(width_nm, height_nm, has_continuous_rails_and_feol)` from a parsed GDS macro."""
    pr_layer, pr_dt = GDS_LAYERS["PRBOUNDARY"]
    nwell_l, nwell_dt = GDS_LAYERS["NWELL"]
    m1_l, m1_dt = GDS_LAYERS["MET1"]
    diff_l, diff_dt = GDS_LAYERS["DIFF"]
    poly_l, poly_dt = GDS_LAYERS["POLY"]
    licon_l, licon_dt = GDS_LAYERS["LICON"]

    pr_boxes = [
        b["bbox"]
        for b in struct_data["boundaries"]
        if b["layer"] == pr_layer and b["datatype"] == pr_dt
    ]
    if pr_boxes:
        x0, y0, x1, y1 = pr_boxes[0]
    else:
        all_b = [b["bbox"] for b in struct_data["boundaries"]]
        x0 = min((b[0] for b in all_b), default=0)
        y0 = min((b[1] for b in all_b), default=0)
        x1 = max((b[2] for b in all_b), default=0)
        y1 = max((b[3] for b in all_b), default=0)
    w = x1 - x0
    h = y1 - y0

    has_nwell = any(
        b["layer"] == nwell_l
        and b["datatype"] == nwell_dt
        and b["bbox"][0] <= 0
        and b["bbox"][2] >= w
        for b in struct_data["boundaries"]
    )
    has_vss = any(
        b["layer"] == m1_l
        and b["datatype"] == m1_dt
        and b["bbox"][0] <= 0
        and b["bbox"][2] >= w
        and b["bbox"][1] <= RAIL_SETBACK_NM
        and b["bbox"][3] >= RAIL_HEIGHT_NM
        for b in struct_data["boundaries"]
    )
    has_vdd = any(
        b["layer"] == m1_l
        and b["datatype"] == m1_dt
        and b["bbox"][0] <= 0
        and b["bbox"][2] >= w
        and b["bbox"][1] <= h - RAIL_HEIGHT_NM
        and b["bbox"][3] >= h - RAIL_SETBACK_NM
        for b in struct_data["boundaries"]
    )
    has_feol = is_filler or (
        any(b["layer"] == diff_l and b["datatype"] == diff_dt for b in struct_data["boundaries"])
        and any(b["layer"] == poly_l and b["datatype"] == poly_dt for b in struct_data["boundaries"])
        and any(b["layer"] == licon_l and b["datatype"] == licon_dt for b in struct_data["boundaries"])
    )
    return w, h, (has_nwell and has_vss and has_vdd and has_feol)


class _BoxGrid:
    """Sparse, inclusive 2-D bins in nanometres. Only the final box test decides contact."""

    def __init__(self, boxes: list, *, vertical: bool = False) -> None:
        self.dx, self.dy = (200, 2000) if vertical else (2000, 200)
        self.bins: dict[tuple[int, int], list[int]] = {}
        self.large: list[int] = []
        self.size = len(boxes)
        for j, box in enumerate(boxes):
            x0, y0, x1, y1 = box[:4]
            left, right = x0 // self.dx, x1 // self.dx
            bottom, top = y0 // self.dy, y1 // self.dy
            # A malformed or unusually large die must not allocate a grid of its entire extent.
            if (right - left + 1) * (top - bottom + 1) > 4096:
                self.large.append(j)
                continue
            for x in range(left, right + 1):
                for y in range(bottom, top + 1):
                    self.bins.setdefault((x, y), []).append(j)

    def candidates(self, x0: int, y0: int, x1: int, y1: int) -> set[int] | range:
        left, right = x0 // self.dx, x1 // self.dx
        bottom, top = y0 // self.dy, y1 // self.dy
        if (right - left + 1) * (top - bottom + 1) > 4096:
            return range(self.size)
        found = set(self.large)
        for x in range(left, right + 1):
            for y in range(bottom, top + 1):
                found.update(self.bins.get((x, y), ()))
        return found


def _sweep_gds_touch_pairs(
    boxes_a: list[list[int]],
    boxes_b: list[list[int]],
    same_list: bool = False,
    min_overlap_2d: bool = False,
    exclude_corner_point: bool = False,
) -> list[tuple[int, int]]:
    """Keep edge contacts, point contacts and positive-area landings distinct."""
    if not boxes_a or not boxes_b:
        return []
    # Rotate the bins for predominantly vertical wires (e.g. MET3).
    sample = boxes_b[:128]
    vertical = sum(b[3] - b[1] for b in sample) > sum(b[2] - b[0] for b in sample)
    grid = _BoxGrid(boxes_b, vertical=vertical)
    pairs: list[tuple[int, int]] = []
    for i, (ax0, ay0, ax1, ay1) in enumerate(boxes_a):
        for j in grid.candidates(ax0, ay0, ax1, ay1):
            if same_list and j <= i:
                continue
            bx0, by0, bx1, by1 = boxes_b[j]
            if min_overlap_2d:
                if ax0 >= bx1 or ax1 <= bx0 or ay0 >= by1 or ay1 <= by0:
                    continue
            elif ax0 > bx1 or ax1 < bx0 or ay0 > by1 or ay1 < by0:
                continue
            elif exclude_corner_point and (ax1 == bx0 or ax0 == bx1) and (ay1 == by0 or ay0 == by1):
                continue
            pairs.append((i, j))
    return pairs


def _sweep_2d_aabb_overlaps(
    boxes: list[tuple[int, int, int, int, str]],
    *,
    ignore_same_tag: bool = False,
    include_touching: bool = False,
) -> list[dict[str, Any]]:
    """Report the first 32 overlaps in the original left-to-right order."""
    overlaps: list[dict[str, Any]] = []
    ordered = sorted(boxes, key=lambda b: b[:4])
    grid = _BoxGrid(ordered)
    for i, (cx0, cy0, cx1, cy1, ctag) in enumerate(ordered):
        for j in sorted(grid.candidates(cx0, cy0, cx1, cy1)):
            if j >= i:
                break
            ax0, ay0, ax1, ay1, atag = ordered[j]
            if ignore_same_tag and atag == ctag:
                continue
            hit = (
                (cx0 <= ax1 and cx1 >= ax0 and cy0 <= ay1 and cy1 >= ay0)
                if include_touching
                else (cx0 < ax1 and cx1 > ax0 and cy0 < ay1 and cy1 > ay0)
            )
            if hit:
                overlaps.append(
                    {
                        "cell_a": atag,
                        "bbox_a": [ax0, ay0, ax1, ay1],
                        "cell_b": ctag,
                        "bbox_b": [cx0, cy0, cx1, cy1],
                    }
                )
                if len(overlaps) >= 32:
                    return overlaps
    return overlaps


def verify_die_drc(die_layout: dict[str, Any], gds_bytes: bytes) -> dict[str, Any]:
    """Independently parse `gds_bytes` and verify physical CMOS die DRC & netlist completeness."""
    parsed = parse_gdsii_structures(gds_bytes)
    structures = parsed["structures"]
    violations: list[str] = []

    # 1. Exact REAL8 UNITS check (1e-3 user unit, 1e-9 m database unit)
    units_ok = (
        abs(parsed["user_unit"] - GDS_USER_UNIT) <= 1e-12
        and abs(parsed["dbu_meters"] - GDS_DBU_METERS) <= 1e-18
    )
    if not units_ok:
        violations.append(
            f"UNITS mismatch: got ({parsed['user_unit']}, {parsed['dbu_meters']}), "
            f"expected ({GDS_USER_UNIT}, {GDS_DBU_METERS})"
        )

    # 2. Undefined SREF check across all structures
    undefined_srefs: list[str] = []
    for st_name, st in structures.items():
        for sr in st["srefs"]:
            if sr["sname"] not in structures:
                undefined_srefs.append(f"{st_name}->{sr['sname']}")
    if undefined_srefs:
        violations.append(f"Undefined GDSII SREF targets ({len(undefined_srefs)}): {undefined_srefs[:5]}")

    # Locate top die structure deterministically (never misidentifying an unreferenced cell macro)
    top_candidates = parsed["top_structures"]
    if not top_candidates:
        raise ValueError("GDSII stream contains no top-level die structure")

    die_w = int(die_layout["die_width_nm"])
    die_h = int(die_layout["die_height_nm"])
    expected_base = str(die_layout.get("die_id") or die_layout.get("top_module") or "")
    top_name: str | None = None
    for cand_name in (f"{expected_base}_top", expected_base):
        if cand_name and cand_name in structures and cand_name in top_candidates:
            top_name = cand_name
            break
    if top_name is None:
        pr_l_chk, pr_dt_chk = GDS_LAYERS["PRBOUNDARY"]
        for cand_name in top_candidates:
            if any(
                b["layer"] == pr_l_chk
                and b["datatype"] == pr_dt_chk
                and b["bbox"] == [0, 0, die_w, die_h]
                for b in structures[cand_name]["boundaries"]
            ):
                top_name = cand_name
                break
    if top_name is None:
        top_name = top_candidates[-1]
    top_st = structures[top_name]
    site_w = int(die_layout.get("site_width_nm", SITE_WIDTH_NM))
    row_h = int(die_layout.get("row_height_nm", ROW_HEIGHT_NM))
    n_rows = int(die_layout["n_rows"])
    sites_per_row = int(die_layout["sites_per_row"])
    core_x0, core_y0, core_x1, core_y1 = (int(v) for v in die_layout["core_bbox_nm"])

    # Verify closed BOUNDARY polygons and top PRBOUNDARY
    unclosed_polygons = sum(
        1 for st in structures.values() for b in st["boundaries"] if not b["closed"]
    )
    if unclosed_polygons > 0:
        violations.append(f"Found {unclosed_polygons} unclosed GDSII BOUNDARY polygons")

    pr_l, pr_dt = GDS_LAYERS["PRBOUNDARY"]
    top_pr = [
        b["bbox"]
        for b in top_st["boundaries"]
        if b["layer"] == pr_l and b["datatype"] == pr_dt
    ]
    prboundary_ok = bool(top_pr) and top_pr[0] == [0, 0, die_w, die_h]
    if not prboundary_ok:
        violations.append(f"Top PRBOUNDARY {top_pr[:1]} does not match [0, 0, {die_w}, {die_h}]")

    # Extract macro dimensions & rail continuity directly from parsed GDS structures
    macro_dims: dict[str, tuple[int, int, bool]] = {}
    for sname, st in structures.items():
        if sname != top_name:
            macro_dims[sname] = _macro_dimensions_from_gds(st, is_filler=(sname == "FILL_X1"))

    # 3 & 4. Check BOTH parsed GDS SREF placements AND die_layout instances for bounds + overlaps
    gds_boxes: list[tuple[int, int, int, int, str]] = []
    oob_cells: list[str] = []
    bad_rail_macros: list[str] = []

    for idx, sr in enumerate(top_st["srefs"]):
        sname = sr["sname"]
        if sname not in macro_dims:
            continue
        mw, mh, rails_ok = macro_dims[sname]
        if not rails_ok:
            bad_rail_macros.append(sname)
        x0 = int(sr["x"])
        y0 = int(sr["y"])
        x1 = x0 + mw
        y1 = y0 + mh
        tag = f"gds_sref_{idx}:{sname}@({x0},{y0})"
        gds_boxes.append((x0, y0, x1, y1, tag))
        if x0 < 0 or y0 < 0 or x1 > die_w or y1 > die_h:
            oob_cells.append(tag)

    # Also check die_layout["instances"] + die_layout["filler_spans"] directly so layout-level
    # mutations are caught even if tested against pre-serialized gds_bytes
    layout_macros: dict[str, dict[str, Any]] = die_layout.get("cell_macros", {})
    layout_boxes: list[tuple[int, int, int, int, str]] = []
    for inst in die_layout.get("instances", ()):
        cname = str(inst["cell"])
        minfo = layout_macros.get(cname, {})
        mw = int(minfo.get("width_nm", site_w))
        mh = int(minfo.get("height_nm", row_h))
        x0 = int(inst["x"])
        y0 = int(inst["y"])
        x1 = x0 + mw
        y1 = y0 + mh
        tag = f"layout_{inst.get('id', cname)}:{cname}@({x0},{y0})"
        layout_boxes.append((x0, y0, x1, y1, tag))
        if x0 < 0 or y0 < 0 or x1 > die_w or y1 > die_h:
            oob_cells.append(tag)

    for sp in die_layout.get("filler_spans", ()):
        x0 = int(sp["x"])
        y0 = int(sp["y"])
        x1 = x0 + int(sp["sites"]) * site_w
        y1 = y0 + row_h
        tag = f"filler_r{sp['row']}_s{sp['site']}"
        layout_boxes.append((x0, y0, x1, y1, tag))
        if x0 < 0 or y0 < 0 or x1 > die_w or y1 > die_h:
            oob_cells.append(tag)

    if bad_rail_macros:
        uniq_bad = sorted(set(bad_rail_macros))
        violations.append(f"Standard-cell macros missing continuous NWELL/VDD/VSS rails: {uniq_bad}")

    # Transistor-level FEOL-to-MET1 LVS & cell_macros 2D polygon union parity across all placed active macros
    placed_active_macros = sorted(
        {
            str(sr["sname"])
            for sr in top_st["srefs"]
            if str(sr["sname"]) in structures and str(sr["sname"]) != "FILL_X1"
        }
        | {
            str(inst["cell"])
            for inst in die_layout.get("instances", ())
            if isinstance(inst, dict) and str(inst.get("cell", "")) not in ("", "FILL_X1")
        }
    )
    feol_macro_errors: list[str] = []
    if "FILL_X1" in structures:
        placed_active_macros.append("FILL_X1")
    for sname_feol in placed_active_macros:
        st_feol = structures.get(sname_feol)
        if st_feol is not None:
            gds_poly_by_ly: dict[str, list[list[int]]] = {
                ln_k: [
                    [int(b["bbox"][0]), int(b["bbox"][1]), int(b["bbox"][2]), int(b["bbox"][3])]
                    for b in st_feol["boundaries"]
                    if (int(b["layer"]), int(b["datatype"])) == lp_v
                ]
                for ln_k, lp_v in GDS_LAYERS.items()
            }
            feol_macro_errors.extend(_audit_active_cmos_macro_feol(sname_feol, gds_poly_by_ly, row_h=row_h))
            cm_entry = layout_macros.get(sname_feol) if isinstance(layout_macros, dict) else None
            if isinstance(cm_entry, dict) and isinstance(cm_entry.get("polygons"), dict):
                cm_polys = cm_entry["polygons"]
                json_poly_by_ly = {
                    ln_k: [
                        [int(r[0]), int(r[1]), int(r[2]), int(r[3])]
                        for r in (cm_polys.get(ln_k) or ())
                        if isinstance(r, (list, tuple)) and len(r) == 4
                    ]
                    for ln_k in GDS_LAYERS
                }
                feol_macro_errors.extend(
                    f"cell_macros.{err_s}"
                    for err_s in _audit_active_cmos_macro_feol(sname_feol, json_poly_by_ly, row_h=row_h)
                )
                if sname_feol == "FILL_X1":
                    continue
                for chk_ly in ("NWELL", "DIFF", "PSDM", "NSDM", "POLY", "LICON", "MET1", "PRBOUNDARY"):
                    if chk_ly in cm_polys or chk_ly in ("NWELL", "DIFF", "POLY", "LICON", "MET1", "PRBOUNDARY"):
                        a_gds = _rect_union_area_2d(gds_poly_by_ly.get(chk_ly, []))
                        a_jsn = _rect_union_area_2d(json_poly_by_ly.get(chk_ly, []))
                        if (a_gds <= 0 or a_gds != a_jsn
                                or a_gds != _rect_union_area_2d(gds_poly_by_ly[chk_ly] + json_poly_by_ly[chk_ly])):
                            feol_macro_errors.append(f"{sname_feol}:{chk_ly}_area_mismatch(gds={a_gds},json={a_jsn})")
    if feol_macro_errors:
        violations.append(
            f"Physical CMOS transistor/LICON/MET1 macro LVS violations ({len(feol_macro_errors)}): {feol_macro_errors[:5]}"
        )

    oob_uniq = list(dict.fromkeys(oob_cells))
    if oob_uniq:
        violations.append(
            f"Out-of-bounds cells outside (0, 0, {die_w}, {die_h}) ({len(oob_uniq)}): {oob_uniq[:5]}"
        )

    gds_overlaps = _sweep_2d_aabb_overlaps(gds_boxes)
    layout_overlaps = _sweep_2d_aabb_overlaps(layout_boxes)
    all_overlaps = gds_overlaps if gds_overlaps else layout_overlaps
    if all_overlaps:
        violations.append(
            f"Cell bounding-box overlaps detected ({len(all_overlaps)}): {all_overlaps[0]}"
        )

    # Check GDS SREF count matches layout active + filler cells
    expected_sref_count = len(die_layout.get("instances", ())) + sum(
        int(sp["sites"]) for sp in die_layout.get("filler_spans", ())
    )
    if len(top_st["srefs"]) != expected_sref_count:
        violations.append(
            f"GDSII SREF count ({len(top_st['srefs'])}) != layout cell count ({expected_sref_count})"
        )

    # 5. Verify 100% row site rail coverage across all `n_rows x sites_per_row` sites from GDS SREFs
    row_site_grid: list[list[int]] = [[0] * sites_per_row for _ in range(n_rows)]
    for x0, y0, x1, y1, _ in gds_boxes:
        if (y0 - core_y0) % row_h != 0 or (y1 - y0) != row_h:
            continue
        r = (y0 - core_y0) // row_h
        if not (0 <= r < n_rows):
            continue
        if (x0 - core_x0) % site_w != 0 or (x1 - x0) % site_w != 0:
            continue
        s_start = (x0 - core_x0) // site_w
        s_end = (x1 - core_x0) // site_w
        for s in range(max(0, s_start), min(sites_per_row, s_end)):
            row_site_grid[r][s] += 1

    rail_gaps: list[tuple[int, int]] = []
    for r in range(n_rows):
        for s in range(sites_per_row):
            if row_site_grid[r][s] != 1:
                rail_gaps.append((r, s))

    total_sites = max(1, n_rows * sites_per_row)
    covered_sites = sum(
        1 for r in range(n_rows) for s in range(sites_per_row) if row_site_grid[r][s] == 1
    )
    rail_coverage_pct = round(100.0 * covered_sites / float(total_sites), 2)
    if rail_gaps or core_x0 < 0 or core_y0 < 0 or core_x1 > die_w or core_y1 > die_h:
        violations.append(
            f"Row rail continuity gaps detected ({len(rail_gaps)} sites uncovered/duplicated; "
            f"coverage={rail_coverage_pct}%)"
        )

    # 6. Verify 0 unrouted multi-pin nets and 100% routed metal inside die boundary
    stats = die_layout.get("stats", {})
    multipin_expected = int(stats.get("multipin_net_count", len(die_layout.get("routes", ()))))
    routes = die_layout.get("routes", ())
    unrouted_nets: list[int] = []
    if len(routes) < multipin_expected:
        unrouted_nets.extend(range(multipin_expected - len(routes)))

    rail_boxes_m1: list[tuple[int, int, int, int]] = [
        (int(pr["bbox"][0]), int(pr["bbox"][1]), int(pr["bbox"][2]), int(pr["bbox"][3]))
        for pr in die_layout.get("power_rails", ())
        if str(pr.get("layer")) == "MET1" and len(pr.get("bbox", ())) == 4
    ]
    m1_pwr_tagged = [
        (int(pr["bbox"][0]), int(pr["bbox"][1]), int(pr["bbox"][2]), int(pr["bbox"][3]), f"pwr:{str(pr.get('net', idx_pr)).strip().upper()}")
        for idx_pr, pr in enumerate(die_layout.get("power_rails", ()))
        if str(pr.get("layer")) == "MET1" and len(pr.get("bbox", ())) == 4
    ]
    m1_pwr_shorts = _sweep_2d_aabb_overlaps(m1_pwr_tagged, ignore_same_tag=True, include_touching=True)
    if m1_pwr_shorts:
        violations.append(f"MET1 VDD-to-VSS power rail touching/overlap shorts detected ({len(m1_pwr_shorts)}): {m1_pwr_shorts[0]}")
    via1_rail_shorts: list[tuple[int, list[int]]] = []
    disconnected_routes: list[int] = []
    unlanded_via1_routes: list[int] = []

    # Whole-wafer inter-net short-circuit sweep lists: (x0, y0, x1, y1, owner_tag)
    m2_plane_boxes: list[tuple[int, int, int, int, str]] = []
    m3_plane_boxes: list[tuple[int, int, int, int, str]] = []

    for idx_pr, pr in enumerate(die_layout.get("power_rails", ())):
        if str(pr.get("layer")) == "MET3" and len(pr.get("bbox", ())) == 4:
            bx = pr["bbox"]
            m3_plane_boxes.append((int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3]), f"pwr:{str(pr.get('net', idx_pr)).strip().upper()}"))
        elif str(pr.get("layer")) == "MET2" and len(pr.get("bbox", ())) == 4:
            bx = pr["bbox"]
            m2_plane_boxes.append((int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3]), f"pwr:{str(pr.get('net', idx_pr)).strip().upper()}"))

    for p in die_layout.get("pins", ()):
        bx = p.get("bbox", [0, 0, 0, 0])
        ptag = f"net:{p.get('net')}"
        if str(p.get("layer")) == "MET2":
            m2_plane_boxes.append((int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3]), ptag))
        elif str(p.get("layer")) == "MET3":
            m3_plane_boxes.append((int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3]), ptag))

    def _boxes_touch(a: list[int], b: list[int]) -> bool:
        return max(a[0], b[0]) <= min(a[2], b[2]) and max(a[1], b[1]) <= min(a[3], b[3])

    for r_idx, raw_r in enumerate(routes):
        dec = expand_route_record(raw_r, die_layout, route_index=r_idx)
        m2_b = dec["met2_boxes"]
        m3_b = dec["met3_boxes"]
        v1_b = dec["via1_boxes"]
        v2_b = dec["via2_boxes"]
        ntag = f"net:{dec['net']}"
        if dec["wirelength_um"] <= 0.0 or (not m2_b and not m3_b):
            unrouted_nets.append(dec["net"])
            continue

        for b in m2_b:
            m2_plane_boxes.append((int(b[0]), int(b[1]), int(b[2]), int(b[3]), ntag))
        for b in v1_b:
            m2_plane_boxes.append((int(b[0]), int(b[1]), int(b[2]), int(b[3]), ntag))
        for b in v2_b:
            m2_plane_boxes.append((int(b[0]), int(b[1]), int(b[2]), int(b[3]), ntag))
            m3_plane_boxes.append((int(b[0]), int(b[1]), int(b[2]), int(b[3]), ntag))
        for b in m3_b:
            m3_plane_boxes.append((int(b[0]), int(b[1]), int(b[2]), int(b[3]), ntag))

        # Check signal VIA1 pillars never short onto MET1 VDD/VSS power rails, and ALWAYS land on an own-net MET2 polygon
        for vb in v1_b:
            for rx0, ry0, rx1, ry1 in rail_boxes_m1:
                if max(vb[0], rx0) < min(vb[2], rx1) and max(vb[1], ry0) < min(vb[3], ry1):
                    via1_rail_shorts.append((dec["net"], vb))
                    break
            if not any(_boxes_touch(vb, mb) for mb in m2_b):
                unlanded_via1_routes.append(dec["net"])

        # Strict 3D physical layer-stack connectivity:
        # VIA1 ONLY connects to MET2 (NEVER directly to VIA2 without an intervening MET2 polygon!),
        # and VIA2 ONLY connects MET2 <-> MET3!
        n_m2 = len(m2_b)
        n_m3 = len(m3_b)
        n_v1 = len(v1_b)
        n_v2 = len(v2_b)
        tot_nodes = n_m2 + n_m3 + n_v1 + n_v2
        if tot_nodes >= 2:
            parent = list(range(tot_nodes))

            def _find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def _union(a: int, b: int) -> None:
                ra, rb = _find(a), _find(b)
                if ra != rb:
                    parent[rb] = ra

            for i in range(n_m2):
                for j in range(i + 1, n_m2):
                    if _boxes_touch(m2_b[i], m2_b[j]):
                        _union(i, j)
            off_m3 = n_m2
            for i in range(n_m3):
                for j in range(i + 1, n_m3):
                    if _boxes_touch(m3_b[i], m3_b[j]):
                        _union(off_m3 + i, off_m3 + j)
            off_v1 = off_m3 + n_m3
            off_v2 = off_v1 + n_v1
            for vi in range(n_v1):
                for mi in range(n_m2):
                    if _boxes_touch(v1_b[vi], m2_b[mi]):
                        _union(off_v1 + vi, mi)
            for v2i in range(n_v2):
                for mi in range(n_m2):
                    if _boxes_touch(v2_b[v2i], m2_b[mi]):
                        _union(off_v2 + v2i, mi)
                for m3i in range(n_m3):
                    if _boxes_touch(v2_b[v2i], m3_b[m3i]):
                        _union(off_v2 + v2i, off_m3 + m3i)

            roots = {_find(k) for k in range(tot_nodes)}
            if len(roots) > 1:
                disconnected_routes.append(dec["net"])

    # Sweep whole wafer for inter-net shorts (only pairs with distinct net owner tags, including 0-nm touches!)
    inter_net_m2_shorts = _sweep_2d_aabb_overlaps(m2_plane_boxes, ignore_same_tag=True, include_touching=True)
    inter_net_m3_shorts = _sweep_2d_aabb_overlaps(m3_plane_boxes, ignore_same_tag=True, include_touching=True)

    if via1_rail_shorts:
        violations.append(
            f"Signal VIA1-to-VDD/VSS power rail shorts detected ({len(via1_rail_shorts)}): {via1_rail_shorts[:4]}"
        )
    if unlanded_via1_routes:
        violations.append(
            f"Unlanded VIA1 missing MET2 landing pad detected ({len(unlanded_via1_routes)}): {unlanded_via1_routes[:6]}"
        )
    if disconnected_routes:
        violations.append(
            f"Disconnected 3D route graphs detected ({len(disconnected_routes)}): {disconnected_routes[:6]}"
        )
    if inter_net_m2_shorts:
        violations.append(
            f"Inter-net MET2/VIA1/VIA2 shorts detected ({len(inter_net_m2_shorts)}): {inter_net_m2_shorts[:4]}"
        )
    if inter_net_m3_shorts:
        violations.append(
            f"Inter-net MET3/VIA2 shorts detected ({len(inter_net_m3_shorts)}): {inter_net_m3_shorts[:4]}"
        )

    if unrouted_nets:
        violations.append(
            f"Unrouted multi-pin nets detected ({len(unrouted_nets)}): {unrouted_nets[:8]}"
        )

    # Verify GDSII top structure actually contains routed MET2/MET3 signal metal rectangles
    m2_l, m2_dt = GDS_LAYERS["MET2"]
    m3_l, m3_dt = GDS_LAYERS["MET3"]
    gds_m2_m3_total = sum(
        1
        for b in top_st["boundaries"]
        if (b["layer"], b["datatype"]) in ((m2_l, m2_dt), (m3_l, m3_dt))
    )
    pin_pad_m2_m3 = sum(
        1 for p in die_layout.get("pins", ()) if str(p.get("layer")) in ("MET2", "MET3")
    )
    rail_m2_m3 = sum(
        1 for r in die_layout.get("power_rails", ()) if str(r.get("layer")) in ("MET2", "MET3")
    )
    gds_routed_metal = max(0, gds_m2_m3_total - pin_pad_m2_m3 - rail_m2_m3)
    if multipin_expected > 0 and gds_routed_metal < multipin_expected:
        unrouted_nets.append(-1)
        violations.append(
            f"GDSII routed MET2/MET3 boundary count ({gds_routed_metal}) < multipin_net_count ({multipin_expected})"
        )

    # Verify 0 boundary I/O pin pad overlaps
    pin_boxes: list[tuple[int, int, int, int, str]] = []
    for p in die_layout.get("pins", ()):
        bx = p.get("bbox", [0, 0, 0, 0])
        pin_boxes.append((int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3]), f"pin:{p.get('name')}"))
    pin_overlaps = _sweep_2d_aabb_overlaps(pin_boxes)
    if pin_overlaps:
        violations.append(
            f"Boundary I/O pin pad overlaps detected ({len(pin_overlaps)}): {pin_overlaps[0]}"
        )

    feol_only_lps = {
        GDS_LAYERS["NWELL"],
        GDS_LAYERS["DIFF"],
        GDS_LAYERS["POLY"],
        GDS_LAYERS["LICON"],
        GDS_LAYERS["NSDM"],
        GDS_LAYERS["PSDM"],
    }
    known_all_lps = set(GDS_LAYERS.values())
    top_feol_illegal: list[tuple[int, int, list[int]]] = []
    unknown_gds_layers: list[tuple[str, int, int]] = []
    for st_nm_chk, st_obj_chk in structures.items():
        is_container_st = st_nm_chk == top_name or bool(st_obj_chk.get("srefs"))
        for b_chk_l in st_obj_chk.get("boundaries", ()):
            lp_chk = (int(b_chk_l["layer"]), int(b_chk_l["datatype"]))
            if lp_chk not in known_all_lps:
                unknown_gds_layers.append((st_nm_chk, lp_chk[0], lp_chk[1]))
            elif is_container_st and lp_chk in feol_only_lps:
                top_feol_illegal.append((lp_chk[0], lp_chk[1], b_chk_l["bbox"]))
    if unknown_gds_layers:
        violations.append(f"Unknown GDSII (layer, datatype) records detected: {unknown_gds_layers[:5]}")
    if top_feol_illegal:
        violations.append(
            f"Illegal top-level/container FEOL transistor/contact polygons outside leaf cells ({len(top_feol_illegal)}): {top_feol_illegal[:4]}"
        )

    oob_metal: list[list[int]] = []
    for b in top_st["boundaries"]:
        bx0, by0, bx1, by1 = b["bbox"]
        if bx0 < 0 or by0 < 0 or bx1 > die_w or by1 > die_h:
            oob_metal.append([b["layer"], bx0, by0, bx1, by1])
    if oob_metal:
        violations.append(
            f"Top-level metal/boundary outside PRBOUNDARY ({len(oob_metal)}): {oob_metal[:3]}"
        )

    # 7. Independent Raw-GDSII 3D Physical Layer-Stack LVS (directly from `gds_bytes` polygons!)
    # Extracts SREF MET1 pin pads & supply straps/rails + top-level VIA1/MET2/VIA2/MET3 BOUNDARY records
    # with ZERO direct VIA1<->VIA2 shortcut, verifying 0 unlanded vias, 0 open terminals, and 0 shorts.
    l_m1 = GDS_LAYERS["MET1"]
    l_v1 = GDS_LAYERS["VIA1"]
    l_m2 = GDS_LAYERS["MET2"]
    l_v2 = GDS_LAYERS["VIA2"]
    l_m3 = GDS_LAYERS["MET3"]

    gds_all_m1_boxes: list[list[int]] = []
    gds_m1_owners: list[int | None] = []
    gds_core_m1_pwr_boxes: list[list[int]] = []
    gds_internal_obs_m1_boxes: list[list[int]] = []
    macro_m1_role_cache: dict[str, list[tuple[list[int], int | None]]] = {}
    for sname_mc, st_mc in structures.items():
        if sname_mc == top_name:
            continue
        mac_mc = CELL_LIBRARY.get(sname_mc)
        pin_pts_mc = [(ps.x_nm, ps.y_nm) for ps in mac_mc.pins.values()] if mac_mc is not None else []
        sig_loc_mc: list[list[int]] = []
        pwr_loc_mc: list[tuple[list[int], int]] = []
        for b_mc in st_mc["boundaries"]:
            if (b_mc["layer"], b_mc["datatype"]) != l_m1:
                continue
            x0_b, y0_b, x1_b, y1_b = b_mc["bbox"]
            if (
                any(x0_b <= px_c <= x1_b and y0_b <= py_c <= y1_b for px_c, py_c in pin_pts_mc)
                or ((x1_b - x0_b) == 220 and (y1_b - y0_b) == 220)
                or (y0_b > RAIL_HEIGHT_NM and y1_b < row_h - RAIL_HEIGHT_NM)
            ):
                sig_loc_mc.append([x0_b, y0_b, x1_b, y1_b])
            elif y0_b <= RAIL_HEIGHT_NM:
                pwr_loc_mc.append(([x0_b, y0_b, x1_b, y1_b], -1001))
            elif y1_b >= row_h - RAIL_HEIGHT_NM:
                pwr_loc_mc.append(([x0_b, y0_b, x1_b, y1_b], -1002))
        uf_mc = list(range(len(sig_loc_mc)))

        def _f_mc(x_m: int) -> int:
            while uf_mc[x_m] != x_m:
                uf_mc[x_m] = uf_mc[uf_mc[x_m]]
                x_m = uf_mc[x_m]
            return x_m

        for ia_m in range(len(sig_loc_mc)):
            ax0, ay0, ax1, ay1 = sig_loc_mc[ia_m]
            for ib_m in range(ia_m + 1, len(sig_loc_mc)):
                bx0, by0, bx1, by1 = sig_loc_mc[ib_m]
                if ax0 <= bx1 and ax1 >= bx0 and ay0 <= by1 and ay1 >= by0 and not (max(ax0, bx0) == min(ax1, bx1) and max(ay0, by0) == min(ay1, by1)):
                    uf_mc[_f_mc(ib_m)] = _f_mc(ia_m)
        pin_roots_mc = {
            _f_mc(k_m)
            for k_m, sbx in enumerate(sig_loc_mc)
            if any(sbx[0] <= px_c <= sbx[2] and sbx[1] <= py_c <= sbx[3] for px_c, py_c in pin_pts_mc)
        }
        roles_mc: list[tuple[list[int], int | None]] = []
        for k_m, sbx in enumerate(sig_loc_mc):
            rk_m = _f_mc(k_m)
            roles_mc.append((sbx, None if rk_m in pin_roots_mc else (10_000 + rk_m)))
        for pbx, pow_m in pwr_loc_mc:
            roles_mc.append((pbx, pow_m))
        macro_m1_role_cache[sname_mc] = roles_mc
    known_m1_pol_drc: dict[tuple[int, int, int, int], int] = {}
    for pr in die_layout.get("power_rails", ()):
        if str(pr.get("layer")) == "MET1" and len(pr.get("bbox", ())) == 4:
            rb_t = (int(pr["bbox"][0]), int(pr["bbox"][1]), int(pr["bbox"][2]), int(pr["bbox"][3]))
            p_nm = str(pr.get("net", "")).strip().upper()
            if p_nm in {"VSS", "VGND"}:
                known_m1_pol_drc[rb_t] = -1001
            elif p_nm in {"VDD", "VPWR"}:
                known_m1_pol_drc[rb_t] = -1002

    for b in top_st["boundaries"]:
        if (b["layer"], b["datatype"]) == l_m1:
            bx_m = [int(b["bbox"][0]), int(b["bbox"][1]), int(b["bbox"][2]), int(b["bbox"][3])]
            gds_all_m1_boxes.append(bx_m)
            ow_m = known_m1_pol_drc.get((bx_m[0], bx_m[1], bx_m[2], bx_m[3]))
            gds_m1_owners.append(ow_m)
            if ow_m is not None:
                gds_core_m1_pwr_boxes.append([max(core_x0, bx_m[0]), bx_m[1], min(core_x1, bx_m[2]), bx_m[3]])

    for idx_sr_m1, sr in enumerate(top_st["srefs"]):
        sname_sr = sr["sname"]
        if sname_sr not in macro_m1_role_cache:
            continue
        sx_sr, sy_sr = int(sr["x"]), int(sr["y"])
        for (x0_b, y0_b, x1_b, y1_b), role_m in macro_m1_role_cache[sname_sr]:
            bx_abs = [sx_sr + x0_b, sy_sr + y0_b, sx_sr + x1_b, sy_sr + y1_b]
            gds_all_m1_boxes.append(bx_abs)
            if role_m is None:
                gds_m1_owners.append(None)
            elif role_m in (-1001, -1002):
                gds_m1_owners.append(role_m)
                gds_core_m1_pwr_boxes.append(bx_abs)
            else:
                gds_m1_owners.append(-(200_000 + idx_sr_m1 * 512 + (role_m - 10_000)))
                gds_internal_obs_m1_boxes.append(bx_abs)

    gds_core_m1_pwr_boxes = [bx for bx in gds_core_m1_pwr_boxes if bx[0] < bx[2] and bx[1] < bx[3]]

    gds_v1_boxes: list[list[int]] = []
    gds_m2_boxes: list[list[int]] = []
    gds_v2_boxes: list[list[int]] = []
    gds_m3_boxes: list[list[int]] = []
    for b in top_st["boundaries"]:
        lp = (b["layer"], b["datatype"])
        if lp == l_v1:
            gds_v1_boxes.append(b["bbox"])
        elif lp == l_m2:
            gds_m2_boxes.append(b["bbox"])
        elif lp == l_v2:
            gds_v2_boxes.append(b["bbox"])
        elif lp == l_m3:
            gds_m3_boxes.append(b["bbox"])
    placed_sref_poly_boxes: list[tuple[int, int, int, int, str]] = []
    placed_sref_diff_boxes: list[tuple[int, int, int, int, str]] = []
    l_poly_drc = GDS_LAYERS["POLY"]
    l_diff_drc = GDS_LAYERS["DIFF"]
    for idx_sr_b, sr in enumerate(top_st["srefs"]):
        sname_sr = sr["sname"]
        if sname_sr not in structures:
            continue
        st_sr = structures[sname_sr]
        sx_sr, sy_sr = int(sr["x"]), int(sr["y"])
        sr_tag = f"sr_{idx_sr_b}"
        for b in st_sr["boundaries"]:
            lp_sr = (b["layer"], b["datatype"])
            bx_sr = [sx_sr + int(b["bbox"][0]), sy_sr + int(b["bbox"][1]), sx_sr + int(b["bbox"][2]), sy_sr + int(b["bbox"][3])]
            if lp_sr == l_v1:
                gds_v1_boxes.append(bx_sr)
            elif lp_sr == l_m2:
                gds_m2_boxes.append(bx_sr)
            elif lp_sr == l_v2:
                gds_v2_boxes.append(bx_sr)
            elif lp_sr == l_m3:
                gds_m3_boxes.append(bx_sr)
            elif lp_sr == l_poly_drc:
                placed_sref_poly_boxes.append((bx_sr[0], bx_sr[1], bx_sr[2], bx_sr[3], sr_tag))
            elif lp_sr == l_diff_drc:
                placed_sref_diff_boxes.append((bx_sr[0], bx_sr[1], bx_sr[2], bx_sr[3], sr_tag))
    inter_sref_poly_shorts = _sweep_2d_aabb_overlaps(placed_sref_poly_boxes, ignore_same_tag=True, include_touching=True)
    inter_sref_diff_shorts = _sweep_2d_aabb_overlaps(placed_sref_diff_boxes, ignore_same_tag=True, include_touching=True)
    if inter_sref_poly_shorts or inter_sref_diff_shorts:
        violations.append(
            f"Inter-cell FEOL POLY/DIFF short across adjacent SREFs (poly={len(inter_sref_poly_shorts)}, diff={len(inter_sref_diff_shorts)})"
        )

    core_v1_boxes = [vb for vb in gds_v1_boxes if int(vb[2]) > core_x0 and int(vb[0]) < core_x1]
    gds_v1_obs_hits = _sweep_gds_touch_pairs(core_v1_boxes, gds_internal_obs_m1_boxes)
    if gds_v1_obs_hits:
        violations.append(
            f"Raw GDSII VIA1 shorting onto internal intra-cell MET1 obstruction ({len(gds_v1_obs_hits)})"
        )
    gds_v1_pwr_hits = _sweep_gds_touch_pairs(core_v1_boxes, gds_core_m1_pwr_boxes)
    if gds_v1_pwr_hits:
        for v1_i, _ in gds_v1_pwr_hits[:4]:
            via1_rail_shorts.append((-2, core_v1_boxes[v1_i]))
        violations.append(
            f"Raw GDSII VIA1-to-VDD/VSS supply shorts inside standard-cell core ({len(gds_v1_pwr_hits)})"
        )

    gds_v1_m1_pairs = _sweep_gds_touch_pairs(gds_v1_boxes, gds_all_m1_boxes, min_overlap_2d=True)
    gds_v1_m2_pairs = _sweep_gds_touch_pairs(gds_v1_boxes, gds_m2_boxes, min_overlap_2d=True)
    gds_unlanded_v1_count = len(gds_v1_boxes) - len({i for i, _ in gds_v1_m1_pairs} & {i for i, _ in gds_v1_m2_pairs})
    if gds_unlanded_v1_count > 0:
        unlanded_via1_routes.append(-2)
        violations.append(f"Raw GDSII unlanded VIA1 records missing MET1 or MET2 pad ({gds_unlanded_v1_count})")

    gds_v2_m2_pairs = _sweep_gds_touch_pairs(gds_v2_boxes, gds_m2_boxes, min_overlap_2d=True)
    gds_v2_m3_pairs = _sweep_gds_touch_pairs(gds_v2_boxes, gds_m3_boxes, min_overlap_2d=True)
    gds_unlanded_v2_count = len(gds_v2_boxes) - len({i for i, _ in gds_v2_m2_pairs} & {i for i, _ in gds_v2_m3_pairs})
    if gds_unlanded_v2_count > 0:
        violations.append(f"Raw GDSII unlanded VIA2 records missing MET2 or MET3 pad ({gds_unlanded_v2_count})")

    off_gm1 = 0
    off_gv1 = off_gm1 + len(gds_all_m1_boxes)
    off_gm2 = off_gv1 + len(gds_v1_boxes)
    off_gv2 = off_gm2 + len(gds_m2_boxes)
    off_gm3 = off_gv2 + len(gds_v2_boxes)
    gds_parent = list(range(off_gm3 + len(gds_m3_boxes)))

    def _gfind(x: int) -> int:
        while gds_parent[x] != x:
            gds_parent[x] = gds_parent[gds_parent[x]]
            x = gds_parent[x]
        return x

    def _gunion(a: int, b: int) -> None:
        ra, rb = _gfind(a), _gfind(b)
        if ra != rb:
            gds_parent[rb] = ra

    for i, j in _sweep_gds_touch_pairs(gds_all_m1_boxes, gds_all_m1_boxes, same_list=True):
        _gunion(off_gm1 + i, off_gm1 + j)
    for i_v, j_m in gds_v1_m1_pairs:
        _gunion(off_gv1 + i_v, off_gm1 + j_m)
    for i, j in _sweep_gds_touch_pairs(gds_v1_boxes, gds_v1_boxes, same_list=True):
        _gunion(off_gv1 + i, off_gv1 + j)
    for i, j in gds_v1_m2_pairs:
        _gunion(off_gv1 + i, off_gm2 + j)
    for i, j in _sweep_gds_touch_pairs(gds_m2_boxes, gds_m2_boxes, same_list=True):
        _gunion(off_gm2 + i, off_gm2 + j)
    for i, j in _sweep_gds_touch_pairs(gds_v2_boxes, gds_v2_boxes, same_list=True):
        _gunion(off_gv2 + i, off_gv2 + j)
    for i, j in gds_v2_m2_pairs:
        _gunion(off_gv2 + i, off_gm2 + j)
    for i, j in gds_v2_m3_pairs:
        _gunion(off_gv2 + i, off_gm3 + j)
    for i, j in _sweep_gds_touch_pairs(gds_m3_boxes, gds_m3_boxes, same_list=True):
        _gunion(off_gm3 + i, off_gm3 + j)

    # Use the same bounded bins for terminal lookups. Keep the original first-hit rule.
    idx_gm1 = (_BoxGrid(gds_all_m1_boxes), gds_all_m1_boxes, off_gm1)
    idx_gm2 = (_BoxGrid(gds_m2_boxes), gds_m2_boxes, off_gm2)
    idx_gm3 = (_BoxGrid(gds_m3_boxes, vertical=True), gds_m3_boxes, off_gm3)

    def _gds_point_comp(px: int, py: int, layer_name: str) -> int | None:
        grid, boxes, offset = idx_gm1 if layer_name == "MET1" else (idx_gm2 if layer_name == "MET2" else idx_gm3)
        for j in sorted(grid.candidates(px, py, px, py)):
            x0_p, y0_p, x1_p, y1_p = boxes[j]
            if x0_p <= px <= x1_p and y0_p <= py <= y1_p:
                return _gfind(offset + j)
        return None

    # Reconstruct every multi-pin net's expected terminal coordinates from pins + instance pin maps
    net_terminals: dict[int, list[tuple[int, int, str]]] = {}
    for p in die_layout.get("pins", ()):
        if "net" in p and "x" in p and "y" in p:
            net_terminals.setdefault(int(p["net"]), []).append((int(p["x"]), int(p["y"]), str(p.get("layer", "MET2"))))

    has_inst_nets = False
    for inst in die_layout.get("instances", ()):
        inst_nets = inst.get("nets")
        cname_i = str(inst.get("cell", ""))
        if isinstance(inst_nets, dict) and cname_i in CELL_LIBRARY:
            has_inst_nets = True
            mac_i = CELL_LIBRARY[cname_i]
            ix_i, iy_i = int(inst["x"]), int(inst["y"])
            for pname_i, nid_i in inst_nets.items():
                if pname_i in mac_i.pins and isinstance(nid_i, int):
                    ps_i = mac_i.pins[pname_i]
                    net_terminals.setdefault(int(nid_i), []).append((ix_i + ps_i.x_nm, iy_i + ps_i.y_nm, "MET1"))

    gds_open_nets: list[int] = []
    gds_comp_owners: dict[int, set[int]] = {}
    vss_3d_comps: set[int] = set()
    vdd_3d_comps: set[int] = set()
    for idx_m1_o, ow_m1 in enumerate(gds_m1_owners):
        if ow_m1 is not None:
            cm1 = _gfind(off_gm1 + idx_m1_o)
            gds_comp_owners.setdefault(cm1, set()).add(ow_m1)
            if ow_m1 == -1001:
                vss_3d_comps.add(cm1)
            elif ow_m1 == -1002:
                vdd_3d_comps.add(cm1)
    # Pre-tag MET3 VDD/VSS power trunks and verify 3D electrical continuity to every row's MET1 supply rail!
    for idx_pr, pr in enumerate(die_layout.get("power_rails", ())):
        if str(pr.get("layer")) == "MET3" and len(pr.get("bbox", ())) == 4:
            bx = pr["bbox"]
            pc = _gds_point_comp((int(bx[0]) + int(bx[2])) // 2, (int(bx[1]) + int(bx[3])) // 2, "MET3")
            p_nm_3 = str(pr.get("net", "")).strip().upper()
            ow_3 = -1001 if p_nm_3 in {"VSS", "VGND"} else (-1002 if p_nm_3 in {"VDD", "VPWR"} else (-100 - idx_pr))
            if pc is not None:
                gds_comp_owners.setdefault(pc, set()).add(ow_3)
                if ow_3 == -1001:
                    vss_3d_comps.add(pc)
                elif ow_3 == -1002:
                    vdd_3d_comps.add(pc)
    if len(vss_3d_comps) > 1:
        gds_open_nets.append(-1001)
    if len(vdd_3d_comps) > 1:
        gds_open_nets.append(-1002)

    if has_inst_nets:
        for nid_chk, raw_terms in net_terminals.items():
            uniq_terms = list(dict.fromkeys(raw_terms))
            if len(uniq_terms) < 2:
                continue
            t_comps = {_gds_point_comp(tx, ty, tl) for tx, ty, tl in uniq_terms}
            if None in t_comps or len(t_comps) != 1:
                gds_open_nets.append(nid_chk)
            for tc in t_comps:
                if tc is not None:
                    gds_comp_owners.setdefault(tc, set()).add(nid_chk)
    elif multipin_expected > 0 and len(gds_v1_boxes) == 0:
        gds_open_nets.append(-1)

    gds_shorted_comp_count = sum(1 for owners in gds_comp_owners.values() if len(owners) > 1)
    if gds_open_nets:
        violations.append(
            f"Raw GDSII 3D LVS open/disconnected terminals detected ({len(gds_open_nets)} nets): {gds_open_nets[:6]}"
        )
    if gds_shorted_comp_count > 0:
        violations.append(
            f"Raw GDSII 3D LVS inter-net/power shorts detected ({gds_shorted_comp_count} shorted components)"
        )

    if "gate_dag" in die_layout:
        error = _gate_dag_error(die_layout["gate_dag"], die_layout)
        if error:
            violations.append(f"die_layout.{error}")

    return {
        "passed": len(violations) == 0,
        "violation_count": len(violations),
        "violations": violations,
        "checks": {
            "units_ok": units_ok,
            "prboundary_ok": prboundary_ok,
            "unclosed_polygon_count": unclosed_polygons,
            "undefined_sref_count": len(undefined_srefs),
            "cell_overlap_count": len(all_overlaps),
            "out_of_bounds_cell_count": len(oob_uniq),
            "rail_gap_count": len(rail_gaps),
            "rail_coverage_pct": rail_coverage_pct,
            "unrouted_multipin_net_count": len(unrouted_nets),
            "via1_rail_short_count": len(via1_rail_shorts),
            "unlanded_via1_count": len(unlanded_via1_routes) + gds_unlanded_v1_count,
            "unlanded_via2_count": gds_unlanded_v2_count,
            "disconnected_route_count": len(disconnected_routes) + len(gds_open_nets),
            "gds_open_net_count": len(gds_open_nets),
            "gds_shorted_net_count": gds_shorted_comp_count,
            "inter_net_m2_short_count": len(inter_net_m2_shorts),
            "inter_net_m3_short_count": len(inter_net_m3_shorts),
            "pin_overlap_count": len(pin_overlaps),
            "out_of_bounds_metal_count": len(oob_metal),
        },
        "gds_summary": {
            "byte_size": parsed["byte_size"],
            "record_count": parsed["record_count"],
            "structure_count": len(structures),
            "top_structure": top_name,
            "sref_count": len(top_st["srefs"]),
            "boundary_count": len(top_st["boundaries"]),
            "text_count": len(top_st["texts"]),
        },
    }
