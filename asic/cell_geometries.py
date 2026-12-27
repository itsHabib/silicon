"""Physical 130 nm Open-CMOS standard-cell geometry, layer map, and timing characterization.

Units:
  - 1 database unit (DBU) = 1 nm (1000 DBU = 1.0 um)
  - Standard-cell site width = 480 nm (0.48 um)
  - Standard-cell row height = 2720 nm (2.72 um)
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
from typing import Any

DBU_PER_UM: int = 1000
SITE_WIDTH_NM: int = 480
ROW_HEIGHT_NM: int = 2720
RAIL_HEIGHT_NM: int = 480
RAIL_SETBACK_NM: int = 80
NWELL_SPLIT_Y_NM: int = 1360

# SkyWater / Open-CMOS 130 nm GDSII (layer, datatype) conventions
GDS_LAYERS: dict[str, tuple[int, int]] = {
    "NWELL": (64, 20),
    "DIFF": (65, 20),
    "POLY": (66, 20),
    "LICON": (66, 44),
    "MET1": (68, 20),
    "VIA1": (68, 44),
    "MET2": (69, 20),
    "VIA2": (69, 44),
    "MET3": (70, 20),
    "NSDM": (93, 44),
    "PSDM": (94, 20),
    "PRBOUNDARY": (81, 4),
}

GDS_LAYER_BY_PAIR: dict[tuple[int, int], str] = {v: k for k, v in GDS_LAYERS.items()}


@dataclass(frozen=True)
class PinSpec:
    name: str
    direction: str  # "input" or "output"
    x_nm: int
    y_nm: int
    cap_ff: float
    is_clock: bool = False


@dataclass(frozen=True)
class CellMacro:
    name: str
    sites: int
    width_nm: int
    height_nm: int
    pmos_count: int
    nmos_count: int
    mosfet_count: int
    poly_fingers: int
    is_sequential: bool
    is_filler: bool
    is_tie: bool
    function_expr: str
    intrinsic_ps: float
    drive_ps_per_ff: float
    setup_ps: float
    hold_ps: float
    toggle_energy_fj: float
    pins: dict[str, PinSpec]
    polygons: dict[str, list[list[int]]]

    @property
    def area_nm2(self) -> int:
        return self.width_nm * self.height_nm

    @property
    def area_um2(self) -> float:
        return self.area_nm2 / 1_000_000.0

    def to_json_macro(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "sites": self.sites,
            "width_nm": self.width_nm,
            "height_nm": self.height_nm,
            "area_um2": round(self.area_um2, 4),
            "pmos_count": self.pmos_count,
            "nmos_count": self.nmos_count,
            "mosfet_count": self.mosfet_count,
            "poly_fingers": self.poly_fingers,
            "is_sequential": self.is_sequential,
            "is_filler": self.is_filler,
            "is_tie": self.is_tie,
            "function": self.function_expr,
            "intrinsic_ps": int(self.intrinsic_ps) if self.intrinsic_ps.is_integer() else self.intrinsic_ps,
            "drive_ps_per_ff": self.drive_ps_per_ff,
            "toggle_energy_fj": self.toggle_energy_fj,
            "pins": {
                pname: {
                    "direction": p.direction,
                    "x_nm": p.x_nm,
                    "y_nm": p.y_nm,
                    "cap_ff": p.cap_ff,
                    "is_clock": p.is_clock,
                }
                for pname, p in self.pins.items()
            },
            "polygons": self.polygons,
        }
        return out


def _licon_box(cx: int, cy: int) -> list[int]:
    # 90 nm x 90 nm local interconnect square contact
    return [cx - 45, cy - 45, cx + 45, cy + 45]


def _ov2d_box(a: list[int], b: list[int]) -> bool:
    return max(int(a[0]), int(b[0])) < min(int(a[2]), int(b[2])) and max(int(a[1]), int(b[1])) < min(int(a[3]), int(b[3]))


def _touch2d_box(a: list[int], b: list[int]) -> bool:
    return max(int(a[0]), int(b[0])) <= min(int(a[2]), int(b[2])) and max(int(a[1]), int(b[1])) <= min(int(a[3]), int(b[3]))


_CMOS_TRUTH_FNS: dict[str, tuple[list[str], str, Any]] = {
    "INV_X1": (["A"], "Y", lambda v: 1 ^ v["A"]),
    "BUF_X1": (["A"], "Y", lambda v: v["A"]),
    "NAND2_X1": (["A", "B"], "Y", lambda v: 1 ^ (v["A"] & v["B"])),
    "NOR2_X1": (["A", "B"], "Y", lambda v: 1 ^ (v["A"] | v["B"])),
    "NAND3_X1": (["A", "B", "C"], "Y", lambda v: 1 ^ (v["A"] & v["B"] & v["C"])),
    "NOR3_X1": (["A", "B", "C"], "Y", lambda v: 1 ^ (v["A"] | v["B"] | v["C"])),
    "AOI21_X1": (["A1", "A2", "B"], "Y", lambda v: 1 ^ ((v["A1"] & v["A2"]) | v["B"])),
    "OAI21_X1": (["A1", "A2", "B"], "Y", lambda v: 1 ^ ((v["A1"] | v["A2"]) & v["B"])),
    "AOI22_X1": (["A1", "A2", "B1", "B2"], "Y", lambda v: 1 ^ ((v["A1"] & v["A2"]) | (v["B1"] & v["B2"]))),
    "OAI22_X1": (["A1", "A2", "B1", "B2"], "Y", lambda v: 1 ^ ((v["A1"] | v["A2"]) & (v["B1"] | v["B2"]))),
    "XOR2_X1": (["A", "B"], "Y", lambda v: v["A"] ^ v["B"]),
    "MUX2_X1": (["A", "B", "S"], "Y", lambda v: v["B"] if v["S"] else v["A"]),
    "TIEHI_X1": ([], "Y", lambda v: 1),
    "TIELO_X1": ([], "Y", lambda v: 0),
}


def audit_cmos_cell_switch_level(
    name: str,
    polygons: dict[str, list[list[int]]],
    pins_xy: dict[str, tuple[int, int]],
    expected_pmos: int,
    expected_nmos: int,
    *,
    row_h: int = ROW_HEIGHT_NM,
    rail_h: int = RAIL_HEIGHT_NM,
) -> list[str]:
    """Extract 2D-polygon MOSFET channels (`DIFF \\ POLY` with `>= 50 nm` gate endcaps) and simulate full switch-level truth table."""
    if name == "FILL_X1" or (expected_pmos == 0 and expected_nmos == 0):
        return [f"{name}:unexpected_{ly}" for ly in ("DIFF", "POLY", "LICON") if polygons.get(ly)]
    nwell = polygons.get("NWELL", [])
    diffs = polygons.get("DIFF", [])
    polys = polygons.get("POLY", [])
    licons = polygons.get("LICON", [])
    met1s = polygons.get("MET1", [])
    for req_ly, arr in (("NWELL", nwell), ("DIFF", diffs), ("POLY", polys), ("LICON", licons), ("MET1", met1s)):
        if not arr:
            return [f"{name}:missing_{req_ly}"]

    n_poly = len(polys)
    uf_p = list(range(n_poly))

    def _fp(x: int) -> int:
        while uf_p[x] != x:
            uf_p[x] = uf_p[uf_p[x]]
            x = uf_p[x]
        return x

    for i in range(n_poly):
        for j in range(i + 1, n_poly):
            if _touch2d_box(polys[i], polys[j]):
                uf_p[_fp(j)] = _fp(i)

    nwell_split = row_h // 2
    sd_regions: list[tuple[list[int], str]] = []
    tap_diffs: list[list[int]] = []
    mosfets: list[tuple[str, int, int, int]] = []
    for db in diffs:
        dx0, dy0, dx1, dy1 = int(db[0]), int(db[1]), int(db[2]), int(db[3])
        in_nw = any(_ov2d_box(db, nw) for nw in nwell)
        if (dy1 <= rail_h and not in_nw) or (dy0 >= row_h - rail_h and in_nw):
            if any(_ov2d_box(db, pb) for pb in polys):
                return [f"{name}:rail_tap_diff_overlaps_poly:{db}"]
            tap_diffs.append([dx0, dy0, dx1, dy1])
            continue
        if in_nw and dy0 >= nwell_split:
            kind = "P"
        elif not in_nw and dy1 <= nwell_split:
            kind = "N"
        else:
            return [f"{name}:diff_straddles_nwell:{db}"]

        cuts: list[tuple[int, int, int]] = []
        for pidx, pb in enumerate(polys):
            if _ov2d_box(db, pb):
                px0, py0, px1, py1 = int(pb[0]), int(pb[1]), int(pb[2]), int(pb[3])
                if py0 > dy0 - 50 or py1 < dy1 + 50:
                    return [f"{name}:poly_missing_50nm_endcap_over_diff:{pb}:{db}"]
                if px0 <= dx0 + 30 or px1 >= dx1 - 30:
                    return [f"{name}:poly_clips_diff_sd_edge:{pb}:{db}"]
                cuts.append((px0, px1, _fp(pidx)))
        cuts.sort()
        if not cuts:
            return [f"{name}:ungated_active_diff_island:{db}"]
        for k in range(len(cuts) - 1):
            if cuts[k][1] >= cuts[k + 1][0]:
                return [f"{name}:overlapping_poly_gate_cuts:{db}"]

        local_sds: list[int] = []
        cur_x = dx0
        for cx0, cx1, _ in cuts:
            local_sds.append(len(sd_regions))
            sd_regions.append(([cur_x, dy0, cx0, dy1], kind))
            cur_x = cx1
        local_sds.append(len(sd_regions))
        sd_regions.append(([cur_x, dy0, dx1, dy1], kind))
        for k, (_, _, p_root) in enumerate(cuts):
            mosfets.append((kind, p_root, local_sds[k], local_sds[k + 1]))

    pmos_cnt = sum(1 for m in mosfets if m[0] == "P")
    nmos_cnt = sum(1 for m in mosfets if m[0] == "N")
    if pmos_cnt != expected_pmos or nmos_cnt != expected_nmos:
        return [f"{name}:extracted_mosfets=({pmos_cnt}P,{nmos_cnt}N)!=({expected_pmos}P,{expected_nmos}N)"]

    n_m1 = len(met1s)
    n_sd = len(sd_regions)
    off_p = n_m1
    off_sd = n_m1 + n_poly
    uf = list(range(off_sd + n_sd))

    def _find(x: int) -> int:
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            uf[rb] = ra

    for i in range(n_m1):
        for j in range(i + 1, n_m1):
            if _touch2d_box(met1s[i], met1s[j]):
                _union(i, j)
    for i in range(n_poly):
        _union(off_p + i, off_p + _fp(i))
    contacted_poly_roots = {
        _fp(i_p)
        for i_p, pb_c in enumerate(polys)
        if any(_ov2d_box(lb_c, pb_c) for lb_c in licons)
    }
    if any(_fp(i_p) not in contacted_poly_roots for i_p in range(n_poly)):
        return [f"{name}:uncontacted_floating_poly_gate"]
    for i in range(n_sd):
        for j in range(i + 1, n_sd):
            if _touch2d_box(sd_regions[i][0], sd_regions[j][0]):
                _union(off_sd + i, off_sd + j)

    m1_pwr_idxs = [i for i, mb in enumerate(met1s) if int(mb[1]) <= rail_h or int(mb[3]) >= row_h - rail_h]
    m1_sig_idxs = [i for i, mb in enumerate(met1s) if int(mb[1]) > rail_h and int(mb[3]) < row_h - rail_h]
    if any(_touch2d_box(met1s[si], met1s[pi]) for si in m1_sig_idxs for pi in m1_pwr_idxs):
        return [f"{name}:intra_cell_met1_signal_to_power_short"]

    # A contact cut conducts across its whole footprint, including into an adjacent cut.
    contact_nodes: list[int] = []
    for lb in licons:
        m1_hits = [i for i, mb in enumerate(met1s) if _ov2d_box(lb, mb)]
        if not m1_hits:
            return [f"{name}:licon_missing_met1_overlap:{lb}"]
        p_hits = [i for i, pb in enumerate(polys) if _ov2d_box(lb, pb)]
        sd_hits = [i for i, (sb, _) in enumerate(sd_regions) if _ov2d_box(lb, sb)]
        tap_hit = any(_ov2d_box(lb, td) for td in tap_diffs)
        if p_hits and (sd_hits or tap_hit):
            return [f"{name}:licon_shorts_poly_to_diff:{lb}"]
        if not (p_hits or sd_hits or tap_hit):
            return [f"{name}:licon_missing_feol_target:{lb}"]
        m0 = m1_hits[0]
        for k, other in enumerate(contact_nodes):
            if _touch2d_box(lb, licons[k]):
                _union(m0, other)
        contact_nodes.append(m0)
        for mi in m1_hits[1:]:
            _union(m0, mi)
        for pi in p_hits:
            _union(m0, off_p + pi)
        for si in sd_hits:
            _union(m0, off_sd + si)

    vss_nodes = {_find(i) for i, mb in enumerate(met1s) if int(mb[1]) <= RAIL_SETBACK_NM and int(mb[3]) >= rail_h}
    vdd_nodes = {_find(i) for i, mb in enumerate(met1s) if int(mb[1]) <= row_h - rail_h and int(mb[3]) >= row_h - RAIL_SETBACK_NM}
    if len(vss_nodes) != 1 or len(vdd_nodes) != 1:
        return [f"{name}:split_or_missing_vdd_vss_rails"]
    vss_node = next(iter(vss_nodes))
    vdd_node = next(iter(vdd_nodes))
    if vss_node == vdd_node:
        return [f"{name}:vdd_shorted_to_vss"]

    if {td[3] <= rail_h for td in tap_diffs} != {True, False}:
        return [f"{name}:missing_supply_tap"]
    for td in tap_diffs:
        expected = vss_node if td[3] <= rail_h else vdd_node
        landed = {_find(node) for lb, node in zip(licons, contact_nodes) if _ov2d_box(lb, td)}
        if landed != {expected}:
            return [f"{name}:open_or_miswired_rail_tap:{td}"]

    pin_nodes: dict[str, int] = {}
    for pname, (px, py) in pins_xy.items():
        hits = {
            _find(i)
            for i in m1_sig_idxs
            if int(met1s[i][0]) <= int(px) <= int(met1s[i][2]) and int(met1s[i][1]) <= int(py) <= int(met1s[i][3])
        }
        if len(hits) != 1:
            return [f"{name}:pin_{pname}_missing_met1_pad"]
        pn_node = next(iter(hits))
        if pn_node in (vss_node, vdd_node):
            return [f"{name}:pin_{pname}_shorted_to_power_rail"]
        if pn_node in pin_nodes.values():
            return [f"{name}:intra_cell_pin_short_on_{pname}"]
        pin_nodes[pname] = pn_node

    transistors = [
        (kind, _find(off_p + pr), _find(off_sd + s0), _find(off_sd + s1))
        for kind, pr, s0, s1 in mosfets
    ]

    def _sim_step(
        in_vals: dict[str, int], prev_state: dict[int, int] | None = None
    ) -> tuple[dict[int, int], dict[int, set[int]], str | None]:
        cur_state: dict[int, int] = dict(prev_state or {})
        strong: dict[int, set[int]] = {}
        src_vals: dict[int, int] = {vss_node: 0, vdd_node: 1}
        for pn, val in in_vals.items():
            src_vals[pin_nodes[pn]] = val
        for _tick in range(12):
            for s_nd, s_v in src_vals.items():
                cur_state[s_nd] = s_v
            strong = {s_nd: {s_v} for s_nd, s_v in src_vals.items()}
            src_short: dict[int, set[int]] = {s_nd: {s_v} for s_nd, s_v in src_vals.items()}
            ch_cond = True
            while ch_cond:
                ch_cond = False
                for kind, gn, n0, n1 in transistors:
                    gv = cur_state.get(gn)
                    if (kind == "P" and gv == 0) or (kind == "N" and gv == 1):
                        s0 = strong.get(n0, set())
                        s1 = strong.get(n1, set())
                        if s0:
                            if n1 in src_vals:
                                src_short[n1].update(s0)
                            elif not (s0 <= s1):
                                strong.setdefault(n1, set()).update(s0)
                                ch_cond = True
                        if s1:
                            if n0 in src_vals:
                                src_short[n0].update(s1)
                            elif not (s1 <= s0):
                                strong.setdefault(n0, set()).update(s1)
                                ch_cond = True
            next_state = dict(cur_state)
            for nd, vals in strong.items():
                if len(vals) == 1:
                    next_state[nd] = next(iter(vals))
            if next_state == cur_state:
                for s_nd, svs in src_short.items():
                    if len(svs) > 1:
                        return cur_state, strong, f"{name}:rail_or_input_short_at_{in_vals}"
                break
            cur_state = next_state
        for nd, vals in strong.items():
            if len(vals) > 1:
                return cur_state, strong, f"{name}:vdd_vss_contention_node_{nd}_at_{in_vals}"
        return cur_state, strong, None

    all_gate_nodes = {gn for _, gn, _, _ in transistors}
    if name == "DFF_P":
        if not {"D", "CLK", "Q"}.issubset(pin_nodes):
            return []
        q_node = pin_nodes["Q"]
        st_dff: dict[int, int] = {}
        for d_in, clk_in, exp_q in (
            (1, 0, None),
            (1, 1, 1),
            (0, 1, 1),
            (0, 0, 1),
            (1, 0, 1),
            (0, 0, 1),
            (0, 1, 0),
            (1, 1, 0),
            # The slave must also actively retain zero while the master follows D.
            (1, 0, 0),
            (0, 0, 0),
            (1, 0, 0),
            (1, 1, 1),
        ):
            st_mid, _, err1 = _sim_step({"D": d_in, "CLK": clk_in}, st_dff)
            if err1:
                return [err1]
            st_dff, strong_dff, err2 = _sim_step({"D": d_in, "CLK": clk_in}, st_mid)
            if err2:
                return [err2]
            if exp_q is not None:
                if st_dff.get(q_node) != exp_q:
                    return [f"DFF_P:truth_mismatch_D={d_in}_CLK={clk_in}_got={st_dff.get(q_node)}_exp={exp_q}"]
                if any(gn not in strong_dff or len(strong_dff[gn]) != 1 for gn in all_gate_nodes):
                    return [f"DFF_P:floating_or_open_feedback_gate_at_D={d_in}_CLK={clk_in}"]
                if q_node not in strong_dff or len(strong_dff[q_node]) != 1:
                    return [f"DFF_P:floating_output_Q_at_D={d_in}_CLK={clk_in}"]
    elif name in _CMOS_TRUTH_FNS:
        in_names, out_name, fn_exp = _CMOS_TRUTH_FNS[name]
        if not ({*in_names, out_name} <= set(pin_nodes)):
            return []
        out_node = pin_nodes[out_name]
        for mask in range(1 << len(in_names)):
            iv = {nm: (mask >> bi) & 1 for bi, nm in enumerate(in_names)}
            s1, _, err1 = _sim_step(iv, None)
            if err1:
                return [err1]
            s2, _, err2 = _sim_step(iv, s1)
            if err2:
                return [err2]
            strong_chk: dict[int, set[int]] = {vss_node: {0}, vdd_node: {1}}
            for pn, val in iv.items():
                strong_chk[pin_nodes[pn]] = {val}
            ch_c = True
            while ch_c:
                ch_c = False
                for kind, gn, n0, n1 in transistors:
                    gv = s2.get(gn)
                    if (kind == "P" and gv == 0) or (kind == "N" and gv == 1):
                        if n0 in strong_chk and n1 not in (vss_node, vdd_node) and not (strong_chk[n0] <= strong_chk.get(n1, set())):
                            strong_chk.setdefault(n1, set()).update(strong_chk[n0])
                            ch_c = True
                        if n1 in strong_chk and n0 not in (vss_node, vdd_node) and not (strong_chk[n1] <= strong_chk.get(n0, set())):
                            strong_chk.setdefault(n0, set()).update(strong_chk[n1])
                            ch_c = True
            if out_node not in strong_chk or len(strong_chk[out_node]) != 1:
                return [f"{name}:floating_or_shorted_output_{out_name}_at_{iv}"]
            if next(iter(strong_chk[out_node])) != fn_exp(iv):
                return [f"{name}:truth_table_mismatch_at_{iv}"]
    return []


_SWITCH_CELL_ISLANDS: dict[str, list[tuple[int, int, list[tuple[int, str, str]], list[str], list[str]]]] = {
    "INV_X1": [(110, 850, [(480, "A", "A")], ["VDD", "Y"], ["VSS", "Y"])],
    "BUF_X1": [
        (90, 660, [(375, "A", "A")], ["VDD", "n1"], ["VSS", "n1"]),
        (780, 1350, [(1065, "n1", "n1")], ["VDD", "Y"], ["VSS", "Y"]),
    ],
    "NAND2_X1": [(110, 1330, [(480, "A", "A"), (960, "B", "B")], ["VDD", "Y", "VDD"], ["VSS", "n_mid", "Y"])],
    "NOR2_X1": [(110, 1330, [(480, "A", "A"), (960, "B", "B")], ["VDD", "p_mid", "Y"], ["VSS", "Y", "VSS"])],
    "NAND3_X1": [(110, 1810, [(480, "A", "A"), (960, "B", "B"), (1440, "C", "C")], ["VDD", "Y", "VDD", "Y"], ["VSS", "n1", "n2", "Y"])],
    "NOR3_X1": [(110, 1810, [(480, "A", "A"), (960, "B", "B"), (1440, "C", "C")], ["VDD", "p1", "p2", "Y"], ["VSS", "Y", "VSS", "Y"])],
    "AOI21_X1": [(110, 1810, [(480, "A1", "A1"), (960, "A2", "A2"), (1440, "B", "B")], ["p_mid", "VDD", "p_mid", "Y"], ["VSS", "n_mid", "Y", "VSS"])],
    "OAI21_X1": [(110, 1810, [(480, "A1", "A1"), (960, "A2", "A2"), (1440, "B", "B")], ["VDD", "p_mid", "Y", "VDD"], ["n_mid", "VSS", "n_mid", "Y"])],
    "AOI22_X1": [(110, 2290, [(480, "A1", "A1"), (960, "A2", "A2"), (1440, "B2", "B2"), (1920, "B1", "B1")], ["p_mid", "VDD", "p_mid", "Y", "p_mid"], ["VSS", "n1", "Y", "n2", "VSS"])],
    "OAI22_X1": [(110, 2290, [(480, "A1", "A1"), (960, "A2", "A2"), (1440, "B2", "B2"), (1920, "B1", "B1")], ["VDD", "p1", "Y", "p2", "VDD"], ["n_mid", "VSS", "n_mid", "Y", "n_mid"])],
    "XOR2_X1": [
        (80, 1160, [(440, "A", "A"), (840, "B", "B")], ["VDD", "p_nor", "nor_ab"], ["VSS", "nor_ab", "VSS"]),
        (1280, 2800, [(1640, "A", "A"), (2040, "B", "B"), (2440, "nor_ab", "nor_ab")], ["p_aoi", "VDD", "p_aoi", "Y"], ["VSS", "n_aoi", "Y", "VSS"]),
    ],
    "MUX2_X1": [
        (50, 410, [(230, "sb", "sb")], ["VDD", "s_buf"], ["VSS", "s_buf"]),
        (580, 1260, [(780, "s_buf", "sb"), (1060, "sb", "s_buf")], ["A", "Y", "B"], ["A", "Y", "B"]),
        (1540, 2040, [(1760, "S", "S")], ["VDD", "sb"], ["VSS", "sb"]),
    ],
    "DFF_P": [
        (60, 760, [(270, "clkb", "clkb2"), (550, "clkb2", "clkb")], ["m_fb", "m_in", "D"], ["m_fb", "m_in", "D"]),
        (880, 1240, [(1060, "m_in", "m_in")], ["VDD", "m_bar"], ["VSS", "m_bar"]),
        (1360, 1720, [(1540, "m_bar", "m_bar")], ["m_fb", "VDD"], ["m_fb", "VSS"]),
        (1860, 2220, [(2040, "clkb", "clkb")], ["VDD", "clkb2"], ["VSS", "clkb2"]),
        (2340, 2740, [(2540, "CLK", "CLK")], ["VDD", "clkb"], ["VSS", "clkb"]),
        (2880, 3600, [(3100, "clkb", "clkb2"), (3380, "clkb2", "clkb")], ["m_bar", "s_in", "s_fb"], ["m_bar", "s_in", "s_fb"]),
        (3720, 4080, [(3900, "s_in", "s_in")], ["VDD", "Q"], ["VSS", "Q"]),
        (4200, 4750, [(4560, "Q", "Q")], ["s_fb", "VDD"], ["s_fb", "VSS"]),
    ],
    "TIEHI_X1": [(110, 850, [(480, "VSS", "VSS")], ["VDD", "Y"], ["VSS", "Y"])],
    "TIELO_X1": [(110, 850, [(480, "VDD", "VDD")], ["VDD", "Y"], ["VSS", "Y"])],
}


def _build_transistor_layout(
    *,
    cell_name: str,
    sites: int,
    poly_fingers: int,
    pin_defs: list[tuple[str, str, int, int, float, bool]],
) -> tuple[dict[str, PinSpec], dict[str, list[list[int]]]]:
    """Construct physical switch-level 130 nm CMOS layout rectangles [x0, y0, x1, y1] in nm."""
    w = sites * SITE_WIDTH_NM
    h = ROW_HEIGHT_NM

    nwell: list[list[int]] = [[0, NWELL_SPLIT_Y_NM, w, h]]
    prboundary: list[list[int]] = [[0, 0, w, h]]
    met1: list[list[int]] = [
        [0, RAIL_SETBACK_NM, w, RAIL_HEIGHT_NM],
        [0, h - RAIL_HEIGHT_NM, w, h - RAIL_SETBACK_NM],
    ]
    islands = _SWITCH_CELL_ISLANDS.get(cell_name, []) if poly_fingers > 0 else []
    diff: list[list[int]] = []
    psdm: list[list[int]] = [[40, 1640, w - 40, 2180]] if islands else []
    nsdm: list[list[int]] = [[40, 540, w - 40, 1080]] if islands else []
    poly: list[list[int]] = []
    licon: list[list[int]] = []

    net_boxes: dict[str, list[list[int]]] = {"VDD": [met1[1]], "VSS": [met1[0]]}
    poly_net_boxes: dict[str, list[list[int]]] = {}
    net_terms: dict[str, list[tuple[int, int]]] = {}

    def _add_poly(pnet: str, pbox: list[int]) -> None:
        poly.append(pbox)
        poly_net_boxes.setdefault(pnet, []).append(pbox)

    def _add_m1(net: str, box: list[int]) -> None:
        met1.append(box)
        net_boxes.setdefault(net, []).append(box)

    pins: dict[str, PinSpec] = {}
    for pname, pdir, px, py, pcap, is_clk in pin_defs:
        pins[pname] = PinSpec(
            name=pname,
            direction=pdir,
            x_nm=px,
            y_nm=py,
            cap_ff=pcap,
            is_clock=is_clk,
        )
        _add_m1(pname, [px - 110, py - 110, px + 110, py + 110])
        net_terms.setdefault(pname, []).append((px, py))

    tapped_vdd = False
    tapped_vss = False
    for dx0, dx1, fingers, p_nets, n_nets in islands:
        diff.append([dx0, 1740, dx1, 2080])
        diff.append([dx0, 640, dx1, 980])
        f_xs = [f[0] for f in fingers]
        sd_xs: list[int] = [(dx0 + (f_xs[0] - 65)) // 2]
        for j in range(len(f_xs) - 1):
            sd_xs.append(((f_xs[j] + 65) + (f_xs[j + 1] - 65)) // 2)
        sd_xs.append(((f_xs[-1] + 65) + dx1) // 2)

        skip_next = False
        for j, (px, pg_net, ng_net) in enumerate(fingers):
            if skip_next:
                skip_next = False
                continue
            if (
                pg_net != ng_net
                and j + 1 < len(fingers)
                and fingers[j + 1][1] == ng_net
                and fingers[j + 1][2] == pg_net
            ):
                px1 = fingers[j + 1][0]
                skip_next = True
                _add_poly(ng_net, [px - 65, 540, px + 65, 1370])
                _add_poly(ng_net, [px - 65, 1290, px1 + 65, 1370])
                _add_poly(ng_net, [px1 - 65, 1290, px1 + 65, 2180])
                _add_poly(ng_net, [px1 - 65, 1540, px1 + 65, 1660])
                licon.append(_licon_box(px1, 1600))
                _add_m1(ng_net, [px1 - 48, 1552, px1 + 48, 1648])
                net_terms.setdefault(ng_net, []).append((px1, 1600))

                _add_poly(pg_net, [px - 65, 1540, px + 65, 2180])
                licon.append(_licon_box(px, 1600))
                _add_m1(pg_net, [px - 48, 1552, px + 48, 1648])
                net_terms.setdefault(pg_net, []).append((px, 1600))

                _add_poly(pg_net, [px1 - 65, 540, px1 + 65, 1180])
                licon.append(_licon_box(px1, 1120))
                _add_m1(pg_net, [px1 - 48, 1072, px1 + 48, 1168])
                net_terms.setdefault(pg_net, []).append((px1, 1120))
            elif pg_net == ng_net:
                _add_poly(pg_net, [px - 65, 540, px + 65, 2180])
                gy = 1280 if (j % 2 == 0) else 1400
                for c_gy in (gy, 1140, 1580, 1220, 1500):
                    tc = [px - 90, c_gy - 90, px + 90, c_gy + 90]
                    conflict = any(
                        on != pg_net
                        and any(max(tc[0], ob[0]) <= min(tc[2], ob[2]) + 15 and max(tc[1], ob[1]) <= min(tc[3], ob[3]) + 15 for ob in obs)
                        for on, obs in net_boxes.items()
                    )
                    if not conflict:
                        gy = c_gy
                        break
                _add_poly(pg_net, [px - 65, gy - 65, px + 65, gy + 65])
                licon.append(_licon_box(px, gy))
                if pg_net == "VSS":
                    _add_m1("VSS", [px - 90, RAIL_HEIGHT_NM, px + 90, gy + 90])
                elif pg_net == "VDD":
                    _add_m1("VDD", [px - 90, gy - 90, px + 90, h - RAIL_HEIGHT_NM])
                else:
                    _add_m1(pg_net, [px - 48, gy - 48, px + 48, gy + 48])
                    net_terms.setdefault(pg_net, []).append((px, gy))
            else:
                ngy = 1130
                _add_poly(ng_net, [px - 65, 540, px + 65, ngy + 65])
                licon.append(_licon_box(px, ngy))
                _add_m1(ng_net, [px - 48, ngy - 48, px + 48, ngy + 48])
                net_terms.setdefault(ng_net, []).append((px, ngy))

                pgy = 1590
                _add_poly(pg_net, [px - 65, pgy - 65, px + 65, 2180])
                licon.append(_licon_box(px, pgy))
                _add_m1(pg_net, [px - 48, pgy - 48, px + 48, pgy + 48])
                net_terms.setdefault(pg_net, []).append((px, pgy))

        for k, sx in enumerate(sd_xs):
            pn = p_nets[k]
            nn = n_nets[k]
            licon.append(_licon_box(sx, 1910))
            licon.append(_licon_box(sx, 810))
            if pn == "VDD":
                _add_m1("VDD", [sx - 48, 1852, sx + 48, h - RAIL_HEIGHT_NM])
                if not tapped_vdd:
                    diff.append([sx - 65, h - 345, sx + 65, h - 215])
                    licon.append(_licon_box(sx, h - 280))
                    tapped_vdd = True
            else:
                _add_m1(pn, [sx - 48, 1852, sx + 48, 1968])
                net_terms.setdefault(pn, []).append((sx, 1910))

            if nn == "VSS":
                _add_m1("VSS", [sx - 48, RAIL_HEIGHT_NM, sx + 48, 868])
                if not tapped_vss:
                    diff.append([sx - 65, 215, sx + 65, 345])
                    licon.append(_licon_box(sx, 280))
                    tapped_vss = True
            else:
                _add_m1(nn, [sx - 48, 752, sx + 48, 868])
                net_terms.setdefault(nn, []).append((sx, 810))

    if islands:
        step = 15
        half_w = 15
        clr = 12
        pad_m = half_w + clr
        pad_vc = 48 + clr
        gx_max = w // step
        gy_min = (RAIL_HEIGHT_NM + pad_m) // step + 1
        gy_max = (h - RAIL_HEIGHT_NM - pad_m) // step - 1
        py_min = 1035 // step
        py_max = 1685 // step

        multi_nets = [
            (n_k, pts)
            for n_k, pts in net_terms.items()
            if n_k not in ("VDD", "VSS") and len(pts) >= 2
        ]
        multi_nets.sort(
            key=lambda it: (
                0 if it[0] in ("D", "clkb", "clkb2") else 1,
                max(p[0] for p in it[1]) - min(p[0] for p in it[1]),
            )
        )
        underpass_poly_boxes: dict[str, list[list[int]]] = {}

        for net_k, pts in multi_nets:
            blocked_m1 = [[False] * (gy_max + 2) for _ in range(gx_max + 2)]
            other_m1 = [b for ok, obs in net_boxes.items() if ok != net_k for b in obs]
            for ob in other_m1:
                x_lo = max(3, (ob[0] - pad_m) // step + 1)
                x_hi = min(gx_max - 3, (ob[2] + pad_m - 1) // step)
                y_lo = max(gy_min, (ob[1] - pad_m) // step + 1)
                y_hi = min(gy_max, (ob[3] + pad_m - 1) // step)
                for gx in range(x_lo, x_hi + 1):
                    row_b = blocked_m1[gx]
                    for gy in range(y_lo, y_hi + 1):
                        row_b[gy] = True

            blocked_poly = [[True] * (gy_max + 2) for _ in range(gx_max + 2)]
            for gx in range(4, gx_max - 3):
                row_p = blocked_poly[gx]
                for gy in range(py_min, py_max + 1):
                    row_p[gy] = False
            other_poly = [
                *(b for ok, obs in poly_net_boxes.items() if ok != net_k for b in obs),
                *(b for ok, obs in underpass_poly_boxes.items() if ok != net_k for b in obs),
            ]
            for pb in other_poly:
                x_lo = max(4, (pb[0] - pad_m) // step + 1)
                x_hi = min(gx_max - 4, (pb[2] + pad_m - 1) // step)
                y_lo = max(py_min, (pb[1] - pad_m) // step + 1)
                y_hi = min(py_max, (pb[3] + pad_m - 1) // step)
                for gx in range(x_lo, x_hi + 1):
                    row_p = blocked_poly[gx]
                    for gy in range(y_lo, y_hi + 1):
                        row_p[gy] = True

            can_via = [[False] * (gy_max + 2) for _ in range(gx_max + 2)]
            for gx in range(5, gx_max - 4):
                row_cv = can_via[gx]
                row_bm = blocked_m1[gx]
                row_bp = blocked_poly[gx]
                for gy in range(py_min, py_max + 1):
                    if not row_bm[gy] and not row_bp[gy]:
                        row_cv[gy] = True
            for ob in (*other_m1, *other_poly):
                x_lo = max(5, (ob[0] - pad_vc) // step + 1)
                x_hi = min(gx_max - 5, (ob[2] + pad_vc - 1) // step)
                y_lo = max(py_min, (ob[1] - pad_vc) // step + 1)
                y_hi = min(py_max, (ob[3] + pad_vc - 1) // step)
                for gx in range(x_lo, x_hi + 1):
                    row_cv = can_via[gx]
                    for gy in range(y_lo, y_hi + 1):
                        row_cv[gy] = False

            for pt_own in pts:
                if any(pb[0] <= pt_own[0] <= pb[2] and pb[1] <= pt_own[1] <= pb[3] for pb in poly_net_boxes.get(net_k, ())):
                    gx_o, gy_o = round(pt_own[0] / step), round(pt_own[1] / step)
                    for dx_v in (-1, 0, 1):
                        for dy_v in (-1, 0, 1):
                            vx_p, vy_p = gx_o + dx_v, gy_o + dy_v
                            if 4 <= vx_p <= gx_max - 3 and py_min <= vy_p <= py_max and not blocked_poly[vx_p][vy_p] and not blocked_m1[vx_p][vy_p]:
                                can_via[vx_p][vy_p] = True

            near_other = [[False] * (gy_max + 2) for _ in range(gx_max + 2)]
            for ok_p, opts in net_terms.items():
                if ok_p != net_k and ok_p not in ("VDD", "VSS"):
                    for opx, opy in opts:
                        x_lo = max(3, (opx - 100 + step - 1) // step)
                        x_hi = min(gx_max - 3, (opx + 100) // step)
                        y_lo = max(gy_min, (opy - 100 + step - 1) // step)
                        y_hi = min(gy_max, (opy + 100) // step)
                        for gx in range(x_lo, x_hi + 1):
                            row_no = near_other[gx]
                            for gy in range(y_lo, y_hi + 1):
                                row_no[gy] = True

            def _nearest_free_m1(px: int, py: int) -> tuple[int, int]:
                own_pads = [mb for mb in net_boxes[net_k] if mb[0] <= px <= mb[2] and mb[1] <= py <= mb[3]]
                gx0 = max(3, min(gx_max - 3, round(px / step)))
                gy0 = max(gy_min, min(gy_max, round(py / step)))
                for r in range(0, 12):
                    for dx in range(-r, r + 1):
                        for dy in range(-r, r + 1):
                            nx, ny = gx0 + dx, gy0 + dy
                            if 3 <= nx <= gx_max - 3 and gy_min <= ny <= gy_max and not blocked_m1[nx][ny]:
                                bx = [nx * step - half_w, ny * step - half_w, nx * step + half_w, ny * step + half_w]
                                if any(_touch2d_box(bx, mb) for mb in own_pads):
                                    return (nx, ny)
                raise RuntimeError(f"{cell_name}: blocked terminal {(px, py)} on net {net_k}")

            def _seed_boxes_into_tree(boxes_in: list[list[int]], tree_out: set[tuple[int, int, int]]) -> None:
                for mb in boxes_in:
                    x_lo = max(3, (mb[0] + step - 1) // step)
                    x_hi = min(gx_max - 3, mb[2] // step)
                    y_lo = max(gy_min, (mb[1] + step - 1) // step)
                    y_hi = min(gy_max, mb[3] // step)
                    for gx in range(x_lo, x_hi + 1):
                        row_bm = blocked_m1[gx]
                        for gy in range(y_lo, y_hi + 1):
                            if not row_bm[gy]:
                                tree_out.add((0, gx, gy))

            tree_nodes: set[tuple[int, int, int]] = set()
            t0 = _nearest_free_m1(*pts[0])
            tree_nodes.add((0, t0[0], t0[1]))
            tb0 = [t0[0] * step - half_w, t0[1] * step - half_w, t0[0] * step + half_w, t0[1] * step + half_w]
            _add_m1(net_k, tb0)
            conn_boxes = [tb0]
            added_cb = True
            while added_cb:
                added_cb = False
                for mb in net_boxes[net_k]:
                    if mb not in conn_boxes and any(_touch2d_box(mb, cb) for cb in conn_boxes):
                        conn_boxes.append(mb)
                        added_cb = True
            _seed_boxes_into_tree(conn_boxes, tree_nodes)

            is_clk_net = net_k in ("clkb", "clkb2", "CLK")
            for pt in pts[1:]:
                added_cb2 = True
                while added_cb2:
                    added_cb2 = False
                    for mb in net_boxes[net_k]:
                        if mb not in conn_boxes and any(_touch2d_box(mb, cb) for cb in conn_boxes):
                            conn_boxes.append(mb)
                            added_cb2 = True
                _seed_boxes_into_tree(conn_boxes, tree_nodes)
                t_xy = _nearest_free_m1(*pt)
                tgt3 = (0, t_xy[0], t_xy[1])
                if any(pb[0] <= pt[0] <= pb[2] and pb[1] <= pt[1] <= pb[3] for pb in poly_net_boxes.get(net_k, ())):
                    for dx_v in (-1, 0, 1):
                        for dy_v in (-1, 0, 1):
                            vx_p, vy_p = t_xy[0] + dx_v, t_xy[1] + dy_v
                            if 4 <= vx_p <= gx_max - 3 and py_min <= vy_p <= py_max and not blocked_poly[vx_p][vy_p] and not blocked_m1[vx_p][vy_p]:
                                can_via[vx_p][vy_p] = True
                tb_pt = [t_xy[0] * step - half_w, t_xy[1] * step - half_w, t_xy[0] * step + half_w, t_xy[1] * step + half_w]
                _add_m1(net_k, tb_pt)

                pq3: list[tuple[int, int, int, int]] = [(0, l_t, x_t, y_t) for (l_t, x_t, y_t) in sorted(tree_nodes)]
                heapq.heapify(pq3)
                dist3: dict[tuple[int, int, int], int] = {c: 0 for c in tree_nodes}
                prev3: dict[tuple[int, int, int], tuple[int, int, int] | None] = {c: None for c in tree_nodes}
                found = tgt3 in prev3
                while pq3:
                    d_u, ul, ux, uy = heapq.heappop(pq3)
                    if (ul, ux, uy) == tgt3:
                        found = True
                        break
                    if d_u > dist3.get((ul, ux, uy), 10**9):
                        continue
                    for vx, vy in ((ux + 1, uy), (ux - 1, uy), (ux, uy + 1), (ux, uy - 1)):
                        if not (3 <= vx <= gx_max - 3 and gy_min <= vy <= gy_max):
                            continue
                        if ul == 0 and blocked_m1[vx][vy]:
                            continue
                        if ul == 1 and blocked_poly[vx][vy]:
                            continue
                        cy_nm = vy * step
                        if ul == 0:
                            step_c = (1 if 1010 <= cy_nm <= 1710 else 12) if is_clk_net else (1 if (cy_nm <= 1040 or cy_nm >= 1680) else 4)
                            if near_other[vx][vy]:
                                step_c += 12
                        else:
                            step_c = 3 if is_clk_net else 14
                        nd = d_u + step_c
                        st_v = (ul, vx, vy)
                        if nd < dist3.get(st_v, 10**9):
                            dist3[st_v] = nd
                            prev3[st_v] = (ul, ux, uy)
                            heapq.heappush(pq3, (nd, ul, vx, vy))
                    if can_via[ux][uy]:
                        vl = 1 - ul
                        nd_v = d_u + 120
                        st_via = (vl, ux, uy)
                        if nd_v < dist3.get(st_via, 10**9):
                            dist3[st_via] = nd_v
                            prev3[st_via] = (ul, ux, uy)
                            heapq.heappush(pq3, (nd_v, vl, ux, uy))
                if not found:
                    raise RuntimeError(f"{cell_name}: failed 2-layer routing net {net_k} to {pt}")
                path3: list[tuple[int, int, int]] = []
                cur3: tuple[int, int, int] | None = tgt3
                while cur3 is not None:
                    path3.append(cur3)
                    cur3 = prev3[cur3]
                tree_nodes.update(path3)
                run_s = run_e = path3[0]

                def _flush_run(rs: tuple[int, int, int], re_pt: tuple[int, int, int]) -> None:
                    bx_r = [
                        min(rs[1], re_pt[1]) * step - half_w,
                        min(rs[2], re_pt[2]) * step - half_w,
                        max(rs[1], re_pt[1]) * step + half_w,
                        max(rs[2], re_pt[2]) * step + half_w,
                    ]
                    if rs[0] == 0:
                        _add_m1(net_k, bx_r)
                        conn_boxes.append(bx_r)
                    else:
                        poly.append(bx_r)
                        underpass_poly_boxes.setdefault(net_k, []).append(bx_r)

                for nxt_p in path3[1:]:
                    if nxt_p[0] != run_e[0]:
                        _flush_run(run_s, run_e)
                        vx_c, vy_c = run_e[1] * step, run_e[2] * step
                        licon.append(_licon_box(vx_c, vy_c))
                        pad_v = [vx_c - 48, vy_c - 48, vx_c + 48, vy_c + 48]
                        _add_m1(net_k, pad_v)
                        conn_boxes.append(pad_v)
                        poly.append(pad_v)
                        underpass_poly_boxes.setdefault(net_k, []).append(pad_v)
                        run_s = run_e = nxt_p
                    elif (run_e[1] == run_s[1] and nxt_p[1] == run_e[1]) or (run_e[2] == run_s[2] and nxt_p[2] == run_e[2]):
                        run_e = nxt_p
                    else:
                        _flush_run(run_s, run_e)
                        run_s = run_e
                        run_e = nxt_p
                _flush_run(run_s, run_e)
                conn_boxes.append(tb_pt)

    polygons: dict[str, list[list[int]]] = {
        "NWELL": nwell,
        "DIFF": diff,
        "PSDM": psdm,
        "NSDM": nsdm,
        "POLY": poly,
        "LICON": licon,
        "MET1": met1,
        "PRBOUNDARY": prboundary,
    }
    return pins, polygons


def _make_cell(
    name: str,
    *,
    sites: int,
    mosfets: int,
    function_expr: str,
    intrinsic_ps: float,
    drive_ps_per_ff: float,
    toggle_energy_fj: float,
    pin_defs: list[tuple[str, str, int, int, float, bool]],
    is_sequential: bool = False,
    is_filler: bool = False,
    is_tie: bool = False,
    setup_ps: float = 0.0,
    hold_ps: float = 0.0,
) -> CellMacro:
    if mosfets % 2 != 0:
        raise ValueError(f"CMOS cell {name} must have an even MOSFET count, got {mosfets}")
    pmos = mosfets // 2
    nmos = mosfets // 2
    fingers = mosfets // 2
    pins, polygons = _build_transistor_layout(
        cell_name=name,
        sites=sites,
        poly_fingers=fingers,
        pin_defs=pin_defs,
    )
    if not is_filler:
        sw_errs = audit_cmos_cell_switch_level(
            name,
            polygons,
            {pn: (ps.x_nm, ps.y_nm) for pn, ps in pins.items()},
            pmos,
            nmos,
        )
        if sw_errs:
            raise RuntimeError(f"CMOS standard cell {name} failed switch-level physical verification: {sw_errs}")
    return CellMacro(
        name=name,
        sites=sites,
        width_nm=sites * SITE_WIDTH_NM,
        height_nm=ROW_HEIGHT_NM,
        pmos_count=pmos,
        nmos_count=nmos,
        mosfet_count=mosfets,
        poly_fingers=fingers,
        is_sequential=is_sequential,
        is_filler=is_filler,
        is_tie=is_tie,
        function_expr=function_expr,
        intrinsic_ps=intrinsic_ps,
        drive_ps_per_ff=drive_ps_per_ff,
        setup_ps=setup_ps,
        hold_ps=hold_ps,
        toggle_energy_fj=toggle_energy_fj,
        pins=pins,
        polygons=polygons,
    )


def _build_library() -> dict[str, CellMacro]:
    cells = [
        _make_cell(
            "INV_X1",
            sites=2,
            mosfets=2,
            function_expr="!A",
            intrinsic_ps=28.0,
            drive_ps_per_ff=5.2,
            toggle_energy_fj=2.1,
            pin_defs=[
                ("A", "input", 480, 1280, 1.6, False),
                ("Y", "output", 740, 1460, 0.0, False),
            ],
        ),
        _make_cell(
            "BUF_X1",
            sites=3,
            mosfets=4,
            function_expr="A",
            intrinsic_ps=46.0,
            drive_ps_per_ff=4.0,
            toggle_energy_fj=3.8,
            pin_defs=[
                ("A", "input", 480, 1280, 1.6, False),
                ("Y", "output", 1200, 1460, 0.0, False),
            ],
        ),
        _make_cell(
            "NAND2_X1",
            sites=3,
            mosfets=4,
            function_expr="!(A & B)",
            intrinsic_ps=36.0,
            drive_ps_per_ff=5.6,
            toggle_energy_fj=3.1,
            pin_defs=[
                ("A", "input", 480, 1280, 1.9, False),
                ("B", "input", 960, 1400, 1.9, False),
                ("Y", "output", 1220, 1140, 0.0, False),
            ],
        ),
        _make_cell(
            "NOR2_X1",
            sites=3,
            mosfets=4,
            function_expr="!(A | B)",
            intrinsic_ps=42.0,
            drive_ps_per_ff=6.4,
            toggle_energy_fj=3.3,
            pin_defs=[
                ("A", "input", 480, 1280, 2.1, False),
                ("B", "input", 960, 1400, 2.1, False),
                ("Y", "output", 1220, 1580, 0.0, False),
            ],
        ),
        _make_cell(
            "NAND3_X1",
            sites=4,
            mosfets=6,
            function_expr="!(A & B & C)",
            intrinsic_ps=48.0,
            drive_ps_per_ff=6.5,
            toggle_energy_fj=4.2,
            pin_defs=[
                ("A", "input", 480, 1280, 2.1, False),
                ("B", "input", 960, 1400, 2.1, False),
                ("C", "input", 1440, 1280, 2.1, False),
                ("Y", "output", 1700, 1580, 0.0, False),
            ],
        ),
        _make_cell(
            "NOR3_X1",
            sites=4,
            mosfets=6,
            function_expr="!(A | B | C)",
            intrinsic_ps=58.0,
            drive_ps_per_ff=7.6,
            toggle_energy_fj=4.5,
            pin_defs=[
                ("A", "input", 480, 1280, 2.3, False),
                ("B", "input", 960, 1400, 2.3, False),
                ("C", "input", 1440, 1280, 2.3, False),
                ("Y", "output", 1700, 1140, 0.0, False),
            ],
        ),
        _make_cell(
            "AOI21_X1",
            sites=4,
            mosfets=6,
            function_expr="!((A1 & A2) | B)",
            intrinsic_ps=52.0,
            drive_ps_per_ff=6.4,
            toggle_energy_fj=4.4,
            pin_defs=[
                ("A1", "input", 480, 1280, 2.1, False),
                ("A2", "input", 960, 1400, 2.1, False),
                ("B", "input", 1440, 1280, 2.1, False),
                ("Y", "output", 1700, 1560, 0.0, False),
            ],
        ),
        _make_cell(
            "OAI21_X1",
            sites=4,
            mosfets=6,
            function_expr="!((A1 | A2) & B)",
            intrinsic_ps=54.0,
            drive_ps_per_ff=6.6,
            toggle_energy_fj=4.5,
            pin_defs=[
                ("A1", "input", 480, 1280, 2.1, False),
                ("A2", "input", 960, 1400, 2.1, False),
                ("B", "input", 1440, 1280, 2.1, False),
                ("Y", "output", 1700, 1160, 0.0, False),
            ],
        ),
        _make_cell(
            "AOI22_X1",
            sites=5,
            mosfets=8,
            function_expr="!((A1 & A2) | (B1 & B2))",
            intrinsic_ps=62.0,
            drive_ps_per_ff=6.8,
            toggle_energy_fj=5.4,
            pin_defs=[
                ("A1", "input", 480, 1280, 2.2, False),
                ("A2", "input", 960, 1400, 2.2, False),
                ("B1", "input", 1440, 1280, 2.2, False),
                ("B2", "input", 1920, 1400, 2.2, False),
                ("Y", "output", 2180, 1140, 0.0, False),
            ],
        ),
        _make_cell(
            "OAI22_X1",
            sites=5,
            mosfets=8,
            function_expr="!((A1 | A2) & (B1 | B2))",
            intrinsic_ps=64.0,
            drive_ps_per_ff=7.0,
            toggle_energy_fj=5.5,
            pin_defs=[
                ("A1", "input", 480, 1280, 2.2, False),
                ("A2", "input", 960, 1400, 2.2, False),
                ("B1", "input", 1440, 1280, 2.2, False),
                ("B2", "input", 1920, 1400, 2.2, False),
                ("Y", "output", 2180, 1580, 0.0, False),
            ],
        ),
        _make_cell(
            "XOR2_X1",
            sites=6,
            mosfets=10,
            function_expr="(A ^ B)",
            intrinsic_ps=78.0,
            drive_ps_per_ff=5.5,
            toggle_energy_fj=7.2,
            pin_defs=[
                ("A", "input", 640, 1280, 2.6, False),
                ("B", "input", 1600, 1400, 2.6, False),
                ("Y", "output", 2560, 1280, 0.0, False),
            ],
        ),
        _make_cell(
            "MUX2_X1",
            sites=5,
            mosfets=8,
            function_expr="((!S & A) | (S & B))",
            intrinsic_ps=68.0,
            drive_ps_per_ff=5.4,
            toggle_energy_fj=6.0,
            pin_defs=[
                ("A", "input", 480, 1280, 2.3, False),
                ("B", "input", 1200, 1400, 2.3, False),
                ("S", "input", 1760, 1280, 2.5, False),
                ("Y", "output", 2180, 1540, 0.0, False),
            ],
        ),
        _make_cell(
            "DFF_P",
            sites=10,
            mosfets=20,
            function_expr="IQ",
            intrinsic_ps=95.0,
            drive_ps_per_ff=4.8,
            toggle_energy_fj=12.5,
            is_sequential=True,
            setup_ps=38.0,
            hold_ps=12.0,
            pin_defs=[
                ("D", "input", 600, 1280, 1.8, False),
                ("CLK", "input", 2400, 1420, 2.4, True),
                ("Q", "output", 4460, 1340, 0.0, False),
            ],
        ),
        _make_cell(
            "TIEHI_X1",
            sites=2,
            mosfets=2,
            function_expr="1",
            intrinsic_ps=0.0,
            drive_ps_per_ff=6.0,
            toggle_energy_fj=0.1,
            is_tie=True,
            pin_defs=[
                ("Y", "output", 720, 1560, 0.0, False),
            ],
        ),
        _make_cell(
            "TIELO_X1",
            sites=2,
            mosfets=2,
            function_expr="0",
            intrinsic_ps=0.0,
            drive_ps_per_ff=6.0,
            toggle_energy_fj=0.1,
            is_tie=True,
            pin_defs=[
                ("Y", "output", 720, 1120, 0.0, False),
            ],
        ),
        _make_cell(
            "FILL_X1",
            sites=1,
            mosfets=0,
            function_expr="",
            intrinsic_ps=0.0,
            drive_ps_per_ff=0.0,
            toggle_energy_fj=0.0,
            is_filler=True,
            pin_defs=[],
        ),
    ]
    return {c.name: c for c in cells}


CELL_LIBRARY: dict[str, CellMacro] = _build_library()
SYNTH_CELL_NAMES: frozenset[str] = frozenset(
    name for name, macro in CELL_LIBRARY.items() if not macro.is_filler
)
