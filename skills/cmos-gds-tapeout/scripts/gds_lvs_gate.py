#!/usr/bin/env python3
"""Standalone IEEE Binary GDSII, 130 nm CMOS Gate Netlist & Raw-Polygon 3D LVS Gate.

Works 100% standalone using ONLY the Python standard library—even when copied outside
the repository to `$HOME/.claude/skills/` or `$HOME/.codex/skills/`. Decodes IBM System/360
excess-64 hexadecimal `REAL8` database units, audits post-synthesis CMOS gate netlists
for `$` internal cells or `DLATCH` primitives, and flattens `SREF` `MET1` cell pads/rails
plus top-level `VIA1`/`MET2`/`VIA2`/`MET3` `BOUNDARY` records via 3D Union-Find with
ZERO unphysical `VIA1<->VIA2` shortcut. Exits 0 when clean and exits 2 on any violation.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import struct
from typing import Any, NoReturn

GDS_USER_UNIT_EXPECTED: float = 1e-3
GDS_DBU_METERS_EXPECTED: float = 1e-9
DEFAULT_ROW_HEIGHT_NM: int = 2720
DEFAULT_RAIL_HEIGHT_NM: int = 480

# SkyWater / Open-CMOS 130 nm layer conventions (primary) + classic MOSIS fallback
SKYWATER_130_LAYERS: dict[str, tuple[int, int]] = {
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

DEFAULT_CMOS130_POLY_FINGERS: dict[str, int] = {
    "INV_X1": 1,
    "BUF_X1": 2,
    "NAND2_X1": 2,
    "NOR2_X1": 2,
    "NAND3_X1": 3,
    "NOR3_X1": 3,
    "AOI21_X1": 3,
    "OAI21_X1": 3,
    "AOI22_X1": 4,
    "OAI22_X1": 4,
    "XOR2_X1": 5,
    "MUX2_X1": 4,
    "DFF_P": 10,
    "TIEHI_X1": 1,
    "TIELO_X1": 1,
}
GENERIC_CMOS_LAYERS: dict[str, tuple[int, int]] = {
    "MET1": (16, 0),
    "VIA1": (19, 0),
    "MET2": (20, 0),
    "VIA2": (29, 0),
    "MET3": (30, 0),
    "PRBOUNDARY": (81, 4),
}

ALLOWED_CMOS130_CELLS: frozenset[str] = frozenset(
    {
        "INV_X1",
        "BUF_X1",
        "NAND2_X1",
        "NOR2_X1",
        "NAND3_X1",
        "NOR3_X1",
        "AOI21_X1",
        "OAI21_X1",
        "AOI22_X1",
        "OAI22_X1",
        "XOR2_X1",
        "MUX2_X1",
        "DFF_P",
        "TIEHI_X1",
        "TIELO_X1",
        "FILL_X1",
    }
)

# Built-in fallback intra-cell MET1 pin coordinates (nm) for 130 nm Open-CMOS cells
DEFAULT_CMOS130_PINS: dict[str, dict[str, tuple[int, int]]] = {
    "INV_X1": {"A": (480, 1280), "Y": (740, 1460)},
    "BUF_X1": {"A": (480, 1280), "Y": (1200, 1460)},
    "NAND2_X1": {"A": (480, 1280), "B": (960, 1400), "Y": (1220, 1140)},
    "NOR2_X1": {"A": (480, 1280), "B": (960, 1400), "Y": (1220, 1580)},
    "NAND3_X1": {"A": (480, 1280), "B": (960, 1400), "C": (1440, 1280), "Y": (1700, 1580)},
    "NOR3_X1": {"A": (480, 1280), "B": (960, 1400), "C": (1440, 1280), "Y": (1700, 1140)},
    "AOI21_X1": {"A1": (480, 1280), "A2": (960, 1400), "B": (1440, 1280), "Y": (1700, 1560)},
    "OAI21_X1": {"A1": (480, 1280), "A2": (960, 1400), "B": (1440, 1280), "Y": (1700, 1160)},
    "AOI22_X1": {
        "A1": (480, 1280),
        "A2": (960, 1400),
        "B1": (1440, 1280),
        "B2": (1920, 1400),
        "Y": (2180, 1140),
    },
    "OAI22_X1": {
        "A1": (480, 1280),
        "A2": (960, 1400),
        "B1": (1440, 1280),
        "B2": (1920, 1400),
        "Y": (2180, 1580),
    },
    "XOR2_X1": {"A": (640, 1280), "B": (1600, 1400), "Y": (2560, 1280)},
    "MUX2_X1": {"A": (480, 1280), "B": (1200, 1400), "S": (1760, 1280), "Y": (2180, 1540)},
    "DFF_P": {"D": (600, 1280), "CLK": (2400, 1420), "Q": (4460, 1340)},
    "TIEHI_X1": {"Y": (720, 1560)},
    "TIELO_X1": {"Y": (720, 1120)},
}

_VERILOG_DECL_KW: frozenset[str] = frozenset(
    {
        "accept_on", "alias", "always", "always_comb", "always_ff", "always_latch", "and", "assert",
        "assign", "assume", "automatic", "before", "begin", "bind", "bins", "binsof", "bit", "break",
        "buf", "bufif0", "bufif1", "byte", "case", "casex", "casez", "cell", "chandle", "checker",
        "class", "clocking", "cmos", "config", "const", "constraint", "context", "continue", "cover",
        "covergroup", "coverpoint", "cross", "deassign", "default", "defparam", "design", "disable",
        "dist", "do", "edge", "else", "end", "endcase", "endchecker", "endclass", "endclocking",
        "endconfig", "endfunction", "endgenerate", "endgroup", "endinterface", "endmodule", "endpackage",
        "endprimitive", "endprogram", "endproperty", "endspecify", "endsequence", "endtable", "endtask",
        "enum", "event", "eventually", "expect", "export", "extends", "extern", "final", "first_match",
        "for", "force", "foreach", "forever", "fork", "forkjoin", "function", "generate", "genvar",
        "global", "highz0", "highz1", "if", "iff", "ifnone", "ignore_bins", "illegal_bins", "implements",
        "implies", "import", "incdir", "include", "initial", "inout", "input", "inside", "instance",
        "int", "integer", "interconnect", "interface", "intersect", "join", "join_any", "join_none",
        "large", "let", "liblist", "library", "local", "localparam", "logic", "longint", "macromodule",
        "matches", "medium", "modport", "module", "nand", "negedge", "nettype", "new", "nexttime",
        "nmos", "nor", "noshowcancelled", "not", "notif0", "notif1", "null", "or", "output", "package",
        "packed", "parameter", "pmos", "posedge", "primitive", "priority", "program", "property",
        "protected", "pull0", "pull1", "pulldown", "pullup", "pulsestyle_ondetect", "pulsestyle_onevent",
        "pure", "rand", "randc", "randcase", "randsequence", "rcmos", "real", "realtime", "ref", "reg",
        "reject_on", "release", "repeat", "restrict", "return", "rnmos", "rpmos", "rtran", "rtranif0",
        "rtranif1", "s_always", "s_eventually", "s_nexttime", "s_until", "s_until_with", "scalared",
        "sequence", "shortint", "shortreal", "showcancelled", "signed", "small", "soft", "solve",
        "specify", "specparam", "static", "string", "strong", "strong0", "strong1", "struct", "super",
        "supply0", "supply1", "sync_accept_on", "sync_reject_on", "table", "tagged", "task", "this",
        "throughout", "time", "timeprecision", "timeunit", "tran", "tranif0", "tranif1", "tri", "tri0",
        "tri1", "triand", "trior", "trireg", "type", "typedef", "union", "unique", "unique0", "unsigned",
        "until", "until_with", "untyped", "use", "uwire", "var", "vectored", "virtual", "void", "wait",
        "wait_order", "wand", "weak", "weak0", "weak1", "while", "wildcard", "wire", "with", "within",
        "wor", "xnor", "xor",
    }
)


def encode_gds_real8(value: float) -> bytes:
    """Encode a Python float into 8-byte big-endian IBM System/360 excess-64 base-16 `REAL8`."""
    if value == 0.0:
        return b"\x00" * 8
    if not math.isfinite(value):
        raise ValueError(f"Cannot encode non-finite float {value!r} as GDSII REAL8")
    sign_bit = 0x80 if value < 0.0 else 0x00
    aval = abs(value)
    exp16 = int(math.floor(math.log(aval, 16.0))) + 1
    while aval >= (16.0 ** exp16):
        exp16 += 1
    while aval < (16.0 ** (exp16 - 1)):
        exp16 -= 1
    frac = aval / (16.0 ** exp16)
    mant = int(round(frac * float(1 << 56)))
    if mant >= (1 << 56):
        mant >>= 4
        exp16 += 1
    biased_exp = exp16 + 64
    if not (0 <= biased_exp <= 127):
        raise OverflowError(f"GDSII REAL8 exponent out of range for {value!r}")
    return bytes([sign_bit | biased_exp]) + mant.to_bytes(7, byteorder="big")


def decode_gds_real8(raw8: bytes) -> float:
    """Decode 8-byte big-endian IBM System/360 excess-64 base-16 `REAL8` into a Python float."""
    if len(raw8) != 8:
        raise ValueError(f"GDSII REAL8 requires 8 bytes, got {len(raw8)}")
    if raw8 == b"\x00" * 8:
        return 0.0
    sign = -1.0 if (raw8[0] & 0x80) else 1.0
    exp16 = (raw8[0] & 0x7F) - 64
    mant = int.from_bytes(raw8[1:8], byteorder="big")
    if mant == 0:
        return 0.0
    return sign * (mant / float(1 << 56)) * (16.0 ** exp16)


def _check_json_nesting_depth(raw_json: str, max_depth: int = 128) -> None:
    """Reject pathologically nested JSON brackets/braces in O(N) before `json.loads`."""
    depth = 0
    in_str = False
    esc = False
    for ch in raw_json:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch in "[{":
                depth += 1
                if depth > max_depth:
                    raise ValueError(f"JSON nesting depth exceeds maximum allowed ({max_depth})")
            elif ch in "]}":
                depth = max(0, depth - 1)


def _decompose_gds_ortho_polygon(xy: list[tuple[int, int]]) -> list[list[int]]:
    """Validate a closed simple orthogonal GDSII `BOUNDARY` and decompose it into exact interior rectangles."""
    if len(xy) < 5 or xy[0] != xy[-1]:
        raise ValueError(f"Unclosed or <5-vertex orthogonal GDSII BOUNDARY (vertices={len(xy)})")
    pts = xy[:-1]
    m_raw = len(pts)
    for i_p in range(m_raw):
        ax, ay = pts[i_p]
        bx, by = pts[(i_p + 1) % m_raw]
        if ax == bx and ay == by:
            raise ValueError("Zero-length edge in GDSII BOUNDARY")
        if ax != bx and ay != by:
            raise ValueError("Non-orthogonal diagonal edge in GDSII BOUNDARY")

    ring: list[tuple[int, int]] = []
    for i_p in range(m_raw):
        prev_pt = pts[(i_p - 1) % m_raw]
        cur_pt = pts[i_p]
        nxt_pt = pts[(i_p + 1) % m_raw]
        dx1, dy1 = cur_pt[0] - prev_pt[0], cur_pt[1] - prev_pt[1]
        dx2, dy2 = nxt_pt[0] - cur_pt[0], nxt_pt[1] - cur_pt[1]
        if (dx1 == 0 and dx2 == 0) or (dy1 == 0 and dy2 == 0):
            if dx1 * dx2 < 0 or dy1 * dy2 < 0:
                raise ValueError("Collinear 180-degree foldback needle in GDSII BOUNDARY")
            continue
        ring.append(cur_pt)

    k = len(ring)
    if k < 4 or (k % 2) != 0:
        raise ValueError("Degenerate orthogonal GDSII BOUNDARY ring")
    if k == 4:
        xs = [p[0] for p in ring]
        ys = [p[1] for p in ring]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        if x1 <= x0 or y1 <= y0:
            raise ValueError("Zero-span GDSII rectangle BOUNDARY")
        return [[x0, y0, x1, y1]]

    edges = [(ring[i_r], ring[(i_r + 1) % k]) for i_r in range(k)]
    edge_boxes = [(min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])) for a, b in edges]
    for i_e in range(k):
        ex0, ey0, ex1, ey1 = edge_boxes[i_e]
        for j_e in range(i_e + 2, k):
            if i_e == 0 and j_e == k - 1:
                continue
            fx0, fy0, fx1, fy1 = edge_boxes[j_e]
            if ex0 <= fx1 and ex1 >= fx0 and ey0 <= fy1 and ey1 >= fy0:
                raise ValueError("Self-intersecting or self-touching GDSII BOUNDARY polygon")

    shoelace2 = sum(
        ring[i_r][0] * ring[(i_r + 1) % k][1] - ring[(i_r + 1) % k][0] * ring[i_r][1]
        for i_r in range(k)
    )
    if shoelace2 == 0:
        raise ValueError("Zero-area GDSII BOUNDARY polygon")

    ys_u = sorted({p[1] for p in ring})
    v_edges = sorted((a[0], min(a[1], b[1]), max(a[1], b[1])) for a, b in edges if a[0] == b[0])
    rects: list[list[int]] = []
    for r_i in range(len(ys_u) - 1):
        ya, yb = ys_u[r_i], ys_u[r_i + 1]
        active_xs = [vx for vx, vy0, vy1 in v_edges if vy0 <= ya and yb <= vy1]
        if len(active_xs) % 2 != 0:
            raise ValueError("Invalid scanline parity in GDSII BOUNDARY polygon")
        for t_i in range(0, len(active_xs), 2):
            xa, xb = active_xs[t_i], active_xs[t_i + 1]
            if xb <= xa:
                raise ValueError("Zero-width scanline slab in GDSII BOUNDARY polygon")
            rects.append([xa, ya, xb, yb])

    area_rects2 = sum((rx1 - rx0) * (ry1 - ry0) for rx0, ry0, rx1, ry1 in rects) * 2
    if not rects or area_rects2 != abs(shoelace2):
        raise ValueError("GDSII BOUNDARY scanline decomposition area mismatch")
    return rects


def parse_gdsii_stream(gds_bytes: bytes) -> dict[str, Any]:
    """Strictly parse an IEEE binary `.gds` stream into structures, SREFs, boundaries, and texts."""
    if len(gds_bytes) < 16:
        raise ValueError("GDSII stream shorter than 16 bytes")

    first_len, first_rtype, first_dtype = struct.unpack_from(">HBB", gds_bytes, 0)
    if (first_rtype, first_dtype) != (0x00, 0x02) or first_len != 6:
        raise ValueError(
            f"Missing GDSII HEADER (0x0002): got rtype=0x{first_rtype:02x}, dtype=0x{first_dtype:02x}, len={first_len}"
        )

    offset = 0
    n_bytes = len(gds_bytes)
    record_count = 0
    version: int | None = None
    saw_header = False
    saw_bgnlib = False
    saw_libname = False
    libname = ""
    saw_units = False
    user_unit = 0.0
    dbu_meters = 0.0
    saw_endlib = False

    def _decode_gds_ascii_strict(raw_pl: bytes, rec_lbl: str) -> str:
        if not raw_pl:
            raise ValueError(f"Empty GDSII {rec_lbl} ASCII record")
        trimmed = raw_pl[:-1] if raw_pl.endswith(b"\x00") else raw_pl
        if not trimmed or b"\x00" in trimmed or any(b < 0x20 or b > 0x7E for b in trimmed):
            raise ValueError(f"Malformed or embedded-NUL GDSII {rec_lbl} ASCII payload")
        return trimmed.decode("ascii")

    structures: dict[str, dict[str, Any]] = {}
    cur_str: dict[str, Any] | None = None
    cur_el: dict[str, Any] | None = None

    while offset < n_bytes:
        if offset + 4 > n_bytes:
            raise ValueError(f"Truncated GDSII record header at byte {offset}")
        rec_len, rtype, dtype = struct.unpack_from(">HBB", gds_bytes, offset)
        if rec_len < 4 or (rec_len % 2) != 0:
            raise ValueError(f"Invalid GDSII record length {rec_len} at byte {offset}")
        if offset + rec_len > n_bytes:
            raise ValueError(f"Truncated GDSII record payload at byte {offset} (len={rec_len})")
        payload = gds_bytes[offset + 4 : offset + rec_len]
        offset += rec_len
        record_count += 1
        if rtype in (0x09, 0x0B, 0x2D, 0x1A, 0x1B, 0x1C):
            raise ValueError(f"Unsupported GDSII record type 0x{rtype:02x}")

        if rtype == 0x00:
            if saw_header or record_count != 1 or dtype != 0x02 or len(payload) != 2:
                raise ValueError("Malformed or duplicate HEADER (0x0002) record")
            (version,) = struct.unpack(">h", payload[:2])
            if version <= 0 or version > 700:
                raise ValueError(f"Invalid GDSII HEADER version {version} (expected 1..700)")
            saw_header = True
        elif rtype == 0x01:
            if not saw_header or saw_bgnlib or saw_libname or saw_units or cur_str is not None or structures or dtype != 0x02 or len(payload) != 24:
                raise ValueError("Malformed, out-of-order, or duplicate BGNLIB (0x0102) record")
            saw_bgnlib = True
        elif rtype == 0x02:
            if not saw_bgnlib or saw_libname or saw_units or cur_str is not None or structures or dtype != 0x06:
                raise ValueError("Malformed, out-of-order, or duplicate LIBNAME (0x0206) record")
            libname = _decode_gds_ascii_strict(payload, "LIBNAME")
            saw_libname = True
        elif rtype == 0x03:
            if not (saw_bgnlib and saw_libname) or saw_units or cur_str is not None or structures:
                raise ValueError("Duplicate, out-of-order, or in-structure GDSII UNITS (0x0305) record")
            if dtype != 0x05 or len(payload) != 16:
                raise ValueError(f"Invalid GDSII UNITS record (dtype=0x{dtype:02x}, len={len(payload)})")
            user_unit = decode_gds_real8(payload[:8])
            dbu_meters = decode_gds_real8(payload[8:16])
            saw_units = True
        elif rtype == 0x05:
            if not (saw_header and saw_bgnlib and saw_libname and saw_units):
                raise ValueError("GDSII BGNSTR encountered before mandatory HEADER/BGNLIB/LIBNAME/UNITS")
            if dtype != 0x02 or len(payload) != 24:
                raise ValueError(f"Malformed BGNSTR record (dtype=0x{dtype:02x}, len={len(payload)})")
            if cur_str is not None or cur_el is not None:
                raise ValueError("Nested or unclosed BGNSTR/element in GDSII stream")
            cur_str = {"name": "", "boundaries": [], "srefs": [], "texts": []}
        elif rtype == 0x06:
            if cur_str is None or cur_el is not None or dtype != 0x06:
                raise ValueError("STRNAME encountered outside BGNSTR or with invalid datatype")
            if cur_str["name"] or cur_str["boundaries"] or cur_str["srefs"] or cur_str["texts"]:
                raise ValueError("Out-of-order or duplicate STRNAME inside single BGNSTR..ENDSTR structure")
            sname = _decode_gds_ascii_strict(payload, "STRNAME")
            if sname in structures:
                raise ValueError(f"Duplicate GDSII structure definition STRNAME={sname!r}")
            cur_str["name"] = sname
            structures[sname] = cur_str
        elif rtype == 0x07:
            if dtype != 0x00 or len(payload) != 0:
                raise ValueError("Malformed ENDSTR (0x0700) record")
            if cur_str is None or cur_el is not None:
                raise ValueError("Orphaned ENDSTR or unclosed element before ENDSTR")
            if not cur_str["name"]:
                raise ValueError("Anonymous BGNSTR..ENDSTR missing STRNAME record")
            cur_str = None
        elif rtype == 0x08:
            if cur_str is None or not cur_str["name"] or cur_el is not None or dtype != 0x00 or len(payload) != 0:
                raise ValueError("Malformed BOUNDARY (0x0800) or before STRNAME / outside BGNSTR")
            cur_el = {"kind": "boundary", "stage": 0, "layer": None, "datatype": None, "xy": None}
        elif rtype == 0x0A:
            if cur_str is None or not cur_str["name"] or cur_el is not None or dtype != 0x00 or len(payload) != 0:
                raise ValueError("Malformed SREF (0x0A00) or before STRNAME / outside BGNSTR")
            cur_el = {"kind": "sref", "stage": 0, "sname": None, "xy": None}
        elif rtype == 0x0C:
            if cur_str is None or not cur_str["name"] or cur_el is not None or dtype != 0x00 or len(payload) != 0:
                raise ValueError("Malformed TEXT (0x0C00) or before STRNAME / outside BGNSTR")
            cur_el = {"kind": "text", "stage": 0, "layer": None, "texttype": 0, "saw_tt": False, "xy": None, "string": None}
        elif rtype == 0x0D:
            if cur_el is None or cur_el["kind"] not in ("boundary", "text") or cur_el["layer"] is not None or cur_el["stage"] >= 3:
                raise ValueError("Orphaned, out-of-order, or duplicate LAYER (0x0D02) record")
            if dtype != 0x02 or len(payload) != 2:
                raise ValueError("Malformed LAYER (0x0D02) record payload")
            (lv_g,) = struct.unpack(">h", payload[:2])
            if lv_g < 0 or lv_g > 1023:
                raise ValueError(f"Out-of-range or negative GDSII LAYER {lv_g}")
            cur_el["layer"] = lv_g
            cur_el["stage"] = 3
        elif rtype == 0x0E:
            if cur_el is None or cur_el["kind"] != "boundary" or cur_el["datatype"] is not None or cur_el["stage"] != 3:
                raise ValueError("Orphaned, out-of-order, or duplicate DATATYPE (0x0E02) record")
            if dtype != 0x02 or len(payload) != 2:
                raise ValueError("Malformed DATATYPE (0x0E02) record payload")
            (dt_g,) = struct.unpack(">h", payload[:2])
            if dt_g < 0 or dt_g > 1023:
                raise ValueError(f"Out-of-range or negative GDSII DATATYPE {dt_g}")
            cur_el["datatype"] = dt_g
            cur_el["stage"] = 4
        elif rtype == 0x16:
            if cur_el is None or cur_el["kind"] != "text" or cur_el.get("saw_tt") or cur_el["stage"] != 3:
                raise ValueError("Orphaned, out-of-order, or duplicate TEXTTYPE (0x1602) record")
            if dtype != 0x02 or len(payload) != 2:
                raise ValueError("Malformed TEXTTYPE (0x1602) record payload")
            (tt_g,) = struct.unpack(">h", payload[:2])
            if tt_g < 0 or tt_g > 1023:
                raise ValueError(f"Out-of-range or negative GDSII TEXTTYPE {tt_g}")
            cur_el["texttype"] = tt_g
            cur_el["saw_tt"] = True
            cur_el["stage"] = 4
        elif rtype == 0x17:
            if cur_el is None or cur_el["kind"] != "text" or cur_el["stage"] != 4 or dtype != 0x01 or len(payload) != 2:
                raise ValueError("Malformed or out-of-order PRESENTATION (0x1701) record")
            cur_el["stage"] = 5
        elif rtype == 0x12:
            if cur_el is None or cur_el["kind"] != "sref" or cur_el["sname"] is not None or cur_el["stage"] >= 3 or dtype != 0x06:
                raise ValueError("Orphaned, out-of-order, duplicate, or malformed SNAME (0x1206) record")
            cur_el["sname"] = _decode_gds_ascii_strict(payload, "SNAME")
            cur_el["stage"] = 3
        elif rtype == 0x19:
            if cur_el is None or cur_el["kind"] != "text" or cur_el["string"] is not None or cur_el["stage"] != 8 or dtype != 0x06:
                raise ValueError("Orphaned, out-of-order, duplicate, or malformed STRING (0x1906) record")
            cur_el["string"] = _decode_gds_ascii_strict(payload, "STRING")
            cur_el["stage"] = 9
        elif rtype == 0x10:
            if cur_el is None or cur_el["xy"] is not None or dtype != 0x03:
                raise ValueError(f"Orphaned, duplicate, or non-INT4 XY record (dtype=0x{dtype:02x})")
            exp_xy_ok = (
                (cur_el["kind"] == "boundary" and cur_el["stage"] == 4)
                or (cur_el["kind"] == "sref" and cur_el["stage"] == 3)
                or (cur_el["kind"] == "text" and cur_el["stage"] in (4, 5))
            )
            if not exp_xy_ok:
                raise ValueError(f"Out-of-order GDSII XY record inside {cur_el['kind'].upper()}")
            if len(payload) == 0 or (len(payload) % 8) != 0:
                raise ValueError(f"Invalid XY payload byte length {len(payload)}")
            n_ints = len(payload) // 4
            ints = struct.unpack(f">{n_ints}i", payload)
            if any(abs(c_v) > 100_000_000 for c_v in ints):
                raise ValueError("GDSII XY coordinate exceeds physical ±100 mm wafer bound")
            cur_el["xy"] = [(ints[k], ints[k + 1]) for k in range(0, n_ints, 2)]
            cur_el["stage"] = 8 if cur_el["kind"] == "text" else 5
        elif rtype == 0x11:
            if dtype != 0x00 or len(payload) != 0:
                raise ValueError("Malformed ENDEL (0x1100) record")
            if cur_str is None or cur_el is None:
                raise ValueError("Orphaned ENDEL record in GDSII stream")
            kind = cur_el["kind"]
            xy = cur_el["xy"]
            if xy is None:
                raise ValueError(f"GDSII {kind.upper()} element missing mandatory XY (0x1003) record")
            if kind == "boundary":
                if cur_el["layer"] is None or cur_el["datatype"] is None:
                    raise ValueError("GDSII BOUNDARY element missing mandatory LAYER (0x0D02) or DATATYPE (0x0E02)")
                xs = [pt[0] for pt in xy]
                ys = [pt[1] for pt in xy]
                try:
                    sub_rects = _decompose_gds_ortho_polygon(xy)
                except ValueError:
                    cur_str["boundaries"].append(
                        {
                            "layer": int(cur_el["layer"]),
                            "datatype": int(cur_el["datatype"]),
                            "xy_count": len(xy),
                            "closed": len(xy) >= 4 and xy[0] == xy[-1],
                            "nonzero_ortho_area": False,
                            "bbox": [min(xs), min(ys), max(xs), max(ys)] if xs else [0, 0, 0, 0],
                        }
                    )
                else:
                    for sr_box in sub_rects:
                        cur_str["boundaries"].append(
                            {
                                "layer": int(cur_el["layer"]),
                                "datatype": int(cur_el["datatype"]),
                                "xy_count": len(xy),
                                "closed": True,
                                "nonzero_ortho_area": True,
                                "bbox": sr_box,
                            }
                        )
            elif kind == "sref":
                if not cur_el.get("sname") or len(xy) != 1:
                    raise ValueError(f"Malformed GDSII SREF (sname={cur_el.get('sname')!r}, xy_len={len(xy)})")
                pt = xy[0]
                cur_str["srefs"].append({"sname": str(cur_el["sname"]), "x": int(pt[0]), "y": int(pt[1])})
            elif kind == "text":
                if cur_el["layer"] is None or cur_el["string"] is None or not str(cur_el["string"]).strip() or len(xy) != 1:
                    raise ValueError("Malformed GDSII TEXT missing LAYER, non-empty STRING, or single XY coordinate")
                pt = xy[0]
                cur_str["texts"].append(
                    {
                        "layer": int(cur_el["layer"]),
                        "texttype": int(cur_el["texttype"]),
                        "x": int(pt[0]),
                        "y": int(pt[1]),
                        "string": str(cur_el["string"]),
                    }
                )
            cur_el = None
        elif rtype == 0x04:
            if dtype != 0x00 or len(payload) != 0:
                raise ValueError(f"Invalid ENDLIB record (dtype=0x{dtype:02x}, len={len(payload)})")
            if cur_str is not None or cur_el is not None:
                raise ValueError("Unclosed BGNSTR or element before ENDLIB (0x0400)")
            saw_endlib = True
            break
        else:
            raise ValueError(f"Unknown or disallowed GDSII record type 0x{rtype:02x} (dtype=0x{dtype:02x})")

    if not saw_endlib or offset != n_bytes:
        raise ValueError("GDSII stream missing terminal ENDLIB (0x0400) or has trailing bytes")
    if not (saw_header and saw_bgnlib and saw_libname and saw_units):
        raise ValueError("GDSII stream missing mandatory HEADER/BGNLIB/LIBNAME/UNITS header records")

    sref_adj: dict[str, list[str]] = {
        st_nm: sorted({sr["sname"] for sr in st_obj["srefs"] if sr["sname"] in structures})
        for st_nm, st_obj in structures.items()
    }
    s_color: dict[str, int] = {}
    for s_root in sorted(structures.keys()):
        if s_color.get(s_root, 0) != 0:
            continue
        stk_s: list[tuple[str, list[str], int]] = [(s_root, sref_adj.get(s_root, []), 0)]
        s_color[s_root] = 1
        while stk_s:
            u_s, nb_s, ix_s = stk_s[-1]
            if ix_s >= len(nb_s):
                s_color[u_s] = 2
                stk_s.pop()
                continue
            stk_s[-1] = (u_s, nb_s, ix_s + 1)
            v_s = nb_s[ix_s]
            st_c = s_color.get(v_s, 0)
            if st_c == 1:
                raise ValueError(f"Cyclic GDSII SREF hierarchy involving {v_s!r}")
            if st_c == 0:
                s_color[v_s] = 1
                stk_s.append((v_s, sref_adj.get(v_s, []), 0))

    referenced = {sr["sname"] for st in structures.values() for sr in st["srefs"]}
    top_structures = sorted(name for name in structures if name not in referenced)
    return {
        "version": version,
        "libname": libname,
        "user_unit": user_unit,
        "dbu_meters": dbu_meters,
        "byte_size": n_bytes,
        "record_count": record_count,
        "structures": structures,
        "top_structures": top_structures,
    }


def _flatten_gds_srefs(
    structures: dict[str, dict[str, Any]],
    root_name: str,
    max_instances: int = 250_000,
) -> list[tuple[str, int, int, bool]]:
    """Flatten all reachable SREF placements from `root_name` into `(sname, acc_x, acc_y, is_leaf_cell)`."""
    out_list: list[tuple[str, int, int, bool]] = []
    root_st = structures.get(root_name)
    if root_st is None:
        return out_list
    stk: list[tuple[str, int, int]] = [
        (str(sr["sname"]), int(sr["x"]), int(sr["y"]))
        for sr in reversed(list(root_st.get("srefs", ())))
        if str(sr.get("sname", "")) in structures
    ]
    while stk:
        sn, ax, ay = stk.pop()
        if len(out_list) >= max_instances:
            raise ValueError(f"GDSII SREF hierarchy expansion exceeds {max_instances} instances")
        st_sub = structures[sn]
        child_srefs = [sr_c for sr_c in st_sub.get("srefs", ()) if str(sr_c.get("sname", "")) in structures]
        out_list.append((sn, ax, ay, len(child_srefs) == 0))
        for sr_c in reversed(child_srefs):
            stk.append((str(sr_c["sname"]), ax + int(sr_c["x"]), ay + int(sr_c["y"])))
    return out_list


def _strip_verilog_comments(
    v_text: str,
    initial_defines: dict[str, str | None] | None = None,
) -> str:
    """Single-pass Verilog comment, string, escaped-identifier, and `(* ... *)` attribute stripper."""
    out: list[str] = []
    esc_map: dict[str, str] = {}
    n = len(v_text)
    i = 0
    while i < n:
        ch = v_text[i]
        nxt = v_text[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and v_text[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and nxt == "*":
            out.extend((" ", " "))
            i += 2
            while i < n:
                if v_text[i] == "*" and i + 1 < n and v_text[i + 1] == "/":
                    out.extend((" ", " "))
                    i += 2
                    break
                out.append("\n" if v_text[i] == "\n" else " ")
                i += 1
        elif ch == '"':
            out.append('"')
            i += 1
            while i < n:
                if v_text[i] == "\\" and i + 1 < n:
                    out.extend((" ", " "))
                    i += 2
                    continue
                if v_text[i] == '"':
                    out.append('"')
                    i += 1
                    break
                out.append("\n" if v_text[i] == "\n" else " ")
                i += 1
        elif ch == "\\" and i + 1 < n and not v_text[i + 1].isspace():
            j = i + 1
            while j < n and not v_text[j].isspace():
                j += 1
            raw_esc = v_text[i:j]
            if re.fullmatch(r"\\\$[A-Za-z0-9_$]+", raw_esc):
                out.append(raw_esc)
            elif (
                re.fullmatch(r"\\[A-Za-z_][A-Za-z0-9_$]*", raw_esc)
                and raw_esc[1:] not in _VERILOG_DECL_KW
                and raw_esc[1:] not in {"module", "endmodule"}
            ):
                out.append(raw_esc)
            elif re.match(
                r"^\\(?:\$_?(?:mul|div|mod|pow|macc)\w*|SB_MAC16|DSP48[A-Z0-9_]*|MULT18X18[A-Z0-9_]*)",
                raw_esc,
                flags=re.I,
            ):
                m_hd_gv = re.match(r"^(\\\$?[A-Za-z0-9_]+)", raw_esc)
                out.append(m_hd_gv.group(1) if m_hd_gv else raw_esc)
            elif "latch" in raw_esc.lower():
                out.append(f"\\__esc_dlatch_{len(esc_map)}__")
            else:
                out.append(esc_map.setdefault(raw_esc, f"\\__esc_id_{len(esc_map)}__"))
            i = j
        else:
            out.append(ch)
            i += 1
    cleaned = "".join(out)
    cleaned = re.sub(r"(?m)^([ \t]*)`timescale\b[^\n]*", r"\1", cleaned)
    cleaned = re.sub(r"@\s*\(\s*\*\s*\)", lambda m: m.group(0).replace("*", " "), cleaned)
    cleaned = re.sub(r"@(\s*)\*", r"@\1()", cleaned)
    cleaned = re.sub(
        r"\(\*[\s\S]*?\*\)",
        lambda m: "".join("\n" if c == "\n" else " " for c in m.group(0)),
        cleaned,
    )
    cleaned = re.sub(r"::\s*\*", lambda m: m.group(0).replace("*", " "), cleaned)
    cleaned = re.sub(
        r"([,(]\s*)\.\s*\*(\s*(?=[,)]))",
        lambda m: f"{m.group(1)}.__sv_wildcard_ports__{m.group(2)}",
        cleaned,
    )
    return _preprocess_gv_conditionals(cleaned, initial_defines=initial_defines)


def _preprocess_gv_conditionals(
    cleaned: str,
    initial_defines: dict[str, str | None] | None = None,
) -> str:
    """Evaluate IEEE 1800 `define / `undef / `ifdef / `ifndef / `elsif / `else / `endif preserving exact line numbers."""
    if "`" not in cleaned:
        return cleaned
    dir_re = re.compile(
        r"`(?:"
        r"(define)[ \t]+([A-Za-z_][A-Za-z0-9_$]*)(?:\()?"
        r"|(undef)[ \t]+([A-Za-z_][A-Za-z0-9_$]*)"
        r"|(ifdef|ifndef|elsif)[ \t]+([A-Za-z_][A-Za-z0-9_$]*)"
        r"|(else|endif|undefineall|resetall)\b"
        r")"
    )
    defined: dict[str, str | None] = (
        {"SYNTHESIS": "1", "YOSYS": "1"} if initial_defines is None else dict(initial_defines)
    )
    stack: list[list[bool]] = []
    segments: list[str] = []
    cur_pos = 0
    bad_pp = False

    def _is_act() -> bool:
        return not stack or stack[-1][2]

    def _emit_span(a: int, b: int, *, active: bool) -> None:
        if a >= b:
            return
        chunk = cleaned[a:b]
        if not active:
            segments.append("".join("\n" if c == "\n" else " " for c in chunk))
            return
        if "`" in chunk and defined:
            obj_m = {k: v for k, v in defined.items() if v is not None and "`" not in v and "\n" not in v}
            if obj_m:
                m_alt = "|".join(re.escape(mk) for mk in sorted(obj_m, key=len, reverse=True))
                chunk = re.sub(rf"`({m_alt})\b", lambda mm: str(obj_m[mm.group(1)]), chunk)
        segments.append(chunk)

    for m in dir_re.finditer(cleaned):
        if m.start() < cur_pos:
            continue
        _emit_span(cur_pos, m.start(), active=_is_act())
        if m.group(1) == "define":
            line_end = cleaned.find("\n", m.end())
            if line_end < 0:
                line_end = len(cleaned)
            if _is_act():
                m_nm_d = m.group(2)
                has_args = m.group(0).endswith("(")
                body_d = None if has_args else cleaned[m.end() : line_end].strip()
                defined[m_nm_d] = body_d if (body_d is not None and len(body_d) <= 128) else None
                if re.search(r"[*/%]", cleaned[m.start() : line_end]):
                    segments.append(cleaned[m.start() : line_end])
                else:
                    _emit_span(m.start(), line_end, active=False)
                cur_pos = line_end
                continue
            _emit_span(m.start(), m.end(), active=False)
        elif m.group(3) == "undef":
            if _is_act():
                defined.pop(m.group(4), None)
            _emit_span(m.start(), m.end(), active=False)
        elif m.group(5) in ("ifdef", "ifndef"):
            p_act = _is_act()
            cond = (m.group(6) in defined) if m.group(5) == "ifdef" else (m.group(6) not in defined)
            c_act = p_act and cond
            stack.append([p_act, c_act, c_act])
            _emit_span(m.start(), m.end(), active=False)
        elif m.group(5) == "elsif":
            if not stack:
                bad_pp = True
            else:
                p_act, taken, _ = stack[-1]
                c_act = p_act and (not taken) and (m.group(6) in defined)
                stack[-1] = [p_act, taken or c_act, c_act]
            _emit_span(m.start(), m.end(), active=False)
        elif m.group(7) == "else":
            if not stack:
                bad_pp = True
            else:
                p_act, taken, _ = stack[-1]
                c_act = p_act and (not taken)
                stack[-1] = [p_act, True, c_act]
            _emit_span(m.start(), m.end(), active=False)
        elif m.group(7) == "endif":
            if not stack:
                bad_pp = True
            else:
                stack.pop()
            _emit_span(m.start(), m.end(), active=False)
        elif m.group(7) == "undefineall":
            if _is_act():
                defined.clear()
            _emit_span(m.start(), m.end(), active=False)
        elif m.group(7) == "resetall":
            _emit_span(m.start(), m.end(), active=False)
        cur_pos = m.end()

    _emit_span(cur_pos, len(cleaned), active=_is_act())
    if stack:
        bad_pp = True
    res_pp = "".join(segments)
    if bad_pp:
        res_pp += "\nDLATCH_UNCLOSED_PREPROCESSOR u_bad_pp ();\n"
    return res_pp


def audit_gate_verilog(
    gate_v_text: str,
    _initial_defines: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    """Audit a post-synthesis CMOS gate-level Verilog netlist for `$` internal or `DLATCH` cells."""
    if _initial_defines is None and "`" in gate_v_text:
        syn_gv = audit_gate_verilog(gate_v_text, _initial_defines={"SYNTHESIS": "1", "YOSYS": "1"})
        sim_gv = audit_gate_verilog(gate_v_text, _initial_defines={})
        return {
            "module_count": max(int(syn_gv["module_count"]), int(sim_gv["module_count"])),
            "cell_count": max(int(syn_gv["cell_count"]), int(sim_gv["cell_count"])),
            "cell_counts": syn_gv.get("cell_counts", {}) if syn_gv["cell_count"] >= sim_gv["cell_count"] else sim_gv.get("cell_counts", {}),
            "unmapped_cells": sorted(set(syn_gv["unmapped_cells"]) | set(sim_gv["unmapped_cells"])),
            "latch_cells": sorted(set(syn_gv["latch_cells"]) | set(sim_gv["latch_cells"])),
            "violations": list(dict.fromkeys([*syn_gv["violations"], *sim_gv["violations"]])),
        }
    cleaned = _strip_verilog_comments(gate_v_text, initial_defines=_initial_defines)
    violations: list[str] = []

    depth_m = 0
    mod_defs: set[str] = set()
    pairing_ok = True
    last_mod_hdr_pos = 0
    for m_tok in re.finditer(r"\b(module|endmodule)\b", cleaned):
        if m_tok.group(1) == "module":
            if depth_m != 0:
                pairing_ok = False
                break
            m_nm = re.match(r"^\s+(\\?\S+?)\s*(?:#|\(|;)", cleaned[m_tok.end() :])
            if not m_nm:
                pairing_ok = False
                break
            raw_nm = m_nm.group(1)
            cand_nm = raw_nm.lstrip("\\")
            if (not raw_nm.startswith("\\")) and (cand_nm in _VERILOG_DECL_KW or cand_nm in {"module", "endmodule"}):
                pairing_ok = False
                break
            mod_defs.add(cand_nm)
            depth_m = 1
            last_mod_hdr_pos = m_tok.end()
        else:
            if depth_m != 1 or ";" not in cleaned[last_mod_hdr_pos : m_tok.start()]:
                pairing_ok = False
                break
            depth_m = 0
    no_at_star_gv = re.sub(r"@\s*\(\s*\*\s*\)|@\s*\*", " ", cleaned)
    has_gv_mul_op = bool(re.search(r"\*\*|[*/%]", no_at_star_gv))
    has_gv_dsp_macro = bool(
        re.search(
            r"(?:\$_?(?:mul|div|mod|pow|macc)\w*|\b(?:SB_MAC16|DSP48[A-Z0-9_]*|MULT18X18[A-Z0-9_]*)\b)",
            no_at_star_gv,
            flags=re.I,
        )
    )
    if not pairing_ok or depth_m != 0 or not mod_defs:
        early_v: list[str] = []
        if has_gv_mul_op or has_gv_dsp_macro:
            early_v.append("MULTIPLIER_OR_DIVIDER_IN_GATE_NETLIST:detected_in_gate_verilog")
        early_v.append("UNMAPPED_OR_LATCH_GATE_NETLIST:missing_or_unclosed_verilog_module")
        return {
            "module_count": 0,
            "cell_count": 0,
            "cell_counts": {},
            "unmapped_cells": [],
            "latch_cells": [],
            "violations": early_v,
        }

    unmapped: list[str] = []
    latches: list[str] = []
    cell_counts: dict[str, int] = {}

    if has_gv_mul_op:
        violations.append("MULTIPLIER_OR_DIVIDER_IN_GATE_NETLIST:unmapped_rtl_multiplier_or_divider")
    if has_gv_dsp_macro:
        violations.append("MULTIPLIER_OR_DIVIDER_IN_GATE_NETLIST:hard_dsp_cell_or_macro")
    if re.search(r"\b(?:always_latch|always_comb|always_ff|always|initial|function|task|primitive|table)\b", cleaned):
        violations.append("UNMAPPED_OR_LATCH_GATE_NETLIST:unmapped_behavioral_procedural_block")
    if has_gv_mul_op:
        violations.append("UNMAPPED_OR_LATCH_GATE_NETLIST:unmapped_rtl_arithmetic_operator")

    # Reject behavioral continuous `assign` OR net/variable declaration initializers (`wire y = a + b;`, `wire q = en ? d : q;`)
    def _split_decl_commas(text_s: str) -> list[str]:
        chunks: list[str] = []
        pd = bd = cd = 0
        st_i = 0
        for ci, ch_c in enumerate(text_s):
            if ch_c == "(":
                pd += 1
            elif ch_c == ")":
                pd = max(0, pd - 1)
            elif ch_c == "[":
                bd += 1
            elif ch_c == "]":
                bd = max(0, bd - 1)
            elif ch_c == "{":
                cd += 1
            elif ch_c == "}":
                cd = max(0, cd - 1)
            elif ch_c == "," and pd == 0 and bd == 0 and cd == 0:
                chunks.append(text_s[st_i:ci])
                st_i = ci + 1
        chunks.append(text_s[st_i:])
        return chunks

    def _gv_strip_lhs_prefix(asg_lhs: str) -> str:
        lhs_expr = asg_lhs.strip()
        while lhs_expr:
            m_pre = re.match(
                r"^(?:"
                r"(?:input|output|inout|var|wire|uwire|tri|tri0|tri1|wand|wor|trior|triand|supply0|supply1|logic|reg|bit|byte|shortint|int|longint|integer|signed|unsigned|scalared|vectored|automatic|static)\b\s*"
                r"|\(\s*(?:supply0|strong0|pull0|weak0|highz0|supply1|strong1|pull1|weak1|highz1)\s*"
                r"(?:,\s*(?:supply0|strong0|pull0|weak0|highz0|supply1|strong1|pull1|weak1|highz1)\s*)?\)\s*"
                r"|#\s*(?:\([^;()]*\)|[0-9._]+[A-Za-z]*)\s*"
                r"|\[[^\]]*\]\s*"
                r")",
                lhs_expr,
            )
            if not m_pre:
                break
            lhs_expr = lhs_expr[m_pre.end() :].strip()
        return lhs_expr

    def _gv_fmt_idx(n_i: int) -> str:
        return str(n_i) if -1_000_000 <= n_i <= 1_000_000 else (f"-0x{-n_i:x}" if n_i < 0 else f"0x{n_i:x}")

    def _gv_eval_const_int(expr_s: str, kc: dict[str, int]) -> int | None:
        try:
            s_c = expr_s.strip()
            if not s_c or "{" in s_c or "?" in s_c:
                return None
            s_c = re.sub(r"\$(?:signed|unsigned)\s*\(", "(", s_c)
            s_c = re.sub(r"\b(?:signed|unsigned)'\s*\(", "(", s_c)

            def _rb(m_b: re.Match[str]) -> str:
                w_s, sf, bc, dg = m_b.group(1), m_b.group(2), m_b.group(3).lower(), m_b.group(4).replace("_", "")
                if not dg or any(c in dg.lower() for c in ("x", "z")):
                    return " __BAD__ "
                val = int(dg, {"b": 2, "o": 8, "d": 10, "h": 16}[bc])
                if w_s:
                    w_i = int(w_s)
                    if 0 < w_i <= 128:
                        val &= (1 << w_i) - 1
                        if sf and (val & (1 << (w_i - 1))):
                            val -= 1 << w_i
                return f"(-0x{-val:x})" if val < 0 else f"(0x{val:x})"

            s_c = re.sub(r"(\d+)?\s*'([sS])?([bBoOdDhH])\s*([0-9a-fA-F_xXzZ]+)", _rb, s_c)
            s_c = s_c.replace(">>>", ">>").replace("<<<", "<<")
            if "__BAD__" in s_c:
                return None
            import ast as _ast

            def _ev(nd: _ast.AST, dp: int = 0) -> int | None:
                if dp > 24:
                    return None
                if isinstance(nd, _ast.Expression):
                    return _ev(nd.body, dp + 1)
                if isinstance(nd, _ast.Constant) and isinstance(nd.value, int) and not isinstance(nd.value, bool):
                    return int(nd.value)
                if isinstance(nd, _ast.Name):
                    return kc.get(nd.id)
                if isinstance(nd, _ast.UnaryOp):
                    v0 = _ev(nd.operand, dp + 1)
                    if v0 is None:
                        return None
                    if isinstance(nd.op, _ast.UAdd):
                        return +v0
                    if isinstance(nd.op, _ast.USub):
                        return -v0
                    if isinstance(nd.op, _ast.Invert):
                        return ~v0
                if isinstance(nd, _ast.BinOp):
                    lv = _ev(nd.left, dp + 1)
                    rv = _ev(nd.right, dp + 1)
                    if lv is None or rv is None:
                        return None
                    if isinstance(nd.op, _ast.Add):
                        return lv + rv
                    if isinstance(nd.op, _ast.Sub):
                        return lv - rv
                    if isinstance(nd.op, _ast.Mult):
                        return lv * rv
                    if isinstance(nd.op, (_ast.FloorDiv, _ast.Div)):
                        return int(lv // rv) if rv != 0 else None
                    if isinstance(nd.op, _ast.Mod):
                        return int(lv % rv) if rv != 0 else None
                    if isinstance(nd.op, _ast.LShift):
                        return (lv << rv) if 0 <= rv <= 256 else None
                    if isinstance(nd.op, _ast.RShift):
                        return (lv >> rv) if 0 <= rv <= 256 else None
                return None

            return _ev(_ast.parse(s_c, mode="eval"))
        except (ValueError, SyntaxError, TypeError, ZeroDivisionError, OverflowError, RecursionError, MemoryError):
            return None

    def _gv_bracket_spans(br_s: str, kc: dict[str, int]) -> list[tuple[int, int]] | None:
        s_cl = re.sub(r"\s+", "", br_s)
        if not s_cl.startswith("[") or not s_cl.endswith("]") or "+:" in s_cl or "-:" in s_cl:
            return None
        chunks_b = re.findall(r"\[[^\[\]]+\]", s_cl)
        if not chunks_b or "".join(chunks_b) != s_cl:
            return None
        out_sp: list[tuple[int, int]] = []
        for ch_b in chunks_b:
            inner = ch_b[1:-1]
            if ":" in inner:
                h_s, l_s = inner.split(":", 1)
                hv = _gv_eval_const_int(h_s, kc)
                lv = _gv_eval_const_int(l_s, kc)
                if hv is None or lv is None:
                    return None
                out_sp.append((min(hv, lv), max(hv, lv)))
            else:
                iv = _gv_eval_const_int(inner, kc)
                if iv is None:
                    return None
                out_sp.append((iv, iv))
        return out_sp

    def _gv_spans_overlap(
        sp_a: list[tuple[int, int]] | None,
        sp_b: list[tuple[int, int]] | None,
    ) -> bool:
        if sp_a is None or sp_b is None:
            return True
        return all(max(a0, b0) <= min(a1, b1) for (a0, a1), (b0, b1) in zip(sp_a, sp_b))

    def _gv_bracket_span(br_s: str, kc: dict[str, int]) -> tuple[int, int] | None:
        sps = _gv_bracket_spans(br_s, kc)
        return sps[0] if (sps is not None and len(sps) == 1) else None

    def _gv_expand_nodes(tok_s: str, kc: dict[str, int]) -> list[str]:
        t = re.sub(r"\s+", "", tok_s)
        if not t:
            return []
        if "[" not in t:
            return [t] if (t not in _VERILOG_DECL_KW and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", t)) else []
        base = t.split("[", 1)[0]
        if not base or base in _VERILOG_DECL_KW or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", base):
            return []
        sps = _gv_bracket_spans(t[len(base) :], kc)
        if sps is not None:
            prod = 1
            for lo, hi in sps:
                prod *= hi - lo + 1
                if prod > 128:
                    return [base]
            acc_n = [base]
            for lo, hi in sps:
                acc_n = [f"{pfx}[{_gv_fmt_idx(b)}]" for pfx in acc_n for b in range(lo, hi + 1)]
            return acc_n
        return [base]

    def _gv_rhs_nodes(rhs_s: str, kc: dict[str, int]) -> set[str]:
        no_l = re.sub(r"(?:\b\d+\s*'|(?<!\w)')[sS]?[bBoOdDhH]\s*[0-9a-fA-F_xXzZ?]+\b", " ", rhs_s)
        out_n: set[str] = set()
        for m_r in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\b((?:\s*\[[^\[\]]+\])+)?", no_l):
            id_r = m_r.group(1)
            if id_r in _VERILOG_DECL_KW or id_r in kc:
                continue
            out_n.update(_gv_expand_nodes(id_r + (m_r.group(2) or ""), kc))
        return out_n

    def _gv_strip_const_brackets(rhs_s: str, kc: dict[str, int]) -> str:
        def _sub_br(m_b: re.Match[str]) -> str:
            return " " if _gv_bracket_span(m_b.group(0), kc) is not None else m_b.group(0)
        return re.sub(r"\[[^\[\]]+\]", _sub_br, rhs_s)

    def _gv_has_feedback(asg_lhs: str, asg_rhs: str, kc: dict[str, int]) -> bool:
        lhs_expr = _gv_strip_lhs_prefix(asg_lhs)
        if not lhs_expr:
            return False
        flat_lhs = lhs_expr.replace("{", " ").replace("}", " ")
        targets = [t.strip() for t in _split_decl_commas(flat_lhs) if t.strip()]
        norm_rhs = re.sub(r"\s+", "", asg_rhs)
        for tgt in targets:
            norm_tgt = re.sub(r"\s+", "", tgt)
            if "[" not in norm_tgt:
                if norm_tgt and norm_tgt not in _VERILOG_DECL_KW and re.search(r"\b" + re.escape(norm_tgt) + r"\b", asg_rhs):
                    return True
            else:
                base_id = norm_tgt.split("[", 1)[0]
                if not base_id or base_id in _VERILOG_DECL_KW:
                    continue
                lhs_br = norm_tgt[len(base_id) :]
                l_sps = _gv_bracket_spans(lhs_br, kc)
                for m_hit in re.finditer(
                    r"(?<![A-Za-z0-9_$])" + re.escape(base_id) + r"(?![A-Za-z0-9_$])((?:\[[^\[\]]+\])+)?",
                    norm_rhs,
                ):
                    rhs_br = m_hit.group(1)
                    if rhs_br is None or rhs_br == lhs_br:
                        return True
                    r_sps = _gv_bracket_spans(rhs_br, kc)
                    if _gv_spans_overlap(l_sps, r_sps):
                        return True
        return False

    saw_behav_assign = False
    saw_feedback_assign = False
    gv_mod_spans = list(
        re.finditer(r"\bmodule\s+(?:(?:automatic|static)\s+)?(\\\S+|[A-Za-z_][A-Za-z0-9_$]*)\b[\s\S]*?\bendmodule\b", cleaned)
    )
    gv_mod_ranges = [(mm.start(), mm.end()) for mm in gv_mod_spans] if gv_mod_spans else [(0, len(cleaned))]
    gv_assign_graphs: list[dict[str, set[str]]] = [{} for _ in gv_mod_ranges]
    gv_mod_consts: list[dict[str, int]] = []
    for mm_c in (gv_mod_spans if gv_mod_spans else [None]):
        mt_c = mm_c.group(0) if mm_c is not None else cleaned
        kc_m: dict[str, int] = {}
        for m_pm in re.finditer(r"\b(?:parameter|localparam)\b([^;#)]*)", mt_c):
            for pc in _split_decl_commas(m_pm.group(1)):
                if "=" in pc:
                    pl, pr = pc.split("=", 1)
                    p_ids = [x for x in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", re.sub(r"\[[^\]]*\]", " ", pl)) if x not in _VERILOG_DECL_KW]
                    if p_ids:
                        pv = _gv_eval_const_int(pr, kc_m)
                        if pv is not None:
                            kc_m[p_ids[-1]] = pv
        gv_mod_consts.append(kc_m)

    def _gv_mod_idx(pos_q: int) -> int:
        for idx_gm, (gs, ge) in enumerate(gv_mod_ranges):
            if gs <= pos_q < ge:
                return idx_gm
        return 0

    def _gv_record_assign(pos_q: int, a_lhs: str, a_rhs: str) -> None:
        l_ex = _gv_strip_lhs_prefix(a_lhs)
        if not l_ex:
            return
        mi_q = _gv_mod_idx(pos_q)
        g_i = gv_assign_graphs[mi_q]
        kc_q = gv_mod_consts[mi_q]
        r_ns = _gv_rhs_nodes(a_rhs, kc_q)
        for t_c in _split_decl_commas(l_ex.replace("{", " ").replace("}", " ")):
            for ln_n in _gv_expand_nodes(t_c, kc_q):
                g_i.setdefault(ln_n, set()).update(r_ns)

    gv_hdr_re = re.compile(
        r"\bmodule\s+(?:(?:automatic|static)\s+)?(\\\S+|[A-Za-z_][A-Za-z0-9_$]*)\s*"
        r"(?:#\s*\(([^;]*?)\)\s*)?\(([^;]*?)\)\s*;",
        flags=re.S,
    )
    for m_gh in gv_hdr_re.finditer(cleaned):
        kc_h = gv_mod_consts[_gv_mod_idx(m_gh.start())]
        for p_chunk in _split_decl_commas(m_gh.group(3) or ""):
            if "=" not in p_chunk:
                continue
            p_lhs, p_rhs = p_chunk.split("=", 1)
            _gv_record_assign(m_gh.start(), p_lhs, p_rhs)
            rhs_p_stripped = _gv_strip_const_brackets(p_rhs, kc_h)
            if not saw_behav_assign and re.search(r"[+\-?<>~^&|!=(\[]", rhs_p_stripped):
                violations.append("UNMAPPED_OR_LATCH_GATE_NETLIST:unmapped_behavioral_assign_expression")
                saw_behav_assign = True
            if not saw_feedback_assign and _gv_has_feedback(p_lhs, p_rhs, kc_h):
                violations.append("UNMAPPED_OR_LATCH_GATE_NETLIST:combinational_feedback_assign_loop")
                saw_feedback_assign = True

    cleaned_no_hdr = gv_hdr_re.sub(lambda m: "".join("\n" if c == "\n" else " " for c in m.group(0)), cleaned)
    for m_asg in re.finditer(
        r"\b(?:assign|output|inout|wire|uwire|tri|tri0|tri1|wand|wor|trior|triand|var|logic|reg|bit|byte|shortint|int|longint|integer|supply0|supply1)\b([^;]*);",
        cleaned_no_hdr,
        flags=re.S,
    ):
        kc_a = gv_mod_consts[_gv_mod_idx(m_asg.start())]
        for decl_chunk in _split_decl_commas(m_asg.group(1)):
            if "=" not in decl_chunk:
                continue
            asg_lhs, asg_rhs = decl_chunk.split("=", 1)
            _gv_record_assign(m_asg.start(), asg_lhs, asg_rhs)
            rhs_const_slice_stripped = _gv_strip_const_brackets(asg_rhs, kc_a)
            if not saw_behav_assign and re.search(r"[+\-?<>~^&|!=(\[]", rhs_const_slice_stripped):
                violations.append("UNMAPPED_OR_LATCH_GATE_NETLIST:unmapped_behavioral_assign_expression")
                saw_behav_assign = True
            if not saw_feedback_assign and _gv_has_feedback(asg_lhs, asg_rhs, kc_a):
                violations.append("UNMAPPED_OR_LATCH_GATE_NETLIST:combinational_feedback_assign_loop")
                saw_feedback_assign = True

    if not saw_feedback_assign:
        for g_m in gv_assign_graphs:
            if not g_m:
                continue
            adj_g: dict[str, set[str]] = {u_k: set(v_s) for u_k, v_s in g_m.items()}
            all_g = set(adj_g.keys()) | {v_x for ds_x in adj_g.values() for v_x in ds_x}
            bits_g: dict[str, list[str]] = {}
            for nd_x in all_g:
                cur_px = nd_x
                while "[" in cur_px:
                    cur_px = cur_px.rsplit("[", 1)[0]
                    if cur_px in all_g:
                        bits_g.setdefault(cur_px, []).append(nd_x)
            for bv_x, bns_x in bits_g.items():
                if bv_x in g_m:
                    for bn_x in bns_x:
                        if bn_x not in g_m:
                            adj_g.setdefault(bn_x, set()).add(bv_x)
                else:
                    adj_g.setdefault(bv_x, set()).update(bn_x for bn_x in bns_x if bn_x in g_m)
            for ua_x, ds_x in list(adj_g.items()):
                ex_x: set[str] = set()
                for dv_x in ds_x:
                    if dv_x in bits_g:
                        for bn_x in bits_g[dv_x]:
                            if bn_x != ua_x and bn_x in g_m:
                                ex_x.add(bn_x)
                if ex_x:
                    ds_x.update(ex_x)
            col_g: dict[str, int] = {}
            found_cyc_g = False
            for nd_g in list(adj_g.keys()):
                if col_g.get(nd_g, 0) != 0:
                    continue
                stk_g: list[tuple[str, list[str], int]] = [(nd_g, sorted(adj_g.get(nd_g, ())), 0)]
                col_g[nd_g] = 1
                while stk_g:
                    u_g, nb_g, ix_g = stk_g[-1]
                    if ix_g >= len(nb_g):
                        col_g[u_g] = 2
                        stk_g.pop()
                        continue
                    stk_g[-1] = (u_g, nb_g, ix_g + 1)
                    v_g = nb_g[ix_g]
                    st_g = col_g.get(v_g, 0)
                    if st_g == 1:
                        found_cyc_g = True
                        break
                    if st_g == 0 and v_g in adj_g:
                        col_g[v_g] = 1
                        stk_g.append((v_g, sorted(adj_g.get(v_g, ())), 0))
                if found_cyc_g:
                    break
            if found_cyc_g:
                violations.append("UNMAPPED_OR_LATCH_GATE_NETLIST:combinational_feedback_assign_loop")
                saw_feedback_assign = True
                break

    # Reject unmapped built-in Verilog gate/switch/pull primitives (`and (y, a, b);`, `tranif1 (...)`, `pullup (...)`, etc.)
    prim_kw_re = re.compile(
        r"(?:^|[;:\n)]|\bbegin\b(?:\s*:\s*(?:\\\S+(?=\s)|[A-Za-z_][A-Za-z0-9_$]*))?|\bend\b(?:\s*:\s*(?:\\\S+(?=\s)|[A-Za-z_][A-Za-z0-9_$]*))?|\bendgenerate\b|\bendcase\b|\bjoin\b|\bjoin_any\b|\bjoin_none\b|\bgenerate\b|\belse\b)\s*\b("
        r"and|nand|or|nor|xor|xnor|buf|not|bufif0|bufif1|notif0|notif1|"
        r"tran|rtran|tranif0|tranif1|rtranif0|rtranif1|"
        r"pmos|nmos|cmos|rpmos|rnmos|rcmos|pullup|pulldown"
        r")\b\s*(?:\([^;()]*\)\s*)?(?:#\s*(?:\([^;]*?\)|[0-9._]+)\s*)?"
        r"(?:(?:\\\S+\s+|[A-Za-z_][A-Za-z0-9_$]*\s*)(?:\[[^\]]*\]\s*)*)?\(",
        flags=re.M,
    )
    for m_pr in prim_kw_re.finditer(cleaned):
        unmapped.append(f"verilog_primitive:{m_pr.group(1)}")

    inst_re = re.compile(
        r"(?:^|[;:\n)]|\bbegin\b(?:\s*:\s*(?:\\\S+(?=\s)|[A-Za-z_][A-Za-z0-9_$]*))?|\bend\b(?:\s*:\s*(?:\\\S+(?=\s)|[A-Za-z_][A-Za-z0-9_$]*))?|\bendgenerate\b|\bendcase\b|\bjoin\b|\bjoin_any\b|\bjoin_none\b|\bgenerate\b|\belse\b)\s*"
        r"(\\[$\S]+|\$[A-Za-z0-9_$]+|[A-Za-z_][A-Za-z0-9_$]*)"
        r"(?:\s*#\s*(?:\([^;]*?\)|[0-9._]+[A-Za-z]*)\s*|\s+)"
        r"(\\\S+|[A-Za-z_][A-Za-z0-9_$]*)(?:\s*\[[^\]]*\])*\s*\(",
        flags=re.M,
    )
    inst_skip_kw = _VERILOG_DECL_KW | {
        "endgenerate",
        "if",
        "else",
        "for",
        "while",
        "case",
        "casez",
        "casex",
        "repeat",
        "forever",
        "function",
        "task",
    }
    mod_block_re = re.compile(
        r"\bmodule\s+(?:(?:automatic|static)\s+)?(\\\S+|[A-Za-z_][A-Za-z0-9_$]*)\b([\s\S]*?)\bendmodule\b"
    )
    def _skip_par_hdr(s_t: str, open_ix: int) -> int:
        dp_i = 0
        for k_ix in range(open_ix, len(s_t)):
            if s_t[k_ix] == "(":
                dp_i += 1
            elif s_t[k_ix] == ")":
                dp_i -= 1
                if dp_i == 0:
                    return k_ix + 1
        return len(s_t)

    inst_chain_re_hdr = re.compile(
        r"\s*,\s*(\\\S+|[A-Za-z_][A-Za-z0-9_$]*)(?:\s*\[[^\]]*\])*\s*\(",
        flags=re.S,
    )
    mod_cmos_counts: dict[str, int] = {}
    mod_sub_deps: dict[str, set[str]] = {}
    for m_blk in mod_block_re.finditer(cleaned):
        m_name = m_blk.group(1).lstrip("\\")
        m_body = m_blk.group(2)
        direct_cmos = 0
        sub_deps: set[str] = set()
        pos_ib = 0
        while True:
            m_inst = inst_re.search(m_body, pos_ib)
            if not m_inst:
                break
            raw_type = m_inst.group(1).strip()
            norm_type = raw_type.lstrip("\\")
            cur_open_ib = m_inst.end() - 1
            if norm_type in inst_skip_kw:
                pos_ib = m_inst.end()
                continue
            while True:
                end_ib = _skip_par_hdr(m_body, cur_open_ib)
                pos_ib = end_ib
                if "latch" in norm_type.lower():
                    latches.append(norm_type)
                if norm_type in ALLOWED_CMOS130_CELLS:
                    cell_counts[norm_type] = cell_counts.get(norm_type, 0) + 1
                    direct_cmos += 1
                elif norm_type in mod_defs and not norm_type.startswith("$"):
                    sub_deps.add(norm_type)
                else:
                    unmapped.append(norm_type)
                m_ch_ib = inst_chain_re_hdr.match(m_body, pos_ib)
                if not m_ch_ib:
                    break
                cur_open_ib = m_ch_ib.end() - 1
        mod_cmos_counts[m_name] = direct_cmos
        mod_sub_deps[m_name] = sub_deps

    # Every defined module in a post-synthesis gate netlist must resolve to >= 1 physical CMOS130 cell (no blackbox stubs)
    memo_cmos: dict[str, bool] = {}

    def _resolves_to_cmos(mn: str, stack: frozenset[str] = frozenset()) -> bool:
        if mn in memo_cmos:
            return memo_cmos[mn]
        if mn in stack or len(stack) > 128:
            return False
        if mod_cmos_counts.get(mn, 0) > 0:
            memo_cmos[mn] = True
            return True
        deps = mod_sub_deps.get(mn, set())
        res_b = bool(deps) and all(_resolves_to_cmos(d, stack | {mn}) for d in deps)
        if not (deps & stack):
            memo_cmos[mn] = res_b
        return res_b

    for mn in sorted(mod_defs):
        if "latch" in mn.lower():
            latches.append(mn)
        if not _resolves_to_cmos(mn):
            unmapped.append(f"blackbox_or_empty_module:{mn}")

    for m_raw_dollar in re.finditer(r"(\$_[A-Za-z0-9_$]+|\$dlatch\w*|\$mul\w*|\$div\w*|\$add\w*|\$dff\w*)", cleaned, flags=re.I):
        dtok = m_raw_dollar.group(1)
        if "latch" in dtok.lower():
            latches.append(dtok)
        unmapped.append(dtok)

    if sum(cell_counts.values()) == 0 and not unmapped and not latches:
        violations.append("UNMAPPED_OR_LATCH_GATE_NETLIST:zero_mapped_cmos_cells")

    if latches:
        uniq_l = sorted(set(latches))
        violations.append(f"UNMAPPED_OR_LATCH_GATE_NETLIST:latch_cells={','.join(uniq_l[:6])}")
    if unmapped:
        uniq_u = sorted(set(unmapped))
        violations.append(f"UNMAPPED_OR_LATCH_GATE_NETLIST:unmapped_cells={','.join(uniq_u[:6])}")

    # When all cells/modules map to CMOS130, audit every module's cell pins, multi-driver shorts,
    # undriven inputs/outputs, and combinational gate feedback cycles (1-cell MUX2_X1 or >=2-cell NAND2 SR latches)!
    if not unmapped and not latches and mod_defs:
        topo_errs = _audit_gv_electrical_and_cycle_topology(cleaned, gv_mod_consts)
        violations.extend(topo_errs)

    return {
        "module_count": len(mod_defs),
        "cell_count": sum(cell_counts.values()),
        "cell_counts": dict(sorted(cell_counts.items())),
        "unmapped_cells": sorted(set(unmapped)),
        "latch_cells": sorted(set(latches)),
        "violations": violations,
    }


def _sweep_touch_pairs(
    boxes_a: list[list[int]],
    boxes_b: list[list[int]],
    *,
    same_list: bool = False,
    min_overlap_2d: bool = False,
    exclude_corner_point: bool = False,
) -> list[tuple[int, int]]:
    """Find all touching or strictly 2D-overlapping rectangle pairs `[x0, y0, x1, y1]` in O(N log N)."""
    if not boxes_a or not boxes_b:
        return []
    pairs: list[tuple[int, int]] = []
    if same_list:
        order = sorted(range(len(boxes_a)), key=lambda idx: (int(boxes_a[idx][0]), idx))
        active: list[tuple[int, int, int, int]] = []
        for i_cur in order:
            ax0, ay0, ax1, ay1 = int(boxes_a[i_cur][0]), int(boxes_a[i_cur][1]), int(boxes_a[i_cur][2]), int(boxes_a[i_cur][3])
            if active:
                if min_overlap_2d:
                    active = [item for item in active if item[1] > ax0]
                else:
                    active = [item for item in active if item[1] >= ax0]
            for j_prev, bx1_prev, by0, by1 in active:
                if min_overlap_2d:
                    hit_y = ay0 < by1 and ay1 > by0
                elif exclude_corner_point:
                    hit_y = (ay0 <= by1 and ay1 >= by0) and not (bx1_prev == ax0 and (ay0 == by1 or ay1 == by0))
                else:
                    hit_y = ay0 <= by1 and ay1 >= by0
                if hit_y:
                    pairs.append((j_prev, i_cur) if j_prev < i_cur else (i_cur, j_prev))
            active.append((i_cur, ax1, ay0, ay1))
        return pairs

    ord_a = sorted(range(len(boxes_a)), key=lambda idx: int(boxes_a[idx][0]))
    ord_b = sorted(range(len(boxes_b)), key=lambda idx: int(boxes_b[idx][0]))
    active_b: list[tuple[int, int, int, int, int]] = []
    ptr_b = 0
    n_b = len(ord_b)
    for i_a in ord_a:
        ax0, ay0, ax1, ay1 = int(boxes_a[i_a][0]), int(boxes_a[i_a][1]), int(boxes_a[i_a][2]), int(boxes_a[i_a][3])
        if min_overlap_2d:
            while ptr_b < n_b and int(boxes_b[ord_b[ptr_b]][0]) < ax1:
                j_b = ord_b[ptr_b]
                bx = boxes_b[j_b]
                if int(bx[2]) > ax0:
                    active_b.append((j_b, int(bx[0]), int(bx[2]), int(bx[1]), int(bx[3])))
                ptr_b += 1
            if active_b:
                active_b = [item for item in active_b if item[2] > ax0]
            for j_b, bx0_b, bx1_b, by0, by1 in active_b:
                if bx0_b < ax1 and bx1_b > ax0 and ay0 < by1 and ay1 > by0:
                    pairs.append((i_a, j_b))
        else:
            while ptr_b < n_b and int(boxes_b[ord_b[ptr_b]][0]) <= ax1:
                j_b = ord_b[ptr_b]
                bx = boxes_b[j_b]
                if int(bx[2]) >= ax0:
                    active_b.append((j_b, int(bx[0]), int(bx[2]), int(bx[1]), int(bx[3])))
                ptr_b += 1
            if active_b:
                active_b = [item for item in active_b if item[2] >= ax0]
            for j_b, bx0_b, bx1_b, by0, by1 in active_b:
                if bx0_b <= ax1 and bx1_b >= ax0 and ay0 <= by1 and ay1 >= by0:
                    if exclude_corner_point and (ax1 == bx0_b or ax0 == bx1_b) and (ay1 == by0 or ay0 == by1):
                        continue
                    pairs.append((i_a, j_b))
    return pairs


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_bbox4(val: Any, label: str) -> tuple[int, int, int, int]:
    if not isinstance(val, (list, tuple)) or len(val) != 4 or not all(_is_strict_int(x) for x in val):
        raise ValueError(f"{label} must be a 4-integer [x0, y0, x1, y1] bbox")
    return (int(val[0]), int(val[1]), int(val[2]), int(val[3]))


def _resolve_layer_map(
    parsed_gds: dict[str, Any],
    die_layout: dict[str, Any] | None,
) -> dict[str, tuple[int, int]]:
    observed_pairs = {
        (b["layer"], b["datatype"])
        for st in parsed_gds["structures"].values()
        for b in st["boundaries"]
    }
    sky_core = {SKYWATER_130_LAYERS[k] for k in ("MET1", "VIA1", "MET2", "VIA2", "MET3")}
    gen_core = {GENERIC_CMOS_LAYERS[k] for k in ("MET1", "VIA1", "MET2", "VIA2", "MET3")}
    if observed_pairs & sky_core:
        canonical = dict(SKYWATER_130_LAYERS)
    elif observed_pairs & gen_core:
        canonical = dict(GENERIC_CMOS_LAYERS)
    else:
        canonical = dict(SKYWATER_130_LAYERS)

    if die_layout is not None and "gds_layers" in die_layout:
        raw_gl = die_layout["gds_layers"]
        if not isinstance(raw_gl, dict):
            raise ValueError("die_json 'gds_layers' must be an object mapping layer names to [layer, datatype]")
        for k, v in raw_gl.items():
            if not isinstance(v, (list, tuple)) or len(v) != 2 or not _is_strict_int(v[0]) or not _is_strict_int(v[1]):
                raise ValueError(f"die_json gds_layers[{k!r}] must be a 2-integer [layer, datatype] pair")
            pair = (int(v[0]), int(v[1]))
            if str(k) in ("MET1", "VIA1", "MET2", "VIA2", "MET3") and pair != canonical[str(k)]:
                raise ValueError(
                    f"die_json gds_layers[{k!r}]={pair} mismatches physical GDSII layer {canonical[str(k)]}"
                )
    return canonical


_HARD_DSP_MACRO_RE = re.compile(
    r"(?:\$_?(?:mul|div|mod|pow|macc)\w*|^(?:SB_MAC16|DSP48[A-Z0-9_]*|MULT18X18[A-Z0-9_]*)$)",
    flags=re.I,
)


def _gv_eval_simple_const(expr_s: str, kc: dict[str, int]) -> int | None:
    s = expr_s.strip()
    if not s:
        return None
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    if s in kc:
        return kc[s]
    m_op = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*|-?\d+)\s*([+-])\s*([A-Za-z_][A-Za-z0-9_]*|-?\d+)", s)
    if m_op:
        la = int(m_op.group(1)) if re.fullmatch(r"-?\d+", m_op.group(1)) else kc.get(m_op.group(1))
        rb = int(m_op.group(3)) if re.fullmatch(r"-?\d+", m_op.group(3)) else kc.get(m_op.group(3))
        if la is not None and rb is not None:
            return (la + rb) if m_op.group(2) == "+" else (la - rb)
    return None


def _audit_gv_electrical_and_cycle_topology(
    cleaned_gv: str,
    mod_consts_list: list[dict[str, int]],
) -> list[str]:
    """Validate CMOS130 cell port maps, net drivers/loads, and combinational gate feedback cycles across all modules."""
    cleaned_gv = re.sub(
        r"`(?:(?:ifdef|ifndef|elsif)\s+[A-Za-z_][A-Za-z0-9_$]*|(?:else|endif)\b)",
        lambda m_pp: " " * len(m_pp.group(0)),
        cleaned_gv,
    )
    mod_re = re.compile(
        r"\bmodule\s+(?:(?:automatic|static)\s+)?(\\\S+|[A-Za-z_][A-Za-z0-9_$]*)\s*"
        r"(?:#\s*\(([^;]*?)\)\s*)?\(([^;]*?)\)\s*;([\s\S]*?)\bendmodule\b",
        flags=re.S,
    )
    inst_hdr_re = re.compile(
        r"(?:^|[;:\n)]|\bendmodule\b|\bbegin\b(?:\s*:\s*(?:\\\S+(?=\s)|[A-Za-z_][A-Za-z0-9_$]*))?|\bend\b(?:\s*:\s*(?:\\\S+(?=\s)|[A-Za-z_][A-Za-z0-9_$]*))?|\bendgenerate\b|\bendcase\b|\bjoin\b|\bjoin_any\b|\bjoin_none\b|\bgenerate\b|\belse\b)\s*"
        r"(\\[$\S]+|\$[A-Za-z0-9_$]+|[A-Za-z_][A-Za-z0-9_$]*)"
        r"(?:\s*#\s*(?:\([^;]*?\)|[0-9._]+[A-Za-z]*)\s*|\s+)"
        r"(\\\S+|[A-Za-z_][A-Za-z0-9_$]*)((?:\s*\[[^\]]*\])*)\s*\(",
        flags=re.M,
    )
    inst_skip = _VERILOG_DECL_KW | {
        "endgenerate", "if", "else", "for", "while", "case", "casez", "casex", "repeat", "forever", "function", "task"
    }

    def _split_c(s_txt: str) -> list[str]:
        out_c: list[str] = []
        pd = bd = cd = 0
        st = 0
        for idx_c, ch_c in enumerate(s_txt):
            if ch_c == "(":
                pd += 1
            elif ch_c == ")":
                pd = max(0, pd - 1)
            elif ch_c == "[":
                bd += 1
            elif ch_c == "]":
                bd = max(0, bd - 1)
            elif ch_c == "{":
                cd += 1
            elif ch_c == "}":
                cd = max(0, cd - 1)
            elif ch_c == "," and pd == 0 and bd == 0 and cd == 0:
                out_c.append(s_txt[st:idx_c])
                st = idx_c + 1
        out_c.append(s_txt[st:])
        return out_c

    def _skip_p(s_txt: str, open_idx: int) -> int:
        dp = 0
        for k_p in range(open_idx, len(s_txt)):
            if s_txt[k_p] == "(":
                dp += 1
            elif s_txt[k_p] == ")":
                dp -= 1
                if dp == 0:
                    return k_p + 1
        return len(s_txt)

    def _ntok(raw_t: str) -> str:
        t_s = raw_t.strip()
        if t_s.startswith("\\"):
            t_s = t_s[1:].strip()
        return re.sub(r"\s+", "", t_s)

    # First pass: harvest port map `(ordered_port_names, {bit_or_port: dir}, {port: (msb, lsb)})` per module
    parsed_mods: list[tuple[str, str, dict[str, int], list[str], dict[str, str], dict[str, tuple[int, int]]]] = []
    submod_specs: dict[str, tuple[list[str], dict[str, str], dict[str, int]]] = {}
    for m_idx, m_b in enumerate(mod_re.finditer(cleaned_gv)):
        mn = m_b.group(1).lstrip("\\").strip()
        hdr_p = m_b.group(3) or ""
        body_p = m_b.group(4) or ""
        kc = mod_consts_list[m_idx] if m_idx < len(mod_consts_list) else {}
        sig_rng: dict[str, tuple[int, int]] = {}
        io_dirs: dict[str, str] = {}
        port_base_dirs: dict[str, str] = {}
        port_base_widths: dict[str, int] = {}
        ordered_ports: list[str] = []

        def _prng(txt_r: str, _kc: dict[str, int] = kc) -> tuple[int, int] | None:
            m_r = re.search(r"\[\s*([^:\[\]]+?)\s*:\s*([^:\[\]]+?)\s*\]", txt_r)
            if not m_r:
                return None
            av = _gv_eval_simple_const(m_r.group(1), _kc)
            bv = _gv_eval_simple_const(m_r.group(2), _kc)
            if av is None or bv is None or abs(av - bv) > 4096:
                return None
            return (av, bv)

        cur_d: str | None = None
        cur_r: tuple[int, int] | None = None
        for p_seg in _split_c(hdr_p):
            seg_l = p_seg.split("=", 1)[0].strip()
            if not seg_l:
                continue
            m_d = re.search(r"\b(input|output|inout)\b", seg_l)
            if m_d:
                cur_d = m_d.group(1)
                cur_r = _prng(seg_l)
            elif "[" in seg_l and cur_d is not None:
                rc = _prng(seg_l)
                if rc is not None:
                    cur_r = rc
            no_br = re.sub(r"\[[^\]]*\]", " ", seg_l)
            toks_p = [tk.lstrip("\\") for tk in re.findall(r"\\\S+|[A-Za-z_][A-Za-z0-9_$]*", no_br) if tk.lstrip("\\") not in _VERILOG_DECL_KW]
            if toks_p:
                pn = toks_p[-1]
                if pn not in ordered_ports:
                    ordered_ports.append(pn)
                if cur_d is not None:
                    port_base_dirs[pn] = cur_d
                    if cur_r is not None:
                        sig_rng[pn] = cur_r
                        port_base_widths[pn] = abs(cur_r[0] - cur_r[1]) + 1
                        for b_i in range(min(cur_r), max(cur_r) + 1):
                            io_dirs[f"{pn}[{b_i}]"] = cur_d
                    else:
                        port_base_widths[pn] = 1
                        io_dirs[pn] = cur_d

        for m_decl in re.finditer(r"\b(input|output|inout|wire|uwire|tri|logic|reg)\b([^;]*);", body_p, flags=re.S):
            dkw = m_decl.group(1)
            drest = m_decl.group(2)
            drng = _prng(drest.split("=", 1)[0])
            d_clean = re.sub(
                r"^\s*(?:wire|uwire|tri|reg|logic|var|signed|unsigned|\[[^;\[\]]*\]|\s)+",
                " ",
                drest,
            )
            for d_ch in _split_c(d_clean):
                dlhs = re.sub(r"\[[^\]]*\]", " ", d_ch.split("=", 1)[0])
                dtoks = [tk.lstrip("\\") for tk in re.findall(r"\\\S+|[A-Za-z_][A-Za-z0-9_$]*", dlhs) if tk.lstrip("\\") not in _VERILOG_DECL_KW]
                if not dtoks:
                    continue
                sn = dtoks[-1]
                if drng is not None:
                    sig_rng[sn] = drng
                if dkw in ("input", "output", "inout"):
                    port_base_dirs[sn] = dkw
                    if sn in io_dirs and drng is not None:
                        del io_dirs[sn]
                    if drng is not None:
                        port_base_widths[sn] = abs(drng[0] - drng[1]) + 1
                        for b_i in range(min(drng), max(drng) + 1):
                            io_dirs[f"{sn}[{b_i}]"] = dkw
                    else:
                        port_base_widths.setdefault(sn, 1)
                        io_dirs[sn] = dkw

        submod_specs[mn] = (ordered_ports, port_base_dirs, port_base_widths)
        parsed_mods.append((mn, hdr_p, body_p, kc, ordered_ports, io_dirs, sig_rng))

    mod_meta_by_name: dict[str, tuple[dict[str, int], dict[str, tuple[int, int]], dict[str, str]]] = {
        mn_m: (kc_m, sr_m, io_m) for mn_m, _, _, kc_m, _, io_m, sr_m in parsed_mods
    }
    mod_comb_adj: dict[str, dict[str, set[str]]] = {}
    mod_io_uf_roots: dict[str, dict[str, tuple[str, str]]] = {}
    mod_sub_insts: dict[str, list[tuple[str, dict[str, str]]]] = {}

    errs: list[str] = []
    for mn, hdr_p, body_p, kc, _, io_dirs, sig_rng in parsed_mods:
        def _exp_bits(expr_raw: str, _kc: dict[str, int] = kc, _sr: dict[str, tuple[int, int]] = sig_rng) -> list[str]:
            ex = expr_raw.strip()
            while ex.startswith("(") and ex.endswith(")") and _skip_p(ex, 0) == len(ex):
                ex = ex[1:-1].strip()
            if not ex:
                return []
            if ex.startswith("{") and ex.endswith("}"):
                b_out: list[str] = []
                for sub_e in _split_c(ex[1:-1]):
                    b_out.extend(_exp_bits(sub_e))
                return b_out
            m_lit = re.fullmatch(r"(\d+)?\s*'[sS]?([bBhHdDoO])\s*([0-9a-fA-FxXzZ_]+)", ex)
            if m_lit:
                w_l = int(m_lit.group(1)) if m_lit.group(1) else 32
                raw_digs = m_lit.group(3).replace("_", "")
                if any(ch_xz in raw_digs.lower() for ch_xz in ("x", "z")):
                    return ["__CONST_XZ__"] * max(1, int(m_lit.group(1)) if m_lit.group(1) else 1)
                val_l = int(raw_digs, {"b": 2, "o": 8, "d": 10, "h": 16}[m_lit.group(2).lower()])
                return [f"__CONST_{(val_l >> bit_k) & 1}__" for bit_k in range(w_l - 1, -1, -1)]
            if ex in ("'0",):
                return ["__CONST_0__"]
            if ex in ("'1",):
                return ["__CONST_1__"]
            if ex.lower() in ("'x", "'z"):
                return ["__CONST_XZ__"]
            if re.fullmatch(r"\d[\d_]*", ex):
                val_d = int(ex.replace("_", ""), 10)
                w_d = max(32, val_d.bit_length())
                return [f"__CONST_{(val_d >> bit_k) & 1}__" for bit_k in range(w_d - 1, -1, -1)]
            m_sl = re.fullmatch(r"(\\\S+|[A-Za-z_][A-Za-z0-9_$]*)\s*\[\s*([^:\[\]]+?)\s*:\s*([^:\[\]]+?)\s*\]", ex)
            if m_sl:
                b_nm = _ntok(m_sl.group(1))
                ms_i = _gv_eval_simple_const(m_sl.group(2), _kc)
                ls_i = _gv_eval_simple_const(m_sl.group(3), _kc)
                if ms_i is not None and ls_i is not None and abs(ms_i - ls_i) <= 4096:
                    step = -1 if ms_i >= ls_i else 1
                    return [f"{b_nm}[{k_b}]" for k_b in range(ms_i, ls_i + step, step)]
            m_ix = re.fullmatch(r"(\\\S+|[A-Za-z_][A-Za-z0-9_$]*)\s*\[\s*([^:\[\]]+?)\s*\]", ex)
            if m_ix:
                b_nm = _ntok(m_ix.group(1))
                ix_v = _gv_eval_simple_const(m_ix.group(2), _kc)
                if ix_v is not None:
                    return [f"{b_nm}[{ix_v}]"]
            nt = _ntok(ex)
            if nt in _sr:
                ms_r, ls_r = _sr[nt]
                step_r = -1 if ms_r >= ls_r else 1
                return [f"{nt}[{k_b}]" for k_b in range(ms_r, ls_r + step_r, step_r)]
            return [nt]

        uf_p: dict[str, str] = {}

        def _f_u(x_s: str) -> str:
            uf_p.setdefault(x_s, x_s)
            while uf_p[x_s] != x_s:
                uf_p[x_s] = uf_p[uf_p[x_s]]
                x_s = uf_p[x_s]
            return x_s

        def _u_u(a_s: str, b_s: str) -> None:
            ra, rb = _f_u(a_s), _f_u(b_s)
            if ra != rb:
                if ra.startswith("__CONST_"):
                    uf_p[rb] = ra
                else:
                    uf_p[ra] = rb

        assigned_lhs_bits: set[str] = set()
        expr_drv_bits: list[str] = []
        directed_assign_pairs: list[tuple[str, str]] = []

        def _proc_gv_assign_chunk(alhs: str, arhs: str) -> None:
            alhs_c = re.sub(
                r"^(?:\s*(?:input|output|inout|wire|uwire|tri|reg|logic|var|signed|unsigned)\b|\s*\[[^;\[\]]*\]|\s+)+",
                "",
                alhs,
            ).strip()
            l_b = _exp_bits(alhs_c)
            arhs_s = arhs.strip()
            has_behav_op = bool(re.search(r"[~&|^?+*/%<>!=]|(?<!\[)\s*-\s*(?!\d+\s*\])", arhs_s))
            if has_behav_op:
                errs.append(f"UNMAPPED_OR_LATCH_GATE_NETLIST:behavioral_assign_expr_in_{mn}")
            r_b = [] if has_behav_op else _exp_bits(arhs_s)
            for lb in l_b:
                if lb.startswith("__CONST_"):
                    errs.append(f"GDS_SHORTED_NET_OR_POWER_RAIL:gate_verilog_const_lhs_in_{mn}")
                else:
                    if lb in assigned_lhs_bits or io_dirs.get(lb) == "input":
                        errs.append(f"GDS_SHORTED_NET_OR_POWER_RAIL:gate_verilog_multiple_drivers_in_{mn}")
                    assigned_lhs_bits.add(lb)
            if has_behav_op:
                expr_drv_bits.extend(lb for lb in l_b if not lb.startswith("__CONST_"))
            elif l_b and r_b:
                if len(r_b) >= len(l_b):
                    r_aligned = r_b[-len(l_b) :]
                else:
                    r_aligned = ["__CONST_0__"] * (len(l_b) - len(r_b)) + r_b
                for lb, rb in zip(l_b, r_aligned):
                    if lb.startswith("__CONST_") and rb.startswith("__CONST_") and lb != rb:
                        errs.append(f"GDS_SHORTED_NET_OR_POWER_RAIL:gate_verilog_const_short_in_{mn}")
                    else:
                        if not lb.startswith("__CONST_"):
                            directed_assign_pairs.append((lb, rb))
                        _u_u(lb, rb)

        for hdr_seg_a in _split_c(hdr_p):
            if "=" in hdr_seg_a and not re.search(r"^\s*(?:parameter|localparam)\b", hdr_seg_a):
                hl_a, hr_a = hdr_seg_a.split("=", 1)
                _proc_gv_assign_chunk(hl_a, hr_a)

        for m_as in re.finditer(r"\b(?:assign|wire|uwire|tri|logic|reg|output|inout)\b([^;]*);", body_p, flags=re.S):
            for ch_a in _split_c(m_as.group(1)):
                if "=" not in ch_a:
                    continue
                alhs, arhs = ch_a.split("=", 1)
                _proc_gv_assign_chunk(alhs, arhs)

        cell_conns: list[tuple[str, dict[str, str]]] = []
        sub_out_bits: list[str] = []
        sub_in_bits: list[str] = []

        inst_chain_topo_re = re.compile(
            r"\s*,\s*(\\\S+|[A-Za-z_][A-Za-z0-9_$]*)((?:\s*\[[^\]]*\])*)\s*\(",
            flags=re.S,
        )
        pos_inst_t = 0
        while True:
            m_inst = inst_hdr_re.search(body_p, pos_inst_t)
            if not m_inst:
                break
            ctype = m_inst.group(1).strip().lstrip("\\")
            cur_arr_s = (m_inst.group(3) or "").strip()
            cur_open_p = m_inst.end() - 1
            if ctype in inst_skip:
                pos_inst_t = m_inst.end()
                continue
            while True:
                close_p = _skip_p(body_p, cur_open_p)
                pos_inst_t = close_p
                if ctype != "FILL_X1":
                    if ":" in cur_arr_s:
                        errs.append(f"UNMAPPED_OR_LATCH_GATE_NETLIST:unflattened_instance_array={ctype}{cur_arr_s}")
                    else:
                        arg_str = body_p[cur_open_p + 1 : max(cur_open_p + 1, close_p - 1)].strip()
                        raw_args = _split_c(arg_str) if arg_str else []

                        if ctype in ALLOWED_CMOS130_CELLS:
                            exp_pins = list(DEFAULT_CMOS130_PINS.get(ctype, {}).keys())
                            exp_set = set(exp_pins)
                            wc_c_gv = sum(1 for a_wgv in raw_args if a_wgv.strip() == ".__sv_wildcard_ports__")
                            if wc_c_gv > 0:
                                if wc_c_gv > 1:
                                    errs.append(f"GDS_SHORTED_NET_OR_POWER_RAIL:duplicate_wildcard_ports_on_{ctype}")
                                exp_named_gv = {
                                    m_egv.group(1).lstrip("\\").strip()
                                    for a_wgv in raw_args
                                    for m_egv in (re.match(r"^\.\s*(\\\S+|[A-Za-z_][A-Za-z0-9_$]*)", a_wgv.strip()),)
                                    if m_egv and m_egv.group(1) != "__sv_wildcard_ports__"
                                }
                                raw_args = [
                                    *(
                                        f".{fp_gv}({fp_gv})"
                                        for a_wgv in raw_args
                                        if a_wgv.strip() == ".__sv_wildcard_ports__"
                                        for fp_gv in exp_pins
                                        if fp_gv not in exp_named_gv
                                    ),
                                    *(a_wgv for a_wgv in raw_args if a_wgv.strip() != ".__sv_wildcard_ports__"),
                                ]
                            pmap: dict[str, str] = {}
                            saw_named = wc_c_gv > 0
                            saw_pos = False
                            for idx_a, arg_c in enumerate(raw_args):
                                ac = arg_c.strip()
                                if not ac:
                                    errs.append(f"GDS_OPEN_SIGNAL_NET:gate_verilog_empty_port_arg_on_{ctype}")
                                    continue
                                m_np = re.match(r"^\.\s*(\\\S+|[A-Za-z_][A-Za-z0-9_$]*)(?:\s*\(([\s\S]*)\))?$", ac)
                                if m_np:
                                    saw_named = True
                                    p_nm = m_np.group(1).lstrip("\\").strip()
                                    p_ex = m_np.group(2).strip() if m_np.group(2) is not None else p_nm
                                    if p_nm not in exp_set:
                                        errs.append(f"UNMAPPED_OR_LATCH_GATE_NETLIST:unknown_cell_pin={ctype}.{p_nm}")
                                        continue
                                    if p_nm in pmap:
                                        errs.append(f"GDS_SHORTED_NET_OR_POWER_RAIL:duplicate_cell_pin={ctype}.{p_nm}")
                                        continue
                                    if not p_ex:
                                        errs.append(f"GDS_OPEN_SIGNAL_NET:unconnected_cell_pin={ctype}.{p_nm}")
                                        continue
                                    eb = _exp_bits(p_ex)
                                    if len(eb) != 1:
                                        errs.append(f"UNMAPPED_OR_LATCH_GATE_NETLIST:invalid_pin_width={ctype}.{p_nm}")
                                        continue
                                    pmap[p_nm] = eb[0]
                                else:
                                    saw_pos = True
                                    if idx_a >= len(exp_pins):
                                        errs.append(f"UNMAPPED_OR_LATCH_GATE_NETLIST:excess_positional_pins_on_{ctype}")
                                        continue
                                    eb = _exp_bits(ac)
                                    if len(eb) != 1:
                                        errs.append(f"UNMAPPED_OR_LATCH_GATE_NETLIST:invalid_pin_width={ctype}.{exp_pins[idx_a]}")
                                        continue
                                    pmap[exp_pins[idx_a]] = eb[0]
                            if saw_named and saw_pos:
                                errs.append(f"UNMAPPED_OR_LATCH_GATE_NETLIST:mixed_named_and_positional_pins_on_{ctype}")
                            missing_cp = sorted(exp_set - set(pmap.keys()))
                            if missing_cp:
                                errs.append(f"GDS_OPEN_SIGNAL_NET:missing_cell_pins={ctype}:{','.join(missing_cp)}")
                            for out_k in ("Y", "Q"):
                                if out_k in pmap and pmap[out_k].startswith("__CONST_"):
                                    errs.append(f"GDS_SHORTED_NET_OR_POWER_RAIL:cell_output_tied_to_constant={ctype}.{out_k}")
                            cell_conns.append((ctype, pmap))
                        elif ctype in submod_specs:
                            if ctype == mn:
                                errs.append(f"UNMAPPED_OR_LATCH_GATE_NETLIST:recursive_module_instantiation_in_{mn}")
                            else:
                                sm_order, sm_dirs, sm_widths = submod_specs[ctype]
                                wc_sm_gv = sum(1 for a_wgv in raw_args if a_wgv.strip() == ".__sv_wildcard_ports__")
                                if wc_sm_gv > 0:
                                    if wc_sm_gv > 1:
                                        errs.append(f"GDS_OPEN_SIGNAL_NET:duplicate_wildcard_ports_on_{ctype}")
                                    exp_sm_gv = {
                                        m_egv.group(1).lstrip("\\").strip()
                                        for a_wgv in raw_args
                                        for m_egv in (re.match(r"^\.\s*(\\\S+|[A-Za-z_][A-Za-z0-9_$]*)", a_wgv.strip()),)
                                        if m_egv and m_egv.group(1) != "__sv_wildcard_ports__"
                                    }
                                    raw_args = [
                                        *(a_wgv for a_wgv in raw_args if a_wgv.strip() != ".__sv_wildcard_ports__"),
                                        *(
                                            f".{fp_gv}({fp_gv})"
                                            for fp_gv in sm_order
                                            if fp_gv not in exp_sm_gv
                                        ),
                                    ]
                                callee_kc, callee_sr, _ = mod_meta_by_name.get(ctype, ({}, {}, {}))
                                seen_sm_p: set[str] = set()
                                inst_fbit_to_caller_root: dict[str, str] = {}
                                for idx_a, arg_c in enumerate(raw_args):
                                    ac = arg_c.strip()
                                    if not ac:
                                        errs.append(f"GDS_OPEN_SIGNAL_NET:empty_submodule_port_on_{ctype}")
                                        continue
                                    m_np = re.match(r"^\.\s*(\\\S+|[A-Za-z_][A-Za-z0-9_$]*)(?:\s*\(([\s\S]*)\))?$", ac)
                                    if m_np:
                                        sp_nm = m_np.group(1).lstrip("\\").strip()
                                        sp_ex = m_np.group(2).strip() if m_np.group(2) is not None else sp_nm
                                    elif idx_a < len(sm_order):
                                        sp_nm = sm_order[idx_a]
                                        sp_ex = ac
                                    else:
                                        errs.append(f"UNMAPPED_OR_LATCH_GATE_NETLIST:excess_ports_on_submodule={ctype}")
                                        continue
                                    if sp_nm not in sm_dirs or sp_nm in seen_sm_p or not sp_ex:
                                        errs.append(f"GDS_OPEN_SIGNAL_NET:invalid_or_duplicate_submodule_port={ctype}.{sp_nm}")
                                        continue
                                    seen_sm_p.add(sp_nm)
                                    eb = _exp_bits(sp_ex)
                                    if len(eb) != sm_widths.get(sp_nm, 1):
                                        errs.append(f"GDS_OPEN_SIGNAL_NET:submodule_port_width_mismatch={ctype}.{sp_nm}")
                                        continue
                                    callee_fbits = _exp_bits(sp_nm, callee_kc, callee_sr)
                                    if len(callee_fbits) == len(eb):
                                        for f_bit, act_bit in zip(callee_fbits, eb):
                                            inst_fbit_to_caller_root[f_bit] = act_bit
                                    s_dir = sm_dirs[sp_nm]
                                    if s_dir in ("output", "inout"):
                                        sub_out_bits.extend(eb)
                                    else:
                                        sub_in_bits.extend(eb)
                                if set(sm_dirs.keys()) != seen_sm_p:
                                    errs.append(f"GDS_OPEN_SIGNAL_NET:missing_submodule_ports_on_{ctype}")
                                if inst_fbit_to_caller_root:
                                    mod_sub_insts.setdefault(mn, []).append((ctype, inst_fbit_to_caller_root))
                m_ch_t = inst_chain_topo_re.match(body_p, pos_inst_t)
                if not m_ch_t:
                    break
                cur_arr_s = (m_ch_t.group(2) or "").strip()
                cur_open_p = m_ch_t.end() - 1

        # Directed per-bit driver count & acyclic reachability from true root drivers (`assign lb = rb` drives `lb` from `rb`, never backward!)
        direct_bit_drvs: Counter[str] = Counter()
        root_driven_bits: set[str] = {"__CONST_0__", "__CONST_1__", "__CONST_XZ__"}
        for io_bit, io_d in io_dirs.items():
            if io_d in ("input", "inout"):
                direct_bit_drvs[io_bit] += 1
                root_driven_bits.add(io_bit)
        for _, pmap in cell_conns:
            for pk, pv in pmap.items():
                if pk in ("Y", "Q"):
                    direct_bit_drvs[pv] += 1
                    root_driven_bits.add(pv)
        for sb_o in sub_out_bits:
            direct_bit_drvs[sb_o] += 1
            root_driven_bits.add(sb_o)
        for ex_b in expr_drv_bits:
            direct_bit_drvs[ex_b] += 1
            root_driven_bits.add(ex_b)
        fwd_assign_adj: dict[str, list[str]] = {}
        for lb_d, rb_d in directed_assign_pairs:
            direct_bit_drvs[lb_d] += 1
            fwd_assign_adj.setdefault(rb_d, []).append(lb_d)

        reach_driven: set[str] = set(root_driven_bits)
        bfs_drv_q: list[str] = list(root_driven_bits)
        while bfs_drv_q:
            cur_db = bfs_drv_q.pop()
            for nxt_db in fwd_assign_adj.get(cur_db, ()):
                if nxt_db not in reach_driven:
                    reach_driven.add(nxt_db)
                    bfs_drv_q.append(nxt_db)

        # Driver count per Union-Find root
        drv_counts: Counter[str] = Counter()
        for r_k in ("__CONST_0__", "__CONST_1__", "__CONST_XZ__"):
            drv_counts[_f_u(r_k)] += 1
        for io_bit, io_d in io_dirs.items():
            if io_d in ("input", "inout"):
                drv_counts[_f_u(io_bit)] += 1
        for _, pmap in cell_conns:
            for pk, pv in pmap.items():
                if pk in ("Y", "Q"):
                    drv_counts[_f_u(pv)] += 1
        for sb_o in sub_out_bits:
            drv_counts[_f_u(sb_o)] += 1
        for ex_b in expr_drv_bits:
            drv_counts[_f_u(ex_b)] += 1

        if (
            any(cnt > 1 for b_k, cnt in direct_bit_drvs.items() if not b_k.startswith("__CONST_"))
            or any(cnt > 1 for cnt in drv_counts.values())
            or (_f_u("__CONST_0__") == _f_u("__CONST_1__"))
        ):
            errs.append(f"GDS_SHORTED_NET_OR_POWER_RAIL:gate_verilog_multiple_drivers_in_{mn}")

        for _, rb_chk in directed_assign_pairs:
            if rb_chk not in reach_driven:
                errs.append(f"GDS_OPEN_SIGNAL_NET:gate_verilog_undriven_assign_rhs={rb_chk}")
        for ct, pmap in cell_conns:
            for pk, pv in pmap.items():
                if pk not in ("Y", "Q") and (drv_counts[_f_u(pv)] == 0 or pv not in reach_driven):
                    errs.append(f"GDS_OPEN_SIGNAL_NET:gate_verilog_undriven_cell_input={ct}.{pk}")
        for sb_i in sub_in_bits:
            if drv_counts[_f_u(sb_i)] == 0 or sb_i not in reach_driven:
                errs.append(f"GDS_OPEN_SIGNAL_NET:gate_verilog_undriven_submodule_input_in_{mn}")
        for io_bit, io_d in io_dirs.items():
            if io_d == "output" and (drv_counts[_f_u(io_bit)] == 0 or io_bit not in reach_driven):
                errs.append(f"GDS_OPEN_SIGNAL_NET:gate_verilog_undriven_output_port={io_bit}")

        # Build direct combinational CMOS gate dependency graph for `mn` (hierarchical propagation & DFS follow below)
        comb_adj: dict[str, set[str]] = {}
        for ct, pmap in cell_conns:
            if ct in ("DFF_P", "DFF_PN0", "TIEHI_X1", "TIELO_X1", "FILL_X1"):
                continue
            out_r = _f_u(pmap["Y"]) if "Y" in pmap else None
            if out_r is None or out_r.startswith("__CONST_"):
                continue
            in_rs = {
                _f_u(pv)
                for pk, pv in pmap.items()
                if pk != "Y" and not _f_u(pv).startswith("__CONST_")
            }
            comb_adj.setdefault(out_r, set()).update(in_rs)

        mod_comb_adj[mn] = comb_adj
        mod_io_uf_roots[mn] = {io_b: (_f_u(io_b), io_d) for io_b, io_d in io_dirs.items()}
        if mn in mod_sub_insts:
            mod_sub_insts[mn] = [
                (callee_nm, {fb_k: _f_u(act_b) for fb_k, act_b in fb_map.items()})
                for callee_nm, fb_map in mod_sub_insts[mn]
            ]

    # Propagate combinational `output_port <- input_port` dependencies across arbitrary-depth submodule hierarchies
    if mod_sub_insts:
        for _ in range(len(parsed_mods) + 1):
            changed_hier = False
            port_comb_summary: dict[str, dict[str, set[str]]] = {}
            for mn_s, io_rmap in mod_io_uf_roots.items():
                c_adj_s = mod_comb_adj.get(mn_s, {})
                in_roots_to_fbits: dict[str, set[str]] = {}
                for fb_i, (r_i, d_i) in io_rmap.items():
                    if d_i in ("input", "inout") and not r_i.startswith("__CONST_"):
                        in_roots_to_fbits.setdefault(r_i, set()).add(fb_i)
                if not in_roots_to_fbits:
                    continue
                mod_sum: dict[str, set[str]] = {}
                for fb_o, (r_o, d_o) in io_rmap.items():
                    if d_o not in ("output", "inout") or r_o.startswith("__CONST_"):
                        continue
                    vis_r: set[str] = {r_o}
                    q_r: list[str] = [r_o]
                    hit_in_fbits: set[str] = set()
                    while q_r:
                        cur_r = q_r.pop()
                        if cur_r in in_roots_to_fbits:
                            hit_in_fbits.update(in_roots_to_fbits[cur_r])
                        for nxt_r in c_adj_s.get(cur_r, ()):
                            if nxt_r not in vis_r and not nxt_r.startswith("__CONST_"):
                                vis_r.add(nxt_r)
                                q_r.append(nxt_r)
                    hit_in_fbits.discard(fb_o)
                    if hit_in_fbits:
                        mod_sum[fb_o] = hit_in_fbits
                if mod_sum:
                    port_comb_summary[mn_s] = mod_sum

            for caller_mn, sub_list in mod_sub_insts.items():
                caller_adj = mod_comb_adj.setdefault(caller_mn, {})
                for callee_nm, conn_map in sub_list:
                    c_sum = port_comb_summary.get(callee_nm)
                    if not c_sum:
                        continue
                    for out_fb, dep_in_fbs in c_sum.items():
                        caller_out_r = conn_map.get(out_fb)
                        if not caller_out_r or caller_out_r.startswith("__CONST_"):
                            continue
                        new_in_rs = {
                            conn_map[in_fb]
                            for in_fb in dep_in_fbs
                            if in_fb in conn_map and not conn_map[in_fb].startswith("__CONST_")
                        }
                        if new_in_rs:
                            dst_set = caller_adj.setdefault(caller_out_r, set())
                            before_n = len(dst_set)
                            dst_set.update(new_in_rs)
                            if len(dst_set) > before_n:
                                changed_hier = True
            if not changed_hier:
                break

    # Iterative 3-color DFS on combinational CMOS gate + submodule dependency graph (`1`-cell MUX2_X1, `>=2`-cell NAND2 SR, & hierarchical loops!)
    for mn, *_ in parsed_mods:
        comb_adj = mod_comb_adj.get(mn, {})
        g_col: dict[str, int] = {}
        found_gate_cycle = False
        for st_r in sorted(comb_adj.keys()):
            if g_col.get(st_r, 0) != 0:
                continue
            stk_c: list[tuple[str, list[str], int]] = [(st_r, sorted(comb_adj.get(st_r, ())), 0)]
            g_col[st_r] = 1
            while stk_c:
                u_r, nb_r, ix_r = stk_c[-1]
                if ix_r >= len(nb_r):
                    g_col[u_r] = 2
                    stk_c.pop()
                    continue
                stk_c[-1] = (u_r, nb_r, ix_r + 1)
                v_r = nb_r[ix_r]
                st_c = g_col.get(v_r, 0)
                if st_c == 1:
                    found_gate_cycle = True
                    break
                if st_c == 0 and v_r in comb_adj:
                    g_col[v_r] = 1
                    stk_c.append((v_r, sorted(comb_adj.get(v_r, ())), 0))
            if found_gate_cycle:
                break
        if found_gate_cycle:
            errs.append(f"UNMAPPED_OR_LATCH_GATE_NETLIST:combinational_gate_feedback_cycle_in_{mn}")

    return list(dict.fromkeys(errs))


def _extract_gv_top_lvs_graph(gate_v_text: str) -> dict[str, Any] | None:
    """Extract top-module name, expanded primary I/O pin set, and active CMOS130 cell connectivity graph from gate Verilog."""
    cleaned = _strip_verilog_comments(gate_v_text)
    mod_block_re = re.compile(
        r"\bmodule\s+(?:(?:automatic|static)\s+)?(\\\S+|[A-Za-z_][A-Za-z0-9_$]*)\s*"
        r"(?:#\s*\(([^;]*?)\)\s*)?\(([^;]*?)\)\s*;([\s\S]*?)\bendmodule\b",
        flags=re.S,
    )
    inst_hdr_re = re.compile(
        r"(?:^|[;:\n)]|\bbegin\b(?:\s*:\s*(?:\\\S+(?=\s)|[A-Za-z_][A-Za-z0-9_$]*))?|\bend\b(?:\s*:\s*(?:\\\S+(?=\s)|[A-Za-z_][A-Za-z0-9_$]*))?|\bendgenerate\b|\bendcase\b|\bjoin\b|\bjoin_any\b|\bjoin_none\b|\bgenerate\b|\belse\b)\s*"
        r"(\\[$\S]+|\$[A-Za-z0-9_$]+|[A-Za-z_][A-Za-z0-9_$]*)"
        r"(?:\s*#\s*(?:\([^;]*?\)|[0-9._]+[A-Za-z]*)\s*|\s+)"
        r"(\\\S+|[A-Za-z_][A-Za-z0-9_$]*)(?:\s*\[[^\]]*\])*\s*\(",
        flags=re.M,
    )
    inst_skip = _VERILOG_DECL_KW | {
        "endgenerate", "if", "else", "for", "while", "case", "casez", "casex", "repeat", "forever", "function", "task"
    }

    def _split_top_c(s_txt: str) -> list[str]:
        out_c: list[str] = []
        pd = bd = cd = 0
        st = 0
        for idx_c, ch_c in enumerate(s_txt):
            if ch_c == "(":
                pd += 1
            elif ch_c == ")":
                pd = max(0, pd - 1)
            elif ch_c == "[":
                bd += 1
            elif ch_c == "]":
                bd = max(0, bd - 1)
            elif ch_c == "{":
                cd += 1
            elif ch_c == "}":
                cd = max(0, cd - 1)
            elif ch_c == "," and pd == 0 and bd == 0 and cd == 0:
                out_c.append(s_txt[st:idx_c])
                st = idx_c + 1
        out_c.append(s_txt[st:])
        return out_c

    def _skip_par(s_txt: str, open_idx: int) -> int:
        dp = 0
        for k_p in range(open_idx, len(s_txt)):
            if s_txt[k_p] == "(":
                dp += 1
            elif s_txt[k_p] == ")":
                dp -= 1
                if dp == 0:
                    return k_p + 1
        return len(s_txt)

    def _norm_tok(raw_t: str) -> str:
        t_s = raw_t.strip()
        if t_s.startswith("\\"):
            t_s = t_s[1:].strip()
        return re.sub(r"\s+", "", t_s)

    mods: dict[str, tuple[str, str]] = {}
    referenced_mods: set[str] = set()
    for m_b in mod_block_re.finditer(cleaned):
        mn = m_b.group(1).lstrip("\\").strip()
        mods[mn] = (m_b.group(3) or "", m_b.group(4) or "")
    if not mods:
        return None
    for mn, (_, mbody) in mods.items():
        for m_i in inst_hdr_re.finditer(mbody):
            ct = m_i.group(1).strip().lstrip("\\")
            if ct in mods and ct != mn:
                referenced_mods.add(ct)
    top_mods = [m for m in mods if m not in referenced_mods]
    if len(top_mods) != 1:
        return {"multiple_or_zero_top_modules": top_mods}
    top_mod = top_mods[0]
    hdr_ports_raw, body_raw = mods[top_mod]

    sig_ranges: dict[str, tuple[int, int]] = {}
    io_dirs: dict[str, str] = {}

    def _parse_rng(txt_r: str) -> tuple[int, int] | None:
        m_r = re.search(r"\[\s*(-?\d+)\s*:\s*(-?\d+)\s*\]", txt_r)
        if not m_r:
            return None
        a_v, b_v = int(m_r.group(1)), int(m_r.group(2))
        if abs(a_v - b_v) > 4096:
            return None
        return (a_v, b_v)

    cur_dir: str | None = None
    cur_rng: tuple[int, int] | None = None
    for p_seg in _split_top_c(hdr_ports_raw):
        seg_lhs = p_seg.split("=", 1)[0].strip()
        if not seg_lhs:
            continue
        m_d = re.search(r"\b(input|output|inout)\b", seg_lhs)
        if m_d:
            cur_dir = m_d.group(1)
            cur_rng = _parse_rng(seg_lhs)
        elif "[" in seg_lhs and cur_dir is not None:
            r_cand = _parse_rng(seg_lhs)
            if r_cand is not None:
                cur_rng = r_cand
        no_br = re.sub(r"\[[^\]]*\]", " ", seg_lhs)
        toks_p = [
            tk.lstrip("\\")
            for tk in re.findall(r"\\\S+|[A-Za-z_][A-Za-z0-9_$]*", no_br)
            if tk.lstrip("\\") not in _VERILOG_DECL_KW
        ]
        if toks_p and cur_dir is not None:
            pname = toks_p[-1]
            if cur_rng is not None:
                sig_ranges[pname] = cur_rng
                lo_p, hi_p = min(cur_rng), max(cur_rng)
                for b_i in range(lo_p, hi_p + 1):
                    io_dirs[f"{pname}[{b_i}]"] = cur_dir
            else:
                io_dirs[pname] = cur_dir

    for m_decl in re.finditer(r"\b(input|output|inout|wire|uwire|tri|logic|reg)\b([^;]*);", body_raw, flags=re.S):
        dkw = m_decl.group(1)
        drest = m_decl.group(2)
        drng = _parse_rng(drest.split("=", 1)[0])
        d_clean = re.sub(
            r"^\s*(?:wire|uwire|tri|reg|logic|var|signed|unsigned|\[\s*-?\d+\s*:\s*-?\d+\s*\]|\s)+",
            " ",
            drest,
        )
        for d_ch in _split_top_c(d_clean):
            dlhs = re.sub(r"\[[^\]]*\]", " ", d_ch.split("=", 1)[0])
            dtoks = [
                tk.lstrip("\\")
                for tk in re.findall(r"\\\S+|[A-Za-z_][A-Za-z0-9_$]*", dlhs)
                if tk.lstrip("\\") not in _VERILOG_DECL_KW
            ]
            if not dtoks:
                continue
            sn = dtoks[-1]
            if drng is not None:
                sig_ranges[sn] = drng
            if dkw in ("input", "output", "inout"):
                if sn in io_dirs and drng is not None:
                    del io_dirs[sn]
                if drng is not None:
                    lo_d, hi_d = min(drng), max(drng)
                    for b_i in range(lo_d, hi_d + 1):
                        io_dirs[f"{sn}[{b_i}]"] = dkw
                else:
                    io_dirs[sn] = dkw

    def _expand_expr_bits(expr_raw: str) -> list[str]:
        ex = expr_raw.strip()
        if not ex:
            return []
        if ex.startswith("{") and ex.endswith("}"):
            bits_out: list[str] = []
            for sub_e in _split_top_c(ex[1:-1]):
                bits_out.extend(_expand_expr_bits(sub_e))
            return bits_out
        m_lit = re.fullmatch(r"(\d+)?\s*'[sS]?([bBhHdDoO])\s*([0-9a-fA-FxXzZ_]+)", ex)
        if m_lit:
            w_l = int(m_lit.group(1)) if m_lit.group(1) else 32
            raw_digs_lvs = m_lit.group(3).replace("_", "")
            if any(ch_xz in raw_digs_lvs.lower() for ch_xz in ("x", "z")):
                return ["__CONST_XZ__"] * max(1, int(m_lit.group(1)) if m_lit.group(1) else 1)
            val_l = int(raw_digs_lvs, {"b": 2, "o": 8, "d": 10, "h": 16}[m_lit.group(2).lower()])
            return [f"__CONST_{(val_l >> bit_k) & 1}__" for bit_k in range(w_l - 1, -1, -1)]
        if ex == "'0":
            return ["__CONST_0__"]
        if ex == "'1":
            return ["__CONST_1__"]
        if ex.lower() in ("'x", "'z"):
            return ["__CONST_XZ__"]
        if re.fullmatch(r"\d[\d_]*", ex):
            val_d_lvs = int(ex.replace("_", ""), 10)
            w_d_lvs = max(32, val_d_lvs.bit_length())
            return [f"__CONST_{(val_d_lvs >> bit_k) & 1}__" for bit_k in range(w_d_lvs - 1, -1, -1)]
        nt = _norm_tok(ex)
        m_sl = re.fullmatch(r"(.+)\[(-?\d+):(-?\d+)\]", nt)
        if m_sl:
            b_nm, ms_i, ls_i = m_sl.group(1), int(m_sl.group(2)), int(m_sl.group(3))
            step = -1 if ms_i >= ls_i else 1
            return [f"{b_nm}[{k_b}]" for k_b in range(ms_i, ls_i + step, step)]
        m_ix = re.fullmatch(r"(.+)\[(-?\d+)\]", nt)
        if m_ix:
            return [f"{m_ix.group(1)}[{int(m_ix.group(2))}]"]
        if nt in sig_ranges:
            ms_r, ls_r = sig_ranges[nt]
            step_r = -1 if ms_r >= ls_r else 1
            return [f"{nt}[{k_b}]" for k_b in range(ms_r, ls_r + step_r, step_r)]
        return [nt]

    uf_parent: dict[str, str] = {}

    def _uf_find(x_s: str) -> str:
        uf_parent.setdefault(x_s, x_s)
        while uf_parent[x_s] != x_s:
            uf_parent[x_s] = uf_parent[uf_parent[x_s]]
            x_s = uf_parent[x_s]
        return x_s

    def _uf_union(a_s: str, b_s: str) -> None:
        ra, rb = _uf_find(a_s), _uf_find(b_s)
        if ra != rb:
            if ra.startswith("__CONST_"):
                uf_parent[rb] = ra
            else:
                uf_parent[ra] = rb

    for hdr_seg_u in _split_top_c(hdr_ports_raw):
        if "=" in hdr_seg_u and not re.search(r"^\s*(?:parameter|localparam)\b", hdr_seg_u):
            hl_u, hr_u = hdr_seg_u.split("=", 1)
            hl_clean = re.sub(
                r"^(?:\s*(?:input|output|inout|wire|uwire|tri|reg|logic|var|signed|unsigned)\b|\s*\[\s*-?\d+\s*:\s*-?\d+\s*\]|\s+)+",
                "",
                hl_u,
            ).strip()
            l_hb = _expand_expr_bits(hl_clean)
            r_hb = _expand_expr_bits(hr_u)
            if len(l_hb) == len(r_hb):
                for lb_h, rb_h in zip(l_hb, r_hb):
                    _uf_union(lb_h, rb_h)

    for m_as in re.finditer(r"\b(?:assign|wire|uwire|tri|logic|reg|output|inout)\b([^;]*);", body_raw, flags=re.S):
        for ch_a in _split_top_c(m_as.group(1)):
            if "=" not in ch_a:
                continue
            alhs, arhs = ch_a.split("=", 1)
            alhs_clean = re.sub(
                r"^(?:\s*(?:wire|uwire|tri|reg|logic|var|output|inout|signed|unsigned)\b|\s*\[\s*-?\d+\s*:\s*-?\d+\s*\]|\s+)+",
                "",
                alhs,
            ).strip()
            l_bits = _expand_expr_bits(alhs_clean)
            r_bits = _expand_expr_bits(arhs)
            if len(l_bits) == len(r_bits):
                for lb, rb in zip(l_bits, r_bits):
                    _uf_union(lb, rb)

    inst_chain_lvs_re = re.compile(
        r"\s*,\s*(\\\S+|[A-Za-z_][A-Za-z0-9_$]*)(?:\s*\[[^\]]*\])*\s*\(",
        flags=re.S,
    )
    raw_cells: list[tuple[str, dict[str, str]]] = []
    pos_lvs_i = 0
    while True:
        m_inst = inst_hdr_re.search(body_raw, pos_lvs_i)
        if not m_inst:
            break
        ctype = m_inst.group(1).strip().lstrip("\\")
        if ctype in inst_skip:
            pos_lvs_i = m_inst.end()
            continue
        cur_open_lvs = m_inst.end() - 1
        while True:
            close_p = _skip_par(body_raw, cur_open_lvs)
            pos_lvs_i = close_p
            if ctype != "FILL_X1":
                if ctype not in ALLOWED_CMOS130_CELLS:
                    return None
                arg_str = body_raw[cur_open_lvs + 1 : max(cur_open_lvs + 1, close_p - 1)]
                pin_map_c: dict[str, str] = {}
                std_p_order = list(DEFAULT_CMOS130_PINS.get(ctype, {}).keys())
                raw_lvs_args = [a_l.strip() for a_l in _split_top_c(arg_str) if a_l.strip()]
                wc_lvs_cnt = sum(1 for a_wl in raw_lvs_args if a_wl in (".*", ".__sv_wildcard_ports__"))
                if wc_lvs_cnt > 1:
                    return None
                if wc_lvs_cnt == 1:
                    exp_lvs_named: set[str] = set()
                    for a_wl in raw_lvs_args:
                        if a_wl in (".*", ".__sv_wildcard_ports__"):
                            continue
                        m_el = re.match(r"^\.\s*(\\\S+|[A-Za-z_][A-Za-z0-9_$]*)(?:\s*\([\s\S]*\))?$", a_wl)
                        if not m_el:
                            return None
                        exp_lvs_named.add(m_el.group(1).lstrip("\\").strip())
                    raw_lvs_args = [
                        *(a_wl for a_wl in raw_lvs_args if a_wl not in (".*", ".__sv_wildcard_ports__")),
                        *(f".{fp_l}({fp_l})" for fp_l in std_p_order if fp_l not in exp_lvs_named),
                    ]
                for idx_arg, ac in enumerate(raw_lvs_args):
                    m_np = re.match(r"^\.\s*(\\\S+|[A-Za-z_][A-Za-z0-9_$]*)(?:\s*\(([\s\S]*)\))?$", ac)
                    if m_np:
                        p_nm = m_np.group(1).lstrip("\\").strip()
                        if p_nm in pin_map_c:
                            return None
                        p_conn_s = m_np.group(2).strip() if m_np.group(2) is not None else p_nm
                        if not p_conn_s:
                            return None
                        eb = _expand_expr_bits(p_conn_s)
                        pin_map_c[p_nm] = eb[0] if len(eb) == 1 else _norm_tok(p_conn_s)
                    elif idx_arg < len(std_p_order):
                        eb = _expand_expr_bits(ac)
                        pin_map_c[std_p_order[idx_arg]] = eb[0] if len(eb) == 1 else _norm_tok(ac)
                raw_cells.append((ctype, pin_map_c))
            m_ch_lvs = inst_chain_lvs_re.match(body_raw, pos_lvs_i)
            if not m_ch_lvs:
                break
            cur_open_lvs = m_ch_lvs.end() - 1

    resolved_cells: list[tuple[str, dict[str, str]]] = [
        (ct, {pk: _uf_find(pv) for pk, pv in pmap.items()}) for ct, pmap in raw_cells
    ]
    net_ios: dict[str, set[str]] = {}
    for io_nm in io_dirs:
        net_ios.setdefault(_uf_find(io_nm), set()).add(io_nm)

    return {
        "top_module": top_mod,
        "io_pins": dict(io_dirs),
        "cells": resolved_cells,
        "net_ios": net_ios,
    }


def _wl_lvs_graphs_match(
    gv_cells: list[tuple[str, dict[str, Any]]],
    gv_net_ios: dict[Any, set[str]],
    phys_cells: list[tuple[str, dict[str, Any]]],
    phys_net_ios: dict[Any, set[str]],
    *,
    use_io_names: bool,
) -> tuple[bool, str]:
    """4-round 1-WL bipartite cell-net hypergraph equivalence check between gate Verilog and 3D GDSII."""
    if len(gv_cells) != len(phys_cells):
        return False, f"active_cell_count_mismatch({len(gv_cells)}!={len(phys_cells)})"

    def _wl_signature(
        cells_in: list[tuple[str, dict[str, Any]]],
        net_ios_in: dict[Any, set[str]],
    ) -> tuple[Counter[Any], Counter[Any], tuple[tuple[str, ...], tuple[str, ...]]]:
        net_inc: dict[Any, list[tuple[int, str]]] = {
            n_id_io: []
            for n_id_io, io_s in net_ios_in.items()
            if io_s and not (isinstance(n_id_io, str) and n_id_io in ("__CONST_0__", "__CONST_1__"))
        }
        for c_idx, (_, pmap) in enumerate(cells_in):
            for p_nm, n_id in pmap.items():
                if isinstance(n_id, str) and n_id in ("__CONST_0__", "__CONST_1__"):
                    continue
                net_inc.setdefault(n_id, []).append((c_idx, p_nm))
        from collections import deque

        def _is_out_pin_wl(_cell_tp: str, pin_nm: str) -> bool:
            return pin_nm.upper() in ("Y", "Q", "QN", "Z", "ZN", "O", "OUT")

        def _is_clk_pin_wl(pin_nm: str) -> bool:
            return pin_nm.upper() in ("CLK", "CK", "CLOCK", "RST", "RST_N", "RESET", "RESET_N")

        cell_in_nets: list[list[tuple[str, Any]]] = []
        cell_out_nets: list[list[tuple[str, Any]]] = []
        net_to_sink_cells: dict[Any, list[tuple[int, str]]] = {n_id: [] for n_id in net_inc}
        net_to_drv_cells: dict[Any, list[tuple[int, str]]] = {n_id: [] for n_id in net_inc}
        for c_idx_d, (ct_d, pmap_d) in enumerate(cells_in):
            ins_d: list[tuple[str, Any]] = []
            outs_d: list[tuple[str, Any]] = []
            for p_nm_d, n_id_d in pmap_d.items():
                if isinstance(n_id_d, str) and n_id_d in ("__CONST_0__", "__CONST_1__"):
                    continue
                if _is_out_pin_wl(ct_d, p_nm_d):
                    outs_d.append((p_nm_d, n_id_d))
                    net_to_drv_cells.setdefault(n_id_d, []).append((c_idx_d, p_nm_d))
                else:
                    ins_d.append((p_nm_d, n_id_d))
                    if not _is_clk_pin_wl(p_nm_d):
                        net_to_sink_cells.setdefault(n_id_d, []).append((c_idx_d, p_nm_d))
            cell_in_nets.append(ins_d)
            cell_out_nets.append(outs_d)

        net_anchor: dict[Any, Any] = {}
        if use_io_names and net_ios_in and len(net_ios_in) <= 512:
            io_fwd_dists: dict[Any, list[tuple[str, int]]] = {n_id: [] for n_id in net_inc}
            io_bwd_dists: dict[Any, list[tuple[str, int]]] = {n_id: [] for n_id in net_inc}
            for io_src_nid, io_lbls in sorted(net_ios_in.items(), key=lambda kv: tuple(sorted(kv[1]))):
                if isinstance(io_src_nid, str) and io_src_nid in ("__CONST_0__", "__CONST_1__"):
                    continue
                if io_src_nid not in net_inc:
                    continue
                lbl_tup = "|".join(sorted(io_lbls))
                # Directed forward causal propagation (non-clock cell inputs -> cell outputs)
                vis_f: dict[Any, int] = {io_src_nid: 0}
                dq_f = deque([io_src_nid])
                while dq_f:
                    cur_n = dq_f.popleft()
                    d_cur = vis_f[cur_n]
                    io_fwd_dists[cur_n].append((lbl_tup, d_cur))
                    for ci_s, _ in net_to_sink_cells.get(cur_n, ()):
                        for _, out_n in cell_out_nets[ci_s]:
                            if out_n not in vis_f:
                                vis_f[out_n] = d_cur + 1
                                dq_f.append(out_n)
                # Directed backward causal propagation (cell outputs -> non-clock cell inputs)
                vis_b: dict[Any, int] = {io_src_nid: 0}
                dq_b = deque([io_src_nid])
                while dq_b:
                    cur_n = dq_b.popleft()
                    d_cur = vis_b[cur_n]
                    io_bwd_dists[cur_n].append((lbl_tup, d_cur))
                    for ci_d, _ in net_to_drv_cells.get(cur_n, ()):
                        for p_in_b, in_n in cell_in_nets[ci_d]:
                            if not _is_clk_pin_wl(p_in_b) and in_n not in vis_b:
                                vis_b[in_n] = d_cur + 1
                                dq_b.append(in_n)
            for n_id in net_inc:
                net_anchor[n_id] = (
                    tuple(sorted(net_ios_in.get(n_id, ()))),
                    tuple(sorted(io_fwd_dists.get(n_id, ()))),
                    tuple(sorted(io_bwd_dists.get(n_id, ()))),
                )
        else:
            for n_id in net_inc:
                net_anchor[n_id] = (tuple(sorted(net_ios_in.get(n_id, ()))) if use_io_names else (), (), ())

        # Per-cell structural invariants beyond 1-WL: same-net pin equalities, per-input-pin restricted walk cycles,
        # full BFS distance spectrum, & return-cycle spectrum
        max_cyc_hops = min(max(len(cells_in) + 4, 64), 8192)
        all_comb_in_pins = sorted(
            {
                p_nm_k
                for ct_k, pm_k in cells_in
                if not ct_k.upper().startswith("DFF")
                for p_nm_k in pm_k
                if not _is_out_pin_wl(ct_k, p_nm_k) and not _is_clk_pin_wl(p_nm_k)
            }
        )
        cell_cyc_sigs: list[tuple[Any, ...]] = []
        for c_idx_c, (_, pmap_c) in enumerate(cells_in):
            same_pairs = tuple(
                sorted(
                    (p1, p2)
                    for p1, n1 in pmap_c.items()
                    for p2, n2 in pmap_c.items()
                    if p1 < p2 and n1 == n2
                )
            )
            ret_cycs: list[tuple[str, str, int]] = []
            bfs_spectra: list[tuple[str, int, tuple[tuple[int, int], ...]]] = []
            pin_walk_sigs: list[tuple[str, str, int, int]] = []
            in_targets = {
                n_in: [p_in for p_in, n_i2 in cell_in_nets[c_idx_c] if n_i2 == n_in and not _is_clk_pin_wl(p_in)]
                for p_in0, n_in in cell_in_nets[c_idx_c]
                if not _is_clk_pin_wl(p_in0)
            }
            for p_out_c, out_nid_c in cell_out_nets[c_idx_c]:
                vis_cyc: dict[Any, int] = {out_nid_c: 1}
                dq_c = deque([out_nid_c])
                rem_t = set(in_targets.keys())
                while dq_c:
                    cn_c = dq_c.popleft()
                    d_cyc = vis_cyc[cn_c]
                    if cn_c in rem_t:
                        for pin_hit in in_targets[cn_c]:
                            ret_cycs.append((p_out_c, pin_hit, d_cyc))
                        rem_t.discard(cn_c)
                    if d_cyc >= max_cyc_hops:
                        continue
                    for ci_nx, _ in net_to_sink_cells.get(cn_c, ()):
                        for _, nx_out in cell_out_nets[ci_nx]:
                            if nx_out not in vis_cyc:
                                vis_cyc[nx_out] = d_cyc + 1
                                dq_c.append(nx_out)
                bfs_spectra.append((p_out_c, len(vis_cyc), tuple(sorted(Counter(vis_cyc.values()).items()))))
                pw_dist_by_pin: dict[str, dict[Any, int]] = {}
                for restrict_pin in all_comb_in_pins:
                    vis_pw: dict[Any, int] = {out_nid_c: 1}
                    dq_pw = deque([out_nid_c])
                    first_ret_pw = -1
                    while dq_pw:
                        cn_pw = dq_pw.popleft()
                        d_pw = vis_pw[cn_pw]
                        if first_ret_pw < 0 and cn_pw in in_targets:
                            if restrict_pin in in_targets[cn_pw] or "D" in in_targets[cn_pw]:
                                first_ret_pw = d_pw
                        if d_pw >= max_cyc_hops:
                            continue
                        for ci_pw, pin_pw in net_to_sink_cells.get(cn_pw, ()):
                            ct_pw = cells_in[ci_pw][0]
                            if pin_pw == restrict_pin or (ct_pw.upper().startswith("DFF") and pin_pw.upper() == "D"):
                                for _, nx_pw in cell_out_nets[ci_pw]:
                                    if nx_pw not in vis_pw:
                                        vis_pw[nx_pw] = d_pw + 1
                                        dq_pw.append(nx_pw)
                    pw_dist_by_pin[restrict_pin] = vis_pw
                    pin_walk_sigs.append((restrict_pin, p_out_c, len(vis_pw), first_ret_pw))
                # Pin-to-pin generator coordinate table: measures exact `p_base`-walk distance to every 1-hop `p_other` neighbor
                for p_base_rel, v_base_map in pw_dist_by_pin.items():
                    for ci_nb, pin_nb in net_to_sink_cells.get(out_nid_c, ()):
                        if pin_nb == p_base_rel:
                            continue
                        for out_p_nb, out_n_nb in cell_out_nets[ci_nb]:
                            rel_d = v_base_map.get(out_n_nb, -1)
                            if rel_d >= 0:
                                pin_walk_sigs.append((f"REL:{p_base_rel}:{pin_nb}:{out_p_nb}", p_out_c, rel_d, 0))
                # Deterministic unique-label Schreier automaton signature (100% permutation-invariant canonical presentation up to 2048 nets)
                vis_sch: dict[Any, tuple[int, int]] = {out_nid_c: (0, 0)}
                dq_sch = deque([out_nid_c])
                sch_edges: list[tuple[int, str, str, str, int]] = []
                while dq_sch and len(vis_sch) <= 2048:
                    cn_sc = dq_sch.popleft()
                    d_sc, u_sid = vis_sch[cn_sc]
                    by_lbl_sc: dict[tuple[str, str, str], list[Any]] = {}
                    for ci_sc, pin_sc in net_to_sink_cells.get(cn_sc, ()):
                        ct_sc = cells_in[ci_sc][0]
                        for out_p_sc, out_n_sc in cell_out_nets[ci_sc]:
                            by_lbl_sc.setdefault((pin_sc, ct_sc, out_p_sc), []).append(out_n_sc)
                    for (pin_sc, ct_sc, out_p_sc), tgts_sc in sorted(by_lbl_sc.items()):
                        if len(tgts_sc) == 1:
                            tgt_n = tgts_sc[0]
                            if tgt_n not in vis_sch:
                                if len(vis_sch) >= 2048:
                                    continue
                                vis_sch[tgt_n] = (d_sc + 1, len(vis_sch))
                                dq_sch.append(tgt_n)
                            sch_edges.append((u_sid, pin_sc, ct_sc, out_p_sc, vis_sch[tgt_n][1]))
                        else:
                            sch_edges.append((u_sid, pin_sc, ct_sc, out_p_sc, -len(tgts_sc)))
                sch_digest = hashlib.blake2b(repr(sch_edges).encode("utf-8"), digest_size=16).hexdigest()
                pin_walk_sigs.append((f"SCH:{sch_digest}", p_out_c, len(vis_sch), 0))
                pin_walk_sigs.sort()
                if len(all_comb_in_pins) <= 5:
                    for p1_w in all_comb_in_pins:
                        for p2_w in all_comb_in_pins:
                            if p1_w == p2_w:
                                continue
                            v_alt_w: dict[tuple[Any, int], int] = {(out_nid_c, 0): 1}
                            dq_alt_w = deque([(out_nid_c, 0)])
                            f_ret_aw = -1
                            while dq_alt_w:
                                cn_aw, par_aw = dq_alt_w.popleft()
                                d_aw = v_alt_w[(cn_aw, par_aw)]
                                if f_ret_aw < 0 and cn_aw in in_targets:
                                    want_iw = p1_w if par_aw == 0 else p2_w
                                    if want_iw in in_targets[cn_aw] or "D" in in_targets[cn_aw]:
                                        f_ret_aw = d_aw
                                if d_aw >= max_cyc_hops:
                                    continue
                                want_pw = p1_w if par_aw == 0 else p2_w
                                for ci_aw, pn_aw in net_to_sink_cells.get(cn_aw, ()):
                                    ct_aw = cells_in[ci_aw][0]
                                    is_dff_dw = ct_aw.upper().startswith("DFF") and pn_aw.upper() == "D"
                                    if pn_aw == want_pw or is_dff_dw:
                                        nxt_pw = par_aw if is_dff_dw else (1 - par_aw)
                                        for _, nx_aw in cell_out_nets[ci_aw]:
                                            if (nx_aw, nxt_pw) not in v_alt_w:
                                                v_alt_w[(nx_aw, nxt_pw)] = d_aw + 1
                                                dq_alt_w.append((nx_aw, nxt_pw))
                            pin_walk_sigs.append((f"{p1_w}>{p2_w}", p_out_c, len(v_alt_w), f_ret_aw))
            cell_cyc_sigs.append((same_pairs, tuple(sorted(ret_cycs)), tuple(sorted(bfs_spectra)), tuple(pin_walk_sigs)))

        def _det_digest(obj: Any) -> bytes:
            return hashlib.blake2b(repr(obj).encode("utf-8"), digest_size=16).digest()

        cell_col: list[bytes] = [
            _det_digest(("C0", ct, cell_cyc_sigs[ci0])) for ci0, (ct, _) in enumerate(cells_in)
        ]
        net_col: dict[Any, bytes] = {
            n_id: _det_digest(
                (
                    "N0",
                    net_anchor[n_id],
                    tuple(sorted((cells_in[ci][0], pn) for ci, pn in inc)),
                )
            )
            for n_id, inc in net_inc.items()
        }
        wl_rounds = min(max(12, len(cells_in) + 4), 2048)
        prev_part = (-1, -1)
        stable_rounds = 0
        for _ in range(wl_rounds):
            new_cell_col: list[bytes] = []
            for c_idx, (ct, pmap) in enumerate(cells_in):
                pin_sigs = tuple(
                    sorted(
                        (
                            p_nm,
                            ("CONST", n_id)
                            if (isinstance(n_id, str) and n_id in ("__CONST_0__", "__CONST_1__"))
                            else ("NET", net_col[n_id]),
                        )
                        for p_nm, n_id in pmap.items()
                    )
                )
                new_cell_col.append(_det_digest((ct, cell_col[c_idx], pin_sigs)))
            cell_col = new_cell_col
            new_net_col: dict[Any, bytes] = {}
            for n_id, inc in net_inc.items():
                inc_sigs = tuple(sorted((cell_col[ci], pn) for ci, pn in inc))
                new_net_col[n_id] = _det_digest((net_anchor[n_id], net_col[n_id], inc_sigs))
            net_col = new_net_col
            cur_part = (len(set(cell_col)), len(set(net_col.values())))
            if cur_part == prev_part:
                stable_rounds += 1
                if stable_rounds >= 3:
                    break
            else:
                stable_rounds = 0
                prev_part = cur_part

        # 1-Individualization-Refinement (`IR`, `nauty`-style) on any non-singleton 1-WL cell equivalence classes (`<= 256` cells):
        # breaks regular graph symmetries such as `C_6` (`k=1`) vs `C_3 + C_3` (`k=2`) common-clock DFF XOR rings!
        c_freq = Counter(cell_col)
        ambig_indices = [idx_a for idx_a, cc_a in enumerate(cell_col) if c_freq[cc_a] > 1]
        if ambig_indices and len(cells_in) <= 256:
            ir_steps = min(max(6, len(cells_in) // 2 + 2), 24)
            indiv_cell_col = list(cell_col)
            for root_ci in ambig_indices:
                ic_col = [
                    _det_digest(("IR_ROOT" if ci_k == root_ci else "IR_OTHER", cell_col[ci_k]))
                    for ci_k in range(len(cells_in))
                ]
                in_col = dict(net_col)
                for _ in range(ir_steps):
                    ic_col = [
                        _det_digest(
                            (
                                ct_i,
                                ic_col[ci_i],
                                tuple(
                                    sorted(
                                        (
                                            pn_i,
                                            ("CONST", nid_i)
                                            if (isinstance(nid_i, str) and nid_i in ("__CONST_0__", "__CONST_1__"))
                                            else ("NET", in_col[nid_i]),
                                        )
                                        for pn_i, nid_i in pm_i.items()
                                    )
                                ),
                            )
                        )
                        for ci_i, (ct_i, pm_i) in enumerate(cells_in)
                    ]
                    in_col = {
                        nid_i: _det_digest(
                            (net_anchor[nid_i], in_col[nid_i], tuple(sorted((ic_col[ci_i], pn_i) for ci_i, pn_i in inc_i)))
                        )
                        for nid_i, inc_i in net_inc.items()
                    }
                trace_hist = tuple(sorted(Counter(ic_col).items()))
                indiv_cell_col[root_ci] = _det_digest(("IR_FIN", cell_col[root_ci], trace_hist))
            cell_col = indiv_cell_col
            net_col = {
                n_id: _det_digest((net_anchor[n_id], net_col[n_id], tuple(sorted((cell_col[ci], pn) for ci, pn in inc))))
                for n_id, inc in net_inc.items()
            }
        const_ios = (
            tuple(sorted(net_ios_in.get("__CONST_0__", ()))) if use_io_names else (),
            tuple(sorted(net_ios_in.get("__CONST_1__", ()))) if use_io_names else (),
        )
        return Counter(cell_col), Counter(net_col.values()), const_ios

    gv_c_sig, gv_n_sig, gv_const_ios = _wl_signature(gv_cells, gv_net_ios)
    ph_c_sig, ph_n_sig, ph_const_ios = _wl_signature(phys_cells, phys_net_ios)
    if gv_const_ios != ph_const_ios:
        return False, "primary_io_constant_tie_lvs_mismatch"
    if gv_c_sig != ph_c_sig:
        return False, "cell_pin_connectivity_wl_mismatch"
    if gv_n_sig != ph_n_sig:
        return False, "signal_net_hypergraph_wl_mismatch"
    return True, ""


def _select_top_structure(parsed_gds: dict[str, Any], die_layout: dict[str, Any] | None) -> str:
    structures = parsed_gds["structures"]
    top_candidates = parsed_gds["top_structures"]
    if not top_candidates:
        raise ValueError("No top-level structure found in GDSII stream")
    non_cell_tops = [s for s in top_candidates if s not in ALLOWED_CMOS130_CELLS]
    if not non_cell_tops:
        raise ValueError("No chip top-level structure found in GDSII stream outside CMOS130 standard-cell macros")
    if len(non_cell_tops) > 1:
        raise ValueError(
            f"Multiple unreferenced non-standard-cell top structures in GDSII stream: {sorted(non_cell_tops)[:4]}"
        )
    selected_top = non_cell_tops[0]
    for u_top in top_candidates:
        if u_top != selected_top and structures[u_top]["srefs"]:
            raise ValueError(f"Unreferenced GDSII structure {u_top!r} illegally contains SREF placements")
    if die_layout is not None:
        exp_cands: list[str] = []
        for k_exp in ("die_id", "top_module"):
            raw_exp = die_layout.get(k_exp)
            if raw_exp is not None:
                if not isinstance(raw_exp, str) or not raw_exp.strip():
                    raise ValueError(f"die_json {k_exp!r} must be a non-empty string")
                s_exp = raw_exp.strip()
                for c_nm in (f"{s_exp}_top", s_exp):
                    if c_nm not in exp_cands:
                        exp_cands.append(c_nm)
        if not exp_cands:
            raise ValueError("die_json must define at least one non-empty 'die_id' or 'top_module'")
        if selected_top not in exp_cands:
            raise ValueError(
                f"GDSII top structure {selected_top!r} mismatches die_json die_id/top_module {exp_cands!r}"
            )
    return selected_top


def audit_raw_gds_and_lvs(
    gds_bytes: bytes,
    die_layout: dict[str, Any] | None = None,
    *,
    gate_verilog_text: str | None = None,
) -> dict[str, Any]:
    """Parse binary `.gds` bytes and verify REAL8 units, via landings, and 3D raw-polygon LVS."""
    violations: list[str] = []
    try:
        parsed = parse_gdsii_stream(gds_bytes)
    except (ValueError, OverflowError, UnicodeDecodeError, struct.error) as exc:
        return {
            "violations": [f"INVALID_GDSII_STREAM_OR_REAL8_UNITS:{exc}"],
            "checks": {"stream_valid": False},
        }

    # 1. Verify exact IBM excess-64 REAL8 database units (1e-3 user unit, 1e-9 m DBU)
    units_ok = (
        math.isfinite(parsed["user_unit"])
        and math.isfinite(parsed["dbu_meters"])
        and abs(parsed["user_unit"] - GDS_USER_UNIT_EXPECTED) <= 1e-12
        and abs(parsed["dbu_meters"] - GDS_DBU_METERS_EXPECTED) <= 1e-18
    )
    if not units_ok:
        violations.append(
            f"INVALID_GDSII_STREAM_OR_REAL8_UNITS:units=({parsed['user_unit']},{parsed['dbu_meters']})"
        )

    structures = parsed["structures"]
    if not structures or not parsed["top_structures"]:
        violations.append("INVALID_GDSII_STREAM_OR_REAL8_UNITS:missing_top_structure")
        return {"violations": violations, "checks": {"stream_valid": False, "units_ok": units_ok}}

    undefined_srefs = [
        f"{st_name}->{sr['sname']}"
        for st_name, st in structures.items()
        for sr in st["srefs"]
        if sr["sname"] not in structures
    ]
    if undefined_srefs:
        violations.append(
            f"INVALID_GDSII_STREAM_OR_REAL8_UNITS:undefined_srefs={','.join(undefined_srefs[:4])}"
        )

    unclosed_count = sum(
        1
        for st in structures.values()
        for b in st["boundaries"]
        if not b["closed"] or not b.get("nonzero_ortho_area", True) or b["bbox"][2] <= b["bbox"][0] or b["bbox"][3] <= b["bbox"][1]
    )
    if unclosed_count > 0:
        violations.append(f"INVALID_GDSII_STREAM_OR_REAL8_UNITS:unclosed_or_degenerate_polygons={unclosed_count}")

    layer_map = _resolve_layer_map(parsed, die_layout)
    for st_chk_nm in structures:
        if _HARD_DSP_MACRO_RE.search(st_chk_nm):
            violations.append(f"MULTIPLIER_OR_DIVIDER_IN_GATE_NETLIST:hard_dsp_sref_cell={st_chk_nm}")
    top_name = _select_top_structure(parsed, die_layout)
    top_st = structures[top_name]

    l_m1 = layer_map["MET1"]
    l_v1 = layer_map["VIA1"]
    l_m2 = layer_map["MET2"]
    l_v2 = layer_map["VIA2"]
    l_m3 = layer_map["MET3"]
    l_pr = layer_map.get("PRBOUNDARY", (81, 4))
    for u_st_nm in parsed["top_structures"]:
        if u_st_nm != top_name:
            if any((b["layer"], b["datatype"]) in (l_v1, l_m2, l_v2, l_m3) for b in structures[u_st_nm]["boundaries"]):
                raise ValueError(f"Unreferenced GDSII structure {u_st_nm!r} contains top-level via/metal routing")

    flat_srefs = _flatten_gds_srefs(structures, top_name)
    for sname_chk, _, _, is_leaf_chk in flat_srefs:
        if _HARD_DSP_MACRO_RE.search(sname_chk):
            violations.append(f"MULTIPLIER_OR_DIVIDER_IN_GATE_NETLIST:hard_dsp_sref_cell={sname_chk}")
        elif is_leaf_chk:
            if "latch" in sname_chk.lower():
                violations.append(f"UNMAPPED_OR_LATCH_GATE_NETLIST:latch_sref_cell={sname_chk}")
            elif sname_chk not in ALLOWED_CMOS130_CELLS:
                violations.append(f"UNMAPPED_OR_LATCH_GATE_NETLIST:non_cmos130_sref_cell={sname_chk}")

    # Derive physical standard-cell row height directly from GDSII SREF macro PRBOUNDARY / extents
    macro_heights: set[int] = set()
    for sname_m, _, _, is_leaf_m in flat_srefs:
        if not is_leaf_m:
            continue
        st_m = structures.get(sname_m)
        if st_m is None:
            continue
        pr_hs = [
            b["bbox"][3] - b["bbox"][1]
            for b in st_m["boundaries"]
            if (b["layer"], b["datatype"]) == l_pr and (b["bbox"][3] - b["bbox"][1]) > 0
        ]
        if pr_hs:
            macro_heights.update(pr_hs)
        elif st_m["boundaries"]:
            ys_all = [b["bbox"][1] for b in st_m["boundaries"]] + [b["bbox"][3] for b in st_m["boundaries"]]
            if max(ys_all) > min(ys_all):
                macro_heights.add(max(ys_all) - min(ys_all))

    gds_row_h = min(macro_heights) if macro_heights else DEFAULT_ROW_HEIGHT_NM
    if die_layout is not None and "row_height_nm" in die_layout:
        raw_rh = die_layout["row_height_nm"]
        if not _is_strict_int(raw_rh) or int(raw_rh) <= 0:
            raise ValueError(f"die_json 'row_height_nm' must be a positive integer, got {raw_rh!r}")
        if macro_heights and int(raw_rh) != gds_row_h:
            raise ValueError(
                f"die_json row_height_nm={raw_rh} mismatches physical GDSII macro height {gds_row_h}"
            )
        row_h = int(raw_rh)
    else:
        row_h = gds_row_h
    rail_h = DEFAULT_RAIL_HEIGHT_NM

    # Identify top-level MET1 power rails (from die_layout or VDD/VSS TEXT labels) vs top-level MET1 pads
    known_m1_rail_set: set[tuple[int, int, int, int]] = set()
    known_m1_rail_pol: dict[tuple[int, int, int, int], set[str]] = {}
    if die_layout is not None and "power_rails" in die_layout:
        raw_pr_top = die_layout["power_rails"]
        if not isinstance(raw_pr_top, (list, tuple)):
            raise ValueError("die_json 'power_rails' must be a list")
        for idx_r, pr in enumerate(raw_pr_top):
            if not isinstance(pr, dict):
                raise ValueError(f"die_json power_rails[{idx_r}] must be an object")
            if str(pr.get("layer")) == "MET1" and "bbox" in pr:
                rb_tup = _validate_bbox4(pr["bbox"], f"power_rails[{idx_r}].bbox")
                known_m1_rail_set.add(rb_tup)
                rlbl = str(pr.get("net", "")).strip().upper()
                if rlbl in {"VDD", "VPWR"}:
                    known_m1_rail_pol.setdefault(rb_tup, set()).add("VDD")
                elif rlbl in {"VSS", "VGND"}:
                    known_m1_rail_pol.setdefault(rb_tup, set()).add("VSS")

    routing_containers_gds: list[tuple[dict[str, Any], int, int]] = [(top_st, 0, 0)]
    for sname_rc, sx_rc, sy_rc, is_leaf_rc in flat_srefs:
        if not is_leaf_rc and sname_rc in structures:
            routing_containers_gds.append((structures[sname_rc], sx_rc, sy_rc))

    pwr_texts_m1_labeled = [
        (int(t["x"]) + ox_rc, int(t["y"]) + oy_rc, "VDD" if t["string"].strip().upper() in {"VDD", "VPWR"} else "VSS")
        for st_rc, ox_rc, oy_rc in routing_containers_gds
        for t in st_rc["texts"]
        if t["layer"] == l_m1[0] and t["string"].strip().upper() in {"VDD", "VSS", "VPWR", "VGND"}
    ]

    sref_row_ys: set[int] = {sy_fl for _, _, sy_fl, is_leaf_fl in flat_srefs if is_leaf_fl}

    m1_top_pad_boxes: list[list[int]] = []
    m1_pin_boxes: list[list[int]] = []
    m1_top_pwr_boxes: list[list[int]] = []
    m1_pwr_boxes: list[list[int]] = []
    m1_pwr_pols: list[set[str]] = []

    top_m1_pin_pts: list[tuple[int, int]] = []
    if die_layout is not None and isinstance(die_layout.get("pins"), list):
        for p_m1c in die_layout["pins"]:
            if isinstance(p_m1c, dict) and str(p_m1c.get("layer", "MET2")) == "MET1":
                if _is_strict_int(p_m1c.get("x")) and _is_strict_int(p_m1c.get("y")):
                    top_m1_pin_pts.append((int(p_m1c["x"]), int(p_m1c["y"])))

    for st_rc, ox_rc, oy_rc in routing_containers_gds:
        for b in st_rc["boundaries"]:
            if (b["layer"], b["datatype"]) == l_m1:
                tup = (b["bbox"][0] + ox_rc, b["bbox"][1] + oy_rc, b["bbox"][2] + ox_rc, b["bbox"][3] + oy_rc)
                matched_text_pols = {
                    tpol for tx, ty, tpol in pwr_texts_m1_labeled if tup[0] <= tx <= tup[2] and tup[1] <= ty <= tup[3]
                }
                if tup in known_m1_rail_set:
                    m1_top_pwr_boxes.append(list(tup))
                    m1_pwr_boxes.append(list(tup))
                    m1_pwr_pols.append(set(known_m1_rail_pol.get(tup, set())) | matched_text_pols)
                    continue
                touches_top_m1_pin = any(
                    tup[0] <= px_t <= tup[2] and tup[1] <= py_t <= tup[3] for px_t, py_t in top_m1_pin_pts
                )
                contained_rail_pols: set[str] = set()
                if not touches_top_m1_pin and known_m1_rail_set:
                    for kr_tup in known_m1_rail_set:
                        if tup[0] >= kr_tup[0] and tup[2] <= kr_tup[2] and tup[1] >= kr_tup[1] and tup[3] <= kr_tup[3]:
                            contained_rail_pols.update(known_m1_rail_pol.get(kr_tup, set()))
                band_pols: set[str] = set()
                if not known_m1_rail_set:
                    for sy_r in sref_row_ys:
                        if tup[1] >= sy_r and tup[3] <= sy_r + rail_h:
                            band_pols.add("VSS")
                        elif tup[1] >= sy_r + row_h - rail_h and tup[3] <= sy_r + row_h:
                            band_pols.add("VDD")
                if (matched_text_pols or contained_rail_pols or band_pols) and not touches_top_m1_pin:
                    m1_top_pwr_boxes.append(list(tup))
                    m1_pwr_boxes.append(list(tup))
                    m1_pwr_pols.append(matched_text_pols | contained_rail_pols | band_pols)
                else:
                    m1_top_pad_boxes.append(list(tup))
                    m1_pin_boxes.append(list(tup))

    # Flatten SREF standard-cell MET1 pin pads & VDD/VSS horizontal rails + supply straps
    sref_macro_pin_texts: dict[str, dict[str, tuple[int, int]]] = {}
    sref_macro_m1_signal_pads: dict[str, list[tuple[int, int, int, int]]] = {}
    raw_cm_for_texts = die_layout.get("cell_macros", {}) if isinstance(die_layout, dict) else {}
    for sname, st in structures.items():
        if sname == top_name:
            continue
        pin_map_t: dict[str, tuple[int, int]] = {}
        for t in st["texts"]:
            t_lbl = str(t.get("string", "")).strip()
            if not t_lbl:
                continue
            if t["layer"] != l_m1[0]:
                if sname in ALLOWED_CMOS130_CELLS:
                    raise ValueError(f"Standard-cell macro {sname!r} TEXT {t_lbl!r} on non-MET1 layer {t['layer']}")
                continue
            if t_lbl.upper() in {"VDD", "VSS", "VPWR", "VGND"}:
                continue
            if t_lbl in pin_map_t:
                raise ValueError(f"Duplicate macro pin TEXT label {t_lbl!r} inside structure {sname!r}")
            if sname in DEFAULT_CMOS130_PINS and t_lbl not in DEFAULT_CMOS130_PINS[sname]:
                raise ValueError(f"Unknown macro pin TEXT label {t_lbl!r} inside standard cell {sname!r}")
            pin_map_t[t_lbl] = (int(t["x"]), int(t["y"]))
        if pin_map_t:
            sref_macro_pin_texts[sname] = pin_map_t
        sig_pin_pts_local = [
            xy_p
            for k_p, xy_p in pin_map_t.items()
            if k_p.strip().upper() not in {"VDD", "VSS", "VPWR", "VGND"}
        ]
        sig_pads_local: list[tuple[int, int, int, int]] = []
        for b in st["boundaries"]:
            if (b["layer"], b["datatype"]) == l_m1:
                x0, y0, x1, y1 = b["bbox"]
                touches_pin_pt = any(x0 <= px_l <= x1 and y0 <= py_l <= y1 for px_l, py_l in sig_pin_pts_local)
                if touches_pin_pt or ((x1 - x0) == 220 and (y1 - y0) == 220):
                    sig_pads_local.append((x0, y0, x1, y1))
                elif y0 > rail_h and y1 < (row_h - rail_h):
                    sig_pads_local.append((x0, y0, x1, y1))
        sref_macro_m1_signal_pads[sname] = sig_pads_local
        if sname in ALLOWED_CMOS130_CELLS and sname != "FILL_X1" and pin_map_t:
            exp_pins_m: dict[str, tuple[int, int]] = dict(DEFAULT_CMOS130_PINS.get(sname, {}))
            if isinstance(raw_cm_for_texts, dict) and isinstance(raw_cm_for_texts.get(sname), dict):
                cm_p_obj = raw_cm_for_texts[sname].get("pins")
                if isinstance(cm_p_obj, dict):
                    for pk_m, pv_m in cm_p_obj.items():
                        if isinstance(pv_m, dict) and _is_strict_int(pv_m.get("x_nm")) and _is_strict_int(pv_m.get("y_nm")):
                            exp_pins_m[str(pk_m)] = (int(pv_m["x_nm"]), int(pv_m["y_nm"]))
            merged_mp = {**exp_pins_m, **pin_map_t}
            pad_owners_m: dict[int, str] = {}
            for p_nm_m, (px_m, py_m) in merged_mp.items():
                if p_nm_m in pin_map_t and p_nm_m in exp_pins_m and pin_map_t[p_nm_m] != exp_pins_m[p_nm_m]:
                    raise ValueError(
                        f"Macro {sname!r} pin TEXT {p_nm_m!r} at {pin_map_t[p_nm_m]} mismatches expected {exp_pins_m[p_nm_m]}"
                    )
                hit_pads_m = [
                    idx_pd
                    for idx_pd, (sx0, sy0, sx1, sy1) in enumerate(sig_pads_local)
                    if sx0 <= px_m <= sx1 and sy0 <= py_m <= sy1
                ]
                if not hit_pads_m:
                    raise ValueError(f"Macro {sname!r} pin TEXT {p_nm_m!r} at {(px_m, py_m)} does not land on any MET1 pad")
                for idx_pd in hit_pads_m:
                    if idx_pd in pad_owners_m and pad_owners_m[idx_pd] != p_nm_m:
                        raise ValueError(
                            f"Macro {sname!r} pins {pad_owners_m[idx_pd]!r} and {p_nm_m!r} collide on same MET1 pad"
                        )
                    pad_owners_m[idx_pd] = p_nm_m

    m1_internal_obs_boxes: list[list[int]] = []
    m1_pin_internal_tags: dict[int, str] = {}
    macro_m1_parts_cache: dict[str, list[tuple[list[int], int | None]]] = {}
    for sname_mc, st_mc in structures.items():
        if sname_mc == top_name:
            continue
        pin_pts_mc = [
            *DEFAULT_CMOS130_PINS.get(sname_mc, {}).values(),
            *(
                xy_p
                for k_p, xy_p in sref_macro_pin_texts.get(sname_mc, {}).items()
                if k_p.strip().upper() not in {"VDD", "VSS", "VPWR", "VGND"}
            ),
        ]
        sig_loc_mc: list[list[int]] = []
        pwr_loc_mc: list[list[int]] = []
        for b_mc in st_mc["boundaries"]:
            if (b_mc["layer"], b_mc["datatype"]) != l_m1:
                continue
            x0, y0, x1, y1 = b_mc["bbox"]
            if (
                any(x0 <= px_l <= x1 and y0 <= py_l <= y1 for px_l, py_l in pin_pts_mc)
                or ((x1 - x0) == 220 and (y1 - y0) == 220)
                or (y0 > rail_h and y1 < (row_h - rail_h))
            ):
                sig_loc_mc.append([x0, y0, x1, y1])
            else:
                pwr_loc_mc.append([x0, y0, x1, y1])
        uf_mc = list(range(len(sig_loc_mc)))

        def _f_mc_g(x_i: int) -> int:
            while uf_mc[x_i] != x_i:
                uf_mc[x_i] = uf_mc[uf_mc[x_i]]
                x_i = uf_mc[x_i]
            return x_i

        for ia_m in range(len(sig_loc_mc)):
            ax0, ay0, ax1, ay1 = sig_loc_mc[ia_m]
            for ib_m in range(ia_m + 1, len(sig_loc_mc)):
                bx0, by0, bx1, by1 = sig_loc_mc[ib_m]
                if ax0 <= bx1 and ax1 >= bx0 and ay0 <= by1 and ay1 >= by0 and not (max(ax0, bx0) == min(ax1, bx1) and max(ay0, by0) == min(ay1, by1)):
                    uf_mc[_f_mc_g(ib_m)] = _f_mc_g(ia_m)
        pin_roots_mc = {
            _f_mc_g(k_m)
            for k_m, sbx in enumerate(sig_loc_mc)
            if any(sbx[0] <= px_l <= sbx[2] and sbx[1] <= py_l <= sbx[3] for px_l, py_l in pin_pts_mc)
        }
        parts_mc: list[tuple[list[int], int | None]] = []
        for k_m, sbx in enumerate(sig_loc_mc):
            rk_m = _f_mc_g(k_m)
            parts_mc.append((sbx, None if rk_m in pin_roots_mc else rk_m))
        for pbx in pwr_loc_mc:
            parts_mc.append((pbx, -1))
        macro_m1_parts_cache[sname_mc] = parts_mc

    for idx_sr_fl, (sname, sx, sy, is_leaf_m1) in enumerate(flat_srefs):
        if not is_leaf_m1 or sname not in macro_m1_parts_cache:
            continue
        for (x0, y0, x1, y1), role_g in macro_m1_parts_cache[sname]:
            bx_abs = [sx + x0, sy + y0, sx + x1, sy + y1]
            if role_g == -1:
                m1_pwr_boxes.append(bx_abs)
                cell_pol: set[str] = set()
                if y0 <= rail_h:
                    cell_pol.add("VSS")
                if y1 >= (row_h - rail_h):
                    cell_pol.add("VDD")
                m1_pwr_pols.append(cell_pol)
            else:
                idx_pin_bx = len(m1_pin_boxes)
                m1_pin_boxes.append(bx_abs)
                if role_g is not None:
                    m1_internal_obs_boxes.append(bx_abs)
                    m1_pin_internal_tags[idx_pin_bx] = f"internal_sref:{idx_sr_fl}:{role_g}"

    # Check physical leaf SREF standard-cell macro overlaps (0-area edge abutment is legal; positive interior overlap is a transistor collision!)
    all_leaf_sref_boxes: list[list[int]] = []
    sref_active_cell_counts: Counter[str] = Counter()
    for sname_ov, sx_ov, sy_ov, is_leaf_ov in flat_srefs:
        if not is_leaf_ov:
            continue
        if sname_ov != "FILL_X1":
            sref_active_cell_counts[sname_ov] += 1
        st_ov = structures.get(sname_ov)
        if st_ov is None or not st_ov["boundaries"]:
            continue
        pr_ov = [b["bbox"] for b in st_ov["boundaries"] if (b["layer"], b["datatype"]) == l_pr]
        ref_ov = pr_ov if pr_ov else [b["bbox"] for b in st_ov["boundaries"]]
        all_leaf_sref_boxes.append(
            [
                min(b[0] for b in ref_ov) + sx_ov,
                min(b[1] for b in ref_ov) + sy_ov,
                max(b[2] for b in ref_ov) + sx_ov,
                max(b[3] for b in ref_ov) + sy_ov,
            ]
        )

    # Verify 130 nm CMOS FEOL transistor layers (`NWELL`, `DIFF`, `POLY`, `LICON`) on placed non-`FILL_X1` standard-cell macros
    # whenever `die_layout` declares `cell_macros`, OR whenever the GDSII stream is a full standard-cell wafer
    # (>2 placed leaf SREFs, intra-cell pin TEXT labels, or any FEOL diffusion/poly/contact/implant boundary present).
    l_nwell = layer_map.get("NWELL", (64, 20))
    l_diff = layer_map.get("DIFF", (65, 20))
    l_poly = layer_map.get("POLY", (66, 20))
    l_licon = layer_map.get("LICON", (66, 44))
    l_nsdm = layer_map.get("NSDM", (93, 44))
    l_psdm = layer_map.get("PSDM", (94, 20))
    fill_json = (die_layout or {}).get("cell_macros") or {}
    if isinstance(fill_json, dict):
        fill_json = (fill_json.get("FILL_X1") or {}).get("polygons") or {}
    if any((b["layer"], b["datatype"]) in {l_poly, l_diff, l_licon}
           for b in structures.get("FILL_X1", {}).get("boundaries", ())) or any(
        fill_json.get(ly) for ly in ("DIFF", "POLY", "LICON")
    ):
        violations.append("GDS_UNLANDED_VIA:FILL_X1_unexpected_device_or_contact")
    feol_probe_lps = {l_diff, l_poly, l_licon, l_nsdm, l_psdm}
    feol_container_lps = {l_nwell, l_diff, l_poly, l_licon, l_nsdm, l_psdm}
    if flat_srefs:
        illegal_top_feol = [
            (int(b_tf["layer"]), int(b_tf["datatype"]))
            for st_rc_f, _, _ in routing_containers_gds
            for b_tf in st_rc_f.get("boundaries", ())
            if (int(b_tf["layer"]), int(b_tf["datatype"])) in feol_container_lps
        ]
        if illegal_top_feol:
            violations.append(
                f"GDS_SHORTED_NET_OR_POWER_RAIL:illegal_top_level_feol_polygons_in_routing_container={len(illegal_top_feol)}"
            )
    else:
        top_lc_f = [b["bbox"] for b in top_st["boundaries"] if (b["layer"], b["datatype"]) == l_licon]
        top_m1_f = [b["bbox"] for b in top_st["boundaries"] if (b["layer"], b["datatype"]) == l_m1]
        top_df_f = [b["bbox"] for b in top_st["boundaries"] if (b["layer"], b["datatype"]) == l_diff]
        top_pl_f = [b["bbox"] for b in top_st["boundaries"] if (b["layer"], b["datatype"]) == l_poly]
        for lb_f in top_lc_f:
            has_m1_f = any(max(lb_f[0], mb[0]) < min(lb_f[2], mb[2]) and max(lb_f[1], mb[1]) < min(lb_f[3], mb[3]) for mb in top_m1_f)
            has_df_f = any(max(lb_f[0], db[0]) < min(lb_f[2], db[2]) and max(lb_f[1], db[1]) < min(lb_f[3], db[3]) for db in top_df_f)
            has_pl_f = any(max(lb_f[0], pb[0]) < min(lb_f[2], pb[2]) and max(lb_f[1], pb[1]) < min(lb_f[3], pb[3]) for pb in top_pl_f)
            if not has_m1_f or not (has_df_f or has_pl_f) or (has_df_f and has_pl_f):
                violations.append("GDS_UNLANDED_VIA:unlanded_or_shorted_top_level_licon")
                break
    has_cm_dict = isinstance(die_layout, dict) and isinstance(die_layout.get("cell_macros"), dict) and bool(die_layout["cell_macros"])
    any_gds_feol_or_pins = bool(sref_macro_pin_texts) or any(
        (b_f["layer"], b_f["datatype"]) in feol_probe_lps
        for sn_f in sref_active_cell_counts
        if sn_f in structures
        for b_f in structures[sn_f]["boundaries"]
    )
    if has_cm_dict or len(all_leaf_sref_boxes) > 2 or any_gds_feol_or_pins:
        def _rect_union_area_feol(rects_u: list[list[int]]) -> int:
            clean_u: list[tuple[int, int, int, int]] = []
            xs_u: set[int] = set()
            for r_u in rects_u:
                if isinstance(r_u, (list, tuple)) and len(r_u) == 4:
                    x0_u, y0_u, x1_u, y1_u = int(r_u[0]), int(r_u[1]), int(r_u[2]), int(r_u[3])
                    if x0_u < x1_u and y0_u < y1_u:
                        clean_u.append((x0_u, y0_u, x1_u, y1_u))
                        xs_u.add(x0_u)
                        xs_u.add(x1_u)
            if not clean_u:
                return 0
            xs_s_u = sorted(xs_u)
            area_u = 0
            for ix_u in range(len(xs_s_u) - 1):
                xa_u, xb_u = xs_s_u[ix_u], xs_s_u[ix_u + 1]
                ys_u = sorted((y0_u, y1_u) for x0_u, y0_u, x1_u, y1_u in clean_u if x0_u <= xa_u and x1_u >= xb_u)
                cy0_u = cy1_u = -(10**18)
                h_u = 0
                for y0_u, y1_u in ys_u:
                    if y0_u > cy1_u:
                        if cy1_u > cy0_u:
                            h_u += cy1_u - cy0_u
                        cy0_u, cy1_u = y0_u, y1_u
                    elif y1_u > cy1_u:
                        cy1_u = y1_u
                if cy1_u > cy0_u:
                    h_u += cy1_u - cy0_u
                area_u += (xb_u - xa_u) * h_u
            return area_u

        _STD_TRUTH_FNS: dict[str, tuple[list[str], str, Any]] = {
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

        def _audit_macro_mosfets_and_licons(
            sn_m: str,
            polys_m: dict[str, list[list[int]]],
            pin_xy_m: dict[str, tuple[int, int]],
        ) -> list[str]:
            if sn_m == "FILL_X1" or sn_m not in DEFAULT_CMOS130_POLY_FINGERS:
                return []

            def _ov_m(a_b: list[int], b_b: list[int]) -> bool:
                return max(int(a_b[0]), int(b_b[0])) < min(int(a_b[2]), int(b_b[2])) and max(int(a_b[1]), int(b_b[1])) < min(int(a_b[3]), int(b_b[3]))

            def _tc_m(a_b: list[int], b_b: list[int]) -> bool:
                return max(int(a_b[0]), int(b_b[0])) <= min(int(a_b[2]), int(b_b[2])) and max(int(a_b[1]), int(b_b[1])) <= min(int(a_b[3]), int(b_b[3]))

            nw_m = polys_m.get("NWELL", [])
            df_m = polys_m.get("DIFF", [])
            pl_m = polys_m.get("POLY", [])
            lc_m = polys_m.get("LICON", [])
            m1_m = polys_m.get("MET1", [])
            if not (nw_m and df_m and pl_m and lc_m and m1_m):
                return []

            exp_gf = DEFAULT_CMOS130_POLY_FINGERS.get(sn_m, 1)
            n_pl = len(pl_m)
            p_uf = list(range(n_pl))

            def _f_pl(x_p: int) -> int:
                while p_uf[x_p] != x_p:
                    p_uf[x_p] = p_uf[p_uf[x_p]]
                    x_p = p_uf[x_p]
                return x_p

            for i_a in range(n_pl):
                for i_b in range(i_a + 1, n_pl):
                    if _tc_m(pl_m[i_a], pl_m[i_b]):
                        p_uf[_f_pl(i_b)] = _f_pl(i_a)

            nw_split = row_h // 2
            sd_regs: list[tuple[list[int], str]] = []
            tap_ds: list[list[int]] = []
            fets_m: list[tuple[str, int, int, int]] = []
            for d_b in df_m:
                dx0, dy0, dx1, dy1 = int(d_b[0]), int(d_b[1]), int(d_b[2]), int(d_b[3])
                in_nw = any(_ov_m(d_b, n_b) for n_b in nw_m)
                if (dy1 <= rail_h and not in_nw) or (dy0 >= row_h - rail_h and in_nw):
                    if any(_ov_m(d_b, p_b) for p_b in pl_m):
                        return [f"{sn_m}:rail_tap_diff_overlaps_poly"]
                    tap_ds.append([dx0, dy0, dx1, dy1])
                    continue
                if in_nw and dy0 >= nw_split:
                    f_kind = "P"
                elif not in_nw and dy1 <= nw_split:
                    f_kind = "N"
                else:
                    return [f"{sn_m}:diff_straddles_nwell"]
                cuts_d: list[tuple[int, int, int]] = []
                for pi_m, p_b in enumerate(pl_m):
                    if _ov_m(d_b, p_b):
                        px0, py0, px1, py1 = int(p_b[0]), int(p_b[1]), int(p_b[2]), int(p_b[3])
                        if py0 > dy0 - 50 or py1 < dy1 + 50:
                            return [f"{sn_m}:poly_missing_50nm_endcap_over_diff"]
                        if px0 <= dx0 + 30 or px1 >= dx1 - 30:
                            return [f"{sn_m}:poly_clips_diff_sd_edge"]
                        cuts_d.append((px0, px1, _f_pl(pi_m)))
                cuts_d.sort()
                if not cuts_d:
                    return [f"{sn_m}:ungated_active_diff_island"]
                for k_c in range(len(cuts_d) - 1):
                    if cuts_d[k_c][1] >= cuts_d[k_c + 1][0]:
                        return [f"{sn_m}:overlapping_poly_gate_cuts"]
                loc_sds: list[int] = []
                cx_cur = dx0
                for cx0_c, cx1_c, _ in cuts_d:
                    loc_sds.append(len(sd_regs))
                    sd_regs.append(([cx_cur, dy0, cx0_c, dy1], f_kind))
                    cx_cur = cx1_c
                loc_sds.append(len(sd_regs))
                sd_regs.append(([cx_cur, dy0, dx1, dy1], f_kind))
                for k_c, (_, _, pr_c) in enumerate(cuts_d):
                    fets_m.append((f_kind, pr_c, loc_sds[k_c], loc_sds[k_c + 1]))

            pm_cnt = sum(1 for fm in fets_m if fm[0] == "P")
            nm_cnt = sum(1 for fm in fets_m if fm[0] == "N")
            if pm_cnt != exp_gf or nm_cnt != exp_gf:
                return [f"{sn_m}:mosfet_count=({pm_cnt}P,{nm_cnt}N)!=({exp_gf}P,{exp_gf}N)"]

            n_m1_c = len(m1_m)
            n_sd_c = len(sd_regs)
            off_pl_c = n_m1_c
            off_sd_c = n_m1_c + n_pl
            uf_c = list(range(off_sd_c + n_sd_c))

            def _fc(x_i: int) -> int:
                while uf_c[x_i] != x_i:
                    uf_c[x_i] = uf_c[uf_c[x_i]]
                    x_i = uf_c[x_i]
                return x_i

            def _uc(a_i: int, b_i: int) -> None:
                ra_i, rb_i = _fc(a_i), _fc(b_i)
                if ra_i != rb_i:
                    uf_c[rb_i] = ra_i

            for i_a in range(n_m1_c):
                for i_b in range(i_a + 1, n_m1_c):
                    if _tc_m(m1_m[i_a], m1_m[i_b]):
                        _uc(i_a, i_b)
            for i_a in range(n_pl):
                _uc(off_pl_c + i_a, off_pl_c + _f_pl(i_a))
            contacted_pl_roots = {
                _f_pl(i_p)
                for i_p, p_bc in enumerate(pl_m)
                if any(_ov_m(l_bc, p_bc) for l_bc in lc_m)
            }
            if any(_f_pl(i_p) not in contacted_pl_roots for i_p in range(n_pl)):
                return [f"{sn_m}:uncontacted_floating_poly_gate"]
            for i_a in range(n_sd_c):
                for i_b in range(i_a + 1, n_sd_c):
                    if _tc_m(sd_regs[i_a][0], sd_regs[i_b][0]):
                        _uc(off_sd_c + i_a, off_sd_c + i_b)

            m1_pw_i = [i_m for i_m, m_b in enumerate(m1_m) if int(m_b[1]) <= rail_h or int(m_b[3]) >= (row_h - rail_h)]
            m1_sg_i = [i_m for i_m, m_b in enumerate(m1_m) if int(m_b[1]) > rail_h and int(m_b[3]) < (row_h - rail_h)]
            if any(_tc_m(m1_m[s_i], m1_m[p_i]) for s_i in m1_sg_i for p_i in m1_pw_i):
                return [f"{sn_m}:met1_sig_pwr_short"]

            contact_nodes: list[int] = []
            for l_b in lc_m:
                m1_hs = [i_m for i_m, m_b in enumerate(m1_m) if _ov_m(l_b, m_b)]
                if not m1_hs:
                    return [f"{sn_m}:unlanded_licon_on_met1"]
                pl_hs = [i_p for i_p, p_b in enumerate(pl_m) if _ov_m(l_b, p_b)]
                sd_hs = [i_s for i_s, (s_b, _) in enumerate(sd_regs) if _ov_m(l_b, s_b)]
                tp_h = any(_ov_m(l_b, td_b) for td_b in tap_ds)
                if pl_hs and (sd_hs or tp_h):
                    return [f"{sn_m}:licon_shorts_poly_to_diff"]
                if not (pl_hs or sd_hs or tp_h):
                    return [f"{sn_m}:unlanded_licon_on_feol"]
                m0_h = m1_hs[0]
                for k, other in enumerate(contact_nodes):
                    if _tc_m(l_b, lc_m[k]):
                        _uc(m0_h, other)
                contact_nodes.append(m0_h)
                for mh_i in m1_hs[1:]:
                    _uc(m0_h, mh_i)
                for ph_i in pl_hs:
                    _uc(m0_h, off_pl_c + ph_i)
                for sh_i in sd_hs:
                    _uc(m0_h, off_sd_c + sh_i)

            vss_ns = {_fc(i_m) for i_m, m_b in enumerate(m1_m) if int(m_b[1]) <= 80 and int(m_b[3]) >= rail_h}
            vdd_ns = {_fc(i_m) for i_m, m_b in enumerate(m1_m) if int(m_b[1]) <= (row_h - rail_h) and int(m_b[3]) >= (row_h - 80)}
            if len(vss_ns) != 1 or len(vdd_ns) != 1:
                return [f"{sn_m}:split_vdd_or_vss_rail"]
            vss_nd = next(iter(vss_ns))
            vdd_nd = next(iter(vdd_ns))
            if vss_nd == vdd_nd:
                return [f"{sn_m}:vdd_shorted_to_vss"]

            if {td[3] <= rail_h for td in tap_ds} != {True, False}:
                return [f"{sn_m}:missing_supply_tap"]
            for td in tap_ds:
                expected = vss_nd if td[3] <= rail_h else vdd_nd
                landed = {_fc(node) for lb, node in zip(lc_m, contact_nodes) if _ov_m(lb, td)}
                if landed != {expected}:
                    return [f"{sn_m}:open_or_miswired_rail_tap"]

            pin_nds: dict[str, int] = {}
            for p_nm_c, (px_c, py_c) in pin_xy_m.items():
                p_hits = {
                    _fc(i_s)
                    for i_s in m1_sg_i
                    if int(m1_m[i_s][0]) <= int(px_c) <= int(m1_m[i_s][2]) and int(m1_m[i_s][1]) <= int(py_c) <= int(m1_m[i_s][3])
                }
                if len(p_hits) != 1:
                    return [f"{sn_m}:pin_{p_nm_c}_missing_met1"]
                pr_c = next(iter(p_hits))
                if pr_c in (vss_nd, vdd_nd):
                    return [f"{sn_m}:pin_{p_nm_c}_shorted_to_power_rail"]
                if pr_c in pin_nds.values():
                    return [f"{sn_m}:pin_short_{p_nm_c}"]
                pin_nds[p_nm_c] = pr_c

            tx_list = [(fk, _fc(off_pl_c + pr), _fc(off_sd_c + s0), _fc(off_sd_c + s1)) for fk, pr, s0, s1 in fets_m]

            def _sim_sw(
                iv_m: dict[str, int], prev_m: dict[int, int] | None = None
            ) -> tuple[dict[int, int], dict[int, set[int]], str | None]:
                cur_m: dict[int, int] = dict(prev_m or {})
                str_m: dict[int, set[int]] = {}
                srcs_m: dict[int, int] = {vss_nd: 0, vdd_nd: 1}
                for pk_m, pv_m in iv_m.items():
                    srcs_m[pin_nds[pk_m]] = pv_m
                for _tk in range(12):
                    for s_k, s_v in srcs_m.items():
                        cur_m[s_k] = s_v
                    str_m = {s_k: {s_v} for s_k, s_v in srcs_m.items()}
                    sh_m: dict[int, set[int]] = {s_k: {s_v} for s_k, s_v in srcs_m.items()}
                    ch_m = True
                    while ch_m:
                        ch_m = False
                        for fk, gn, n0, n1 in tx_list:
                            gv = cur_m.get(gn)
                            if (fk == "P" and gv == 0) or (fk == "N" and gv == 1):
                                s0 = str_m.get(n0, set())
                                s1 = str_m.get(n1, set())
                                if s0:
                                    if n1 in srcs_m:
                                        sh_m[n1].update(s0)
                                    elif not (s0 <= s1):
                                        str_m.setdefault(n1, set()).update(s0)
                                        ch_m = True
                                if s1:
                                    if n0 in srcs_m:
                                        sh_m[n0].update(s1)
                                    elif not (s1 <= s0):
                                        str_m.setdefault(n0, set()).update(s1)
                                        ch_m = True
                    nxt_m = dict(cur_m)
                    for nd_k, vs_k in str_m.items():
                        if len(vs_k) == 1:
                            nxt_m[nd_k] = next(iter(vs_k))
                    if nxt_m == cur_m:
                        if any(len(vs_s) > 1 for vs_s in sh_m.values()):
                            return cur_m, str_m, f"{sn_m}:rail_or_input_short"
                        break
                    cur_m = nxt_m
                if any(len(vs_k) > 1 for vs_k in str_m.values()):
                    return cur_m, str_m, f"{sn_m}:vdd_vss_contention"
                return cur_m, str_m, None

            all_gns_m = {gn for _, gn, _, _ in tx_list}
            if sn_m == "DFF_P" and {"D", "CLK", "Q"}.issubset(pin_nds):
                qn_m = pin_nds["Q"]
                st_q: dict[int, int] = {}
                for dv_i, cv_i, eq_i in (
                    (1, 0, None), (1, 1, 1), (0, 1, 1), (0, 0, 1), (1, 0, 1), (0, 0, 1),
                    (0, 1, 0), (1, 1, 0), (1, 0, 0), (0, 0, 0), (1, 0, 0), (1, 1, 1),
                ):
                    st_1, _, e1 = _sim_sw({"D": dv_i, "CLK": cv_i}, st_q)
                    if e1:
                        return [e1]
                    st_q, str_q, e2 = _sim_sw({"D": dv_i, "CLK": cv_i}, st_1)
                    if e2:
                        return [e2]
                    if eq_i is not None:
                        if st_q.get(qn_m) != eq_i:
                            return [f"DFF_P:posedge_truth_mismatch"]
                        if any(gn_c not in str_q or len(str_q[gn_c]) != 1 for gn_c in all_gns_m) or qn_m not in str_q:
                            return [f"DFF_P:open_feedback_or_floating_gate"]
            elif sn_m in _STD_TRUTH_FNS:
                in_ns, out_n, fn_t = _STD_TRUTH_FNS[sn_m]
                if {*in_ns, out_n} <= set(pin_nds):
                    out_nd = pin_nds[out_n]
                    for msk in range(1 << len(in_ns)):
                        iv_c = {nm_i: (msk >> bi_i) & 1 for bi_i, nm_i in enumerate(in_ns)}
                        s1_c, _, e1_c = _sim_sw(iv_c, None)
                        if e1_c:
                            return [e1_c]
                        s2_c, _, e2_c = _sim_sw(iv_c, s1_c)
                        if e2_c:
                            return [e2_c]
                        sc_m: dict[int, set[int]] = {vss_nd: {0}, vdd_nd: {1}}
                        for pk_c, pv_c in iv_c.items():
                            sc_m[pin_nds[pk_c]] = {pv_c}
                        ch_s = True
                        while ch_s:
                            ch_s = False
                            for fk, gn, n0, n1 in tx_list:
                                gv = s2_c.get(gn)
                                if (fk == "P" and gv == 0) or (fk == "N" and gv == 1):
                                    if n0 in sc_m and n1 not in (vss_nd, vdd_nd) and not (sc_m[n0] <= sc_m.get(n1, set())):
                                        sc_m.setdefault(n1, set()).update(sc_m[n0])
                                        ch_s = True
                                    if n1 in sc_m and n0 not in (vss_nd, vdd_nd) and not (sc_m[n1] <= sc_m.get(n0, set())):
                                        sc_m.setdefault(n0, set()).update(sc_m[n1])
                                        ch_s = True
                        if out_nd not in sc_m or len(sc_m[out_nd]) != 1:
                            return [f"{sn_m}:floating_or_shorted_output_{out_n}"]
                        if next(iter(sc_m[out_nd])) != fn_t(iv_c):
                            return [f"{sn_m}:truth_table_mismatch"]
            return []

        cm_feol_map = die_layout["cell_macros"] if has_cm_dict and isinstance(die_layout, dict) else {}
        missing_feol_macros: list[str] = []
        macro_lvs_defects: list[str] = []
        gds_lp_lookup: dict[str, tuple[int, int]] = {
            "NWELL": l_nwell,
            "DIFF": l_diff,
            "PSDM": l_psdm,
            "NSDM": l_nsdm,
            "POLY": l_poly,
            "LICON": l_licon,
            "MET1": l_m1,
            "PRBOUNDARY": l_pr,
        }
        for sn_act in sorted(sref_active_cell_counts.keys()):
            st_act = structures.get(sn_act)
            if st_act is None:
                continue
            present_lps = {(int(b_a["layer"]), int(b_a["datatype"])) for b_a in st_act["boundaries"]}
            req_feol_lps: dict[str, tuple[int, int]] = {
                "NWELL": l_nwell,
                "DIFF": l_diff,
                "POLY": l_poly,
                "LICON": l_licon,
                "MET1": l_m1,
            }
            gds_polys_act: dict[str, list[list[int]]] = {
                lk_a: [
                    [int(b_a["bbox"][0]), int(b_a["bbox"][1]), int(b_a["bbox"][2]), int(b_a["bbox"][3])]
                    for b_a in st_act["boundaries"]
                    if (int(b_a["layer"]), int(b_a["datatype"])) == lp_a
                ]
                for lk_a, lp_a in gds_lp_lookup.items()
            }
            pin_xy_act = {
                **DEFAULT_CMOS130_PINS.get(sn_act, {}),
                **{k_t: v_t for k_t, v_t in sref_macro_pin_texts.get(sn_act, {}).items() if k_t.strip().upper() not in {"VDD", "VSS", "VPWR", "VGND"}},
            }
            macro_lvs_defects.extend(_audit_macro_mosfets_and_licons(sn_act, gds_polys_act, pin_xy_act))
            if isinstance(cm_feol_map, dict) and isinstance(cm_feol_map.get(sn_act), dict):
                cm_polys = cm_feol_map[sn_act].get("polygons")
                if isinstance(cm_polys, dict):
                    for req_k in ("NWELL", "DIFF", "POLY", "LICON", "MET1"):
                        if not isinstance(cm_polys.get(req_k), list) or len(cm_polys[req_k]) == 0:
                            missing_feol_macros.append(f"{sn_act}:die_json_missing_{req_k}")
                    for ly_k, ly_rects in cm_polys.items():
                        if isinstance(ly_rects, list) and len(ly_rects) > 0 and str(ly_k) in gds_lp_lookup:
                            req_feol_lps[str(ly_k)] = gds_lp_lookup[str(ly_k)]
                    jsn_polys_act: dict[str, list[list[int]]] = {
                        lk_a: [
                            [int(r_j[0]), int(r_j[1]), int(r_j[2]), int(r_j[3])]
                            for r_j in (cm_polys.get(lk_a) or ())
                            if isinstance(r_j, (list, tuple)) and len(r_j) == 4
                        ]
                        for lk_a in gds_lp_lookup
                    }
                    macro_lvs_defects.extend(
                        f"die_json.{e_j}" for e_j in _audit_macro_mosfets_and_licons(sn_act, jsn_polys_act, pin_xy_act)
                    )
                    for chk_lk in ("NWELL", "DIFF", "PSDM", "NSDM", "POLY", "LICON", "MET1", "PRBOUNDARY"):
                        if chk_lk in cm_polys or chk_lk in ("NWELL", "DIFF", "POLY", "LICON", "MET1", "PRBOUNDARY"):
                            ag_u = _rect_union_area_feol(gds_polys_act.get(chk_lk, []))
                            aj_u = _rect_union_area_feol(jsn_polys_act.get(chk_lk, []))
                            if (ag_u <= 0 or ag_u != aj_u
                                    or ag_u != _rect_union_area_feol(gds_polys_act[chk_lk] + jsn_polys_act[chk_lk])):
                                macro_lvs_defects.append(f"{sn_act}:{chk_lk}_area_mismatch({ag_u}!={aj_u})")
            for ly_nm_req, lp_req in req_feol_lps.items():
                if lp_req not in present_lps:
                    missing_feol_macros.append(f"{sn_act}:{ly_nm_req}")
        if missing_feol_macros:
            violations.append(
                f"INVALID_GDSII_STREAM_OR_REAL8_UNITS:missing_feol_transistor_layers={','.join(missing_feol_macros[:6])}"
            )
        if macro_lvs_defects:
            violations.append(
                f"GDS_UNLANDED_VIA:cmos_feol_licon_or_gate_finger_defect={','.join(macro_lvs_defects[:6])}"
            )
    sref_overlap_cnt = 0
    for ia_s, ib_s in _sweep_touch_pairs(all_leaf_sref_boxes, all_leaf_sref_boxes, same_list=True):
        ax0_s, ay0_s, ax1_s, ay1_s = all_leaf_sref_boxes[ia_s]
        bx0_s, by0_s, bx1_s, by1_s = all_leaf_sref_boxes[ib_s]
        if ax0_s < bx1_s and ax1_s > bx0_s and ay0_s < by1_s and ay1_s > by0_s:
            sref_overlap_cnt += 1
    if sref_overlap_cnt > 0:
        violations.append(f"GDS_SHORTED_NET_OR_POWER_RAIL:overlapping_standard_cell_srefs={sref_overlap_cnt}")
    # Enforce top-level wafer PRBOUNDARY containment on ALL flattened SREF placements, BOUNDARY polygons, and TEXT points
    top_pr_bxs_gds = [b["bbox"] for b in top_st["boundaries"] if (b["layer"], b["datatype"]) == l_pr]
    if top_pr_bxs_gds:
        pr_x0_g = min(int(b[0]) for b in top_pr_bxs_gds)
        pr_y0_g = min(int(b[1]) for b in top_pr_bxs_gds)
        pr_x1_g = max(int(b[2]) for b in top_pr_bxs_gds)
        pr_y1_g = max(int(b[3]) for b in top_pr_bxs_gds)
    elif die_layout is not None and _is_strict_int(die_layout.get("die_width_nm")) and _is_strict_int(die_layout.get("die_height_nm")):
        pr_x0_g, pr_y0_g, pr_x1_g, pr_y1_g = 0, 0, int(die_layout["die_width_nm"]), int(die_layout["die_height_nm"])
    else:
        pr_x0_g = pr_y0_g = pr_x1_g = pr_y1_g = 0

    if top_pr_bxs_gds or (pr_x1_g > pr_x0_g and pr_y1_g > pr_y0_g):
        if (
            die_layout is not None
            and _is_strict_int(die_layout.get("die_width_nm"))
            and _is_strict_int(die_layout.get("die_height_nm"))
            and [pr_x0_g, pr_y0_g, pr_x1_g, pr_y1_g] != [0, 0, int(die_layout["die_width_nm"]), int(die_layout["die_height_nm"])]
        ):
            violations.append("GDS_OPEN_SIGNAL_NET:prboundary_mismatches_die_dimensions")
        oob_poly_cnt = 0
        for st_chk_b, ox_chk_b, oy_chk_b in [(top_st, 0, 0), *((structures[sn_f], sx_f, sy_f) for sn_f, sx_f, sy_f, _ in flat_srefs if sn_f in structures)]:
            for b_chk in st_chk_b.get("boundaries", ()):
                bx0_c = int(b_chk["bbox"][0]) + ox_chk_b
                by0_c = int(b_chk["bbox"][1]) + oy_chk_b
                bx1_c = int(b_chk["bbox"][2]) + ox_chk_b
                by1_c = int(b_chk["bbox"][3]) + oy_chk_b
                if bx0_c < pr_x0_g or by0_c < pr_y0_g or bx1_c > pr_x1_g or by1_c > pr_y1_g:
                    oob_poly_cnt += 1
            for t_chk in st_chk_b.get("texts", ()):
                tx_c = int(t_chk["x"]) + ox_chk_b
                ty_c = int(t_chk["y"]) + oy_chk_b
                if tx_c < pr_x0_g or ty_c < pr_y0_g or tx_c > pr_x1_g or ty_c > pr_y1_g:
                    oob_poly_cnt += 1
        if oob_poly_cnt > 0:
            violations.append(f"GDS_OPEN_SIGNAL_NET:polygons_outside_wafer_prboundary={oob_poly_cnt}")

    if die_layout is not None and _is_strict_int(die_layout.get("die_width_nm")) and _is_strict_int(die_layout.get("die_height_nm")):
        dw_chk, dh_chk = int(die_layout["die_width_nm"]), int(die_layout["die_height_nm"])
        oob_srefs = sum(1 for bx_s in all_leaf_sref_boxes if bx_s[0] < 0 or bx_s[1] < 0 or bx_s[2] > dw_chk or bx_s[3] > dh_chk)
        if oob_srefs > 0:
            violations.append(f"GDS_OPEN_SIGNAL_NET:sref_cells_outside_die_boundary={oob_srefs}")

    # Check MET1 VDD-to-VSS dead shorts across all touching or overlapping MET1 power polygons
    if m1_pwr_boxes:
        uf_mp = list(range(len(m1_pwr_boxes)))

        def _f_mp(x_m: int) -> int:
            while uf_mp[x_m] != x_m:
                uf_mp[x_m] = uf_mp[uf_mp[x_m]]
                x_m = uf_mp[x_m]
            return x_m

        for i_mp, j_mp in _sweep_touch_pairs(m1_pwr_boxes, m1_pwr_boxes, same_list=True):
            ra_m, rb_m = _f_mp(i_mp), _f_mp(j_mp)
            if ra_m != rb_m:
                uf_mp[rb_m] = ra_m

        mp_comp_pols: dict[int, set[str]] = {}
        for idx_mp, pol_set in enumerate(m1_pwr_pols):
            if pol_set:
                mp_comp_pols.setdefault(_f_mp(idx_mp), set()).update(pol_set)
        m1_vdd_vss_shorts = sum(1 for ps in mp_comp_pols.values() if "VDD" in ps and "VSS" in ps)
        if m1_vdd_vss_shorts > 0:
            violations.append(
                f"GDS_SHORTED_NET_OR_POWER_RAIL:met1_vdd_to_vss_power_rail_shorts={m1_vdd_vss_shorts}"
            )

    v1_boxes: list[list[int]] = []
    m2_boxes: list[list[int]] = []
    v2_boxes: list[list[int]] = []
    m3_boxes: list[list[int]] = []
    for b in top_st["boundaries"]:
        lp = (b["layer"], b["datatype"])
        if lp == l_v1:
            v1_boxes.append(b["bbox"])
        elif lp == l_m2:
            m2_boxes.append(b["bbox"])
        elif lp == l_v2:
            v2_boxes.append(b["bbox"])
        elif lp == l_m3:
            m3_boxes.append(b["bbox"])
    for sname_fl, sx_fl, sy_fl, _ in flat_srefs:
        st_fl = structures.get(sname_fl)
        if st_fl is None:
            continue
        for b_fl in st_fl["boundaries"]:
            lp_fl = (b_fl["layer"], b_fl["datatype"])
            bx_fl = [b_fl["bbox"][0] + sx_fl, b_fl["bbox"][1] + sy_fl, b_fl["bbox"][2] + sx_fl, b_fl["bbox"][3] + sy_fl]
            if lp_fl == l_v1:
                v1_boxes.append(bx_fl)
            elif lp_fl == l_m2:
                m2_boxes.append(bx_fl)
            elif lp_fl == l_v2:
                v2_boxes.append(bx_fl)
            elif lp_fl == l_m3:
                m3_boxes.append(bx_fl)

    # 2. Check signal VIA1 (inside placed SREF core X-span) or signal MET1 shorting onto MET1 VDD/VSS power rails;
    #    perimeter power-ring stitch VIA1s outside `[sref_min_x .. sref_max_x]` are audited in the full 3D Union-Find below!
    if all_leaf_sref_boxes:
        sref_min_x_v1 = min(int(b[0]) for b in all_leaf_sref_boxes)
        sref_max_x_v1 = max(int(b[2]) for b in all_leaf_sref_boxes)
        core_v1_boxes = [vb for vb in v1_boxes if int(vb[2]) > sref_min_x_v1 and int(vb[0]) < sref_max_x_v1]
    else:
        core_v1_boxes = v1_boxes
    v1_obs_hits = _sweep_touch_pairs(core_v1_boxes, m1_internal_obs_boxes)
    if v1_obs_hits:
        violations.append(
            f"GDS_SHORTED_NET_OR_POWER_RAIL:via1_to_internal_cell_met1_obs_shorts={len(v1_obs_hits)}"
        )
    v1_pwr_hits = _sweep_touch_pairs(core_v1_boxes, m1_pwr_boxes)
    if v1_pwr_hits:
        violations.append(
            f"GDS_SHORTED_NET_OR_POWER_RAIL:via1_to_met1_power_shorts={len(v1_pwr_hits)}"
        )
    m1_pwr_hits = _sweep_touch_pairs(m1_pin_boxes, m1_pwr_boxes)
    if m1_pwr_hits:
        violations.append(
            f"GDS_SHORTED_NET_OR_POWER_RAIL:met1_signal_to_power_rail_shorts={len(m1_pwr_hits)}"
        )

    # 3. Check 100% of VIA1 land with strictly positive 2D contact area on BOTH MET1 and MET2,
    #    and 100% of VIA2 land with strictly positive 2D contact area on BOTH MET2 and MET3!
    all_m1_boxes = m1_pin_boxes + m1_pwr_boxes
    v1_m1_pairs = _sweep_touch_pairs(v1_boxes, all_m1_boxes, min_overlap_2d=True)
    v1_m2_pairs = _sweep_touch_pairs(v1_boxes, m2_boxes, min_overlap_2d=True)
    landed_v1_m1 = {i for i, _ in v1_m1_pairs}
    landed_v1_m2 = {i for i, _ in v1_m2_pairs}
    unlanded_v1 = len(v1_boxes) - len(landed_v1_m1 & landed_v1_m2)

    v2_m2_pairs = _sweep_touch_pairs(v2_boxes, m2_boxes, min_overlap_2d=True)
    v2_m3_pairs = _sweep_touch_pairs(v2_boxes, m3_boxes, min_overlap_2d=True)
    landed_v2_m2 = {i for i, _ in v2_m2_pairs}
    landed_v2_m3 = {i for i, _ in v2_m3_pairs}
    unlanded_v2 = len(v2_boxes) - len(landed_v2_m2 & landed_v2_m3)

    if unlanded_v1 > 0 or unlanded_v2 > 0:
        violations.append(
            f"GDS_UNLANDED_VIA:unlanded_via1={unlanded_v1}:unlanded_via2={unlanded_v2}"
        )

    # 4. 3D Union-Find across MET1(signal + power) <-> VIA1 <-> MET2 <-> VIA2 <-> MET3 (ZERO VIA1<->VIA2 shortcut!)
    off_m1 = 0
    off_v1 = off_m1 + len(m1_pin_boxes)
    off_m2 = off_v1 + len(v1_boxes)
    off_v2 = off_m2 + len(m2_boxes)
    off_m3 = off_v2 + len(v2_boxes)
    off_m1_pwr = off_m3 + len(m3_boxes)
    parent = list(range(off_m1_pwr + len(m1_pwr_boxes)))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for i_m1, j_m1 in _sweep_touch_pairs(m1_pin_boxes, m1_pin_boxes, same_list=True, exclude_corner_point=True):
        _union(off_m1 + i_m1, off_m1 + j_m1)
    for i_m1, j_v1 in _sweep_touch_pairs(m1_pin_boxes, v1_boxes, min_overlap_2d=True):
        _union(off_m1 + i_m1, off_v1 + j_v1)
    for i_mp, j_mp in _sweep_touch_pairs(m1_pwr_boxes, m1_pwr_boxes, same_list=True, exclude_corner_point=True):
        _union(off_m1_pwr + i_mp, off_m1_pwr + j_mp)
    for i_mp, j_v1 in _sweep_touch_pairs(m1_pwr_boxes, v1_boxes, min_overlap_2d=True):
        _union(off_m1_pwr + i_mp, off_v1 + j_v1)
    for i_v1, j_v1 in _sweep_touch_pairs(v1_boxes, v1_boxes, same_list=True, exclude_corner_point=True):
        _union(off_v1 + i_v1, off_v1 + j_v1)
    for i_v1, j_m2 in v1_m2_pairs:
        _union(off_v1 + i_v1, off_m2 + j_m2)
    for i_m2, j_m2 in _sweep_touch_pairs(m2_boxes, m2_boxes, same_list=True, exclude_corner_point=True):
        _union(off_m2 + i_m2, off_m2 + j_m2)
    for i_v2, j_v2 in _sweep_touch_pairs(v2_boxes, v2_boxes, same_list=True, exclude_corner_point=True):
        _union(off_v2 + i_v2, off_v2 + j_v2)
    for i_v2, j_m2 in v2_m2_pairs:
        _union(off_v2 + i_v2, off_m2 + j_m2)
    for i_v2, j_m3 in v2_m3_pairs:
        _union(off_v2 + i_v2, off_m3 + j_m3)
    for i_m3, j_m3 in _sweep_touch_pairs(m3_boxes, m3_boxes, same_list=True, exclude_corner_point=True):
        _union(off_m3 + i_m3, off_m3 + j_m3)

    def _build_pt_index(
        arr: list[list[int]], base_off: int
    ) -> tuple[list[int], list[int], list[tuple[int, int, int, int, int]]]:
        ordered = sorted(
            ((int(bx[0]), int(bx[2]), int(bx[1]), int(bx[3]), base_off + k_i) for k_i, bx in enumerate(arr)),
            key=lambda item: item[0],
        )
        x0s = [item[0] for item in ordered]
        pref_x1: list[int] = []
        cur_max = -(10**18)
        for item in ordered:
            if item[1] > cur_max:
                cur_max = item[1]
            pref_x1.append(cur_max)
        return x0s, pref_x1, ordered

    idx_top_m1 = _build_pt_index(m1_top_pad_boxes, off_m1)
    idx_m1 = _build_pt_index(m1_pin_boxes, off_m1)
    idx_m2 = _build_pt_index(m2_boxes, off_m2)
    idx_m3 = _build_pt_index(m3_boxes, off_m3)

    def _point_comp(px: int, py: int, lname: str) -> int | None:
        if lname == "TOP_MET1":
            x0s, pref_x1, ordered = idx_top_m1
        elif lname in ("MET1",):
            x0s, pref_x1, ordered = idx_m1
        elif lname in ("MET2", "TOP_MET2"):
            x0s, pref_x1, ordered = idx_m2
        else:
            x0s, pref_x1, ordered = idx_m3
        k_hi = bisect_right(x0s, px) - 1
        while k_hi >= 0:
            if pref_x1[k_hi] < px:
                break
            _, x1, y0, y1, node_id = ordered[k_hi]
            if x1 >= px and y0 <= py <= y1:
                return _find(node_id)
            k_hi -= 1
        return None

    open_nets: list[int] = []
    shorted_comp_count = 0
    pwr_names = {"VDD", "VSS", "VPWR", "VGND"}

    def _clipped_rect_union_area_gds(rects_in: list[list[int]], clip_bx: tuple[int, int, int, int]) -> int:
        cx0, cy0, cx1, cy1 = clip_bx
        clipped_r: list[tuple[int, int, int, int]] = []
        xs_s: set[int] = set()
        for r_item in rects_in:
            x0_c = max(cx0, int(r_item[0]))
            y0_c = max(cy0, int(r_item[1]))
            x1_c = min(cx1, int(r_item[2]))
            y1_c = min(cy1, int(r_item[3]))
            if x0_c < x1_c and y0_c < y1_c:
                clipped_r.append((x0_c, y0_c, x1_c, y1_c))
                xs_s.add(x0_c)
                xs_s.add(x1_c)
        if not clipped_r:
            return 0
        xs_ord = sorted(xs_s)
        tot_a = 0
        for xi_c in range(len(xs_ord) - 1):
            xa_c, xb_c = xs_ord[xi_c], xs_ord[xi_c + 1]
            ys_c = sorted((y0_c, y1_c) for x0_c, y0_c, x1_c, y1_c in clipped_r if x0_c <= xa_c and x1_c >= xb_c)
            cy_a = cy_b = -(10**18)
            h_s = 0
            for y0_c, y1_c in ys_c:
                if y0_c > cy_b:
                    if cy_b > cy_a:
                        h_s += cy_b - cy_a
                    cy_a, cy_b = y0_c, y1_c
                elif y1_c > cy_b:
                    cy_b = y1_c
            if cy_b > cy_a:
                h_s += cy_b - cy_a
            tot_a += (xb_c - xa_c) * h_s
        return tot_a

    # Always pre-tag MET1/MET2/MET3 VDD and VSS supply polygons in the 3D Union-Find (prevents floating MET3 trunks & power_rails: [] spoofing!)
    gds_pwr_comp_tags: dict[int, set[str]] = {}
    for idx_mp_t, pol_mp_t in enumerate(m1_pwr_pols):
        cid_mp_t = _find(off_m1_pwr + idx_mp_t)
        if "VDD" in pol_mp_t:
            gds_pwr_comp_tags.setdefault(cid_mp_t, set()).add("pwr:VDD")
        if "VSS" in pol_mp_t:
            gds_pwr_comp_tags.setdefault(cid_mp_t, set()).add("pwr:VSS")
    floating_pwr_texts = 0
    for st_rc, ox_rc, oy_rc in routing_containers_gds:
        for t_pwr in st_rc.get("texts", ()):
            raw_lbl = str(t_pwr.get("string", "")).strip().upper()
            if raw_lbl not in pwr_names:
                continue
            canon_pwr = "pwr:VDD" if raw_lbl in {"VDD", "VPWR"} else "pwr:VSS"
            t_ly = int(t_pwr.get("layer", -1))
            tx_p, ty_p = int(t_pwr["x"]) + ox_rc, int(t_pwr["y"]) + oy_rc
            if t_ly == l_m2[0]:
                pc_t = _point_comp(tx_p, ty_p, "MET2")
                if pc_t is None:
                    floating_pwr_texts += 1
            elif t_ly == l_m3[0]:
                pc_t = _point_comp(tx_p, ty_p, "MET3")
                if pc_t is None:
                    floating_pwr_texts += 1
            elif t_ly == l_m1[0]:
                pc_t = None
                for k_pb, pb in enumerate(m1_pwr_boxes):
                    if pb[0] <= tx_p <= pb[2] and pb[1] <= ty_p <= pb[3]:
                        pc_t = _find(off_m1_pwr + k_pb)
                        break
                if pc_t is None:
                    pc_t = _point_comp(tx_p, ty_p, "TOP_MET1")
                    floating_pwr_texts += 1
            else:
                pc_t = None
            if pc_t is not None:
                gds_pwr_comp_tags.setdefault(pc_t, set()).add(canon_pwr)
    if floating_pwr_texts > 0:
        violations.append(f"GDS_OPEN_SIGNAL_NET:floating_power_text_labels={floating_pwr_texts}")

    # Standalone raw-GDS (`--gds` without `--die-json`) physical SREF core 3D PDN continuity check:
    # every placed cell's MET1 VDD/VSS straps + MET3 supply trunks MUST stitch into 1 single global VDD net and 1 single global VSS net!
    if die_layout is None and all_leaf_sref_boxes:
        phys_cy0_raw = min(int(b[1]) for b in all_leaf_sref_boxes)
        phys_cy1_raw = max(int(b[3]) for b in all_leaf_sref_boxes)
        raw_broken_pdn = 0
        for req_sup_r in ("pwr:VDD", "pwr:VSS"):
            sup_c_raw = [cid_r for cid_r, ows_r in gds_pwr_comp_tags.items() if req_sup_r in ows_r]
            if len(sup_c_raw) != 1:
                raw_broken_pdn += 1
            elif (phys_cy1_raw - phys_cy0_raw) > row_h:
                cid_r0 = sup_c_raw[0]
                rm3_bxs = [m3_boxes[k_m] for k_m in range(len(m3_boxes)) if _find(off_m3 + k_m) == cid_r0]
                ys_r = sorted(
                    (max(phys_cy0_raw, int(b[1])), min(phys_cy1_raw, int(b[3])))
                    for b in rm3_bxs
                    if int(b[3]) > phys_cy0_raw and int(b[1]) < phys_cy1_raw
                )
                ry0 = ry1 = -(10**18)
                ry_cov = 0
                for ya_r, yb_r in ys_r:
                    if ya_r > ry1:
                        if ry1 > ry0:
                            ry_cov += ry1 - ry0
                        ry0, ry1 = ya_r, yb_r
                    elif yb_r > ry1:
                        ry1 = yb_r
                if ry1 > ry0:
                    ry_cov += ry1 - ry0
                if ry_cov < (phys_cy1_raw - phys_cy0_raw):
                    raw_broken_pdn += 1
        if raw_broken_pdn > 0:
            violations.append(f"GDS_OPEN_SIGNAL_NET:broken_or_missing_power_rails={raw_broken_pdn}")

    if die_layout is not None:
        if not isinstance(die_layout, dict):
            raise ValueError("die_json root must be a JSON object")
        for dim_k in ("die_width_nm", "die_height_nm", "site_width_nm", "n_rows", "sites_per_row"):
            if dim_k in die_layout:
                if not _is_strict_int(die_layout[dim_k]) or int(die_layout[dim_k]) <= 0:
                    raise ValueError(f"die_json {dim_k!r} must be a positive strict integer")
        raw_pins = die_layout.get("pins")
        raw_insts = die_layout.get("instances")
        if not isinstance(raw_pins, list) or not isinstance(raw_insts, list):
            raise ValueError("die_json must contain list fields 'pins' and 'instances' (full placed die layout required)")

        gds_active_srefs = Counter(
            (sname_fl, sx_fl, sy_fl)
            for sname_fl, sx_fl, sy_fl, is_leaf_fl in flat_srefs
            if is_leaf_fl and sname_fl != "FILL_X1"
        )
        active_sref_count = sum(gds_active_srefs.values())
        if active_sref_count > 0 and len(raw_insts) == 0:
            raise ValueError("die_json 'instances' is empty despite active SREF standard cells in .gds")
        if len(raw_insts) == 0 and len(raw_pins) == 0:
            raise ValueError("die_json contains zero instances and zero pins")

        # Build placed leaf SREF macro bounding boxes so boundary I/O pins cannot spoof internal standard-cell pads
        placed_sref_bboxes: list[tuple[int, int, int, int]] = []
        for sname_c, sx_c, sy_c, is_leaf_c in flat_srefs:
            if not is_leaf_c:
                continue
            st_c = structures.get(sname_c)
            if st_c is None or not st_c["boundaries"]:
                continue
            pr_b = [b["bbox"] for b in st_c["boundaries"] if (b["layer"], b["datatype"]) == l_pr]
            ref_bs = pr_b if pr_b else [b["bbox"] for b in st_c["boundaries"]]
            cx0 = min(b[0] for b in ref_bs) + sx_c
            cy0 = min(b[1] for b in ref_bs) + sy_c
            cx1 = max(b[2] for b in ref_bs) + sx_c
            cy1 = max(b[3] for b in ref_bs) + sy_c
            placed_sref_bboxes.append((cx0, cy0, cx1, cy1))

        # Verify top-level + intermediate-subblock GDS signal I/O TEXT labels match die.json pins 1-to-1 when present in .gds
        gds_top_io_pins: dict[str, tuple[int, int]] = {}
        gds_top_io_layers: dict[str, int] = {}
        for st_rc, ox_rc, oy_rc in routing_containers_gds:
            for t in st_rc.get("texts", ()):
                t_s = t["string"].strip()
                if t_s and t_s.upper() not in pwr_names:
                    if t_s in gds_top_io_pins:
                        raise ValueError(f"Duplicate GDSII I/O TEXT label {t_s!r} in top/routing structures")
                    gds_top_io_pins[t_s] = (int(t["x"]) + ox_rc, int(t["y"]) + oy_rc)
                    gds_top_io_layers[t_s] = int(t.get("layer", -1))

        comp_owners: dict[int, set[str]] = {
            cid: set(tags) for cid, tags in gds_pwr_comp_tags.items()
        }
        for idx_int_m1, int_tag_m1 in m1_pin_internal_tags.items():
            comp_owners.setdefault(_find(off_m1 + idx_int_m1), set()).add(int_tag_m1)
        # Pre-tag MET2/MET3 VDD and VSS power trunks across ALL overlapping polygons + enforce 100% continuous rail coverage
        raw_prails = die_layout.get("power_rails", ())
        if not isinstance(raw_prails, (list, tuple)):
            raise ValueError("die_json 'power_rails' must be a list")
        broken_power_rails = 0
        for idx_pr, pr in enumerate(raw_prails):
            if not isinstance(pr, dict):
                raise ValueError(f"die_json power_rails[{idx_pr}] must be an object")
            pr_layer = str(pr.get("layer", ""))
            if "bbox" in pr:
                bx = _validate_bbox4(pr["bbox"], f"power_rails[{idx_pr}].bbox")
                rx0, ry0, rx1, ry1 = int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3])
                exp_pr_area = max(0, rx1 - rx0) * max(0, ry1 - ry0)
                if exp_pr_area <= 0:
                    broken_power_rails += 1
                    continue
                raw_net_lbl = str(pr.get("net", idx_pr)).strip().upper()
                pwr_tag = (
                    "pwr:VDD"
                    if raw_net_lbl in {"VDD", "VPWR"}
                    else ("pwr:VSS" if raw_net_lbl in {"VSS", "VGND"} else f"pwr:{pr.get('net', idx_pr)}")
                )
                if pr_layer in ("MET2", "MET3", "VIA1", "VIA2"):
                    if pr_layer == "MET2":
                        cand_arr, cand_off = m2_boxes, off_m2
                    elif pr_layer == "MET3":
                        cand_arr, cand_off = m3_boxes, off_m3
                    elif pr_layer == "VIA1":
                        cand_arr, cand_off = v1_boxes, off_v1
                    else:
                        cand_arr, cand_off = v2_boxes, off_v2
                    hit_bxs: list[list[int]] = []
                    hit_comps: set[int] = set()
                    for k_pr, c_bx in enumerate(cand_arr):
                        if c_bx[0] <= rx1 and c_bx[2] >= rx0 and c_bx[1] <= ry1 and c_bx[3] >= ry0:
                            hit_bxs.append(c_bx)
                            pc_hit = _find(cand_off + k_pr)
                            hit_comps.add(pc_hit)
                            comp_owners.setdefault(pc_hit, set()).add(pwr_tag)
                    cov_area = _clipped_rect_union_area_gds(hit_bxs, (rx0, ry0, rx1, ry1))
                    if cov_area < exp_pr_area or len(hit_comps) != 1:
                        broken_power_rails += 1
                elif pr_layer == "MET1":
                    hit_m1_comps: set[int] = set()
                    for k_mp, mp_bx in enumerate(m1_pwr_boxes):
                        if mp_bx[0] <= rx1 and mp_bx[2] >= rx0 and mp_bx[1] <= ry1 and mp_bx[3] >= ry0:
                            pc_m1 = _find(off_m1_pwr + k_mp)
                            hit_m1_comps.add(pc_m1)
                            comp_owners.setdefault(pc_m1, set()).add(pwr_tag)
                    cov_m1 = _clipped_rect_union_area_gds(m1_top_pwr_boxes, (rx0, ry0, rx1, ry1))
                    if cov_m1 < exp_pr_area or not hit_m1_comps:
                        broken_power_rails += 1
                else:
                    broken_power_rails += 1
        # Anti-spoofing physical SREF core 3D PDN check: each supply (`pwr:VDD`, `pwr:VSS`) across MET3+VIA2+MET2+VIA1+MET1
        # MUST form 1 single connected 3D component, and multi-row wafers must have continuous MET3 VDD & VSS trunks
        # spanning the full placed SREF vertical extent `[phys_cy0 .. phys_cy1]`!
        if placed_sref_bboxes:
            phys_cx0 = min(b[0] for b in placed_sref_bboxes)
            phys_cy0 = min(b[1] for b in placed_sref_bboxes)
            phys_cx1 = max(b[2] for b in placed_sref_bboxes)
            phys_cy1 = max(b[3] for b in placed_sref_bboxes)
            if "core_bbox_nm" in die_layout:
                cb_j = _validate_bbox4(die_layout["core_bbox_nm"], "core_bbox_nm")
                if [int(cb_j[0]), int(cb_j[1]), int(cb_j[2]), int(cb_j[3])] != [phys_cx0, phys_cy0, phys_cx1, phys_cy1]:
                    broken_power_rails += 1
            row_h_gds = int(die_layout.get("row_height_nm", DEFAULT_ROW_HEIGHT_NM))
            for req_sup in ("pwr:VDD", "pwr:VSS"):
                sup_comps = [cid_s for cid_s, ows_s in comp_owners.items() if req_sup in ows_s]
                if len(sup_comps) != 1:
                    broken_power_rails += 1
                if (phys_cy1 - phys_cy0) > row_h_gds:
                    if len(sup_comps) != 1:
                        broken_power_rails += 1
                    else:
                        cid_only = sup_comps[0]
                        sup_m3_bxs = [m3_boxes[k_m] for k_m in range(len(m3_boxes)) if _find(off_m3 + k_m) == cid_only]
                        ys_iv = sorted(
                            (max(phys_cy0, int(b[1])), min(phys_cy1, int(b[3])))
                            for b in sup_m3_bxs
                            if int(b[3]) > phys_cy0 and int(b[1]) < phys_cy1
                        )
                        cy0_iv = cy1_iv = -(10**18)
                        y_cov_iv = 0
                        for ya_i, yb_i in ys_iv:
                            if ya_i > cy1_iv:
                                if cy1_iv > cy0_iv:
                                    y_cov_iv += cy1_iv - cy0_iv
                                cy0_iv, cy1_iv = ya_i, yb_i
                            elif yb_i > cy1_iv:
                                cy1_iv = yb_i
                        if cy1_iv > cy0_iv:
                            y_cov_iv += cy1_iv - cy0_iv
                        if y_cov_iv < (phys_cy1 - phys_cy0):
                            broken_power_rails += 1

        if broken_power_rails > 0:
            violations.append(f"GDS_OPEN_SIGNAL_NET:broken_or_missing_power_rails={broken_power_rails}")

        cell_macros_json: dict[str, Any] = die_layout.get("cell_macros", {})
        if not isinstance(cell_macros_json, dict):
            raise ValueError("die_json 'cell_macros' must be an object")
        net_terminals: dict[int, list[tuple[int, int, str]]] = {}
        driver_counts: Counter[int] = Counter()
        output_pin_nets: list[int] = []
        cell_input_pins: list[tuple[int, str, str, int]] = []
        json_pin_coords: dict[str, tuple[int, int]] = {}
        json_pin_layers: dict[str, str] = {}
        json_pin_nets: dict[str, int] = {}

        top_layer_boxes = {
            "MET1": m1_top_pad_boxes,
            "MET2": m2_boxes,
            "MET3": m3_boxes,
        }

        missing_top_pad_nets: set[int] = set()
        for idx_p, p in enumerate(raw_pins):
            if (
                not isinstance(p, dict)
                or not _is_strict_int(p.get("net"))
                or not _is_strict_int(p.get("x"))
                or not _is_strict_int(p.get("y"))
            ):
                raise ValueError(f"die_json pins[{idx_p}] requires strict integer 'net', 'x', 'y' fields")
            if "bbox" in p:
                _validate_bbox4(p["bbox"], f"pins[{idx_p}].bbox")
            p_layer = str(p.get("layer", "MET2"))
            if p_layer not in ("MET1", "MET2", "MET3"):
                raise ValueError(f"die_json pins[{idx_p}] has invalid layer {p_layer!r}")
            px, py = int(p["x"]), int(p["y"])
            p_nid = int(p["net"])
            # Top-level I/O pin MUST land on an actual top-level GDSII BOUNDARY polygon outside placed SREF macros!
            if any(
                cx0 <= px <= cx1 and cy0 <= py <= cy1 for cx0, cy0, cx1, cy1 in placed_sref_bboxes
            ):
                raise ValueError(
                    f"die_json pins[{idx_p}]@({px},{py}) illegally overlaps an internal SREF standard-cell macro"
                )
            if not any(bx[0] <= px <= bx[2] and bx[1] <= py <= bx[3] for bx in top_layer_boxes[p_layer]):
                missing_top_pad_nets.add(p_nid)
            net_terminals.setdefault(p_nid, []).append((px, py, f"TOP_{p_layer}"))
            p_name_str = str(p.get("name", "")).strip()
            raw_dir = p.get("direction")
            if raw_dir is None:
                p_dir = "output" if p_name_str.lower().startswith("out") else "input"
            elif isinstance(raw_dir, str) and raw_dir.strip().lower() in ("input", "output", "inout"):
                p_dir = raw_dir.strip().lower()
            else:
                raise ValueError(f"die_json pins[{idx_p}] has invalid direction {raw_dir!r}")
            if p_dir in ("input", "inout"):
                driver_counts[p_nid] += 1
            else:
                output_pin_nets.append(p_nid)
            if p_name_str:
                if p_name_str in json_pin_coords:
                    raise ValueError(f"Duplicate pin name {p_name_str!r} in die_json 'pins'")
                json_pin_coords[p_name_str] = (px, py)
                json_pin_layers[p_name_str] = p_layer
                json_pin_nets[p_name_str] = p_nid

        if gds_top_io_pins:
            if set(json_pin_coords.keys()) != set(gds_top_io_pins.keys()) or len(raw_pins) != len(gds_top_io_pins):
                missing_io = sorted(set(gds_top_io_pins.keys()) - set(json_pin_coords.keys()))[:6]
                extra_io = sorted(set(json_pin_coords.keys()) - set(gds_top_io_pins.keys()))[:6]
                raise ValueError(
                    f"die_json 'pins' mismatch top-level GDSII I/O TEXT pins (missing={missing_io}, extra={extra_io})"
                )
            ly_num_to_name = {l_m1[0]: "MET1", l_m2[0]: "MET2", l_m3[0]: "MET3"}
            for io_nm, gds_xy in gds_top_io_pins.items():
                if json_pin_coords.get(io_nm) != gds_xy:
                    raise ValueError(
                        f"die_json pin {io_nm!r} coordinate {json_pin_coords.get(io_nm)} != GDSII TEXT {gds_xy}"
                    )
                t_ly_nm = ly_num_to_name.get(gds_top_io_layers.get(io_nm, -1))
                if t_ly_nm is None or t_ly_nm != json_pin_layers.get(io_nm):
                    raise ValueError(
                        f"GDSII I/O TEXT {io_nm!r} layer {gds_top_io_layers.get(io_nm)} mismatches die_json pin layer {json_pin_layers.get(io_nm)!r}"
                    )
                c_io_txt = _point_comp(gds_xy[0], gds_xy[1], "TOP_MET1" if t_ly_nm == "MET1" else t_ly_nm)
                if c_io_txt is None:
                    missing_top_pad_nets.add(json_pin_nets[io_nm])
                else:
                    comp_owners.setdefault(c_io_txt, set()).add(f"net:{json_pin_nets[io_nm]}")

        json_active_insts: Counter[tuple[str, int, int]] = Counter()
        lvs_phys_cells: list[tuple[str, dict[str, int]]] = []
        lvs_phys_net_ios: dict[int, set[str]] = {}
        for p_io_d in raw_pins:
            if isinstance(p_io_d, dict) and _is_strict_int(p_io_d.get("net")):
                p_nm_d = str(p_io_d.get("name", "")).strip()
                if p_nm_d:
                    lvs_phys_net_ios.setdefault(int(p_io_d["net"]), set()).add(p_nm_d)
        lvs_has_io_names = True
        lvs_phys_io_pins = set(json_pin_coords.keys())
        saw_disallowed_json_cell = False
        for idx_i, inst in enumerate(raw_insts):
            if (
                not isinstance(inst, dict)
                or not isinstance(inst.get("cell"), str)
                or not _is_strict_int(inst.get("x"))
                or not _is_strict_int(inst.get("y"))
            ):
                raise ValueError(f"die_json instances[{idx_i}] requires string 'cell' and strict integer 'x', 'y' fields")
            cname = str(inst["cell"])
            if cname == "FILL_X1":
                continue
            if _HARD_DSP_MACRO_RE.search(cname):
                violations.append(f"MULTIPLIER_OR_DIVIDER_IN_GATE_NETLIST:hard_dsp_sref_cell={cname}")
                saw_disallowed_json_cell = True
                continue
            if "latch" in cname.lower():
                violations.append(f"UNMAPPED_OR_LATCH_GATE_NETLIST:latch_sref_cell={cname}")
                saw_disallowed_json_cell = True
                continue
            if cname not in ALLOWED_CMOS130_CELLS:
                violations.append(f"UNMAPPED_OR_LATCH_GATE_NETLIST:non_cmos130_sref_cell={cname}")
                saw_disallowed_json_cell = True
                continue
            ix, iy = int(inst["x"]), int(inst["y"])
            json_active_insts[(cname, ix, iy)] += 1

            inst_nets = inst.get("nets")
            if not isinstance(inst_nets, dict) or len(inst_nets) == 0:
                raise ValueError(
                    f"die_json instances[{idx_i}] ({cname}) missing non-empty 'nets' map "
                    "(pass full <die>.json rather than browser *_view.json)"
                )
            macro_entry = cell_macros_json.get(cname, {})
            if not isinstance(macro_entry, dict):
                raise ValueError(f"die_json cell_macros[{cname!r}] must be an object")
            json_pins = macro_entry.get("pins", {})
            if not isinstance(json_pins, dict):
                raise ValueError(f"die_json cell_macros[{cname!r}].pins must be an object")
            gds_pins = {
                k: v
                for k, v in sref_macro_pin_texts.get(cname, {}).items()
                if k.strip().upper() not in pwr_names
            }
            std_pins = DEFAULT_CMOS130_PINS.get(cname, {})
            expected_pins = set(std_pins.keys()) | set(gds_pins.keys())
            if not expected_pins:
                expected_pins = set(json_pins.keys())
            if not expected_pins:
                raise ValueError(f"die_json instances[{idx_i}] references unknown CMOS cell {cname!r} with no pin spec")
            actual_pins = {str(k) for k in inst_nets.keys()}
            if actual_pins != expected_pins:
                missing_p = sorted(expected_pins - actual_pins)
                extra_p = sorted(actual_pins - expected_pins)
                raise ValueError(
                    f"die_json instances[{idx_i}] ({cname}) incomplete or invalid pin map "
                    f"(missing={missing_p}, unexpected={extra_p})"
                )

            local_m1_pads = sref_macro_m1_signal_pads.get(cname, [])
            for pname, nid in inst_nets.items():
                if not _is_strict_int(nid):
                    raise ValueError(
                        f"die_json instances[{idx_i}] ({cname}) pin {pname!r} net must be strict integer, got {nid!r}"
                    )
                if pname in gds_pins:
                    ox, oy = gds_pins[pname]
                elif pname in std_pins:
                    ox, oy = std_pins[pname]
                elif pname in json_pins:
                    jp = json_pins[pname]
                    if not isinstance(jp, dict) or not _is_strict_int(jp.get("x_nm")) or not _is_strict_int(jp.get("y_nm")):
                        raise ValueError(f"die_json cell_macros[{cname!r}].pins[{pname!r}] requires strict integer x_nm, y_nm")
                    ox = int(jp["x_nm"])
                    oy = int(jp["y_nm"])
                else:
                    raise ValueError(f"die_json instances[{idx_i}] ({cname}) references unknown pin {pname!r}")
                if local_m1_pads and not any(px0 <= ox <= px1 and py0 <= oy <= py1 for px0, py0, px1, py1 in local_m1_pads):
                    raise ValueError(
                        f"die_json instances[{idx_i}] ({cname}) pin {pname!r}@({ox},{oy}) does not land on any GDSII MET1 pad"
                    )
                nid_int = int(nid)
                net_terminals.setdefault(nid_int, []).append((ix + ox, iy + oy, "MET1"))
                if pname in ("Y", "Q"):
                    driver_counts[nid_int] += 1
                else:
                    cell_input_pins.append((idx_i, cname, str(pname), nid_int))
            lvs_phys_cells.append((cname, {str(pk_l): int(nv_l) for pk_l, nv_l in inst_nets.items()}))

        if not saw_disallowed_json_cell and json_active_insts != gds_active_srefs:
            raise ValueError(
                f"die_json active instances ({sum(json_active_insts.values())}) do not match top GDSII active SREFs ({active_sref_count})"
            )

        multi_drv_nets = sorted(nid for nid, cnt in driver_counts.items() if cnt > 1)
        if multi_drv_nets:
            violations.append(
                f"GDS_SHORTED_NET_OR_POWER_RAIL:multiple_drivers_on_net={','.join(str(n) for n in multi_drv_nets[:8])}"
            )

        uniq_terms_by_net: dict[int, list[tuple[int, int, str]]] = {
            nid: list(dict.fromkeys(raw_terms)) for nid, raw_terms in sorted(net_terminals.items())
        }
        multipin_net_count = sum(1 for terms in uniq_terms_by_net.values() if len(terms) >= 2)
        if active_sref_count > 0 and multipin_net_count == 0:
            raise ValueError("die_json defines zero multi-terminal signal nets across active CMOS cells")

        open_net_set: set[int] = set(missing_top_pad_nets)
        for _, _, _, in_nid in cell_input_pins:
            if len(uniq_terms_by_net.get(in_nid, ())) < 2 or driver_counts[in_nid] == 0:
                open_net_set.add(in_nid)
        for out_nid in output_pin_nets:
            if active_sref_count > 0 and (len(uniq_terms_by_net.get(out_nid, ())) < 2 or driver_counts[out_nid] == 0):
                open_net_set.add(out_nid)

        for nid, uniq_terms in uniq_terms_by_net.items():
            if len(uniq_terms) < 2:
                if len(uniq_terms) == 1:
                    tx, ty, tl = uniq_terms[0]
                    tc0 = _point_comp(tx, ty, tl)
                    if tc0 is not None:
                        comp_owners.setdefault(tc0, set()).add(f"net:{nid}")
                continue
            t_comps = {_point_comp(tx, ty, tl) for tx, ty, tl in uniq_terms}
            if None in t_comps or len(t_comps) != 1:
                open_net_set.add(nid)
            for tc in t_comps:
                if tc is not None:
                    comp_owners.setdefault(tc, set()).add(f"net:{nid}")

        open_nets = sorted(open_net_set)

        shorted_comp_count = sum(1 for owners in comp_owners.values() if len(owners) > 1)
        if open_nets:
            violations.append(
                f"GDS_OPEN_SIGNAL_NET:open_net_count={len(open_nets)}:nets={','.join(str(n) for n in open_nets[:8])}"
            )
        if shorted_comp_count > 0:
            violations.append(
                f"GDS_SHORTED_NET_OR_POWER_RAIL:shorted_3d_components={shorted_comp_count}"
            )
    else:
        # Standalone raw-.gds 3D LVS (no --die-json): verify every active SREF cell pin & top-level I/O TEXT pad
        # directly against the 3D MET1/VIA1/MET2/VIA2/MET3 Union-Find graph!
        comp_term_counts: Counter[int] = Counter()
        comp_cell_drivers: dict[int, set[str]] = {}
        comp_io_labels: dict[int, set[str]] = {}
        comp_io_coords: dict[int, list[tuple[str, int, int]]] = {}
        comp_has_signal: set[int] = set()
        standalone_open_ids: list[int] = []
        cell_pin_records: list[tuple[int, str, str, int | None]] = []
        comb_self_shorts = 0

        # Only exterior peripheral top-level MET1 pads strictly outside the standard-cell core bounding box
        # (and never overlapping any placed SREF macro) can represent unlabeled primary boundary pads—and ONLY
        # when the .gds stream provides zero explicit top-level I/O TEXT labels!
        exterior_boundary_pad_comps: set[int] = set()
        if all_leaf_sref_boxes:
            core_x0 = min(bx_s[0] for bx_s in all_leaf_sref_boxes)
            core_y0 = min(bx_s[1] for bx_s in all_leaf_sref_boxes)
            core_x1 = max(bx_s[2] for bx_s in all_leaf_sref_boxes)
            core_y1 = max(bx_s[3] for bx_s in all_leaf_sref_boxes)
        else:
            core_x0 = core_y0 = 10**18
            core_x1 = core_y1 = -(10**18)
        for idx_tp, tp_bx in enumerate(m1_top_pad_boxes):
            overlaps_sref = any(
                tp_bx[0] <= sb[2] and tp_bx[2] >= sb[0] and tp_bx[1] <= sb[3] and tp_bx[3] >= sb[1]
                for sb in all_leaf_sref_boxes
            )
            outside_core = (
                not all_leaf_sref_boxes
                or tp_bx[2] <= core_x0
                or tp_bx[0] >= core_x1
                or tp_bx[3] <= core_y0
                or tp_bx[1] >= core_y1
            )
            if not overlaps_sref and outside_core:
                exterior_boundary_pad_comps.add(_find(off_m1 + idx_tp))

        idx_t_io = 0
        seen_top_io_labels: dict[str, int] = {}
        for st_rc, ox_rc, oy_rc in routing_containers_gds:
            for t_io in st_rc.get("texts", ()):
                idx_t_io += 1
                lbl = str(t_io.get("string", "")).strip()
                if not lbl or lbl.upper() in pwr_names:
                    continue
                t_ly = int(t_io.get("layer", -1))
                tx_io, ty_io = int(t_io["x"]) + ox_rc, int(t_io["y"]) + oy_rc
                if any(sb[0] <= tx_io <= sb[2] and sb[1] <= ty_io <= sb[3] for sb in all_leaf_sref_boxes):
                    standalone_open_ids.append(100000 + idx_t_io)
                    continue
                if t_ly == l_m1[0]:
                    tc_io = _point_comp(tx_io, ty_io, "TOP_MET1")
                elif t_ly == l_m2[0]:
                    tc_io = _point_comp(tx_io, ty_io, "MET2")
                elif t_ly == l_m3[0]:
                    tc_io = _point_comp(tx_io, ty_io, "MET3")
                else:
                    tc_io = None
                if tc_io is None:
                    standalone_open_ids.append(100000 + idx_t_io)
                else:
                    if lbl in seen_top_io_labels:
                        # Duplicate top-level signal pin TEXT label (split open net across components or duplicate pin pad)
                        standalone_open_ids.append(300000 + idx_t_io)
                    else:
                        seen_top_io_labels[lbl] = tc_io
                    comp_term_counts[tc_io] += 1
                    comp_has_signal.add(tc_io)
                    comp_io_labels.setdefault(tc_io, set()).add(lbl)
                    comp_io_coords.setdefault(tc_io, []).append((lbl, int(tx_io), int(ty_io)))

        active_cell_total = 0
        lvs_phys_cells = []
        lvs_has_io_names = bool(comp_io_labels)
        lvs_phys_io_pins = {lbl_x for s_x in comp_io_labels.values() for lbl_x in s_x}
        lvs_phys_net_ios = {cid_x: set(lbls_x) for cid_x, lbls_x in comp_io_labels.items()}
        leaf_srefs = [(sn_l, sx_l, sy_l) for sn_l, sx_l, sy_l, is_lf in flat_srefs if is_lf]
        for idx_sr, (sname, sx_i, sy_i) in enumerate(leaf_srefs):
            if sname == "FILL_X1":
                continue
            if sname not in structures:
                raise ValueError(f"SREF[{idx_sr}] references undefined GDSII structure {sname!r}")
            if sname not in ALLOWED_CMOS130_CELLS:
                continue
            active_cell_total += 1
            pin_map = {
                **DEFAULT_CMOS130_PINS.get(sname, {}),
                **sref_macro_pin_texts.get(sname, {}),
            }
            if not pin_map:
                raise ValueError(f"Active SREF[{idx_sr}] ({sname}) missing MET1 pin TEXT labels or CMOS130 pin spec")
            local_pads_std = sref_macro_m1_signal_pads.get(sname, [])
            in_comps_this_cell: set[int] = set()
            out_comps_this_cell: set[int] = set()
            this_cell_comp_map: dict[str, int] = {}
            for p_ord_i, (pname, (ox, oy)) in enumerate(pin_map.items()):
                if not local_pads_std or not any(
                    px0 <= int(ox) <= px1 and py0 <= int(oy) <= py1 for px0, py0, px1, py1 in local_pads_std
                ):
                    standalone_open_ids.append(idx_sr)
                    cell_pin_records.append((idx_sr, sname, str(pname), None))
                    this_cell_comp_map[str(pname)] = -(idx_sr * 64 + p_ord_i + 1)
                    continue
                tc_p = _point_comp(sx_i + int(ox), sy_i + int(oy), "MET1")
                cell_pin_records.append((idx_sr, sname, str(pname), tc_p))
                this_cell_comp_map[str(pname)] = tc_p if tc_p is not None else -(idx_sr * 64 + p_ord_i + 1)
                if tc_p is None:
                    standalone_open_ids.append(idx_sr)
                else:
                    comp_term_counts[tc_p] += 1
                    comp_has_signal.add(tc_p)
                    if pname in ("Y", "Q"):
                        comp_cell_drivers.setdefault(tc_p, set()).add(f"inst_{idx_sr}:{pname}")
                        out_comps_this_cell.add(tc_p)
                    else:
                        in_comps_this_cell.add(tc_p)
            lvs_phys_cells.append((sname, this_cell_comp_map))
            if sname not in ("DFF_P", "DFF_PN0") and (in_comps_this_cell & out_comps_this_cell):
                comb_self_shorts += 1

        if active_cell_total > 0 and len(v1_boxes) == 0:
            standalone_open_ids.append(0)

        for idx_sr, sname, pname, tc_p in cell_pin_records:
            if tc_p is None:
                continue
            if comp_term_counts[tc_p] < 2:
                standalone_open_ids.append(idx_sr * 16 + (0 if pname in ("Y", "Q") else 1))
            elif pname not in ("Y", "Q"):
                has_drv = (
                    bool(comp_cell_drivers.get(tc_p))
                    or bool(comp_io_labels.get(tc_p))
                    or (not comp_io_labels and (tc_p in exterior_boundary_pad_comps))
                )
                if not has_drv:
                    standalone_open_ids.append(idx_sr * 16 + 2)

        shorted_3d_set: set[int] = set()
        for cid, ptags in gds_pwr_comp_tags.items():
            if len(ptags) > 1 or cid in comp_has_signal:
                shorted_3d_set.add(cid)
        for cid, drvs in comp_cell_drivers.items():
            if len(drvs) > 1:
                shorted_3d_set.add(cid)
        die_min_x = float(min((int(b["bbox"][0]) for b in top_st.get("boundaries", ())), default=0))
        die_max_x = float(max((int(b["bbox"][2]) for b in top_st.get("boundaries", ())), default=6000))
        die_span_x = max(1.0, die_max_x - die_min_x)
        die_mid_x = 0.5 * (die_min_x + die_max_x)
        standalone_out_pin_re = re.compile(
            r"(?:^|_)(?:out|dout|uo_out|uio_out|uio_oe|q|qb|qn|y|z|zn|tx|valid|ready|done|vote|mask|pred|flag|alert|bit_b|hit|err|ack|res|result)(?:$|_|\d|\[)",
            flags=re.I,
        )
        standalone_in_pin_re = re.compile(
            r"(?:^|_)(?:in|din|ui_in|uio_in|clk|clock|rst|rst_n|reset|rx|ena|en|sel|stb|we|cs|f\d+|feat|locked|raw|is_first_pair|[abcds])(?:$|_|\d|\[)",
            flags=re.I,
        )
        gv_io_dir_hint: dict[str, str] = {}
        if gate_verilog_text is not None:
            gv_hint_obj = _extract_gv_top_lvs_graph(gate_verilog_text)
            if isinstance(gv_hint_obj, dict) and isinstance(gv_hint_obj.get("io_pins"), dict):
                gv_io_dir_hint = dict(gv_hint_obj["io_pins"])

        for cid, io_pts in comp_io_coords.items():
            cell_drv_cnt = len(comp_cell_drivers.get(cid, ()))
            if len(io_pts) == 1:
                lbl_0, tx_0, _ = io_pts[0]
                known_dir_0 = gv_io_dir_hint.get(lbl_0)
                is_out_0 = (known_dir_0 == "output") or (
                    known_dir_0 is None and bool(standalone_out_pin_re.search(lbl_0))
                )
                is_in_0 = (known_dir_0 in ("input", "inout")) or (
                    known_dir_0 is None
                    and not is_out_0
                    and (
                        bool(standalone_in_pin_re.search(lbl_0))
                        or float(tx_0) <= (die_min_x + 0.12 * die_span_x)
                    )
                )
                if is_in_0 and cell_drv_cnt >= 1:
                    shorted_3d_set.add(cid)
                elif is_out_0 and cell_drv_cnt == 0:
                    standalone_open_ids.append(200000 + cid)
                continue

            in_drv_cnt = 0
            saw_out_io = False
            for lbl_c, tx_c, _ in io_pts:
                known_dir_c = gv_io_dir_hint.get(lbl_c)
                if known_dir_c in ("input", "inout"):
                    in_drv_cnt += 1
                elif known_dir_c == "output":
                    saw_out_io = True
                elif standalone_out_pin_re.search(lbl_c):
                    saw_out_io = True
                elif standalone_in_pin_re.search(lbl_c):
                    in_drv_cnt += 1
                elif float(tx_c) <= die_mid_x:
                    in_drv_cnt += 1
                else:
                    saw_out_io = True
            total_drvs_cid = in_drv_cnt + cell_drv_cnt
            if total_drvs_cid > 1:
                shorted_3d_set.add(cid)
            elif total_drvs_cid == 0:
                if saw_out_io:
                    standalone_open_ids.append(200000 + cid)
                else:
                    shorted_3d_set.add(cid)
        open_nets = sorted(set(standalone_open_ids))
        shorted_comp_count = len(shorted_3d_set) + comb_self_shorts

        if open_nets:
            violations.append(
                f"GDS_OPEN_SIGNAL_NET:open_net_count={len(open_nets)}:standalone_gds_unconnected_pins={','.join(str(n) for n in open_nets[:8])}"
            )
        if shorted_comp_count > 0:
            violations.append(
                f"GDS_SHORTED_NET_OR_POWER_RAIL:shorted_3d_components={shorted_comp_count}"
            )

    # Physical 3D combinational gate feedback cycle check across ALL placed active CMOS SREFs (`1`-cell & `>=2`-cell SR latches)
    phys_comb_adj: dict[int, set[int]] = {}
    for sname_cy, pmap_cy in lvs_phys_cells:
        if sname_cy in ("DFF_P", "DFF_PN0", "TIEHI_X1", "TIELO_X1", "FILL_X1"):
            continue
        out_cid = pmap_cy.get("Y")
        if out_cid is None or out_cid < 0:
            continue
        in_cids = {cid_in for pk_in, cid_in in pmap_cy.items() if pk_in != "Y" and cid_in >= 0}
        phys_comb_adj.setdefault(out_cid, set()).update(in_cids)
    p_col: dict[int, int] = {}
    phys_has_comb_cycle = False
    for st_cid in sorted(phys_comb_adj.keys()):
        if p_col.get(st_cid, 0) != 0:
            continue
        stk_p: list[tuple[int, list[int], int]] = [(st_cid, sorted(phys_comb_adj.get(st_cid, ())), 0)]
        p_col[st_cid] = 1
        while stk_p:
            u_cid, nb_cids, ix_c = stk_p[-1]
            if ix_c >= len(nb_cids):
                p_col[u_cid] = 2
                stk_p.pop()
                continue
            stk_p[-1] = (u_cid, nb_cids, ix_c + 1)
            v_cid = nb_cids[ix_c]
            st_pc = p_col.get(v_cid, 0)
            if st_pc == 1:
                phys_has_comb_cycle = True
                break
            if st_pc == 0 and v_cid in phys_comb_adj:
                p_col[v_cid] = 1
                stk_p.append((v_cid, sorted(phys_comb_adj.get(v_cid, ())), 0))
        if phys_has_comb_cycle:
            break
    if phys_has_comb_cycle:
        violations.append("UNMAPPED_OR_LATCH_GATE_NETLIST:combinational_gds_gate_feedback_cycle")

    return {
        "violations": violations,
        "checks": {
            "stream_valid": True,
            "units_ok": units_ok,
            "top_structure": top_name,
            "structure_count": len(structures),
            "sref_count": len(top_st["srefs"]),
            "met1_pin_pad_count": len(m1_pin_boxes),
            "via1_count": len(v1_boxes),
            "met2_count": len(m2_boxes),
            "via2_count": len(v2_boxes),
            "met3_count": len(m3_boxes),
            "unlanded_via1_count": unlanded_v1,
            "unlanded_via2_count": unlanded_v2,
            "via1_power_short_count": len(v1_pwr_hits),
            "open_signal_net_count": len(open_nets),
            "shorted_component_count": shorted_comp_count,
            "active_cell_counts": dict(sorted(sref_active_cell_counts.items())),
        },
        "_lvs_graph": {
            "has_io_names": lvs_has_io_names,
            "io_pins": lvs_phys_io_pins,
            "cells": lvs_phys_cells,
            "net_ios": lvs_phys_net_ios,
        },
    }


def _fast_gds_or_die_has_dsp(gds_bytes: bytes | None, die_layout: dict[str, Any] | None) -> list[str]:
    hits: list[str] = []
    if isinstance(die_layout, dict) and isinstance(die_layout.get("instances"), list):
        for inst_d in die_layout["instances"]:
            if isinstance(inst_d, dict) and isinstance(inst_d.get("cell"), str):
                cn_d = inst_d["cell"].strip()
                if _HARD_DSP_MACRO_RE.search(cn_d):
                    hits.append(cn_d)
    if gds_bytes and len(gds_bytes) >= 16:
        off_f = 0
        n_f = len(gds_bytes)
        while off_f + 4 <= n_f:
            rlen_f, rtype_f, dtype_f = struct.unpack_from(">HBB", gds_bytes, off_f)
            if rlen_f < 4 or off_f + rlen_f > n_f:
                break
            if rtype_f in (0x06, 0x12) and dtype_f == 0x06:
                raw_nm_f = gds_bytes[off_f + 4 : off_f + rlen_f].rstrip(b"\x00").decode("latin-1").strip()
                if _HARD_DSP_MACRO_RE.search(raw_nm_f):
                    hits.append(raw_nm_f)
            off_f += rlen_f
    return sorted(set(hits))


# Kept local so the copied skill checks the same pin and timing contract without a package import.
GATE_DAG_SCHEMA = "silicon-lab-m4/cmos130-gate-dag-v1"
CELL_TO_OP_AND_PINS: dict[str, tuple[int, tuple[str, ...], str | None]] = {
    "FILL_X1":  (0, (), None),
    "TIELO_X1": (0, (), "Y"),
    "TIEHI_X1": (1, (), "Y"),
    "BUF_X1":   (2, ("A",), "Y"),
    "INV_X1":   (3, ("A",), "Y"),
    "NAND2_X1": (4, ("A", "B"), "Y"),
    "NOR2_X1":  (5, ("A", "B"), "Y"),
    "NAND3_X1": (6, ("A", "B", "C"), "Y"),
    "NOR3_X1":  (7, ("A", "B", "C"), "Y"),
    "AOI21_X1": (8, ("A1", "A2", "B"), "Y"),
    "OAI21_X1": (9, ("A1", "A2", "B"), "Y"),
    "AOI22_X1": (10, ("A1", "A2", "B1", "B2"), "Y"),
    "OAI22_X1": (11, ("A1", "A2", "B1", "B2"), "Y"),
    "XOR2_X1":  (12, ("A", "B"), "Y"),
    "MUX2_X1":  (13, ("A", "B", "S"), "Y"),
    "DFF_P":    (14, ("D", "CLK"), "Q"),
}

def _gate_dag_error(dag: Any, die: Any) -> str | None:
    """Cross-check the simulator's schedule, pin map and tenths-of-ps timeline."""
    if not isinstance(dag, dict) or dag.get("schema") != GATE_DAG_SCHEMA:
        return "gate_dag invalid schema"
    rows, topo = dag.get("cells"), dag.get("topo")
    limit, times = dag.get("max_net_id"), dag.get("net_arrival_tenths_ps")
    if not isinstance(rows, list) or not rows or not isinstance(topo, list) or not topo:
        return "gate_dag requires nonempty cells and topo"
    if type(limit) is not int or limit < 0 or not isinstance(times, list) or len(times) != limit + 1:
        return "gate_dag.net_arrival_tenths_ps length mismatches max_net_id"
    if any(type(t) is not int or t < 0 for t in times):
        return "gate_dag.net_arrival_tenths_ps requires nonnegative integer values"
    if any(type(i) is not int or not 0 <= i < len(rows) for i in topo) or len(topo) != len(set(topo)):
        return "gate_dag.topo contains duplicate or out-of-range cell indices"
    rank = {i: pos for pos, i in enumerate(topo)}
    drivers: dict[int, int] = {}
    dffs: list[int] = []
    for i, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != 8 or any(type(v) is not int for v in row):
            return f"gate_dag.cells[{i}] must be an 8-integer row"
        op, out = row[:2]
        if not 0 <= op <= 14 or any(v < -1 or v > limit for v in row[1:6]) or min(row[6:]) < 0:
            return f"gate_dag.cells[{i}] invalid opcode, timing or net outside max_net_id"
        if op == 14:
            dffs.append(i)
        if out == -1:
            if op != 0:
                return f"gate_dag.cells[{i}] missing output"
            continue
        if i not in rank:
            return f"gate_dag.topo missing active cell {i}"
        if out in drivers:
            return f"gate_dag multiple drivers for net {out}"
        drivers[out] = i
        if times[out] != row[6]:
            return f"gate_dag.net_arrival_tenths_ps[{out}] differs from driver {i}"
    slots = dag.get("dff_cells")
    if not isinstance(slots, list) or any(type(v) is not int for v in slots) or sorted(slots) != dffs:
        return "gate_dag.dff_cells mismatches DFF_P cells"
    for i, row in enumerate(rows):
        if row[0] == 14:
            continue  # Q is available before its consumers. D is sampled on the next edge.
        for net in row[2:6]:
            if net in drivers and (i not in rank or rank[drivers[net]] >= rank[i]):
                return f"gate_dag.topo violates topological order on net {net}"
            if net >= 0 and times[net] > row[6]:
                return f"gate_dag.cells[{i}] output arrives before its input net {net}"
    for key in ("input_buses", "output_buses"):
        buses = dag.get(key)
        if not isinstance(buses, dict) or any(
            not isinstance(ids, list) or not ids or any(type(v) is not int or not 0 <= v <= limit for v in ids)
            for ids in buses.values()
        ):
            return f"gate_dag.{key} contains invalid net IDs"
        if die and die.get("pins"):
            expected = {}
            for pin in die["pins"]:
                if not isinstance(pin, dict) or not isinstance(pin.get("name"), str) or type(pin.get("net")) is not int:
                    return "gate_dag requires named integer-net pins"
                if (key == "output_buses") != (pin.get("direction") == "output"):
                    continue
                m = re.fullmatch(r"([^\[\]]+)(?:\[(\d{1,9})\])?", pin["name"])
                if not m:
                    return "gate_dag invalid bus pin name"
                expected[m[1], int(m[2] or 0)] = pin["net"]
            if expected != {(name, i): net for name, ids in buses.items() for i, net in enumerate(ids)}:
                return f"gate_dag.{key} mismatches physical die.pins net mapping"
    if die and die.get("instances"):
        insts = die["instances"]
        if not isinstance(insts, list) or not all(isinstance(inst, dict) for inst in insts):
            return "gate_dag requires instance records"
        if len(insts) != len(rows):
            insts = [inst for inst in insts if inst.get("cell") != "FILL_X1"]
        if len(insts) != len(rows):
            return "gate_dag.cells length mismatches instances"
        for i, (inst, row) in enumerate(zip(insts, rows)):
            name = str(inst.get("cell"))
            if name not in CELL_TO_OP_AND_PINS:
                return f"gate_dag.cells[{i}] unknown cell"
            op, inputs, out = CELL_TO_OP_AND_PINS[name]
            if op != row[0] or any(v != -1 for v in row[2 + len(inputs):6]):
                return f"gate_dag.cells[{i}] opcode or input slots mismatch {name}"
            if (out is None) != (row[1] == -1) or any(v < 0 for v in row[2:2 + len(inputs)]):
                return f"gate_dag.cells[{i}] missing or unexpected net"
            if inst.get("nets") and out is not None:
                nets = {out: row[1], **dict(zip(inputs, row[2:]))}
                if nets != inst["nets"]:
                    return f"gate_dag.cells[{i}] mismatches physical pin assignments"
    return None


def evaluate_gds_lvs_gate(
    *,
    gds_bytes: bytes | None = None,
    die_layout: dict[str, Any] | None = None,
    gate_verilog_text: str | None = None,
) -> dict[str, Any]:
    """Run raw binary GDSII, optional die.json 3D LVS, and optional gate-level Verilog checks."""
    violations: list[str] = []
    prescriptions: list[str] = []
    report: dict[str, Any] = {}

    for dsp_hit in _fast_gds_or_die_has_dsp(gds_bytes, die_layout):
        violations.append(f"MULTIPLIER_OR_DIVIDER_IN_GATE_NETLIST:hard_dsp_sref_cell={dsp_hit}")

    if gate_verilog_text is not None:
        gv_res = audit_gate_verilog(gate_verilog_text)
        report["gate_netlist_audit"] = gv_res
        violations.extend(gv_res["violations"])

    if die_layout is not None and gds_bytes is None:
        violations.append("INVALID_GDSII_STREAM_OR_REAL8_UNITS:missing_gds_for_die_json")

    if isinstance(die_layout, dict) and "gate_dag" in die_layout:
        error = _gate_dag_error(die_layout["gate_dag"], die_layout)
        if error:
            violations.append(f"UNMAPPED_OR_LATCH_GATE_NETLIST:{error}")

    if gds_bytes is not None:
        try:
            gds_res = audit_raw_gds_and_lvs(
                gds_bytes,
                die_layout=die_layout,
                gate_verilog_text=gate_verilog_text,
            )
            report["gds_lvs_audit"] = gds_res["checks"]
            violations.extend(gds_res["violations"])
            if gate_verilog_text is not None and "gate_netlist_audit" in report:
                gv_cells_active = {
                    k_c: int(v_c)
                    for k_c, v_c in report["gate_netlist_audit"].get("cell_counts", {}).items()
                    if k_c != "FILL_X1" and int(v_c) > 0
                }
                gds_cells_active = {
                    k_c: int(v_c)
                    for k_c, v_c in gds_res["checks"].get("active_cell_counts", {}).items()
                    if k_c != "FILL_X1" and int(v_c) > 0
                }
                if gv_cells_active != gds_cells_active:
                    violations.append(
                        f"GDS_OPEN_SIGNAL_NET:gate_verilog_cell_counts_mismatch_gds:gv={gv_cells_active}!=gds={gds_cells_active}"
                    )
                elif not report["gate_netlist_audit"].get("violations"):
                    gv_lvs = _extract_gv_top_lvs_graph(gate_verilog_text)
                    phys_lvs = gds_res.get("_lvs_graph")
                    if gv_lvs is None or "multiple_or_zero_top_modules" in gv_lvs:
                        violations.append("GDS_OPEN_SIGNAL_NET:gate_verilog_ambiguous_or_invalid_top_module")
                    elif phys_lvs is not None:
                        gv_top_nm = str(gv_lvs["top_module"])
                        if die_layout is not None:
                            exp_mod = die_layout.get("top_module") or die_layout.get("die_id")
                            if isinstance(exp_mod, str) and exp_mod.strip() and gv_top_nm != exp_mod.strip():
                                violations.append(
                                    f"GDS_OPEN_SIGNAL_NET:gate_verilog_top_module_mismatch:{gv_top_nm}!={exp_mod.strip()}"
                                )
                            if isinstance(die_layout.get("pins"), list):
                                die_pin_dirs: dict[str, str] = {}
                                for dp_it in die_layout["pins"]:
                                    if isinstance(dp_it, dict) and str(dp_it.get("name", "")).strip():
                                        dp_n = str(dp_it["name"]).strip()
                                        raw_dd = dp_it.get("direction")
                                        die_pin_dirs[dp_n] = (
                                            str(raw_dd).strip().lower()
                                            if isinstance(raw_dd, str) and str(raw_dd).strip()
                                            else ("output" if dp_n.lower().startswith("out") else "input")
                                        )
                                for io_nm_chk, gv_d_chk in gv_lvs["io_pins"].items():
                                    exp_d_chk = die_pin_dirs.get(io_nm_chk)
                                    if exp_d_chk is not None and exp_d_chk not in (gv_d_chk, "inout"):
                                        violations.append(
                                            f"GDS_OPEN_SIGNAL_NET:gate_verilog_port_direction_mismatch:{io_nm_chk}:{gv_d_chk}!={exp_d_chk}"
                                        )
                                        break
                        gv_io_set = set(gv_lvs["io_pins"].keys())
                        if phys_lvs["has_io_names"] and gv_io_set != phys_lvs["io_pins"]:
                            violations.append(
                                f"GDS_OPEN_SIGNAL_NET:gate_verilog_io_pins_mismatch_gds:diff={sorted(gv_io_set ^ phys_lvs['io_pins'])[:6]}"
                            )
                        wl_ok, wl_reason = _wl_lvs_graphs_match(
                            gv_lvs["cells"],
                            gv_lvs["net_ios"],
                            phys_lvs["cells"],
                            phys_lvs["net_ios"],
                            use_io_names=bool(phys_lvs["has_io_names"]),
                        )
                        if not wl_ok:
                            violations.append(f"GDS_OPEN_SIGNAL_NET:gate_verilog_lvs_topology_mismatch:{wl_reason}")
        except (
            KeyError,
            TypeError,
            ValueError,
            AttributeError,
            IndexError,
            ZeroDivisionError,
            OverflowError,
            struct.error,
        ) as exc:
            violations.append(f"GDS_OPEN_SIGNAL_NET:malformed_die_schema:{exc}")

    dedup = list(dict.fromkeys(violations))
    if any(v.startswith("MULTIPLIER_OR_DIVIDER_IN_GATE_NETLIST") for v in dedup):
        prescriptions.append(
            "Eliminate *, /, %, $mul/$div, and DSP48/MULT18X18/SB_MAC16 macros; map zero-multiplier shift-add logic strictly to cmos130.lib cells."
        )
    if any(v.startswith("INVALID_GDSII_STREAM_OR_REAL8_UNITS") for v in dedup):
        prescriptions.append(
            "Emit big-endian IEEE GDSII with HEADER (0x0002), IBM excess-64 REAL8 UNITS (1e-3, 1e-9 m), closed BOUNDARY boxes, and ENDLIB (0x0400)."
        )
    if any(v.startswith("UNMAPPED_OR_LATCH_GATE_NETLIST") for v in dedup):
        prescriptions.append(
            "Map 100% of logic to cmos130.lib (`dfflibmap -liberty` + `abc -liberty`) and eliminate combinational latches before placement."
        )
    if any(v.startswith("GDS_UNLANDED_VIA") for v in dedup):
        prescriptions.append(
            "Ensure every VIA1 overlaps both MET1 and MET2 and every VIA2 overlaps both MET2 and MET3 (never stack VIA1 directly onto VIA2 without MET2)."
        )
    if any(v.startswith("GDS_OPEN_SIGNAL_NET") for v in dedup):
        prescriptions.append(
            "Reconnect broken 3D routes in raw GDSII polygons so every multi-pin net shares a single connected MET1-VIA1-MET2-VIA2-MET3 component."
        )
    if any(v.startswith("GDS_SHORTED_NET_OR_POWER_RAIL") for v in dedup):
        prescriptions.append(
            "Clear signal VIA1 pillars away from MET1 VDD/VSS rails and separate overlapping MET2/MET3 traces belonging to distinct nets."
        )

    out_regime = "TAPEOUT_READY"
    if any(v.startswith("MULTIPLIER_OR_DIVIDER_IN_GATE_NETLIST") for v in dedup):
        out_regime = "DSP_MULTIPLIER_TRAP"
    elif dedup:
        out_regime = "PHYSICAL_DRC_LVS_VIOLATION"

    return {
        "passed": len(dedup) == 0,
        "regime": out_regime,
        "violations": dedup,
        "prescriptions": prescriptions,
        **report,
    }


def _pack_gds_record(rtype: int, dtype: int, payload: bytes = b"") -> bytes:
    if (len(payload) % 2) == 1:
        payload += b"\x00"
    return struct.pack(">HBB", 4 + len(payload), rtype, dtype) + payload


def _emit_gds_rect(buf: bytearray, layer: int, datatype: int, x0: int, y0: int, x1: int, y1: int) -> None:
    buf.extend(_pack_gds_record(0x08, 0x00))
    buf.extend(_pack_gds_record(0x0D, 0x02, struct.pack(">h", layer)))
    buf.extend(_pack_gds_record(0x0E, 0x02, struct.pack(">h", datatype)))
    buf.extend(_pack_gds_record(0x10, 0x03, struct.pack(">10i", x0, y0, x1, y0, x1, y1, x0, y1, x0, y0)))
    buf.extend(_pack_gds_record(0x11, 0x00))


def _emit_gds_text(buf: bytearray, layer: int, x: int, y: int, label: str) -> None:
    buf.extend(_pack_gds_record(0x0C, 0x00))
    buf.extend(_pack_gds_record(0x0D, 0x02, struct.pack(">h", layer)))
    buf.extend(_pack_gds_record(0x16, 0x02, struct.pack(">h", 0)))
    buf.extend(_pack_gds_record(0x10, 0x03, struct.pack(">2i", x, y)))
    buf.extend(_pack_gds_record(0x19, 0x06, label.encode("ascii")))
    buf.extend(_pack_gds_record(0x11, 0x00))


def _build_demo_mini_wafer(
    *,
    strip_met2_under_stack: bool = False,
    break_net2_route: bool = False,
    short_via1_to_vdd: bool = False,
) -> tuple[bytes, dict[str, Any], str]:
    """Synthesize a self-contained 2-cell (`INV_X1` + `NAND2_X1`) 130 nm CMOS `.gds` wafer in memory."""
    ts = struct.pack(">12h", 2026, 12, 25, 0, 0, 0, 2026, 12, 25, 0, 0, 0)
    buf = bytearray()
    buf.extend(_pack_gds_record(0x00, 0x02, struct.pack(">h", 600)))
    buf.extend(_pack_gds_record(0x01, 0x02, ts))
    buf.extend(_pack_gds_record(0x02, 0x06, b"MINI_CMOS130"))
    buf.extend(
        _pack_gds_record(
            0x03,
            0x05,
            encode_gds_real8(GDS_USER_UNIT_EXPECTED) + encode_gds_real8(GDS_DBU_METERS_EXPECTED),
        )
    )

    # Cell macro 1: INV_X1 (width=960, height=2720, pins A@(480,1280), Y@(740,1460))
    buf.extend(_pack_gds_record(0x05, 0x02, ts))
    buf.extend(_pack_gds_record(0x06, 0x06, b"INV_X1"))
    _emit_gds_rect(buf, 64, 20, 0, 1360, 960, 2720)
    _emit_gds_rect(buf, 68, 20, 0, 0, 960, 480)       # VSS rail
    _emit_gds_rect(buf, 68, 20, 0, 2240, 960, 2720)   # VDD rail
    _emit_gds_rect(buf, 68, 20, 370, 1170, 590, 1390) # Pin A 220x220 MET1 pad
    _emit_gds_rect(buf, 68, 20, 630, 1350, 850, 1570) # Pin Y 220x220 MET1 pad
    _emit_gds_rect(buf, 81, 4, 0, 0, 960, 2720)
    buf.extend(_pack_gds_record(0x07, 0x00))

    # Cell macro 2: NAND2_X1 (width=1440, height=2720, pins A@(480,1280), B@(960,1400), Y@(1220,1140))
    buf.extend(_pack_gds_record(0x05, 0x02, ts))
    buf.extend(_pack_gds_record(0x06, 0x06, b"NAND2_X1"))
    _emit_gds_rect(buf, 64, 20, 0, 1360, 1440, 2720)
    _emit_gds_rect(buf, 68, 20, 0, 0, 1440, 480)
    _emit_gds_rect(buf, 68, 20, 0, 2240, 1440, 2720)
    _emit_gds_rect(buf, 68, 20, 370, 1170, 590, 1390)  # Pin A
    _emit_gds_rect(buf, 68, 20, 850, 1290, 1070, 1510) # Pin B
    _emit_gds_rect(buf, 68, 20, 1110, 1030, 1330, 1250) # Pin Y
    _emit_gds_rect(buf, 81, 4, 0, 0, 1440, 2720)
    buf.extend(_pack_gds_record(0x07, 0x00))

    # Top structure: mini_wafer_top (die 6000 x 5000 nm)
    # Place INV_X1 at (1000, 1000): A@(1480, 2280), Y@(1740, 2460)
    # Place NAND2_X1 at (3000, 1000): A@(3480, 2280), B@(3960, 2400), Y@(4220, 2140)
    buf.extend(_pack_gds_record(0x05, 0x02, ts))
    buf.extend(_pack_gds_record(0x06, 0x06, b"mini_wafer_top"))
    _emit_gds_rect(buf, 81, 4, 0, 0, 6000, 5000)

    for sname, sx, sy in ((b"INV_X1", 1000, 1000), (b"NAND2_X1", 3000, 1000)):
        buf.extend(_pack_gds_record(0x0A, 0x00))
        buf.extend(_pack_gds_record(0x12, 0x06, sname))
        buf.extend(_pack_gds_record(0x10, 0x03, struct.pack(">2i", sx, sy)))
        buf.extend(_pack_gds_record(0x11, 0x00))

    # Top-level row MET1 rails
    _emit_gds_rect(buf, 68, 20, 1000, 1000, 4440, 1480) # VSS
    _emit_gds_rect(buf, 68, 20, 1000, 3240, 4440, 3720) # VDD

    # Net 1 (input `in_a`@(400, 2280) on MET2 -> INV_X1.A@(1480, 2280))
    _emit_gds_rect(buf, 69, 20, 320, 2200, 1560, 2360)  # MET2 strap from boundary pin to INV_X1.A
    _emit_gds_rect(buf, 68, 44, 1420, 2220, 1540, 2340) # VIA1 at INV_X1.A

    # Net 2 (INV_X1.Y@(1740, 2460) -> MET1->VIA1->MET2->VIA2->MET3->VIA2->MET2->VIA1 -> NAND2_X1.A@(3480, 2280))
    _emit_gds_rect(buf, 68, 44, 1680, 2400, 1800, 2520) # VIA1 at INV_X1.Y
    if not strip_met2_under_stack:
        _emit_gds_rect(buf, 69, 20, 1660, 2380, 1820, 2540) # Landed MET2 pad between VIA1 and VIA2
    _emit_gds_rect(buf, 69, 44, 1680, 2400, 1800, 2520) # VIA2 up to MET3
    if not break_net2_route:
        _emit_gds_rect(buf, 70, 20, 1660, 2200, 3560, 2540) # MET3 bridge across to NAND2_X1.A
    _emit_gds_rect(buf, 69, 44, 3420, 2220, 3540, 2340) # VIA2 down to MET2 at NAND2_X1.A
    _emit_gds_rect(buf, 69, 20, 3400, 2200, 3560, 2360) # MET2 pad at NAND2_X1.A
    _emit_gds_rect(buf, 68, 44, 3420, 2220, 3540, 2340) # VIA1 down to MET1 at NAND2_X1.A

    # Net 3 (input `in_b`@(5200, 2400) on MET2 -> NAND2_X1.B@(3960, 2400))
    _emit_gds_rect(buf, 69, 20, 3880, 2320, 5280, 2480)
    _emit_gds_rect(buf, 68, 44, 3900, 2340, 4020, 2460)

    # Net 4 (NAND2_X1.Y@(4220, 2140) -> output `out_y`@(5200, 2140) on MET2)
    _emit_gds_rect(buf, 69, 20, 4140, 2060, 5280, 2220)
    _emit_gds_rect(buf, 68, 44, 4160, 2080, 4280, 2200)

    # Top-level I/O pin TEXT labels matching die_json["pins"] 1-to-1
    _emit_gds_text(buf, 69, 400, 2280, "in_a")
    _emit_gds_text(buf, 69, 5200, 2400, "in_b")
    _emit_gds_text(buf, 69, 5200, 2140, "out_y")

    if short_via1_to_vdd:
        _emit_gds_rect(buf, 68, 44, 2000, 3300, 2120, 3420)
        _emit_gds_rect(buf, 69, 20, 1980, 3280, 2140, 3440)

    buf.extend(_pack_gds_record(0x07, 0x00))
    buf.extend(_pack_gds_record(0x04, 0x00))

    die_json: dict[str, Any] = {
        "die_id": "mini_wafer",
        "top_module": "mini_wafer",
        "die_width_nm": 6000,
        "die_height_nm": 5000,
        "row_height_nm": 2720,
        "gds_layers": {k: list(v) for k, v in SKYWATER_130_LAYERS.items()},
        "power_rails": [
            {"net": "VSS", "layer": "MET1", "bbox": [1000, 1000, 4440, 1480]},
            {"net": "VDD", "layer": "MET1", "bbox": [1000, 3240, 4440, 3720]},
        ],
        "pins": [
            {"name": "in_a", "direction": "input", "net": 1, "layer": "MET2", "x": 400, "y": 2280, "bbox": [320, 2200, 480, 2360]},
            {"name": "in_b", "direction": "input", "net": 3, "layer": "MET2", "x": 5200, "y": 2400, "bbox": [5120, 2320, 5280, 2480]},
            {"name": "out_y", "direction": "output", "net": 4, "layer": "MET2", "x": 5200, "y": 2140, "bbox": [5120, 2060, 5280, 2220]},
        ],
        "instances": [
            {"id": 0, "cell": "INV_X1", "x": 1000, "y": 1000, "nets": {"A": 1, "Y": 2}},
            {"id": 1, "cell": "NAND2_X1", "x": 3000, "y": 1000, "nets": {"A": 2, "B": 3, "Y": 4}},
        ],
    }
    gates_v = (
        "module mini_wafer(in_a, in_b, out_y);\n"
        "  input in_a;\n  input in_b;\n  output out_y;\n  wire n2;\n"
        "  INV_X1 u0 (.A(in_a), .Y(n2));\n"
        "  NAND2_X1 u1 (.A(n2), .B(in_b), .Y(out_y));\n"
        "endmodule\n"
    )
    return bytes(buf), die_json, gates_v


def run_demo() -> dict[str, Any]:
    """Synthesize a clean mini 130 nm CMOS `.gds` wafer and verify positive + 5 negative self-tests."""
    clean_gds, clean_die, clean_v = _build_demo_mini_wafer()
    clean_res = evaluate_gds_lvs_gate(
        gds_bytes=clean_gds,
        die_layout=clean_die,
        gate_verilog_text=clean_v,
    )

    bad_hdr_res = evaluate_gds_lvs_gate(gds_bytes=b"\x99\x99\x00\x00" + clean_gds[4:])
    bad_latch_res = evaluate_gds_lvs_gate(
        gate_verilog_text="module bad_g(d, en, q); input d, en; output q; $_DLATCH_P_ u0 (.D(d), .E(en), .Q(q)); endmodule\n"
    )
    unlanded_gds, unlanded_die, _ = _build_demo_mini_wafer(strip_met2_under_stack=True)
    unlanded_res = evaluate_gds_lvs_gate(gds_bytes=unlanded_gds, die_layout=unlanded_die)

    open_gds, open_die, _ = _build_demo_mini_wafer(break_net2_route=True)
    open_res = evaluate_gds_lvs_gate(gds_bytes=open_gds, die_layout=open_die)

    short_gds, short_die, _ = _build_demo_mini_wafer(short_via1_to_vdd=True)
    short_res = evaluate_gds_lvs_gate(gds_bytes=short_gds, die_layout=short_die)

    ok = (
        clean_res["passed"]
        and any(v.startswith("INVALID_GDSII_STREAM_OR_REAL8_UNITS") for v in bad_hdr_res["violations"])
        and any(v.startswith("UNMAPPED_OR_LATCH_GATE_NETLIST") for v in bad_latch_res["violations"])
        and any(v.startswith("GDS_UNLANDED_VIA") for v in unlanded_res["violations"])
        and any(v.startswith("GDS_OPEN_SIGNAL_NET") for v in open_res["violations"])
        and any(v.startswith("GDS_SHORTED_NET_OR_POWER_RAIL") for v in short_res["violations"])
    )
    return {
        "passed": ok,
        "clean_mini_wafer_passed": clean_res["passed"],
        "invalid_gds_caught": not bad_hdr_res["passed"],
        "unmapped_latch_netlist_caught": not bad_latch_res["passed"],
        "unlanded_via_caught": not unlanded_res["passed"],
        "open_signal_net_caught": not open_res["passed"],
        "shorted_power_rail_caught": not short_res["passed"],
    }


class _JsonArgumentParser(argparse.ArgumentParser):
    """Fail-closed ArgumentParser emitting structured exit-2 JSON on stdout for CLI errors."""

    def error(self, message: str) -> NoReturn:
        err_payload = {
            "passed": False,
            "regime": "PHYSICAL_DRC_LVS_VIOLATION",
            "violations": [f"CLI_USAGE_ERROR:{message}"],
            "prescriptions": [
                "Pass valid CLI flags (--gds <wafer.gds>, --die-json <die.json>, --gate-verilog <gates.v>, or --demo)."
            ],
        }
        print(json.dumps(err_payload, indent=2, sort_keys=True, allow_nan=False))
        self.exit(status=2)


def build_parser() -> argparse.ArgumentParser:
    parser = _JsonArgumentParser(
        description="Standalone IEEE binary GDSII REAL8, 130 nm CMOS gate-netlist & 3D raw-polygon LVS gate (exits 2 on any defect)."
    )
    parser.add_argument("--gds", default=None, help="Path to binary .gds wafer stream")
    parser.add_argument("--die-json", default=None, help="Optional placed-and-routed die.json for 3D net LVS")
    parser.add_argument("--gate-verilog", default=None, help="Optional post-synthesis CMOS gate-level Verilog (.v)")
    parser.add_argument("--out", default=None, help="Optional path to write JSON audit report")
    parser.add_argument("--demo", action="store_true", help="Run built-in 2-cell CMOS GDSII synthesis + LVS self-tests")
    return parser


def _fast_gv_has_multiplier(raw_gv: str | None) -> bool:
    if not raw_gv:
        return False
    try:
        cleaned_g = _strip_verilog_comments(raw_gv)
        return bool(
            re.search(
                r"\*\*|[*/%]|\$_?(?:mul|div|mod|pow|macc)\w*|\b(?:SB_MAC16|DSP48[A-Z0-9_]*|MULT18X18[A-Z0-9_]*)\b",
                cleaned_g,
                flags=re.I,
            )
        )
    except (ValueError, TypeError, RecursionError):
        return False


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.demo:
        if args.gds is not None or args.die_json is not None or args.gate_verilog is not None:
            parser.error("--demo cannot be combined with audit inputs")
        summary = run_demo()
        print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
        return 0 if summary["passed"] else 2

    if args.gds is None and args.gate_verilog is None and args.die_json is None:
        parser.error("provide at least one of --gds, --gate-verilog, or --demo")

    # Pre-probe --gate-verilog first so Priority-1 DSP_MULTIPLIER_TRAP is preserved even when --gds/--die-json/--out fail!
    gate_v_text: str | None = None
    gv_load_err: dict[str, Any] | None = None
    if args.gate_verilog is not None:
        if not str(args.gate_verilog).strip():
            gv_load_err = {
                "passed": False,
                "regime": "PHYSICAL_DRC_LVS_VIOLATION",
                "violations": ["UNMAPPED_OR_LATCH_GATE_NETLIST:empty_gate_verilog_path"],
                "prescriptions": ["Pass a non-empty readable gate-level .v file path to --gate-verilog."],
            }
        else:
            vp = Path(args.gate_verilog).resolve()
            if not vp.is_file():
                gv_load_err = {
                    "passed": False,
                    "regime": "PHYSICAL_DRC_LVS_VIOLATION",
                    "violations": [f"UNMAPPED_OR_LATCH_GATE_NETLIST:file_not_found:{vp}"],
                    "prescriptions": ["Pass a valid readable gate-level .v file path to --gate-verilog."],
                }
            else:
                try:
                    gate_v_text = vp.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError) as exc:
                    gv_load_err = {
                        "passed": False,
                        "regime": "PHYSICAL_DRC_LVS_VIOLATION",
                        "violations": [f"UNMAPPED_OR_LATCH_GATE_NETLIST:unreadable_gate_verilog:{exc}"],
                        "prescriptions": ["Pass a valid UTF-8 gate-level .v file path to --gate-verilog."],
                    }
    has_p1_gv_mul = _fast_gv_has_multiplier(gate_v_text)

    def _emit_gds_cli_err(v_msg: str, p_msg: str) -> int:
        v_list = (
            ["MULTIPLIER_OR_DIVIDER_IN_GATE_NETLIST:detected_in_gate_verilog", v_msg]
            if has_p1_gv_mul
            else [v_msg]
        )
        err_obj = {
            "passed": False,
            "regime": "DSP_MULTIPLIER_TRAP" if has_p1_gv_mul else "PHYSICAL_DRC_LVS_VIOLATION",
            "violations": v_list,
            "prescriptions": [p_msg],
        }
        print(json.dumps(err_obj, indent=2, sort_keys=True, allow_nan=False))
        return 2

    if args.gds is not None and not str(args.gds).strip():
        return _emit_gds_cli_err(
            "INVALID_GDSII_STREAM_OR_REAL8_UNITS:empty_gds_path",
            "Pass a non-empty readable .gds file path to --gds.",
        )
    if args.die_json is not None and not str(args.die_json).strip():
        return _emit_gds_cli_err(
            "GDS_OPEN_SIGNAL_NET:empty_die_json_path",
            "Pass a non-empty readable die.json file path to --die-json.",
        )
    if args.out is not None and not str(args.out).strip():
        return _emit_gds_cli_err(
            "CLI_OUTPUT_WRITE_FAILED:empty_out_path",
            "Pass a non-empty writable file path to --out.",
        )

    if args.die_json is not None and args.gds is None:
        return _emit_gds_cli_err(
            "INVALID_GDSII_STREAM_OR_REAL8_UNITS:missing_gds_for_die_json",
            "Supply --gds <wafer.gds> alongside --die-json <die.json>.",
        )

    gds_bytes: bytes | None = None
    if args.gds is not None:
        gp = Path(args.gds).resolve()
        if not gp.is_file():
            return _emit_gds_cli_err(
                f"INVALID_GDSII_STREAM_OR_REAL8_UNITS:file_not_found:{gp}",
                "Pass a valid readable .gds file path to --gds.",
            )
        try:
            gds_bytes = gp.read_bytes()
        except OSError as exc:
            return _emit_gds_cli_err(
                f"INVALID_GDSII_STREAM_OR_REAL8_UNITS:unreadable_gds:{exc}",
                "Pass a readable binary .gds file path to --gds.",
            )

    die_layout: dict[str, Any] | None = None
    if args.die_json:
        dp = Path(args.die_json).resolve()
        if not dp.is_file():
            return _emit_gds_cli_err(
                f"GDS_OPEN_SIGNAL_NET:die_json_not_found:{dp}",
                "Pass a valid readable die.json file path to --die-json.",
            )
        try:
            def _reject_const(c: str) -> None:
                raise ValueError(f"Non-finite JSON constant {c!r}")

            def _finite_float(num_str: str) -> float:
                val = float(num_str)
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite JSON float {num_str!r}")
                return val

            def _reject_dup_die_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
                out_d: dict[str, Any] = {}
                for kd, vd in pairs:
                    if kd in out_d:
                        raise ValueError(f"Duplicate JSON object key {kd!r}")
                    out_d[kd] = vd
                return out_d

            raw_die_txt = dp.read_text(encoding="utf-8")
            _check_json_nesting_depth(raw_die_txt)
            parsed_die = json.loads(
                raw_die_txt,
                parse_constant=_reject_const,
                parse_float=_finite_float,
                object_pairs_hook=_reject_dup_die_keys,
            )
            if not isinstance(parsed_die, dict):
                raise ValueError("die.json root must be a JSON object")
            die_layout = parsed_die
        except (ValueError, RecursionError, OSError, UnicodeDecodeError) as exc:
            return _emit_gds_cli_err(
                f"GDS_OPEN_SIGNAL_NET:invalid_die_json:{exc}",
                "Pass a valid UTF-8 JSON object without NaN/Infinity to --die-json.",
            )

    if gv_load_err is not None:
        print(json.dumps(gv_load_err, indent=2, sort_keys=True, allow_nan=False))
        return 2

    try:
        res = evaluate_gds_lvs_gate(
            gds_bytes=gds_bytes,
            die_layout=die_layout,
            gate_verilog_text=gate_v_text,
        )
    except (
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        IndexError,
        ZeroDivisionError,
        OverflowError,
        RuntimeError,
        RecursionError,
        struct.error,
    ) as exc:
        return _emit_gds_cli_err(
            f"GDS_OPEN_SIGNAL_NET:malformed_die_schema:{exc}",
            "Ensure --die-json matches the placed CMOS die schema (instances[].x/y/cell/nets, pins[]).",
        )
    if args.out:
        try:
            out_p = Path(args.out).resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        except OSError as exc:
            keep_p1 = has_p1_gv_mul or res.get("regime") == "DSP_MULTIPLIER_TRAP"
            err = {
                "passed": False,
                "regime": "DSP_MULTIPLIER_TRAP" if keep_p1 else "PHYSICAL_DRC_LVS_VIOLATION",
                "violations": [*res.get("violations", ()), f"CLI_OUTPUT_WRITE_FAILED:{exc}"],
                "prescriptions": [*res.get("prescriptions", ()), "Pass a writable output file path to --out."],
            }
            print(json.dumps(err, indent=2, sort_keys=True, allow_nan=False))
            return 2
    print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
    return 0 if res["passed"] else 2


if __name__ == "__main__":
    _cli_parser = build_parser()
    _rc = main()
    _cli_parser.exit(status=_rc)
