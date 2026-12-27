"""Pure-Python Big-Endian Calma/IEEE `GDSII` Binary Wafer Stream Writer & Reader (`asic/gdsii.py`).

Implements exact IBM System/360 excess-64 base-16 `REAL8` floating-point encoding/decoding
(`1e-3` user unit, `1e-9` meter database unit -> `1 DBU = 1 nm`), hierarchical `BGNSTR`
standard-cell macro structures, top-level `SREF` cell placements (active + `FILL_X1` sites),
`BOUNDARY` rectangles for power rails, pins, routed `MET2`/`MET3`/`VIA1`/`VIA2`, `PRBOUNDARY`,
and `TEXT` pin labels.
"""

from __future__ import annotations

import math
import struct
from typing import Any

from .cell_geometries import GDS_LAYERS, SITE_WIDTH_NM
from .place_route import expand_route_record

# GDSII Record Types (record_type, data_type)
REC_HEADER = (0x00, 0x02)
REC_BGNLIB = (0x01, 0x02)
REC_LIBNAME = (0x02, 0x06)
REC_UNITS = (0x03, 0x05)
REC_ENDLIB = (0x04, 0x00)
REC_BGNSTR = (0x05, 0x02)
REC_STRNAME = (0x06, 0x06)
REC_ENDSTR = (0x07, 0x00)
REC_BOUNDARY = (0x08, 0x00)
REC_PATH = (0x09, 0x00)
REC_SREF = (0x0A, 0x00)
REC_AREF = (0x0B, 0x00)
REC_TEXT = (0x0C, 0x00)
REC_LAYER = (0x0D, 0x02)
REC_DATATYPE = (0x0E, 0x02)
REC_WIDTH = (0x0F, 0x03)
REC_XY = (0x10, 0x03)
REC_ENDEL = (0x11, 0x00)
REC_SNAME = (0x12, 0x06)
REC_COLROW = (0x13, 0x02)
REC_TEXTTYPE = (0x16, 0x02)
REC_STRING = (0x19, 0x06)
REC_STRANS = (0x1A, 0x01)

GDS_USER_UNIT: float = 1e-3
GDS_DBU_METERS: float = 1e-9
_FIXED_TIMESTAMP_12 = (2026, 12, 25, 0, 0, 0, 2026, 12, 25, 0, 0, 0)


def encode_gds_real8(value: float) -> bytes:
    """Encode a Python float into 8-byte big-endian IBM excess-64 hexadecimal `REAL8`."""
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

    frac = aval / (16.0 ** exp16)  # Normalized in [1/16, 1)
    mant = int(round(frac * float(1 << 56)))
    if mant >= (1 << 56):
        mant >>= 4
        exp16 += 1

    biased_exp = exp16 + 64
    if not (0 <= biased_exp <= 127):
        raise OverflowError(f"GDSII REAL8 exponent out of range for {value!r}")

    return bytes([sign_bit | biased_exp]) + mant.to_bytes(7, byteorder="big")


def decode_gds_real8(raw8: bytes) -> float:
    """Decode 8-byte big-endian IBM excess-64 hexadecimal `REAL8` into a Python float."""
    if len(raw8) != 8:
        raise ValueError(f"GDSII REAL8 requires exactly 8 bytes, got {len(raw8)}")
    if raw8 == b"\x00" * 8:
        return 0.0
    sign = -1.0 if (raw8[0] & 0x80) else 1.0
    exp16 = (raw8[0] & 0x7F) - 64
    mant = int.from_bytes(raw8[1:8], byteorder="big")
    return sign * (mant / float(1 << 56)) * (16.0 ** exp16)


def _pack_record(rec_spec: tuple[int, int], payload: bytes = b"") -> bytes:
    rtype, dtype = rec_spec
    if len(payload) % 2 == 1:
        payload = payload + b"\x00"
    total_len = 4 + len(payload)
    if total_len > 0xFFFF:
        raise ValueError(f"GDSII record payload exceeds 65535-byte limit ({total_len})")
    return struct.pack(">HBB", total_len, rtype, dtype) + payload


def _pack_ascii(text: str) -> bytes:
    raw = text.encode("ascii")
    if len(raw) % 2 == 1:
        raw += b"\x00"
    return raw


def _pack_int2(*vals: int) -> bytes:
    return struct.pack(f">{len(vals)}h", *vals)


def _pack_int4(*vals: int) -> bytes:
    return struct.pack(f">{len(vals)}i", *vals)


def _emit_boundary_rect(
    buf: bytearray,
    layer: int,
    datatype: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> None:
    buf.extend(_pack_record(REC_BOUNDARY))
    buf.extend(_pack_record(REC_LAYER, _pack_int2(layer)))
    buf.extend(_pack_record(REC_DATATYPE, _pack_int2(datatype)))
    buf.extend(
        _pack_record(
            REC_XY,
            _pack_int4(x0, y0, x1, y0, x1, y1, x0, y1, x0, y0),
        )
    )
    buf.extend(_pack_record(REC_ENDEL))


def _emit_sref(buf: bytearray, sname: str, x: int, y: int) -> None:
    buf.extend(_pack_record(REC_SREF))
    buf.extend(_pack_record(REC_SNAME, _pack_ascii(sname)))
    buf.extend(_pack_record(REC_XY, _pack_int4(x, y)))
    buf.extend(_pack_record(REC_ENDEL))


def _emit_text(buf: bytearray, layer: int, texttype: int, x: int, y: int, label: str) -> None:
    buf.extend(_pack_record(REC_TEXT))
    buf.extend(_pack_record(REC_LAYER, _pack_int2(layer)))
    buf.extend(_pack_record(REC_TEXTTYPE, _pack_int2(texttype)))
    buf.extend(_pack_record(REC_XY, _pack_int4(x, y)))
    buf.extend(_pack_record(REC_STRING, _pack_ascii(label)))
    buf.extend(_pack_record(REC_ENDEL))


def write_gdsii_bytes(die_layout: dict[str, Any]) -> bytes:
    """Compile a `die_layout` dict into a standards-compliant binary `.gds` stream."""
    buf = bytearray()
    ts_bytes = _pack_int2(*_FIXED_TIMESTAMP_12)

    # Library header + UNITS (1e-3 user unit, 1e-9 m database unit)
    buf.extend(_pack_record(REC_HEADER, _pack_int2(600)))
    buf.extend(_pack_record(REC_BGNLIB, ts_bytes))
    lib_name = f"SILICON_LAB_{str(die_layout.get('die_id', 'CMOS130')).upper()}"
    buf.extend(_pack_record(REC_LIBNAME, _pack_ascii(lib_name)))
    buf.extend(
        _pack_record(
            REC_UNITS,
            encode_gds_real8(GDS_USER_UNIT) + encode_gds_real8(GDS_DBU_METERS),
        )
    )

    layer_map: dict[str, tuple[int, int]] = {
        k: (int(v[0]), int(v[1]))
        for k, v in die_layout.get("gds_layers", GDS_LAYERS).items()
    }
    for k, v in GDS_LAYERS.items():
        layer_map.setdefault(k, v)

    # 1. Emit hierarchical BGNSTR macro structures for every used standard cell
    cell_macros: dict[str, dict[str, Any]] = die_layout.get("cell_macros", {})
    for cell_name in sorted(cell_macros.keys()):
        macro = cell_macros[cell_name]
        buf.extend(_pack_record(REC_BGNSTR, ts_bytes))
        buf.extend(_pack_record(REC_STRNAME, _pack_ascii(cell_name)))
        polygons: dict[str, list[list[int]]] = macro.get("polygons", {})
        for lname, rects in polygons.items():
            layer_num, dtype_num = layer_map[lname]
            for rect in rects:
                _emit_boundary_rect(
                    buf,
                    layer_num,
                    dtype_num,
                    int(rect[0]),
                    int(rect[1]),
                    int(rect[2]),
                    int(rect[3]),
                )
        for pname, pinfo in macro.get("pins", {}).items():
            m1_layer, m1_dt = layer_map["MET1"]
            _emit_text(buf, m1_layer, m1_dt, int(pinfo["x_nm"]), int(pinfo["y_nm"]), str(pname))
        buf.extend(_pack_record(REC_ENDSTR))

    # 2. Emit top-level die BGNSTR structure
    top_str_name = str(die_layout.get("die_id") or die_layout.get("top_module") or "top_die")
    if top_str_name in cell_macros:
        top_str_name = f"{top_str_name}_top"
    die_w = int(die_layout["die_width_nm"])
    die_h = int(die_layout["die_height_nm"])

    buf.extend(_pack_record(REC_BGNSTR, ts_bytes))
    buf.extend(_pack_record(REC_STRNAME, _pack_ascii(top_str_name)))

    # Die PRBOUNDARY
    pr_layer, pr_dt = layer_map["PRBOUNDARY"]
    _emit_boundary_rect(buf, pr_layer, pr_dt, 0, 0, die_w, die_h)

    # SREF placements for all active standard-cell instances
    for inst in die_layout.get("instances", ()):
        _emit_sref(buf, str(inst["cell"]), int(inst["x"]), int(inst["y"]))

    # SREF placements for 100% of FILL_X1 sites across all standard-cell rows
    site_w = int(die_layout.get("site_width_nm", SITE_WIDTH_NM))
    for span in die_layout.get("filler_spans", ()):
        sx0 = int(span["x"])
        sy0 = int(span["y"])
        n_sites = int(span["sites"])
        for k in range(n_sites):
            _emit_sref(buf, "FILL_X1", sx0 + k * site_w, sy0)

    # Power rails & vertical supply rings
    for rail in die_layout.get("power_rails", ()):
        rlayer, rdt = layer_map[str(rail["layer"])]
        bx = rail["bbox"]
        _emit_boundary_rect(buf, rlayer, rdt, int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3]))
        if int(rail.get("row", -1)) == -1:
            _emit_text(
                buf,
                rlayer,
                rdt,
                (int(bx[0]) + int(bx[2])) // 2,
                (int(bx[1]) + int(bx[3])) // 2,
                str(rail["net"]),
            )

    # Boundary I/O pin pads + TEXT labels
    for pin in die_layout.get("pins", ()):
        player, pdt = layer_map[str(pin["layer"])]
        bx = pin["bbox"]
        _emit_boundary_rect(buf, player, pdt, int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3]))
        _emit_text(buf, player, pdt, int(pin["x"]), int(pin["y"]), str(pin["name"]))

    # Multi-layer routed signal nets (MET2, MET3, VIA1, VIA2)
    m2_l, m2_dt = layer_map["MET2"]
    m3_l, m3_dt = layer_map["MET3"]
    v1_l, v1_dt = layer_map["VIA1"]
    v2_l, v2_dt = layer_map["VIA2"]

    for r_idx, raw_route in enumerate(die_layout.get("routes", ())):
        dec = expand_route_record(raw_route, die_layout, route_index=r_idx)
        for bx in dec["met2_boxes"]:
            _emit_boundary_rect(buf, m2_l, m2_dt, bx[0], bx[1], bx[2], bx[3])
        for bx in dec["met3_boxes"]:
            _emit_boundary_rect(buf, m3_l, m3_dt, bx[0], bx[1], bx[2], bx[3])
        for bx in dec["via1_boxes"]:
            _emit_boundary_rect(buf, v1_l, v1_dt, bx[0], bx[1], bx[2], bx[3])
        for bx in dec["via2_boxes"]:
            _emit_boundary_rect(buf, v2_l, v2_dt, bx[0], bx[1], bx[2], bx[3])

    buf.extend(_pack_record(REC_ENDSTR))
    buf.extend(_pack_record(REC_ENDLIB))
    return bytes(buf)


def parse_gdsii_structures(gds_bytes: bytes) -> dict[str, Any]:
    """Independently parse a binary `.gds` stream into structures, SREFs, boundaries, and texts."""
    if len(gds_bytes) < 16:
        raise ValueError("GDSII byte stream too short (< 16 bytes)")

    offset = 0
    n_bytes = len(gds_bytes)
    record_count = 0
    version: int | None = None
    libname: str = ""
    user_unit: float = 0.0
    dbu_meters: float = 0.0
    saw_endlib = False

    structures: dict[str, dict[str, Any]] = {}
    cur_str: dict[str, Any] | None = None
    cur_el: dict[str, Any] | None = None

    while offset < n_bytes:
        if offset + 4 > n_bytes:
            raise ValueError(f"Truncated GDSII record header at byte {offset}")
        rec_len, rtype, dtype = struct.unpack_from(">HBB", gds_bytes, offset)
        if rec_len < 4 or rec_len % 2 != 0:
            raise ValueError(f"Invalid GDSII record length {rec_len} at byte {offset}")
        if offset + rec_len > n_bytes:
            raise ValueError(f"Truncated GDSII record payload at byte {offset} (len={rec_len})")
        payload = gds_bytes[offset + 4 : offset + rec_len]
        offset += rec_len
        record_count += 1

        if rtype == 0x00:  # HEADER
            (version,) = struct.unpack(">h", payload[:2])
        elif rtype == 0x02:  # LIBNAME
            libname = payload.rstrip(b"\x00").decode("ascii")
        elif rtype == 0x03:  # UNITS
            if len(payload) != 16:
                raise ValueError(f"GDSII UNITS record must be 16 bytes, got {len(payload)}")
            user_unit = decode_gds_real8(payload[:8])
            dbu_meters = decode_gds_real8(payload[8:16])
        elif rtype == 0x05:  # BGNSTR
            if cur_str is not None or cur_el is not None:
                raise ValueError("Nested or unclosed BGNSTR in GDSII stream")
            cur_str = {"name": "", "boundaries": [], "srefs": [], "texts": []}
        elif rtype == 0x06:  # STRNAME
            if cur_str is None or cur_el is not None or cur_str["name"] or cur_str["boundaries"] or cur_str["srefs"] or cur_str["texts"]:
                raise ValueError("Out-of-order or duplicate STRNAME in GDSII stream")
            sname = payload.rstrip(b"\x00").decode("ascii")
            if not sname or sname in structures:
                raise ValueError(f"Empty or duplicate STRNAME {sname!r} in GDSII stream")
            cur_str["name"] = sname
            structures[sname] = cur_str
        elif rtype == 0x07:  # ENDSTR
            if cur_str is None or cur_el is not None or not cur_str["name"]:
                raise ValueError("Orphaned or unnamed ENDSTR in GDSII stream")
            cur_str = None
        elif rtype == 0x08:  # BOUNDARY
            if cur_str is None or not cur_str["name"] or cur_el is not None:
                raise ValueError("BOUNDARY encountered before STRNAME or inside unclosed element")
            cur_el = {"kind": "boundary", "stage": 0, "layer": 0, "datatype": 0, "xy": []}
        elif rtype == 0x0A:  # SREF
            if cur_str is None or not cur_str["name"] or cur_el is not None:
                raise ValueError("SREF encountered before STRNAME or inside unclosed element")
            cur_el = {"kind": "sref", "stage": 0, "sname": "", "xy": []}
        elif rtype == 0x0C:  # TEXT
            if cur_str is None or not cur_str["name"] or cur_el is not None:
                raise ValueError("TEXT encountered before STRNAME or inside unclosed element")
            cur_el = {"kind": "text", "stage": 0, "layer": 0, "texttype": 0, "xy": [], "string": ""}
        elif rtype == 0x0D and cur_el is not None:  # LAYER
            if cur_el["kind"] not in ("boundary", "text") or cur_el["stage"] >= 3:
                raise ValueError("Out-of-order or duplicate GDSII LAYER record")
            (cur_el["layer"],) = struct.unpack(">h", payload[:2])
            cur_el["stage"] = 3
        elif rtype == 0x0E and cur_el is not None:  # DATATYPE
            if cur_el["kind"] != "boundary" or cur_el["stage"] != 3:
                raise ValueError("Out-of-order or duplicate GDSII DATATYPE record")
            (cur_el["datatype"],) = struct.unpack(">h", payload[:2])
            cur_el["stage"] = 4
        elif rtype == 0x16 and cur_el is not None:  # TEXTTYPE
            if cur_el["kind"] != "text" or cur_el["stage"] != 3:
                raise ValueError("Out-of-order or duplicate GDSII TEXTTYPE record")
            (cur_el["texttype"],) = struct.unpack(">h", payload[:2])
            cur_el["stage"] = 4
        elif rtype == 0x12 and cur_el is not None:  # SNAME
            if cur_el["kind"] != "sref" or cur_el["stage"] >= 3:
                raise ValueError("Out-of-order or duplicate GDSII SNAME record")
            cur_el["sname"] = payload.rstrip(b"\x00").decode("ascii")
            cur_el["stage"] = 3
        elif rtype == 0x19 and cur_el is not None:  # STRING
            if cur_el["kind"] != "text" or cur_el["stage"] != 8:
                raise ValueError("Out-of-order or duplicate GDSII STRING record")
            cur_el["string"] = payload.rstrip(b"\x00").decode("ascii")
            cur_el["stage"] = 9
        elif rtype == 0x10 and cur_el is not None:  # XY
            exp_xy_ok = (
                (cur_el["kind"] == "boundary" and cur_el["stage"] == 4)
                or (cur_el["kind"] == "sref" and cur_el["stage"] == 3)
                or (cur_el["kind"] == "text" and cur_el["stage"] in (4, 5))
            )
            if not exp_xy_ok:
                raise ValueError(f"Out-of-order GDSII XY record in {cur_el['kind'].upper()}")
            if len(payload) % 8 != 0:
                raise ValueError(f"GDSII XY payload length {len(payload)} is not a multiple of 8")
            n_ints = len(payload) // 4
            ints = struct.unpack(f">{n_ints}i", payload)
            cur_el["xy"] = [(ints[i], ints[i + 1]) for i in range(0, n_ints, 2)]
            cur_el["stage"] = 8 if cur_el["kind"] == "text" else 5
        elif rtype == 0x11:  # ENDEL
            if cur_str is not None and cur_el is not None:
                kind = cur_el["kind"]
                xy = cur_el["xy"]
                if kind == "boundary":
                    xs = [pt[0] for pt in xy]
                    ys = [pt[1] for pt in xy]
                    cur_str["boundaries"].append(
                        {
                            "layer": cur_el["layer"],
                            "datatype": cur_el["datatype"],
                            "xy_count": len(xy),
                            "closed": len(xy) >= 4 and xy[0] == xy[-1],
                            "bbox": [min(xs), min(ys), max(xs), max(ys)] if xs else [0, 0, 0, 0],
                        }
                    )
                elif kind == "sref":
                    pt = xy[0] if xy else (0, 0)
                    cur_str["srefs"].append({"sname": cur_el["sname"], "x": pt[0], "y": pt[1]})
                elif kind == "text":
                    pt = xy[0] if xy else (0, 0)
                    cur_str["texts"].append(
                        {
                            "layer": cur_el["layer"],
                            "texttype": cur_el["texttype"],
                            "x": pt[0],
                            "y": pt[1],
                            "string": cur_el["string"],
                        }
                    )
            cur_el = None
        elif rtype == 0x04:  # ENDLIB
            saw_endlib = True
            break

    if not saw_endlib or offset != n_bytes:
        raise ValueError("GDSII stream missing terminal ENDLIB or contains trailing garbage bytes")

    referenced = {sr["sname"] for st in structures.values() for sr in st["srefs"]}
    top_structures = sorted(name for name in structures if name not in referenced)

    return {
        "version": version,
        "libname": libname,
        "user_unit": user_unit,
        "dbu_meters": dbu_meters,
        "byte_size": n_bytes,
        "record_count": record_count,
        "structure_names": sorted(structures.keys()),
        "top_structures": top_structures,
        "structures": structures,
    }


def read_gdsii_summary(gds_bytes: bytes) -> dict[str, Any]:
    """Parse binary `.gds` bytes and return a compact wafer stream summary."""
    parsed = parse_gdsii_structures(gds_bytes)
    structures = parsed["structures"]
    layer_hist: dict[str, int] = {}
    total_boundaries = 0
    total_srefs = 0
    total_texts = 0

    for st in structures.values():
        total_boundaries += len(st["boundaries"])
        total_srefs += len(st["srefs"])
        total_texts += len(st["texts"])
        for b in st["boundaries"]:
            key = f"{b['layer']}:{b['datatype']}"
            layer_hist[key] = layer_hist.get(key, 0) + 1

    return {
        "version": parsed["version"],
        "libname": parsed["libname"],
        "user_unit": parsed["user_unit"],
        "dbu_meters": parsed["dbu_meters"],
        "byte_size": parsed["byte_size"],
        "record_count": parsed["record_count"],
        "structure_count": len(structures),
        "structure_names": parsed["structure_names"],
        "top_structures": parsed["top_structures"],
        "total_boundaries": total_boundaries,
        "total_srefs": total_srefs,
        "total_texts": total_texts,
        "layer_histogram": dict(sorted(layer_hist.items())),
    }
