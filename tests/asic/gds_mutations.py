"""Mutate one known IR layout feature while preserving valid GDSII records."""

from asic.gdsii import _emit_boundary_rect


def _replace_boundary(raw: bytes, layer: int, datatype: int, before: tuple[int, ...], after: tuple[int, ...]) -> bytes:
    def record(box: tuple[int, ...]) -> bytes:
        buf = bytearray()
        if box:
            _emit_boundary_rect(buf, layer, datatype, *box)
        return bytes(buf)

    target = record(before)
    if raw.count(target) != 1:
        raise AssertionError(f"Expected one boundary at {layer}/{datatype} {before}")
    return raw.replace(target, record(after), 1)


def ir_cut_via1(raw: bytes) -> bytes:
    return _replace_boundary(raw, 68, 44, (6180, 7100, 6260, 7180), ())


def ir_unlanded_via2(raw: bytes) -> bytes:
    return _replace_boundary(raw, 69, 44, (8080, 27160, 8160, 27240), (8030, 27160, 8080, 27240))


def ir_overlapping_via2(raw: bytes) -> bytes:
    raw = _replace_boundary(raw, 69, 44, (39880, 24840, 39960, 24920), (39880, 24840, 39960, 24980))
    return _replace_boundary(raw, 69, 44, (39880, 25020, 39960, 25100), (39880, 24960, 39960, 25100))


def ir_outside_die(raw: bytes) -> bytes:
    return _replace_boundary(raw, 69, 20, (51120, 15160, 52160, 15440), (51120, 15160, 52241, 15440))
