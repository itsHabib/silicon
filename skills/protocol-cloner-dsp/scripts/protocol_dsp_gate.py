#!/usr/bin/env python3
"""Standalone Streaming RF/IR Protocol, CORDIC/CIC DSP & 38 kHz Cloner Pulse Gate.

Works 100% standalone using only the Python standard library—even when copied outside
the repository into `$HOME/.claude/skills/` or `$HOME/.codex/skills/`. Audits streaming DSP and
hardware-cloner SystemVerilog for implicit `*`/`/`/`%` multipliers and missing glitch/CRC
integrity guards, and stress-tests microsecond / Pronto Hex pulse captures against the
68-pair (136-pulse) ring-buffer limit and `±15%` coin-cell RC drift + `-120 µs` sunlight
TSOP mark shrinkage. Exits 0 when clean and exits 2 on any violation.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import re
from typing import Any, NoReturn

MAX_CLONE_PULSES: int = 136  # 68 (mark, space) hardware ring-buffer pairs
MIN_PULSE_FLOOR_US: float = 128.0
MIN_SURVIVING_PULSE_US: float = 50.0  # < 2 cycles of 38 kHz carrier extinguishes TSOP envelope
MAX_ACTIVE_PULSE_US: float = 19_200.0  # > 19.2 ms (SAT_TICKS=1200 * 16 us) active mark/space indicates timer saturation
MAX_TAIL_GAP_US: float = 250_000.0
DRIFT_RECOVERY_FLOOR: float = 0.80


def _preprocess_sv_conditionals_dsp(
    cleaned: str,
    initial_defines: dict[str, str | None] | None = None,
) -> str:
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
    if stack or bad_pp:
        segments.append("\nendmodule\n")
    return "".join(segments)


def strip_sv_non_code(
    sv_text: str,
    initial_defines: dict[str, str | None] | None = None,
) -> str:
    """Strip comments, strings, timescale lines, `@*`/`@(*)`, `(* attr *)`, `.*` ports, and canonicalize escaped IDs."""
    out: list[str] = []
    esc_map: dict[str, str] = {}
    n = len(sv_text)
    i = 0
    while i < n:
        ch = sv_text[i]
        nxt = sv_text[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and sv_text[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and nxt == "*":
            out.extend((" ", " "))
            i += 2
            while i < n:
                if sv_text[i] == "*" and i + 1 < n and sv_text[i + 1] == "/":
                    out.extend((" ", " "))
                    i += 2
                    break
                out.append("\n" if sv_text[i] == "\n" else " ")
                i += 1
        elif ch == '"':
            out.append(" ")
            i += 1
            while i < n:
                if sv_text[i] == "\\" and i + 1 < n:
                    out.extend((" ", " "))
                    i += 2
                    continue
                if sv_text[i] == '"':
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if sv_text[i] == "\n" else " ")
                i += 1
        elif ch == "\\" and i + 1 < n and not sv_text[i + 1].isspace():
            j = i + 1
            while j < n and not sv_text[j].isspace():
                j += 1
            raw_esc = sv_text[i:j]
            if re.fullmatch(r"\\\$[A-Za-z0-9_$]+", raw_esc):
                out.append(raw_esc[1:])
            elif (
                re.fullmatch(r"\\[A-Za-z_][A-Za-z0-9_]*", raw_esc)
                and raw_esc[1:] not in _RESERVED_MOD_NAMES
            ):
                out.append(raw_esc[1:])
            elif re.match(
                r"^\\(?:\$_?(?:mul|div|mod|pow|macc)\w*|SB_MAC16|DSP48[A-Z0-9_]*|MULT18X18[A-Z0-9_]*)",
                raw_esc,
                flags=re.I,
            ):
                m_hd_esc = re.match(r"^\\(\$?[A-Za-z0-9_]+)", raw_esc)
                out.append(m_hd_esc.group(1) if m_hd_esc else raw_esc[1:])
            else:
                out.append(esc_map.setdefault(raw_esc, f"__sv_esc_{len(esc_map)}__"))
            i = j
        else:
            out.append(ch)
            i += 1

    cleaned = "".join(out)
    cleaned = re.sub(r"(?m)^([ \t]*)`timescale\b[^\n]*", r"\1", cleaned)
    cleaned = re.sub(
        r"@\s*\(\s*\*\s*\)",
        lambda m: "@(__sv_wild_star__)" + ("\n" * m.group(0).count("\n")),
        cleaned,
    )
    cleaned = re.sub(r"@(\s*)\*", r"@\1(__sv_wild_star__)", cleaned)
    cleaned = re.sub(
        r"\(\*[\s\S]*?\*\)",
        lambda m: "".join("\n" if c == "\n" else " " for c in m.group(0)),
        cleaned,
    )
    cleaned = re.sub(r"::\s*\*", lambda m: m.group(0).replace("*", " "), cleaned)
    cleaned = re.sub(r"([,(]\s*)\.\*(\s*(?=[,)]))", lambda m: m.group(0).replace(".*", "  "), cleaned)
    return _preprocess_sv_conditionals_dsp(cleaned, initial_defines=initial_defines)


_RESERVED_MOD_NAMES: frozenset[str] = frozenset(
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


def _has_valid_module_pairing(cleaned_sv: str) -> bool:
    depth = 0
    mod_count = 0
    last_mod_end = 0
    for m in re.finditer(r"\b(module|endmodule)\b", cleaned_sv):
        kw = m.group(1)
        if kw == "module":
            if depth != 0:
                return False
            tail = cleaned_sv[m.end() :]
            m_nm = re.match(r"^\s+(?:(?:automatic|static)\s+)?([A-Za-z_][A-Za-z0-9_]*)\b", tail)
            if not m_nm or m_nm.group(1) in _RESERVED_MOD_NAMES:
                return False
            depth = 1
            mod_count += 1
            last_mod_end = m.end() + m_nm.end()
        else:
            if depth != 1:
                return False
            if ";" not in cleaned_sv[last_mod_end : m.start()]:
                return False
            depth = 0
    return depth == 0 and mod_count >= 1


def audit_streaming_dsp_sv(
    sv_text: str,
    *,
    require_guards: bool = False,
    _initial_defines: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    """Audit streaming DSP / protocol cloner RTL for multipliers and optional glitch/integrity guards."""
    if _initial_defines is None and "`" in sv_text:
        syn_r = audit_streaming_dsp_sv(
            sv_text,
            require_guards=require_guards,
            _initial_defines={"SYNTHESIS": "1", "YOSYS": "1"},
        )
        sim_r = audit_streaming_dsp_sv(
            sv_text,
            require_guards=require_guards,
            _initial_defines={},
        )
        return {
            "dsp_operator_count": max(int(syn_r["dsp_operator_count"]), int(sim_r["dsp_operator_count"])),
            "has_glitch_filter": bool(syn_r["has_glitch_filter"]) and bool(sim_r["has_glitch_filter"]),
            "has_integrity_guard": bool(syn_r["has_integrity_guard"]) and bool(sim_r["has_integrity_guard"]),
            "violations": list(dict.fromkeys([*syn_r["violations"], *sim_r["violations"]])),
        }
    cleaned = strip_sv_non_code(sv_text, initial_defines=_initial_defines)
    violations: list[str] = []

    if not _has_valid_module_pairing(cleaned):
        violations.append("STRUCTURAL_RTL_SYNTAX_DEFECT:missing_or_unclosed_module")

    dsp_hits: list[dict[str, Any]] = []
    hard_dsp_re = re.compile(
        r"(?:\$_?(?:mul|div|mod|pow|macc)\w*|\b(?:SB_MAC16|DSP48[A-Z0-9_]*|MULT18X18[A-Z0-9_]*)\b)",
        flags=re.I,
    )
    for lineno, line in enumerate(cleaned.split("\n"), start=1):
        for m_op in re.finditer(r"\*\*|[*/%]", line):
            op = m_op.group(0)
            dsp_hits.append({"line": lineno, "op": op})
            violations.append(f"MULTIPLIER_IN_STREAMING_DSP:line={lineno}:op={op}")
        for m_cell in hard_dsp_re.finditer(line):
            cell_tok = m_cell.group(0)
            dsp_hits.append({"line": lineno, "op": cell_tok})
            violations.append(f"MULTIPLIER_IN_STREAMING_DSP:line={lineno}:hard_dsp_cell={cell_tok}")

    # Harvest declared multi-bit vectors/ports (width >= 2 bits, and >= 4 bits for CRC shift registers)
    multibit_sigs: set[str] = set()
    crc_wide_sigs: set[str] = set()
    sig_vec_ranges: dict[str, tuple[int, int]] = {}
    for m_vdecl in re.finditer(
        r"\b(?:input|output|inout|wire|uwire|tri|reg|logic|var)\b"
        r"(?:\s+(?:wire|reg|logic|signed|unsigned))*"
        r"\s*\[\s*(\d+|[A-Za-z_][A-Za-z0-9_]*\s*-\s*1)\s*:\s*(\d+)\s*\]\s*([^;()]+)",
        cleaned,
    ):
        msb_tok, lsb_tok = m_vdecl.group(1).strip(), m_vdecl.group(2).strip()
        names_blob = re.split(r"\b(?:input|output|inout)\b", m_vdecl.group(3), maxsplit=1)[0]
        width_est = 8
        exact_rng: tuple[int, int] | None = None
        if msb_tok.isdigit() and lsb_tok.isdigit():
            msb_i, lsb_i = int(msb_tok), int(lsb_tok)
            width_est = abs(msb_i - lsb_i) + 1
            exact_rng = (msb_i, lsb_i)
        if width_est >= 2:
            for nm_v in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", re.sub(r"\[[^\]]*\]|=[^,;]*", " ", names_blob)):
                if nm_v not in _RESERVED_MOD_NAMES:
                    multibit_sigs.add(nm_v)
                    if exact_rng is not None and abs(exact_rng[0] - exact_rng[1]) <= 128:
                        sig_vec_ranges[nm_v] = exact_rng
                    if width_est >= 4:
                        crc_wide_sigs.add(nm_v)

    def _split_top_commas_p(txt_s: str) -> list[str]:
        parts_p: list[str] = []
        pd_p = bd_p = cd_p = 0
        st_p = 0
        for ix_p, ch_p in enumerate(txt_s):
            if ch_p == "(":
                pd_p += 1
            elif ch_p == ")":
                pd_p = max(0, pd_p - 1)
            elif ch_p == "[":
                bd_p += 1
            elif ch_p == "]":
                bd_p = max(0, bd_p - 1)
            elif ch_p == "{":
                cd_p += 1
            elif ch_p == "}":
                cd_p = max(0, cd_p - 1)
            elif ch_p == "," and pd_p == 0 and bd_p == 0 and cd_p == 0:
                parts_p.append(txt_s[st_p:ix_p])
                st_p = ix_p + 1
        parts_p.append(txt_s[st_p:])
        return parts_p

    def _extract_ids(txt_s: str) -> set[str]:
        no_lit = re.sub(r"\b\d*\s*'[sS]?[bBoOdDhH]\s*[0-9a-fA-FxXzZ_]+", " ", txt_s)
        return {
            t
            for t in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", no_lit)
            if t not in _RESERVED_MOD_NAMES and not t[0].isdigit()
        }

    def _skip_parens_p(txt_s: str, open_i: int) -> int:
        dep_p = 0
        idx_p = open_i
        n_p = len(txt_s)
        while idx_p < n_p:
            if txt_s[idx_p] == "(":
                dep_p += 1
            elif txt_s[idx_p] == ")":
                dep_p -= 1
                if dep_p <= 0:
                    return idx_p + 1
            idx_p += 1
        return n_p

    # Extract ANSI module headers from `cleaned` BEFORE stripping body `parameter`/`localparam` statements
    # (otherwise `#(parameter N = 68) (input ..., output ...);` would get eaten up to `);`!).
    out_ports_set: set[str] = set()
    in_ports_hdr_set: set[str] = set()
    mod_hdr_re = re.compile(
        r"\bmodule\s+(?:(?:automatic|static)\s+)?[A-Za-z_][A-Za-z0-9_]*\s*"
        r"(?:import\s+[^;]+;\s*)*(?:#\s*\([^;]*?\)\s*)?\(([^;]*?)\)\s*;",
        flags=re.S,
    )
    for m_mhdr in mod_hdr_re.finditer(cleaned):
        cur_pdir = ""
        for p_item in _split_top_commas_p(m_mhdr.group(1)):
            lhs_p = p_item.split("=", 1)[0]
            m_pdir = re.search(r"\b(input|output|inout)\b", lhs_p)
            if m_pdir:
                cur_pdir = m_pdir.group(1)
            if cur_pdir in ("output", "inout"):
                ids_p = [
                    t
                    for t in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", re.sub(r"\[[^\]]*\]", " ", lhs_p))
                    if t not in _RESERVED_MOD_NAMES
                ]
                if ids_p:
                    out_ports_set.add(ids_p[-1])
            if cur_pdir in ("input", "inout"):
                ids_in_p = [
                    t
                    for t in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", re.sub(r"\[[^\]]*\]", " ", lhs_p))
                    if t not in _RESERVED_MOD_NAMES
                ]
                if ids_in_p:
                    in_ports_hdr_set.add(ids_in_p[-1])

    body_no_hdr = mod_hdr_re.sub(lambda m: "".join("\n" if c == "\n" else " " for c in m.group(0)), cleaned)
    # Strip body parameter/localparam declarations so unused constants (`localparam CRC_NONE = 0;`) cannot spoof guards
    guard_body = re.sub(
        r"\b(?:parameter|localparam)\b[^;]*;",
        lambda m: "".join("\n" if c == "\n" else " " for c in m.group(0)),
        body_no_hdr,
        flags=re.S,
    )

    for m_op_decl in re.finditer(
        r"\b(?:output|inout)\b([^;]+);",
        guard_body,
        flags=re.S,
    ):
        for chunk_o in _split_top_commas_p(m_op_decl.group(1)):
            lhs_o = chunk_o.split("=", 1)[0]
            ids_o = [
                t
                for t in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", re.sub(r"\[[^\]]*\]", " ", lhs_o))
                if t not in _RESERVED_MOD_NAMES
            ]
            if ids_o:
                out_ports_set.add(ids_o[-1])

    rev_dep_graph: dict[str, set[str]] = {}
    rhs_target_spans: list[tuple[int, int, set[str]]] = []
    cond_target_spans: list[tuple[int, int, set[str]]] = []

    raw_dep_edges: list[tuple[str, str, str]] = []

    def _add_dep_edge(dst_s: str, srcs_s: set[str], expr_ctx: str = "") -> None:
        if dst_s and dst_s not in _RESERVED_MOD_NAMES:
            for s_dep in srcs_s:
                if s_dep != dst_s:
                    raw_dep_edges.append((dst_s, s_dep, expr_ctx))

    # 1) Continuous `assign` and wire/port declaration initializers
    for m_ca_p in re.finditer(
        r"\b(?:assign|wire|uwire|tri|logic|reg|output|inout)\b([^;]*);",
        guard_body,
        flags=re.S,
    ):
        stmt_ca = m_ca_p.group(1)
        stmt_base = m_ca_p.start(1)
        cur_off = 0
        for d_ca in _split_top_commas_p(stmt_ca):
            d_off = stmt_base + cur_off
            cur_off += len(d_ca) + 1
            if "=" not in d_ca or "<=" in d_ca or "==" in d_ca.split("=", 1)[0]:
                continue
            eq_rel = d_ca.index("=")
            lhs_ca = d_ca[:eq_rel]
            rhs_ca = d_ca[eq_rel + 1 :]
            lhs_tgts = {
                t
                for t in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", re.sub(r"\[[^\]]*\]", " ", lhs_ca))
                if t not in _RESERVED_MOD_NAMES
            }
            if lhs_tgts:
                target_id = sorted(lhs_tgts)[-1] if len(lhs_tgts) == 1 else next(
                    (
                        t
                        for t in reversed(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", re.sub(r"\[[^\]]*\]", " ", lhs_ca)))
                        if t not in _RESERVED_MOD_NAMES
                    ),
                    "",
                )
                use_tgts = {target_id} if re.search(r"\b(?:wire|uwire|tri|logic|reg|output|inout)\b", m_ca_p.group(0).split(stmt_ca, 1)[0]) and "{" not in lhs_ca else lhs_tgts
                rhs_ids = _extract_ids(rhs_ca)
                for l_id in use_tgts:
                    _add_dep_edge(l_id, rhs_ids, rhs_ca)
                rhs_target_spans.append((d_off + eq_rel + 1, d_off + len(d_ca), set(use_tgts)))

    # 2) Procedural statement walker tracking exact `(span_start, span_end, targets)` for `if`/`case` & assignments
    def _walk_proc_deps(txt_s: str, pos_s: int, cond_sigs: frozenset[str], depth_s: int = 0) -> tuple[int, set[str]]:
        n_s = len(txt_s)
        idx_s = pos_s
        while idx_s < n_s and txt_s[idx_s].isspace():
            idx_s += 1
        if idx_s >= n_s or depth_s > 128:
            return n_s, set()
        if txt_s[idx_s] == "@":
            k_s = idx_s + 1
            while k_s < n_s and txt_s[k_s].isspace():
                k_s += 1
            if k_s < n_s and txt_s[k_s] == "(":
                idx_s = _skip_parens_p(txt_s, k_s)
            elif k_s < n_s and txt_s[k_s] == "*":
                idx_s = k_s + 1
            else:
                m_ev_id = re.match(r"^[A-Za-z_][A-Za-z0-9_]*", txt_s[k_s:])
                idx_s = (k_s + m_ev_id.end()) if m_ev_id else k_s
            while idx_s < n_s and txt_s[idx_s].isspace():
                idx_s += 1
        for mod_kw in ("unique0", "unique", "priority"):
            if txt_s.startswith(mod_kw, idx_s) and (
                idx_s + len(mod_kw) >= n_s or not (txt_s[idx_s + len(mod_kw)].isalnum() or txt_s[idx_s + len(mod_kw)] == "_")
            ):
                idx_s += len(mod_kw)
                while idx_s < n_s and txt_s[idx_s].isspace():
                    idx_s += 1
        if idx_s >= n_s:
            return n_s, set()
        if txt_s[idx_s] == ";":
            return idx_s + 1, set()
        m_bg = re.match(r"^begin\b(?:\s*:\s*[A-Za-z_][A-Za-z0-9_]*)?", txt_s[idx_s:])
        if m_bg:
            idx_s += m_bg.end()
            assigned_blk: set[str] = set()
            while idx_s < n_s:
                while idx_s < n_s and txt_s[idx_s].isspace():
                    idx_s += 1
                m_en = re.match(r"^end\b(?:\s*:\s*[A-Za-z_][A-Za-z0-9_]*)?", txt_s[idx_s:])
                if m_en:
                    return idx_s + m_en.end(), assigned_blk
                nxt_s, ch_asg = _walk_proc_deps(txt_s, idx_s, cond_sigs, depth_s + 1)
                assigned_blk |= ch_asg
                idx_s = nxt_s if nxt_s > idx_s else (idx_s + 1)
            return n_s, assigned_blk
        m_if_p = re.match(r"^if\b\s*\(", txt_s[idx_s:])
        if m_if_p:
            p_op = txt_s.find("(", idx_s)
            p_ed = _skip_parens_p(txt_s, p_op)
            cond_str = txt_s[p_op + 1 : max(p_op + 1, p_ed - 1)]
            end_t, asg_t = _walk_proc_deps(txt_s, p_ed, cond_sigs, depth_s + 1)
            asg_all = set(asg_t)
            j_e = end_t
            while j_e < n_s and txt_s[j_e].isspace():
                j_e += 1
            m_el = re.match(r"^else\b", txt_s[j_e:])
            if m_el:
                end_t, asg_e = _walk_proc_deps(txt_s, j_e + m_el.end(), cond_sigs, depth_s + 1)
                asg_all |= asg_e
            cond_ids = _extract_ids(cond_str)
            for tgt_if in asg_all:
                _add_dep_edge(tgt_if, cond_ids, cond_str)
            cond_target_spans.append((p_op + 1, max(p_op + 1, p_ed - 1), asg_all))
            return end_t, asg_all
        m_cs_p = re.match(r"^(?:case|casez|casex)\b\s*\(", txt_s[idx_s:])
        if m_cs_p:
            p_op = txt_s.find("(", idx_s)
            p_ed = _skip_parens_p(txt_s, p_op)
            c_expr = txt_s[p_op + 1 : max(p_op + 1, p_ed - 1)]
            next_c = cond_sigs | frozenset(_extract_ids(c_expr))
            c_dep = 1
            body_cs_end = n_s
            end_cs = n_s
            for m_ce in re.finditer(r"\b(case|casez|casex|endcase)\b", txt_s[p_ed:]):
                if m_ce.group(1) == "endcase":
                    c_dep -= 1
                    if c_dep == 0:
                        body_cs_end = p_ed + m_ce.start()
                        end_cs = p_ed + m_ce.end()
                        break
                else:
                    c_dep += 1
            body_cs = txt_s[p_ed:body_cs_end]
            asg_cs: set[str] = set()
            for m_as in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*(?:\s*\[[^\]]*\])*)\s*(?:<=|(?<![=!<>])=(?!=))\s*([^;]+);", body_cs):
                lhs_id = m_as.group(1).split("[", 1)[0].strip()
                _add_dep_edge(lhs_id, _extract_ids(m_as.group(2)), m_as.group(2))
                _add_dep_edge(lhs_id, set(next_c), "")
                asg_cs.add(lhs_id)
                rhs_target_spans.append((p_ed + m_as.start(2), p_ed + m_as.end(2), {lhs_id}))
            cond_target_spans.append((p_op + 1, max(p_op + 1, p_ed - 1), asg_cs))
            return end_cs, asg_cs
        m_lp_p = re.match(r"^(?:for|foreach|while|repeat)\b\s*\(", txt_s[idx_s:])
        if m_lp_p:
            p_op = txt_s.find("(", idx_s)
            p_ed = _skip_parens_p(txt_s, p_op)
            return _walk_proc_deps(txt_s, p_ed, cond_sigs, depth_s + 1)
        semi_i = txt_s.find(";", idx_s)
        end_lf = (semi_i + 1) if semi_i >= 0 else n_s
        leaf_s = txt_s[idx_s : max(idx_s, semi_i if semi_i >= 0 else n_s)]
        asg_lf: set[str] = set()
        m_as_lf = re.match(r"^(\s*([A-Za-z_][A-Za-z0-9_]*(?:\s*\[[^\]]*\])*)\s*(?:<=|(?<![=!<>])=(?!=))\s*)([\s\S]+)$", leaf_s)
        if m_as_lf:
            lhs_id = m_as_lf.group(2).split("[", 1)[0].strip()
            idx_ids = _extract_ids(m_as_lf.group(2)[len(lhs_id) :])
            _add_dep_edge(lhs_id, _extract_ids(m_as_lf.group(3)), m_as_lf.group(3))
            _add_dep_edge(lhs_id, idx_ids | set(cond_sigs), "")
            asg_lf.add(lhs_id)
            rhs_target_spans.append((idx_s + m_as_lf.start(3), idx_s + m_as_lf.end(3), {lhs_id}))
        return end_lf, asg_lf

    for m_alw in re.finditer(r"\b(?:always_comb|always_ff|always)\b", guard_body):
        _walk_proc_deps(guard_body, m_alw.end(), frozenset(), 0)

    def _bool_skeleton_is_sensitive(s_with_tgt: str) -> bool:
        import ast as _bool_ast

        if "__G_TARGET__" not in s_with_tgt:
            return False
        if re.search(
            r"(?:^|[(\s?:])(?:[1-9]\d*(?:\s*'[sS]?[bBoOdDhH]\s*[0-9a-fA-F_]+)?|\d+\s*'[sS]?[bBoOdDhH]\s*0*[1-9a-fA-F][0-9a-fA-F_]*|'1|~\s*0)\s*(?:\|\||\|(?!\|))"
            r"|(?:\|\||\|(?!\|))\s*(?:[1-9]\d*(?:\s*'[sS]?[bBoOdDhH]\s*[0-9a-fA-F_]+)?|\d+\s*'[sS]?[bBoOdDhH]\s*0*[1-9a-fA-F][0-9a-fA-F_]*|'1|~\s*0)(?=$|[)\s?:;])"
            r"|(?:^|[(\s?:])(?:0|\d+\s*'[sS]?[bBoOdDhH]\s*0+|'0)\s*(?:&&|&(?!&))"
            r"|(?:&&|&(?!&))\s*(?:0|\d+\s*'[sS]?[bBoOdDhH]\s*0+|'0)(?=$|[)\s?:;])",
            s_with_tgt,
        ):
            return False

        norm_b = re.sub(r"\[[^\[\]]*\]", lambda m_b: "_" + re.sub(r"\W+", "_", m_b.group(0)) + "_", s_with_tgt)
        while "{" in norm_b and "}" in norm_b:
            nxt_nb = re.sub(r"\{[^{}]*\}", lambda m_c: "__CAT_" + re.sub(r"\W+", "_", m_c.group(0)) + "__", norm_b)
            if nxt_nb == norm_b:
                break
            norm_b = nxt_nb

        def _lit_to_py_bool(m_l: re.Match[str]) -> str:
            digs = re.sub(r"[0_]", "", m_l.group(3))
            return " True " if digs else " False "

        norm_b = re.sub(r"(\d+)?\s*'[sS]?([bBoOdDhH])\s*([0-9a-fA-F_xXzZ?]+)", _lit_to_py_bool, norm_b)
        norm_b = re.sub(r"(?<!\w)'1\b", " True ", norm_b)
        norm_b = re.sub(r"(?<!\w)'0\b", " False ", norm_b)
        norm_b = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*==\s*\1\b", " True ", norm_b)
        norm_b = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*!=\s*\1\b", " False ", norm_b)

        atom_vars: list[str] = []

        def _alloc_atom(_m_a: re.Match[str]) -> str:
            txt_a = _m_a.group(0)
            if "__G_TARGET__" in txt_a:
                return txt_a
            v_nm = f"__BV_{len(atom_vars)}__"
            atom_vars.append(v_nm)
            return f" {v_nm} "

        norm_b = re.sub(
            r"[A-Za-z0-9_]+\s*(?:===|!==|==|!=|<=|>=|<|>)\s*[A-Za-z0-9_]+",
            _alloc_atom,
            norm_b,
        )
        norm_b = re.sub(
            r"\b(\d+)\b",
            lambda m_d: " True " if int(m_d.group(1)) != 0 else " False ",
            norm_b,
        )

        def _conv_tern(expr_t: str, depth_t: int = 0) -> str:
            if "?" not in expr_t or depth_t > 16:
                return expr_t
            dp = 0
            q_idx = -1
            c_idx = -1
            q_nest = 0
            for ix_t, ch_t in enumerate(expr_t):
                if ch_t == "(":
                    dp += 1
                elif ch_t == ")":
                    dp = max(0, dp - 1)
                elif dp == 0:
                    if ch_t == "?":
                        if q_idx < 0:
                            q_idx = ix_t
                        else:
                            q_nest += 1
                    elif ch_t == ":" and q_idx >= 0:
                        if q_nest > 0:
                            q_nest -= 1
                        else:
                            c_idx = ix_t
                            break
            if q_idx >= 0 and c_idx > q_idx:
                c_p = _conv_tern(expr_t[:q_idx], depth_t + 1)
                t_p = _conv_tern(expr_t[q_idx + 1 : c_idx], depth_t + 1)
                f_p = _conv_tern(expr_t[c_idx + 1 :], depth_t + 1)
                return f"(({t_p}) if ({c_p}) else ({f_p}))"
            return expr_t

        for _ in range(8):
            if "?" not in norm_b:
                break
            nxt_t = re.sub(r"\(([^()]*\?[^()]*:[^()]*)\)", lambda m_pt: "(" + _conv_tern(m_pt.group(1)) + ")", norm_b)
            if nxt_t == norm_b:
                norm_b = _conv_tern(norm_b)
                break
            norm_b = nxt_t

        norm_b = re.sub(r"&&|&", " and ", norm_b)
        norm_b = re.sub(r"\|\||\|", " or ", norm_b)
        norm_b = re.sub(r"\^", " != ", norm_b)
        norm_b = re.sub(r"(?:!(?!=)|~)", " not ", norm_b)

        try:
            b_tree = _bool_ast.parse(norm_b.strip(), mode="eval")
        except SyntaxError:
            return True

        free_names = sorted(
            {
                nd.id
                for nd in _bool_ast.walk(b_tree)
                if isinstance(nd, _bool_ast.Name) and nd.id not in {"__G_TARGET__", "True", "False"}
            }
        )

        def _ev_bool(nd: _bool_ast.AST, env_b: dict[str, bool]) -> bool:
            if isinstance(nd, _bool_ast.Expression):
                return _ev_bool(nd.body, env_b)
            if isinstance(nd, _bool_ast.Constant) and isinstance(nd.value, bool):
                return bool(nd.value)
            if isinstance(nd, _bool_ast.Name):
                if nd.id == "True":
                    return True
                if nd.id == "False":
                    return False
                return bool(env_b[nd.id])
            if isinstance(nd, _bool_ast.UnaryOp) and isinstance(nd.op, _bool_ast.Not):
                return not _ev_bool(nd.operand, env_b)
            if isinstance(nd, _bool_ast.BoolOp):
                if isinstance(nd.op, _bool_ast.And):
                    return all(_ev_bool(v_n, env_b) for v_n in nd.values)
                if isinstance(nd.op, _bool_ast.Or):
                    return any(_ev_bool(v_n, env_b) for v_n in nd.values)
            if isinstance(nd, _bool_ast.IfExp):
                return _ev_bool(nd.body, env_b) if _ev_bool(nd.test, env_b) else _ev_bool(nd.orelse, env_b)
            if isinstance(nd, _bool_ast.Compare) and len(nd.ops) == 1 and isinstance(nd.ops[0], (_bool_ast.Eq, _bool_ast.NotEq)):
                lv = _ev_bool(nd.left, env_b)
                rv = _ev_bool(nd.comparators[0], env_b)
                return (lv == rv) if isinstance(nd.ops[0], _bool_ast.Eq) else (lv != rv)
            raise ValueError("non-boolean subexpression")

        k_free = len(free_names)
        masks = range(1 << k_free) if k_free <= 7 else [((m_i * 0x9E3779B1) >> 3) for m_i in range(64)]
        try:
            for mask_v in masks:
                base_env = {fn_i: bool((mask_v >> bit_i) & 1) for bit_i, fn_i in enumerate(free_names)}
                v0 = _ev_bool(b_tree, {**base_env, "__G_TARGET__": False})
                v1 = _ev_bool(b_tree, {**base_env, "__G_TARGET__": True})
                if v0 != v1:
                    return True
            return False
        except ValueError:
            return True

    def _enclosing_bool_expr_is_sensitive(encl_txt: str, rel_s: int, rel_e: int) -> bool:
        return _bool_skeleton_is_sensitive(encl_txt[:rel_s] + " __G_TARGET__ " + encl_txt[rel_e:])

    for dst_e, src_e, ctx_e in raw_dep_edges:
        if ctx_e:
            # Verify `ctx_e` actually depends on `src_e` (rejects `nec_chk_ok || !nec_chk_ok`, `src_e & 0`, `1 || src_e`, etc.)
            if re.search(rf"\b{re.escape(src_e)}\b\s*&\s*(?:0\b|\d+\s*'[sS]?[bBoOdDhH]\s*0+\b|'0\b)", ctx_e):
                continue
            sub_ctx = re.sub(rf"\b{re.escape(src_e)}\b(?:\s*\[[^\[\]]*\])?", " __G_TARGET__ ", ctx_e)
            if not _bool_skeleton_is_sensitive(sub_ctx):
                continue
        rev_dep_graph.setdefault(dst_e, set()).add(src_e)

    live_sigs: set[str] = set(out_ports_set)
    bfs_q: list[str] = list(out_ports_set)
    while bfs_q:
        cur_sig = bfs_q.pop()
        for dep_sig in rev_dep_graph.get(cur_sig, ()):
            if dep_sig not in live_sigs:
                live_sigs.add(dep_sig)
                bfs_q.append(dep_sig)

    def _expr_reaches_live_output(span_start: int, span_end: int) -> bool:
        if not out_ports_set:
            return False
        n_gb = len(guard_body)
        span_start = max(0, min(span_start, n_gb))
        span_end = max(span_start, min(span_end, n_gb))
        while span_start < span_end and guard_body[span_start].isspace():
            span_start += 1
        while span_end > span_start and guard_body[span_end - 1].isspace():
            span_end -= 1
        for rs_0, rs_1, lhs_s in rhs_target_spans:
            if span_start >= rs_0 and span_end <= rs_1:
                if not (lhs_s & live_sigs):
                    return False
                return _enclosing_bool_expr_is_sensitive(guard_body[rs_0:rs_1], span_start - rs_0, span_end - rs_0)
        for cs_0, cs_1, c_tgts in cond_target_spans:
            if span_start >= cs_0 and span_end <= cs_1:
                if not (c_tgts & live_sigs):
                    return False
                return _enclosing_bool_expr_is_sensitive(guard_body[cs_0:cs_1], span_start - cs_0, span_end - cs_0)
        return False

    # Harvest single-driver acyclic combinational wire/assign/always_comb/always @* aliases FIRST
    # so `wire a=rx,b=rx,c=rx; assign y=(a&b)|(a&c)|(b&c);` AND `wire [7:0] z=x; assign ok=(x==~z);`
    # expand `a,b,c -> (rx)` and `z -> (x)` before majority-voter, shift-tap, and integrity checks!
    seq_assigned_sigs: set[str] = {
        m_sq.group(1)
        for m_sq in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)(?:\s*\[[^\]]*\])*\s*<=", guard_body)
    }
    for m_sq_cat in re.finditer(r"\{([^{};=]+)\}\s*<=", guard_body):
        for id_sc in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", m_sq_cat.group(1)):
            if id_sc not in _RESERVED_MOD_NAMES:
                seq_assigned_sigs.add(id_sc)

    def _norm_bit_tap_tokens(s_tok: str) -> str:
        return re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]", r"\1__bit_\2__", s_tok)

    vec_ranges: dict[str, tuple[int, int]] = {}
    for m_vr in re.finditer(
        r"\b(?:input|output|inout|wire|uwire|tri|logic|reg)\b(?:\s+(?:wire|logic|reg|signed|unsigned))*\s*\[\s*(\d+)\s*:\s*(\d+)\s*\]([^;)]*)",
        cleaned,
    ):
        hi_v, lo_v = int(m_vr.group(1)), int(m_vr.group(2))
        for ch_vr in _split_top_commas_p(m_vr.group(3)):
            lhs_vr = ch_vr.split("=", 1)[0]
            ids_vr = [
                t for t in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", re.sub(r"\[[^\]]*\]", " ", lhs_vr))
                if t not in _RESERVED_MOD_NAMES
            ]
            if ids_vr:
                vec_ranges.setdefault(ids_vr[-1], (hi_v, lo_v))

    def _vec_bit_indices(sig_nm: str, count_n: int) -> list[int]:
        if sig_nm in vec_ranges:
            hi_b, lo_b = vec_ranges[sig_nm]
            step_b = -1 if hi_b >= lo_b else 1
            if abs(hi_b - lo_b) + 1 == count_n:
                return list(range(hi_b, lo_b + step_b, step_b))
        return list(range(count_n - 1, -1, -1))

    comb_alias_candidates: dict[str, list[str]] = {}
    comb_lhs_rhs_pairs: list[tuple[str, str]] = []
    for m_ca_al in re.finditer(
        r"\b(?:assign|wire|uwire|tri|logic|reg|output|inout)\b([^;]*);",
        guard_body,
        flags=re.S,
    ):
        for d_al in _split_top_commas_p(m_ca_al.group(1)):
            if "=" not in d_al or "<=" in d_al or "==" in d_al.split("=", 1)[0]:
                continue
            lhs_al, rhs_al = d_al.split("=", 1)
            comb_lhs_rhs_pairs.append((lhs_al.strip(), rhs_al.strip()))
            lhs_no_decl = re.sub(
                r"^\s*(?:(?:wire|uwire|tri|logic|reg|output|inout|signed|unsigned)\b\s*|\[\s*\d+\s*:\s*\d+\s*\]\s*)+",
                "",
                lhs_al,
            ).strip()
            lhs_norm_b = _norm_bit_tap_tokens(lhs_no_decl).strip()
            lhs_base_b = lhs_norm_b.split("__bit_", 1)[0]
            if (
                re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", lhs_norm_b)
                and lhs_base_b not in _RESERVED_MOD_NAMES
                and lhs_base_b not in seq_assigned_sigs
            ):
                comb_alias_candidates.setdefault(lhs_norm_b, []).append(rhs_al.strip())
    for m_ac_al in re.finditer(
        r"\b(?:always_comb|always\s*@\s*(?:\(\s*\*\s*\)|\(\s*\)|\*))([\s\S]*?)(?=\b(?:always_comb|always_ff|always|endmodule)\b|$)",
        guard_body,
    ):
        blk_ac = m_ac_al.group(1)
        for m_cat_ac in re.finditer(r"(\{[^{};=]+\}|\b[A-Za-z_][A-Za-z0-9_]*(?:\s*\[[^;\]]+\])*)\s*=(?!=)\s*([^;]+);", blk_ac):
            comb_lhs_rhs_pairs.append((m_cat_ac.group(1).strip(), m_cat_ac.group(2).strip()))
        if re.search(r"\b(?:if|case|casez|casex|for|while)\b", blk_ac):
            continue
        for m_st_ac in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\s*\[\s*\d+\s*\])?)\s*=(?!=)\s*([^;]+);", blk_ac):
            nm_ac = _norm_bit_tap_tokens(m_st_ac.group(1)).strip()
            rh_ac = m_st_ac.group(2).strip()
            nm_base_ac = nm_ac.split("__bit_", 1)[0]
            if nm_base_ac not in _RESERVED_MOD_NAMES and nm_base_ac not in seq_assigned_sigs:
                comb_alias_candidates.setdefault(nm_ac, []).append(rh_ac)

    def _unwrap_sv_single_concat(expr_raw: str) -> str:
        cur_s = expr_raw.strip()
        for _ in range(6):
            nxt_s = re.sub(r"\{\s*1\s*\{\s*([^{},;]+?)\s*\}\s*\}", r"(\1)", cur_s)
            nxt_s = re.sub(r"\{\s*([^{},;]+?)\s*\}", r"(\1)", nxt_s)
            if nxt_s == cur_s:
                break
            cur_s = nxt_s
        return cur_s

    def _strip_outer_parens(expr: str) -> str:
        expr = expr.strip()
        while expr.startswith("(") and expr.endswith(")") and _skip_parens_p(expr, 0) == len(expr):
            expr = expr[1:-1].strip()
        return expr

    def _expand_sv_concat_elements(expr_raw: str, depth: int = 0) -> list[str] | None:
        """Return MSB-first sources for small fixed-width captures, including mux branches."""
        if depth > 16:
            return None
        expr = _strip_outer_parens(expr_raw)
        bit_range = re.fullmatch(r"([A-Za-z_]\w*)\s*\[\s*(\d+)\s*:\s*(\d+)\s*\]", expr)
        if bit_range or expr in vec_ranges:
            if bit_range:
                name, hi, lo = bit_range[1], int(bit_range[2]), int(bit_range[3])
            else:
                name, (hi, lo) = expr, vec_ranges[expr]
            if abs(hi - lo) >= 64:
                return None
            step = 1 if hi < lo else -1
            return [f"{name}[{bit}]" for bit in range(hi, lo + step, step)]
        if "?" in expr:
            nesting = pending = 0
            for i, char in enumerate(expr):
                if char in "({[":
                    nesting += 1
                elif char in ")}]":
                    nesting -= 1
                elif not nesting and char == "?":
                    if not pending:
                        question = i
                    pending += 1
                elif not nesting and char == ":" and pending:
                    pending -= 1
                    if not pending:
                        a = _expand_sv_concat_elements(expr[question + 1:i], depth + 1)
                        b = _expand_sv_concat_elements(expr[i + 1:], depth + 1)
                        if a and b and len(a) == len(b):
                            return [f"({expr[:question]})?({l}):({r})" for l, r in zip(a, b)]
                        return None
        if not (expr.startswith("{") and expr.endswith("}")):
            return None
        rep = re.fullmatch(r"\{\s*(\d+)\s*(\{.*\})\s*\}", expr, re.S)
        if rep:
            count = int(rep[1])
            inner = _expand_sv_concat_elements(rep[2], depth + 1)
            return inner * count if inner and 0 < count * len(inner) <= 64 else None
        items: list[str] = []
        for item in _split_top_commas_p(expr[1:-1]):
            items.extend(_expand_sv_concat_elements(item, depth + 1) or [item.strip()])
            if len(items) > 64:
                return None
        return items or None

    for lhs_p, rhs_p in comb_lhs_rhs_pairs:
        lhs_clean_p = re.sub(
            r"^\s*(?:(?:assign|wire|uwire|tri|logic|reg|output|inout|signed|unsigned)\b\s*|\[\s*\d+\s*:\s*\d+\s*\]\s*)+",
            "",
            lhs_p,
        ).strip()
        rhs_els = _expand_sv_concat_elements(rhs_p)
        if lhs_clean_p.startswith("{") and lhs_clean_p.endswith("}"):
            lhs_els = [_norm_bit_tap_tokens(e).strip() for e in _split_top_commas_p(lhs_clean_p[1:-1]) if e.strip()]
            if rhs_els is not None and len(lhs_els) == len(rhs_els):
                for le_i, re_i in zip(lhs_els, rhs_els):
                    le_base_i = le_i.split("__bit_", 1)[0]
                    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", le_i) and le_base_i not in _RESERVED_MOD_NAMES and le_base_i not in seq_assigned_sigs:
                        comb_alias_candidates.setdefault(le_i, []).append(re_i)
        elif (
            rhs_els is not None
            and len(rhs_els) >= 2
            and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", lhs_clean_p)
            and lhs_clean_p not in _RESERVED_MOD_NAMES
            and lhs_clean_p not in seq_assigned_sigs
        ):
            for bit_idx_c, re_i in zip(_vec_bit_indices(lhs_clean_p, len(rhs_els)), rhs_els):
                comb_alias_candidates.setdefault(f"{lhs_clean_p}__bit_{bit_idx_c}__", []).append(re_i)

    comb_wire_aliases: dict[str, str] = {
        k_al: _norm_bit_tap_tokens(_unwrap_sv_single_concat(vals_al[0]))
        for k_al, vals_al in comb_alias_candidates.items()
        if len(vals_al) == 1 and "{" not in _unwrap_sv_single_concat(vals_al[0])
    }

    def _expand_comb_wire_aliases(expr_in: str) -> str:
        cur_ex = _norm_bit_tap_tokens(_unwrap_sv_single_concat(expr_in))
        for _ in range(8):
            changed_al = False
            for al_k, al_rhs in comb_wire_aliases.items():
                if al_k in _extract_ids(al_rhs):
                    continue
                nxt_ex = re.sub(rf"\b{re.escape(al_k)}\b(?!\s*\[)", lambda _m, r=al_rhs: f"({r})", cur_ex)
                if nxt_ex != cur_ex:
                    cur_ex = _norm_bit_tap_tokens(_unwrap_sv_single_concat(nxt_ex))
                    changed_al = True
            if not changed_al:
                break
        return cur_ex

    def _canonical_source(expr: str) -> str:
        return _strip_outer_parens(re.sub(r"\s+", "", _expand_comb_wire_aliases(expr)))

    # Deduplicate parallel sequential flip-flops (including `{a,b,c} <= {3{rx}}` and replicated `sr <= {3{rx}}` vectors!)
    seq_rhs_cands: dict[str, list[str]] = {}
    uniform_seq_vecs: set[str] = set()
    for m_sq_r in re.finditer(r"(\{[^{};=]+\}|\b[A-Za-z_][A-Za-z0-9_]*(?:\s*\[\s*\d+\s*\])?)\s*<=\s*([^;]+);", guard_body):
        sq_lhs = _norm_bit_tap_tokens(m_sq_r.group(1)).strip()
        sq_rhs_raw = m_sq_r.group(2).strip()
        if sq_lhs.startswith("{") and sq_lhs.endswith("}"):
            l_els_sq = [_norm_bit_tap_tokens(e).strip() for e in _split_top_commas_p(sq_lhs[1:-1]) if e.strip()]
            r_els_sq = _expand_sv_concat_elements(sq_rhs_raw)
            for idx_le, le_sq in enumerate(l_els_sq):
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", le_sq) and le_sq.split("__bit_", 1)[0] not in _RESERVED_MOD_NAMES:
                    chosen_r = r_els_sq[idx_le] if (r_els_sq is not None and len(r_els_sq) == len(l_els_sq)) else sq_rhs_raw
                    seq_rhs_cands.setdefault(le_sq, []).append(_canonical_source(chosen_r))
        elif sq_lhs.split("__bit_", 1)[0] not in _RESERVED_MOD_NAMES:
            seq_rhs_cands.setdefault(sq_lhs, []).append(_canonical_source(sq_rhs_raw))
            r_els_v = _expand_sv_concat_elements(sq_rhs_raw)
            if r_els_v is not None and len(r_els_v) >= 2:
                norm_els = {_canonical_source(el_v) for el_v in r_els_v}
                if len(norm_els) == 1 and not re.fullmatch(r"\(?(\d+'[sS]?[bBoOdDhH]0+|'0|0)\)?", next(iter(norm_els))):
                    uniform_seq_vecs.add(sq_lhs)
                if "__bit_" not in sq_lhs:
                    for bit_idx_s, el_v in zip(_vec_bit_indices(sq_lhs, len(r_els_v)), r_els_v):
                        seq_rhs_cands.setdefault(f"{sq_lhs}__bit_{bit_idx_s}__", []).append(
                            _canonical_source(el_v)
                        )
    seq_identical_rhs_canon: dict[str, str] = {}
    rhs_first_owner: dict[str, str] = {}
    for sq_reg in sorted(seq_rhs_cands.keys()):
        non_rst_rhss = [r_s for r_s in seq_rhs_cands[sq_reg] if not re.fullmatch(r"\(?(\d+'[sS]?[bBoOdDhH]0+|'0|0)\)?", r_s)]
        uniq_rhss = sorted(set(non_rst_rhss))
        if len(uniq_rhss) == 1 and uniq_rhss[0]:
            r_key = uniq_rhss[0]
            if r_key in rhs_first_owner:
                seq_identical_rhs_canon[sq_reg] = rhs_first_owner[r_key]
            else:
                rhs_first_owner[r_key] = sq_reg

    in_ports_set: set[str] = set(in_ports_hdr_set)
    for m_ip_decl in re.finditer(r"\b(?:input|inout)\b([^;]+);", guard_body, flags=re.S):
        for chunk_ip in _split_top_commas_p(m_ip_decl.group(1)):
            lhs_ip = chunk_ip.split("=", 1)[0]
            ids_ip = [
                t
                for t in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", re.sub(r"\[[^\]]*\]", " ", lhs_ip))
                if t not in _RESERVED_MOD_NAMES
            ]
            if ids_ip:
                in_ports_set.add(ids_ip[-1])
    all_comb_deps: dict[str, set[str]] = {}
    for lhs_cd_raw, rhs_cd in comb_lhs_rhs_pairs:
        norm_lhs = re.sub(
            r"\b(?:assign|wire|uwire|tri|logic|reg|output|inout|signed|unsigned)\b",
            " ",
            lhs_cd_raw,
        )
        norm_lhs = re.sub(r"\[\s*\d+\s*:\s*\d+\s*\]", " ", norm_lhs)
        norm_lhs = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]", r"\1__bit_\2__", norm_lhs)
        lhs_toks = [t_l for t_l in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", norm_lhs) if t_l not in _RESERVED_MOD_NAMES]
        norm_rhs = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]", r"\1__bit_\2__", rhs_cd)
        norm_rhs = re.sub(r"\b\d+\s*'[sS]?[bBoOdDhH][0-9a-fA-FxXzZ_]+", " ", norm_rhs)
        rhs_toks = {t_r for t_r in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", norm_rhs) if t_r not in _RESERVED_MOD_NAMES}
        for lt in lhs_toks:
            lt_base = lt.split("__bit_", 1)[0]
            if lt_base not in seq_assigned_sigs:
                all_comb_deps.setdefault(lt, set()).update(t_r for t_r in rhs_toks if t_r != lt)
                if lt != lt_base:
                    all_comb_deps.setdefault(lt_base, set()).update(t_r for t_r in rhs_toks if t_r != lt_base)

    def _leaf_support_sources(tok_in: str) -> set[str]:
        leaves: set[str] = set()
        seen_w: set[str] = set()
        stk_w = [tok_in]
        while stk_w:
            cur_t = stk_w.pop()
            if cur_t in seen_w:
                continue
            seen_w.add(cur_t)
            base_t = cur_t.split("__bit_", 1)[0]
            if base_t in seq_assigned_sigs:
                if base_t in uniform_seq_vecs:
                    leaves.add(f"{base_t}__uniform__")
                else:
                    canon_b = seq_identical_rhs_canon.get(base_t, base_t)
                    suffix_b = cur_t[len(base_t):]
                    leaves.add(canon_b + suffix_b)
            elif cur_t in all_comb_deps:
                stk_w.extend(all_comb_deps[cur_t])
            elif base_t in all_comb_deps:
                stk_w.extend(all_comb_deps[base_t])
            elif base_t in in_ports_set:
                leaves.add(cur_t)
        return leaves

    def _has_3_independent_leaf_sources(taps_set: set[str]) -> bool:
        if len(taps_set) != 3:
            return False
        s0, s1, s2 = (_leaf_support_sources(t_k) for t_k in sorted(taps_set))
        for a_l in s0:
            for b_l in s1:
                if b_l == a_l:
                    continue
                for c_l in s2:
                    if c_l != a_l and c_l != b_l:
                        return True
        return False

    # Detect structural hardware glitch filter (never pass on bare identifier names, single-wire aliases/tautologies, or dead wires!):
    #   (1) 3-tap majority voter `(a & b) | (b & c) | (a & c)` over >= 3 distinct canonical tap signals feeding a live output cone, OR
    #   (2) >=2-stage shift-register tap chain (`b <= a; c <= b;`) with >=3-tap consensus feeding a live output cone, OR
    #   (3) explicit spike-blanking sample-hold mux (`if (...spike/glitch/blank...) x = prev_x`) or
    #       bounce-resetting saturating/thresholded counter (`cnt + 1` paired with reset/decrement AND `cnt >= K`) in live cone.
    has_majority_expr = False
    import ast as _maj_ast

    def _is_true_3tap_majority_expr(raw_maj_sv: str, taps_3: list[str]) -> bool:
        if len(taps_3) != 3:
            return False
        py_m = _norm_bit_tap_tokens(raw_maj_sv)
        py_m = re.sub(r"&&|&", " and ", py_m)
        py_m = re.sub(r"\|\||\|", " or ", py_m)
        py_m = re.sub(r"\^", " != ", py_m)
        py_m = re.sub(r"(?:!(?!=)|~)", " not ", py_m)
        try:
            m_tr = _maj_ast.parse(py_m.strip(), mode="eval")
        except SyntaxError:
            return False
        free_m = {nd.id for nd in _maj_ast.walk(m_tr) if isinstance(nd, _maj_ast.Name)}
        if free_m != set(taps_3):
            return False

        def _ev_m(nd: _maj_ast.AST, env_m: dict[str, bool]) -> bool:
            if isinstance(nd, _maj_ast.Expression):
                return _ev_m(nd.body, env_m)
            if isinstance(nd, _maj_ast.Name):
                return bool(env_m[nd.id])
            if isinstance(nd, _maj_ast.UnaryOp) and isinstance(nd.op, _maj_ast.Not):
                return not _ev_m(nd.operand, env_m)
            if isinstance(nd, _maj_ast.BoolOp):
                if isinstance(nd.op, _maj_ast.And):
                    return all(_ev_m(v_i, env_m) for v_i in nd.values)
                if isinstance(nd.op, _maj_ast.Or):
                    return any(_ev_m(v_i, env_m) for v_i in nd.values)
            if isinstance(nd, _maj_ast.Compare) and len(nd.ops) == 1 and isinstance(nd.ops[0], (_maj_ast.Eq, _maj_ast.NotEq)):
                lv_m = _ev_m(nd.left, env_m)
                rv_m = _ev_m(nd.comparators[0], env_m)
                return (lv_m == rv_m) if isinstance(nd.ops[0], _maj_ast.Eq) else (lv_m != rv_m)
            raise ValueError("unsupported majority AST")

        t0_m, t1_m, t2_m = taps_3[0], taps_3[1], taps_3[2]
        try:
            for mask_m in range(8):
                b0_m = bool(mask_m & 1)
                b1_m = bool(mask_m & 2)
                b2_m = bool(mask_m & 4)
                exp_maj = (int(b0_m) + int(b1_m) + int(b2_m)) >= 2
                if _ev_m(m_tr, {t0_m: b0_m, t1_m: b1_m, t2_m: b2_m}) != exp_maj:
                    return False
            return True
        except ValueError:
            return False

    majority_spans: list[tuple[int, int]] = []
    for m_maj in re.finditer(
        r"\(([^()]+)&([^()]+)\)\s*\|\s*\(([^()]+)&([^()]+)\)\s*\|\s*\(([^()]+)&([^()]+)\)",
        guard_body,
    ):
        majority_spans.append(m_maj.span())
        raw_pair_exprs: list[tuple[str, str]] = []
        exp_branch_map: dict[str, str] = {}
        pair_tuples: list[tuple[str, str]] = []
        distinct_taps: set[str] = set()
        valid_pairs = True
        for k_p in range(0, 6, 2):
            raw_l = _norm_bit_tap_tokens(m_maj.group(k_p + 1)).strip()
            raw_r = _norm_bit_tap_tokens(m_maj.group(k_p + 2)).strip()
            exp_l = re.sub(r"\s+", "", _norm_bit_tap_tokens(_expand_comb_wire_aliases(m_maj.group(k_p + 1))))
            exp_r = re.sub(r"\s+", "", _norm_bit_tap_tokens(_expand_comb_wire_aliases(m_maj.group(k_p + 2))))
            while exp_l.startswith("(") and exp_l.endswith(")") and _skip_parens_p(exp_l, 0) == len(exp_l):
                exp_l = exp_l[1:-1]
            while exp_r.startswith("(") and exp_r.endswith(")") and _skip_parens_p(exp_r, 0) == len(exp_r):
                exp_r = exp_r[1:-1]
            ids_l = [t for t in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", exp_l) if t not in _RESERVED_MOD_NAMES]
            ids_r = [t for t in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", exp_r) if t not in _RESERVED_MOD_NAMES]
            if len(ids_l) != 1 or len(ids_r) != 1 or ids_l[0] == ids_r[0] or exp_l == exp_r:
                valid_pairs = False
                break
            raw_pair_exprs.append((raw_l, raw_r))
            exp_branch_map[ids_l[0]] = exp_l
            exp_branch_map[ids_r[0]] = exp_r
            pair_tuples.append(tuple(sorted((ids_l[0], ids_r[0]))))
            distinct_taps.update((ids_l[0], ids_r[0]))
        canon_tap_sources = {seq_identical_rhs_canon.get(t_d, t_d) for t_d in distinct_taps}
        if (
            valid_pairs
            and len(distinct_taps) == 3
            and len(set(exp_branch_map.values())) == 3
            and len(canon_tap_sources) == 3
            and _has_3_independent_leaf_sources(distinct_taps)
            and len(set(pair_tuples)) == 3
            and _is_true_3tap_majority_expr(_expand_comb_wire_aliases(m_maj.group(0)), sorted(distinct_taps))
            and _expr_reaches_live_output(m_maj.start(), m_maj.end())
        ):
            has_majority_expr = True
            break

    raw_shift_edges: list[tuple[str, str]] = re.findall(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\s*<=\s*([A-Za-z_][A-Za-z0-9_]*)\s*;",
        guard_body,
    )
    shift_edges: list[tuple[str, str]] = []
    for dst_s, src_s in raw_shift_edges:
        exp_src_ids = [
            t for t in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", _expand_comb_wire_aliases(src_s))
            if t not in _RESERVED_MOD_NAMES
        ]
        eff_src = exp_src_ids[0] if len(exp_src_ids) == 1 else src_s
        shift_edges.append((dst_s, eff_src))
    shift_dsts = {dst for dst, src in shift_edges if dst != src}
    chained_taps = {
        dst
        for dst, src in shift_edges
        if dst != src and src in shift_dsts
    } | {
        src
        for dst, src in shift_edges
        if dst != src and src in shift_dsts
    }
    has_shift_tap_consensus = len(chained_taps) >= 2 and any(
        (t1 != t2)
        and bool(out_ports_set)
        and ({t1, t2} <= live_sigs)
        and any(
            # A product inside a rejected three-tap voter is not a separate filter.
            not any(lo <= m_tc.start() < hi for lo, hi in majority_spans)
            and _expr_reaches_live_output(m_tc.start(), m_tc.end())
            for m_tc in re.finditer(rf"\b{re.escape(t1)}\b\s*(?:&|&&|==)\s*\b{re.escape(t2)}\b", guard_body)
        )
        for t1 in chained_taps
        for t2 in chained_taps
    )
    has_spike_blank_hold = bool(
        bool(out_ports_set)
        and re.search(r"\bif\s*\([^;()]*\b(?:spike|glitch|blank)\w*[^;()]*\)", guard_body, flags=re.I)
        and any(
            m_sh.group(1) in live_sigs
            for m_sh in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:<=|=)\s*prev_[A-Za-z0-9_]+\b", guard_body)
        )
    )
    inc_counters = set(
        re.findall(
            r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:<=|=)\s*[^;]*\b([A-Za-z_][A-Za-z0-9_]*)\s*\+\s*(?:\d+'[bBoOdDhH])?0*1\b",
            guard_body,
        )
    )
    cnt_candidates = {src_c for _, src_c in inc_counters} | {dst_c for dst_c, _ in inc_counters}
    has_thresholded_debounce_cnt = any(
        bool(out_ports_set)
        and (cn in live_sigs)
        and bool(
            re.search(
                rf"\b{re.escape(cn)}\b\s*(?:>=|>)\s*(?:\d+'[sS]?[bBoOdDhH][0-9a-fA-F_]+|[2-9]|\d{{2,}})\b",
                guard_body,
            )
        )
        and bool(
            re.search(
                rf"\b{re.escape(cn)}\b\s*(?:<=|=)\s*(?:\d+'[sS]?[bBoOdDhH]0+|0)\s*;|"
                rf"\b{re.escape(cn)}\b\s*-\s*(?:\d+'[bBoOdDhH])?0*1\b",
                guard_body,
            )
        )
        for cn in cnt_candidates
    )
    has_glitch_filter = (
        has_majority_expr
        or has_shift_tap_consensus
        or has_spike_blank_hold
        or has_thresholded_debounce_cnt
    )

    def _is_multibit_ref(ref_txt: str) -> bool:
        s_r = re.sub(r"(?:\b\d+\s*'|(?<!\w)')[sS]?[bBoOdDhH]\s*[0-9a-fA-F_xXzZ?]+", " ", ref_txt.strip())
        for m_rf in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?:\s*\[\s*([^\]]+)\])?", s_r):
            id_r, br_r = m_rf.group(1), m_rf.group(2)
            if id_r in _RESERVED_MOD_NAMES:
                continue
            if br_r is not None:
                if ":" in br_r:
                    p_hi, p_lo = br_r.split(":", 1)
                    if p_hi.strip() != p_lo.strip():
                        return True
                continue
            if id_r in multibit_sigs:
                return True
        return False

    def _strip_balanced_parens(txt_bp: str) -> str:
        s_bp = txt_bp.strip()
        while len(s_bp) >= 2 and s_bp[0] == "(" and s_bp[-1] == ")":
            dep_b = 0
            ok_b = True
            for ix_b, ch_b in enumerate(s_bp):
                if ch_b == "(":
                    dep_b += 1
                elif ch_b == ")":
                    dep_b -= 1
                    if dep_b == 0 and ix_b < len(s_bp) - 1:
                        ok_b = False
                        break
            if ok_b and dep_b == 0:
                s_bp = s_bp[1:-1].strip()
            else:
                break
        return s_bp

    def _iter_equality_exprs(txt_eq: str) -> list[tuple[int, int, str, str]]:
        out_eq: list[tuple[int, int, str, str]] = []
        n_eq = len(txt_eq)
        for m_op_eq in re.finditer(r"(?<![=!<>])(==|!=)(?!=)", txt_eq):
            op_s, op_e = m_op_eq.start(), m_op_eq.end()
            dep_l = 0
            l_pos = op_s
            while l_pos > 0:
                ch_l = txt_eq[l_pos - 1]
                if ch_l in ")]}":
                    dep_l += 1
                elif ch_l in "([{":
                    if dep_l == 0:
                        break
                    dep_l -= 1
                elif dep_l == 0 and ch_l in ";=?,:\n&|=":
                    break
                l_pos -= 1
            dep_r = 0
            r_pos = op_e
            while r_pos < n_eq:
                ch_r = txt_eq[r_pos]
                if ch_r in "([{":
                    dep_r += 1
                elif ch_r in ")]}":
                    if dep_r == 0:
                        break
                    dep_r -= 1
                elif dep_r == 0 and ch_r in ";=?,:\n&|=":
                    break
                r_pos += 1
            lhs_e = txt_eq[l_pos:op_s].strip()
            rhs_e = txt_eq[op_e:r_pos].strip()
            if lhs_e and rhs_e:
                out_eq.append((l_pos, r_pos, lhs_e, rhs_e))
        return out_eq

    equality_exprs = _iter_equality_exprs(guard_body)

    def _expand_bit_taps(expr_b: str) -> list[str]:
        expr_b = _expand_comb_wire_aliases(expr_b)
        no_lit_b = re.sub(r"(?:\b\d+\s*'|(?<!\w)')[sS]?[bBoOdDhH]\s*[0-9a-fA-F_xXzZ?]+", " ", expr_b)
        taps_out: list[str] = []
        for m_tb in re.finditer(
            r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?:\s*\[\s*(\d+)\s*(?::\s*(\d+)\s*)?\])?",
            no_lit_b,
        ):
            id_b, hi_b, lo_b = m_tb.group(1), m_tb.group(2), m_tb.group(3)
            if id_b in _RESERVED_MOD_NAMES:
                continue
            if hi_b is not None and lo_b is not None:
                h_i, l_i = int(hi_b), int(lo_b)
                if abs(h_i - l_i) <= 128:
                    taps_out.extend(f"{id_b}[{k_b}]" for k_b in range(min(h_i, l_i), max(h_i, l_i) + 1))
                else:
                    taps_out.append(f"{id_b}[{h_i}:{l_i}]")
            elif hi_b is not None:
                taps_out.append(f"{id_b}[{int(hi_b)}]")
            elif id_b in sig_vec_ranges:
                vh_i, vl_i = sig_vec_ranges[id_b]
                taps_out.extend(f"{id_b}[{k_b}]" for k_b in range(min(vh_i, vl_i), max(vh_i, vl_i) + 1))
            else:
                taps_out.append(id_b)
        return taps_out

    def _bitvec_equality_is_nontrivial(lhs_sv: str, rhs_sv: str, req_sigs: set[str] | None = None) -> bool:
        import ast as _bv_ast

        def _sv_to_py_bv(s_in: str) -> str:
            def _rep_sized(m_s: re.Match[str]) -> str:
                w_s = int(m_s.group(1)) if m_s.group(1) else 32
                base_s = {"b": 2, "o": 8, "d": 10, "h": 16}[m_s.group(2).lower()]
                raw_d = re.sub(r"[_xXzZ?]", "0", m_s.group(3)) or "0"
                val_s = int(raw_d, base_s) & ((1 << max(1, min(w_s, 64))) - 1)
                return f" {val_s} "

            s1 = re.sub(r"(\d+)?\s*'[sS]?([bBoOdDhH])\s*([0-9a-fA-F_xXzZ?]+)", _rep_sized, s_in)
            s1 = re.sub(r"(?<!\w)'1\b", " 0xFFFFFFFF ", s1)
            s1 = re.sub(r"(?<!\w)'0\b", " 0 ", s1)

            def _rep_slice(m_sl: re.Match[str]) -> str:
                id_s = m_sl.group(1)
                hi_s, lo_s = int(m_sl.group(2)), int(m_sl.group(3))
                lo_v, hi_v = min(hi_s, lo_s), max(hi_s, lo_s)
                w_v = min(64, hi_v - lo_v + 1)
                return f"(({id_s} >> {lo_v}) & {(1 << w_v) - 1})"

            s1 = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*:\s*(\d+)\s*\]", _rep_slice, s1)
            s1 = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]", r"((\1 >> \2) & 1)", s1)
            return s1.strip()

        try:
            t_l = _bv_ast.parse(_sv_to_py_bv(_expand_comb_wire_aliases(lhs_sv)), mode="eval")
            t_r = _bv_ast.parse(_sv_to_py_bv(_expand_comb_wire_aliases(rhs_sv)), mode="eval")
        except SyntaxError:
            return True

        free_v = sorted(
            {
                nd.id
                for tr in (t_l, t_r)
                for nd in _bv_ast.walk(tr)
                if isinstance(nd, _bv_ast.Name)
            }
        )
        if not free_v:
            return False
        var_widths = {
                vn: min(64, abs(sig_vec_ranges[vn][0] - sig_vec_ranges[vn][1]) + 1) if vn in sig_vec_ranges else 8
                for vn in free_v
        }

        def _ev_bv(nd: _bv_ast.AST, env_v: dict[str, int]) -> int:
            if isinstance(nd, _bv_ast.Expression):
                return _ev_bv(nd.body, env_v)
            if isinstance(nd, _bv_ast.Constant) and isinstance(nd.value, int) and not isinstance(nd.value, bool):
                return int(nd.value)
            if isinstance(nd, _bv_ast.Name):
                return int(env_v[nd.id]) & ((1 << var_widths[nd.id]) - 1)
            if isinstance(nd, _bv_ast.UnaryOp):
                vo = _ev_bv(nd.operand, env_v)
                if isinstance(nd.op, _bv_ast.Invert):
                    w_inv = var_widths.get(nd.operand.id, 8) if isinstance(nd.operand, _bv_ast.Name) else 32
                    return (~vo) & ((1 << w_inv) - 1)
                if isinstance(nd.op, _bv_ast.USub):
                    return -vo
                if isinstance(nd.op, _bv_ast.UAdd):
                    return vo
            if isinstance(nd, _bv_ast.BinOp):
                la = _ev_bv(nd.left, env_v)
                rb = _ev_bv(nd.right, env_v)
                if isinstance(nd.op, _bv_ast.BitAnd):
                    return la & rb
                if isinstance(nd.op, _bv_ast.BitOr):
                    return la | rb
                if isinstance(nd.op, _bv_ast.BitXor):
                    return la ^ rb
                if isinstance(nd.op, _bv_ast.LShift):
                    return (la << max(0, min(rb, 64))) & 0xFFFFFFFFFFFFFFFF
                if isinstance(nd.op, _bv_ast.RShift):
                    return la >> max(0, min(rb, 64))
                if isinstance(nd.op, _bv_ast.Add):
                    return (la + rb) & 0xFFFFFFFFFFFFFFFF
                if isinstance(nd.op, _bv_ast.Sub):
                    return (la - rb) & 0xFFFFFFFFFFFFFFFF
            raise ValueError("unsupported bv op")

        test_envs: list[dict[str, int]] = []
        for s_idx in range(32):
            base_val = ((s_idx * 0x5BD1E995) ^ 0xA5A55A5A) & 0xFFFFFFFF
            if s_idx < 8:
                # Uniform value across variables so `rx_crc == crc_reg` hits satisfying assignments!
                test_envs.append({vn: base_val & ((1 << var_widths[vn]) - 1) for vn in free_v})
            else:
                test_envs.append(
                    {
                        vn: ((base_val ^ ((v_i + 1) * 0x9E3779B1 * (s_idx + 3))) & ((1 << var_widths[vn]) - 1))
                        for v_i, vn in enumerate(free_v)
                    }
                )
        # Also craft complement-byte & pairwise bitwise-complement / target-constant patterns so `(u ^ v) == 8'hFF` and `(fin_bits[7:0] ^ fin_bits[15:8]) == 8'hFF` always hit satisfying assignments!
        for b_pat in (0xA5, 0x3C, 0x00, 0xF0, 0x5A, 0xFF):
            comp_w = b_pat | ((b_pat ^ 0xFF) << 8) | (b_pat << 16) | ((b_pat ^ 0xFF) << 24)
            test_envs.append({vn: comp_w & ((1 << var_widths[vn]) - 1) for vn in free_v})
            if len(free_v) >= 2:
                test_envs.append(
                    {
                        vn: (
                            (comp_w & ((1 << var_widths[vn]) - 1))
                            if (v_ix % 2 == 0)
                            else ((~comp_w) & ((1 << var_widths[vn]) - 1))
                        )
                        for v_ix, vn in enumerate(free_v)
                    }
                )

        try:
            zero_env = {vn: 0 for vn in free_v}
            for const_cand in (_ev_bv(t_r, zero_env), _ev_bv(t_l, zero_env)):
                if len(free_v) >= 2:
                    for b_pat in (0xA5, 0x3C, 0x12):
                        v0_w = (1 << var_widths[free_v[0]]) - 1
                        v1_w = (1 << var_widths[free_v[1]]) - 1
                        p0 = b_pat & v0_w
                        base_c_env = {vn: 0 for vn in free_v}
                        test_envs.append({**base_c_env, free_v[0]: p0, free_v[1]: (p0 ^ const_cand) & v1_w})
                        test_envs.append({**base_c_env, free_v[0]: p0, free_v[1]: (const_cand - p0) & v1_w})

            outcomes: list[bool] = []
            sat_envs: list[dict[str, int]] = []
            for env_i in test_envs:
                eq_b = _ev_bv(t_l, env_i) == _ev_bv(t_r, env_i)
                outcomes.append(eq_b)
                if eq_b:
                    sat_envs.append(env_i)
            # Reject constant-True (`(a & 0) == (b & 0)`, `x != ~x`) or constant-False (`x == ~x`) comparisons
            if all(outcomes) or not any(outcomes):
                return False
            check_targets = (req_sigs & set(free_v)) if req_sigs else set(free_v)
            for req_v in check_targets:
                w_rv = min(var_widths[req_v], 32)
                if w_rv < 2:
                    return False
                sens_bits = 0
                probe_bases = sat_envs[:6] + test_envs[:8]
                for bit_k in range(w_rv):
                    for p_env in probe_bases:
                        orig_eq = _ev_bv(t_l, p_env) == _ev_bv(t_r, p_env)
                        flp_env = {**p_env, req_v: p_env[req_v] ^ (1 << bit_k)}
                        if (_ev_bv(t_l, flp_env) == _ev_bv(t_r, flp_env)) != orig_eq:
                            sens_bits += 1
                            break
                if sens_bits < 2:
                    return False
            return True
        except ValueError:
            return True

    # Detect genuine multi-bit frame integrity hardware reaching live module outputs:
    has_multibit_xor_eq = False
    for eq_s, eq_e, xlhs, xrhs in equality_exprs:
        if "^" not in xlhs and "^" not in xrhs:
            continue
        xor_side = xlhs if "^" in xlhs else xrhs
        other_side = xrhs if "^" in xlhs else xlhs
        from collections import Counter as _TapCounter

        bit_taps_all = _expand_bit_taps(xlhs) + _expand_bit_taps(xrhs)
        odd_bit_taps_all = [t_k for t_k, cnt_k in _TapCounter(bit_taps_all).items() if (cnt_k % 2) == 1]
        bit_taps_xor = _expand_bit_taps(xor_side)
        odd_bit_taps_xor = [t_k for t_k, cnt_k in _TapCounter(bit_taps_xor).items() if (cnt_k % 2) == 1]
        xlhs_exp = _expand_comb_wire_aliases(xlhs)
        xrhs_exp = _expand_comb_wire_aliases(xrhs)
        xor_side_exp = _expand_comb_wire_aliases(xor_side)
        no_lit_l = re.sub(r"(?:\b\d+\s*'|(?<!\w)')[sS]?[bBoOdDhH]\s*[0-9a-fA-F_xXzZ?]+", " ", xlhs_exp)
        no_lit_r = re.sub(r"(?:\b\d+\s*'|(?<!\w)')[sS]?[bBoOdDhH]\s*[0-9a-fA-F_xXzZ?]+", " ", xrhs_exp)
        norm_eq_taps = [
            re.sub(r"\s+", "", t)
            for t in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\s*\[[^\]]+\])?", no_lit_l + " " + no_lit_r)
            if t.split("[", 1)[0].strip() not in _RESERVED_MOD_NAMES
        ]
        odd_f2_taps = [t_k for t_k, cnt_k in _TapCounter(norm_eq_taps).items() if (cnt_k % 2) == 1]
        xor_taps = [
            re.sub(r"\s+", "", t)
            for t in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\s*\[[^\]]+\])?", xor_side_exp)
            if t.split("[", 1)[0].strip() not in _RESERVED_MOD_NAMES
        ]
        odd_xor_side = [t_k for t_k, cnt_k in _TapCounter(xor_taps).items() if (cnt_k % 2) == 1]
        has_wide_lit = bool(re.search(r"\b(?:[2-9]|\d{2,})\s*'[sS]?[bBoOdDhH]\s*[0-9a-fA-F_]+", other_side))
        if (
            len(odd_f2_taps) >= 2
            and len(odd_xor_side) >= 2
            and len(odd_bit_taps_all) >= 4
            and len(odd_bit_taps_xor) >= 4
            and (any(_is_multibit_ref(tp) for tp in odd_f2_taps) or has_wide_lit or len(odd_xor_side) >= 4)
            and _bitvec_equality_is_nontrivial(xlhs, xrhs)
            and _expr_reaches_live_output(eq_s, eq_e)
        ):
            has_multibit_xor_eq = True
            break

    direct_copy_pairs: list[tuple[str, str]] = [
        (m_cp_d.group(1), m_cp_d.group(2))
        for m_cp_d in re.finditer(
            r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:<=|=)(?!=)\s*([A-Za-z_][A-Za-z0-9_]*)\s*;",
            guard_body,
        )
        if m_cp_d.group(1) not in _RESERVED_MOD_NAMES and m_cp_d.group(2) not in _RESERVED_MOD_NAMES
    ]

    def _has_valid_crc_feedback(csig: str) -> bool:
        if ("crc" not in csig.lower()) or (not out_ports_set) or (csig not in live_sigs):
            return False
        from collections import Counter as _CrcCounter

        saw_nontrivial_xor_upd = False
        for m_cu in re.finditer(rf"\b{re.escape(csig)}\b(?:\s*\[[^\]]+\])?\s*(?:<=|=)(?!=)\s*([^;]+);", guard_body):
            rhs_cu = m_cu.group(1)
            if "^" not in rhs_cu:
                continue
            odd_bits_cu = [tk for tk, cnt in _CrcCounter(_expand_bit_taps(rhs_cu)).items() if (cnt % 2) == 1]
            odd_bases_cu = {tk.split("[", 1)[0] for tk in odd_bits_cu}
            if len(odd_bits_cu) >= 2 and len(odd_bases_cu) >= 2:
                saw_nontrivial_xor_upd = True
                break
        if not saw_nontrivial_xor_upd:
            return False
        downstream_crc_sigs = {csig}
        crc_family_sigs = {csig}
        changed_cf = True
        while changed_cf:
            changed_cf = False
            for dst_cp, src_cp in direct_copy_pairs:
                if src_cp in downstream_crc_sigs and dst_cp in live_sigs and dst_cp not in downstream_crc_sigs:
                    downstream_crc_sigs.add(dst_cp)
                    changed_cf = True
                if (src_cp in crc_family_sigs or dst_cp in crc_family_sigs) and not ({src_cp, dst_cp} <= crc_family_sigs):
                    if "crc" in src_cp.lower() and "crc" in dst_cp.lower() and "rx" not in src_cp.lower() and "rx" not in dst_cp.lower():
                        crc_family_sigs.update((src_cp, dst_cp))
                        changed_cf = True

        for eq_s, eq_e, c_lhs, c_rhs in equality_exprs:
            lhs_ids = _extract_ids(c_lhs)
            rhs_ids = _extract_ids(c_rhs)
            if not ((lhs_ids | rhs_ids) & downstream_crc_sigs):
                continue
            # Reject comparing a CRC register (or full/partial slices of it) strictly against itself / its own next-state family!
            if lhs_ids and rhs_ids and ((lhs_ids | rhs_ids) <= crc_family_sigs):
                continue
            odd_cmp_bits = [
                tk for tk, cnt in _CrcCounter(_expand_bit_taps(c_lhs) + _expand_bit_taps(c_rhs)).items() if (cnt % 2) == 1
            ]
            if not odd_cmp_bits:
                continue
            norm_l = re.sub(r"\s+", "", _strip_balanced_parens(c_lhs))
            norm_r = re.sub(r"\s+", "", _strip_balanced_parens(c_rhs))
            if norm_l == norm_r:
                continue
            if not _bitvec_equality_is_nontrivial(c_lhs, c_rhs, lhs_ids | rhs_ids):
                continue
            if _expr_reaches_live_output(eq_s, eq_e):
                return True
        return False

    has_crc_lfsr = any(_has_valid_crc_feedback(csig) for csig in crc_wide_sigs)
    has_complement_pair_check = False
    for m_cp in re.finditer(
        r"\b([A-Za-z_][A-Za-z0-9_]*(?:\s*\[[^\]]+\])?)\s*(?:==|!=)\s*~\s*([A-Za-z_][A-Za-z0-9_]*(?:\s*\[[^\]]+\])?)"
        r"|~\s*([A-Za-z_][A-Za-z0-9_]*(?:\s*\[[^\]]+\])?)\s*(?:==|!=)\s*\b([A-Za-z_][A-Za-z0-9_]*(?:\s*\[[^\]]+\])?)",
        guard_body,
    ):
        a1, b1, a2, b2 = m_cp.groups()
        is_valid_cp = (
            (
                bool(a1 and b1)
                and re.sub(r"\s+", "", a1) != re.sub(r"\s+", "", b1)
                and _is_multibit_ref(a1)
                and _is_multibit_ref(b1)
            )
            or (
                bool(a2 and b2)
                and re.sub(r"\s+", "", a2) != re.sub(r"\s+", "", b2)
                and _is_multibit_ref(a2)
                and _is_multibit_ref(b2)
            )
        )
        cp_lhs = a1 if (a1 and b1) else f"~({a2})"
        cp_rhs = f"~({b1})" if (a1 and b1) else (b2 or "")
        if is_valid_cp and _bitvec_equality_is_nontrivial(cp_lhs, cp_rhs) and _expr_reaches_live_output(m_cp.start(), m_cp.end()):
            has_complement_pair_check = True
            break
    has_integrity_guard = has_multibit_xor_eq or has_crc_lfsr or has_complement_pair_check

    if require_guards:
        if not has_glitch_filter:
            violations.append("MISSING_GLITCH_OR_INTEGRITY_GUARD:missing_glitch_majority_or_blanking_filter")
        if not has_integrity_guard:
            violations.append("MISSING_GLITCH_OR_INTEGRITY_GUARD:missing_crc_or_complement_integrity_check")

    return {
        "dsp_operator_count": len(dsp_hits),
        "has_glitch_filter": has_glitch_filter,
        "has_integrity_guard": has_integrity_guard,
        "violations": violations,
    }


def _decode_pronto_hex_to_us(pronto_text: str) -> list[Fraction]:
    """Decode a raw `0000` Pronto Hex string into exact alternating `[mark_us, space_us, ...]`."""
    words = [w for w in pronto_text.strip().split() if w]
    if len(words) < 6 or (len(words) % 2) != 0:
        raise ValueError("Pronto Hex requires a 4-word header plus at least one mark/space word pair")
    for w in words:
        if re.fullmatch(r"[0-9A-Fa-f]{4}", w) is None:
            raise ValueError(f"Pronto Hex token {w!r} must be an unsigned 4-digit hex word")
    vals = [int(w, 16) for w in words]
    if vals[0] != 0x0000 or vals[1] <= 0:
        raise ValueError("Pronto Hex must start with 0000 and a positive carrier frequency divisor")
    pronto_clock_hz = 4_145_146
    carrier_hz_exact = Fraction(pronto_clock_hz, vals[1])
    carrier_hz_rounded = int(round(float(carrier_hz_exact)))
    if not (20_000 <= carrier_hz_rounded <= 60_000):
        raise ValueError(
            f"Pronto Hex carrier frequency {carrier_hz_rounded} Hz (divisor 0x{vals[1]:04X}) must be in 20..60 kHz"
        )
    pair_total = vals[2] + vals[3]
    payload = vals[4:]
    if pair_total <= 0 or len(payload) != 2 * pair_total:
        raise ValueError(f"Pronto Hex payload length {len(payload)} != expected positive {2 * pair_total}")
    if any(c <= 0 for c in payload):
        raise ValueError("Pronto Hex burst cycle counts must all be > 0")
    unit_us = Fraction(vals[1] * 1_000_000, pronto_clock_hz)
    return [Fraction(c) * unit_us for c in payload]


_NORMALIZED_SLICER_ALIASES: frozenset[str] = frozenset(
    {"", "auto", "leader_normalized", "normalized", "ratio", "pulse_ai"}
)
_FIXED_WINDOW_SLICER_ALIASES: frozenset[str] = frozenset(
    {"fixed_window", "fixed", "unnormalized"}
)
_ALL_VALID_SLICER_MODES: frozenset[str] = _NORMALIZED_SLICER_ALIASES | _FIXED_WINDOW_SLICER_ALIASES


def _to_exact_frac(val: int | float | Fraction) -> Fraction:
    return val if isinstance(val, Fraction) else Fraction(str(val))


def _has_trailing_gap_pair(
    data_pairs: list[tuple[float, float]] | list[tuple[Fraction, Fraction]],
    leader_sum: float | Fraction,
) -> bool:
    if len(data_pairs) <= 1:
        return False
    last_s = _to_exact_frac(data_pairs[-1][1])
    max_prev_s = max(_to_exact_frac(s) for _, s in data_pairs[:-1])
    ls_f = _to_exact_frac(leader_sum)
    return last_s > Fraction(12, 5) * max(Fraction(1), max_prev_s) and last_s >= Fraction(45, 100) * ls_f


def _apply_tail_check_idx(pulses_us: list[float] | list[Fraction], idx_space: int) -> bool:
    n = len(pulses_us)
    if idx_space != n - 1 or n < 6:
        return False
    p_f = [_to_exact_frac(p) for p in pulses_us]
    leader_sum = max(Fraction(1), p_f[0] + p_f[1])
    data_pairs = [(p_f[k], p_f[k + 1]) for k in range(2, n, 2)]
    return _has_trailing_gap_pair(data_pairs, leader_sum)


def _apply_drift_and_sunlight_exact(
    pulses_f: list[Fraction],
    *,
    clock_drift_pct: float | Fraction,
    mark_shrink_us: float | Fraction,
) -> list[Fraction]:
    """Exact rational coin-cell RC clock drift (`1 + drift/100`) + unclamped sunlight TSOP mark shrinkage."""
    scale = (Fraction(100) + _to_exact_frac(clock_drift_pct)) / Fraction(100)
    scaled = [p * scale for p in pulses_f]
    min_surv = _to_exact_frac(MIN_SURVIVING_PULSE_US)
    eff_delta = _to_exact_frac(mark_shrink_us)
    impaired: list[Fraction] = []
    n = len(scaled)
    for i in range(0, n, 2):
        m_val = scaled[i]
        s_val = scaled[i + 1]
        is_tail_gap = _apply_tail_check_idx(scaled, i + 1)
        new_m = m_val + eff_delta
        new_s = s_val - (Fraction(0) if is_tail_gap else eff_delta)
        impaired.append(Fraction(0) if new_m < min_surv else new_m)
        impaired.append(Fraction(0) if (not is_tail_gap and new_s < min_surv) else max(Fraction(1), new_s))
    return impaired


def _apply_drift_and_sunlight(
    pulses_us: list[float],
    *,
    clock_drift_pct: float,
    mark_shrink_us: float,
) -> list[float]:
    """Simulate coin-cell RC clock drift (`1 + drift/100`) + unclamped sunlight TSOP mark shrinkage."""
    return [
        float(v)
        for v in _apply_drift_and_sunlight_exact(
            [_to_exact_frac(p) for p in pulses_us],
            clock_drift_pct=clock_drift_pct,
            mark_shrink_us=mark_shrink_us,
        )
    ]


def _classify_pairs_leader_normalized(pulses_us: list[float] | list[Fraction]) -> list[int]:
    """Decode per-pair binary symbols using exact dimensionless shift-add leader ratios (`(m + s) / (L_m + L_s)`)."""
    if len(pulses_us) < 4:
        return [1]
    p_f = [_to_exact_frac(p) for p in pulses_us]
    min_surv = _to_exact_frac(MIN_SURVIVING_PULSE_US)
    leader_m = p_f[0]
    leader_s = p_f[1]
    leader_sum = max(Fraction(1), leader_m + leader_s)

    data_pairs = [(p_f[i], p_f[i + 1]) for i in range(2, len(p_f), 2)]
    drop_tail = _has_trailing_gap_pair(data_pairs, leader_sum)
    eval_pairs = data_pairs[:-1] if drop_tail else data_pairs
    if not eval_pairs:
        return [1]
    if leader_m < min_surv or leader_s < min_surv:
        return [-2 for _ in eval_pairs]

    # Pair sum `(m + s)` cancels TSOP mark-shrinkage + space-expansion ONLY when both mark and space survive
    # TSOP AGC envelope lock (>= 50 us); extinguished marks (`0`) fail closed as `-2` bit-drop errors!
    valid_sums = [m + s for m, s in eval_pairs if m >= min_surv and s >= min_surv]
    if not valid_sums:
        return [-2 for _ in eval_pairs]
    mid_ratio = Fraction(1, 2) * (min(valid_sums) + max(valid_sums)) / leader_sum
    shift_add_ratios = (
        Fraction(1, 8),    # leader_sum >>> 3 (NEC)
        Fraction(3, 16),   # (leader_sum >>> 3) + (leader_sum >>> 4) (Samsung32)
        Fraction(1, 4),    # leader_sum >>> 2
        Fraction(5, 16),   # (leader_sum >>> 2) + (leader_sum >>> 4) (Split-AC)
        Fraction(1, 2),    # leader_sum >>> 1 (Sony SIRC)
        Fraction(5, 4),    # leader_sum + (leader_sum >>> 2) (RC-5)
    )
    best_ratio = min(shift_add_ratios, key=lambda r: abs(r - mid_ratio))
    ref = leader_sum * best_ratio
    out_bits: list[int] = []
    for m, s in eval_pairs:
        if m < min_surv or s < min_surv:
            out_bits.append(-2)
        else:
            out_bits.append(1 if (m + s) >= ref else 0)
    return out_bits


def _classify_pairs_fixed_window(
    impaired_us: list[float] | list[Fraction],
    nominal_us: list[float] | list[Fraction],
    tolerance_pct: float | Fraction = 10.0,
) -> list[int]:
    """Simulate a brittle fixed `±10%` nominal mark-and-space window slicer (`1` if within window, `-1` on reject)."""
    tol = _to_exact_frac(tolerance_pct) / Fraction(100)
    imp_f = [_to_exact_frac(p) for p in impaired_us]
    nom_f = [_to_exact_frac(p) for p in nominal_us]
    nom_bits = _classify_pairs_leader_normalized(nom_f)
    if len(nom_f) < 4:
        m0_ok = abs(imp_f[0] - nom_f[0]) <= tol * nom_f[0]
        return [1 if m0_ok else -1]

    # Check leader mark/space against fixed ±10% nominal leader window first!
    leader_ok = (
        abs(imp_f[0] - nom_f[0]) <= tol * nom_f[0]
        and abs(imp_f[1] - nom_f[1]) <= tol * nom_f[1]
    )
    if not leader_ok:
        return [-1 for _ in nom_bits]

    out: list[int] = []
    pair_idx = 0
    nom_data_pairs = [(nom_f[i], nom_f[i + 1]) for i in range(2, len(nom_f), 2)]
    drop_nom_tail = _has_trailing_gap_pair(nom_data_pairs, max(Fraction(1), nom_f[0] + nom_f[1]))
    n_pairs = len(nom_data_pairs)
    for k in range(n_pairs):
        if drop_nom_tail and k == n_pairs - 1:
            continue
        ni = 2 + 2 * k
        nm, ns = nom_f[ni], nom_f[ni + 1]
        im, is_ = imp_f[ni], imp_f[ni + 1]
        if abs(im - nm) <= tol * nm and abs(is_ - ns) <= tol * ns:
            out.append(nom_bits[pair_idx])
        else:
            out.append(-1)
        pair_idx += 1
    return out


def audit_pulse_capture_payload(
    raw_json_text: str,
    *,
    force_slicer_mode: str = "",
) -> dict[str, Any]:
    """Validate microsecond / Pronto pulse capture JSON and stress-test `±15%` drift + `-120 µs` sunlight shrink."""
    violations: list[str] = []

    def _bad_const(tok: str) -> Any:
        raise ValueError(f"non_finite_constant:{tok}")

    def _exact_json_decimal(num_str: str) -> Fraction:
        if len(num_str) > 65536:
            raise ValueError(f"oversized_float_token:{len(num_str)}")
        val_chk = float(num_str)
        if not math.isfinite(val_chk):
            raise ValueError(f"non_finite_float:{num_str}")
        return Fraction(num_str)

    def _safe_frac(v_in: Any) -> Fraction | None:
        if isinstance(v_in, bool):
            return None
        if isinstance(v_in, Fraction):
            return v_in
        if isinstance(v_in, int):
            if abs(v_in) > 10**18:
                return None
            return Fraction(v_in)
        if isinstance(v_in, float):
            if not math.isfinite(v_in):
                return None
            return Fraction(str(v_in))
        return None

    def _safe_float(v_in: Any) -> float | None:
        fr = _safe_frac(v_in)
        if fr is None:
            return None
        try:
            fv = float(fr)
        except OverflowError:
            return None
        return fv if math.isfinite(fv) else None

    try:
        dep_p = 0
        in_sp = False
        es_p = False
        for ch_p in raw_json_text:
            if in_sp:
                if es_p:
                    es_p = False
                elif ch_p == "\\":
                    es_p = True
                elif ch_p == '"':
                    in_sp = False
            else:
                if ch_p == '"':
                    in_sp = True
                elif ch_p in ("{", "["):
                    dep_p += 1
                    if dep_p > 128:
                        raise ValueError("json_nesting_depth_exceeds_128")
                elif ch_p in ("}", "]"):
                    dep_p = max(0, dep_p - 1)

        def _reject_dup_pulse_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            out_p: dict[str, Any] = {}
            for kp, vp in pairs:
                if kp in out_p:
                    raise ValueError(f"duplicate_json_key:{kp}")
                out_p[kp] = vp
            return out_p

        parsed = json.loads(
            raw_json_text,
            parse_constant=_bad_const,
            parse_float=_exact_json_decimal,
            object_pairs_hook=_reject_dup_pulse_keys,
        )
    except (ValueError, OverflowError, RecursionError) as exc:
        return {
            "pulse_count": 0,
            "violations": [f"INVALID_OR_OVERFLOW_PULSE_CAPTURE:{exc}"],
        }

    slicer_mode = force_slicer_mode.strip().lower()
    tol_exact: Fraction = Fraction(10)
    raw_list: Any = None

    if isinstance(parsed, list):
        raw_list = parsed
    elif isinstance(parsed, dict):
        if "unnormalized_fixed_window" in parsed and not isinstance(parsed["unnormalized_fixed_window"], bool):
            return {
                "pulse_count": 0,
                "violations": ["INVALID_OR_OVERFLOW_PULSE_CAPTURE:invalid_unnormalized_fixed_window_flag"],
            }
        seen_json_modes: list[str] = []
        for mk in ("slicer_mode", "threshold_mode"):
            if mk in parsed:
                if not isinstance(parsed[mk], str):
                    return {
                        "pulse_count": 0,
                        "violations": [f"INVALID_OR_OVERFLOW_PULSE_CAPTURE:invalid_{mk}_type"],
                    }
                mv = parsed[mk].strip().lower()
                if mv not in _ALL_VALID_SLICER_MODES:
                    return {
                        "pulse_count": 0,
                        "violations": [f"INVALID_OR_OVERFLOW_PULSE_CAPTURE:unknown_{mk}={mv}"],
                    }
                if mv in _FIXED_WINDOW_SLICER_ALIASES:
                    seen_json_modes.append("fixed_window")
                elif mv in _NORMALIZED_SLICER_ALIASES - {"", "auto"}:
                    seen_json_modes.append("leader_normalized")
        if parsed.get("unnormalized_fixed_window") is True:
            seen_json_modes.append("fixed_window")
        if len(set(seen_json_modes)) > 1:
            return {
                "pulse_count": 0,
                "violations": ["INVALID_OR_OVERFLOW_PULSE_CAPTURE:contradictory_slicer_and_threshold_modes"],
            }
        if not slicer_mode and seen_json_modes:
            slicer_mode = seen_json_modes[0]
        if "fixed_window_tolerance_pct" in parsed:
            tol_fr = _safe_frac(parsed["fixed_window_tolerance_pct"])
            if tol_fr is None or tol_fr <= Fraction(0) or tol_fr > Fraction(25):
                return {
                    "pulse_count": 0,
                    "violations": [
                        "INVALID_OR_OVERFLOW_PULSE_CAPTURE:invalid_or_ambiguous_fixed_window_tolerance_pct_must_be_in_0_to_25"
                    ],
                }
            tol_exact = tol_fr
        if "pronto_hex" in parsed:
            raw_ph = parsed.get("pronto_hex")
            if not isinstance(raw_ph, str) or not raw_ph.strip():
                return {
                    "pulse_count": 0,
                    "violations": ["INVALID_OR_OVERFLOW_PULSE_CAPTURE:invalid_pronto_hex:expected_non_empty_string"],
                }
            try:
                decoded_pronto = _decode_pronto_hex_to_us(raw_ph)
            except ValueError as exc:
                return {
                    "pulse_count": 0,
                    "violations": [f"INVALID_OR_OVERFLOW_PULSE_CAPTURE:invalid_pronto_hex:{exc}"],
                }
            if len(decoded_pronto) < 4 or (len(decoded_pronto) % 2) != 0 or len(decoded_pronto) > MAX_CLONE_PULSES:
                return {
                    "pulse_count": len(decoded_pronto),
                    "violations": [
                        f"INVALID_OR_OVERFLOW_PULSE_CAPTURE:pronto_hex_bounds_invalid:len={len(decoded_pronto)}"
                    ],
                }
            if any(
                (
                    _safe_frac(pv) is None
                    or (_safe_frac(pv) or Fraction(0)) < _to_exact_frac(MIN_PULSE_FLOOR_US)
                    or (_safe_frac(pv) or Fraction(0))
                    > (_to_exact_frac(MAX_TAIL_GAP_US) if idx_pv == len(decoded_pronto) - 1 else _to_exact_frac(MAX_ACTIVE_PULSE_US))
                )
                for idx_pv, pv in enumerate(decoded_pronto)
            ):
                return {
                    "pulse_count": len(decoded_pronto),
                    "violations": ["INVALID_OR_OVERFLOW_PULSE_CAPTURE:pronto_hex_sub_carrier_or_out_of_range_us"],
                }
            if "pulses_us" in parsed or "pulses" in parsed:
                raw_list = parsed.get("pulses_us", parsed.get("pulses"))
                if not isinstance(raw_list, list) or len(raw_list) != len(decoded_pronto):
                    return {
                        "pulse_count": len(decoded_pronto),
                        "violations": [
                            "INVALID_OR_OVERFLOW_PULSE_CAPTURE:pronto_hex_length_mismatch_with_pulses_us"
                        ],
                    }
                for idx_cmp, (p_dec, p_raw) in enumerate(zip(decoded_pronto, raw_list)):
                    fr_raw = _safe_frac(p_raw)
                    fr_dec = _to_exact_frac(p_dec)
                    if fr_raw is None or abs(fr_dec - fr_raw) > max(Fraction(50), Fraction(1, 20) * abs(fr_raw)):
                        return {
                            "pulse_count": len(decoded_pronto),
                            "violations": [
                                f"INVALID_OR_OVERFLOW_PULSE_CAPTURE:pronto_hex_contradicts_pulses_us_at_{idx_cmp}"
                            ],
                        }
                raw_list = decoded_pronto
            else:
                raw_list = decoded_pronto
        else:
            raw_list = parsed.get("pulses_us", parsed.get("pulses"))

        if "pulses_us" in parsed and "pulses" in parsed:
            p_a = parsed["pulses_us"]
            p_b = parsed["pulses"]
            if not isinstance(p_a, list) or not isinstance(p_b, list) or len(p_a) != len(p_b):
                return {
                    "pulse_count": 0,
                    "violations": ["INVALID_OR_OVERFLOW_PULSE_CAPTURE:mismatched_pulses_us_and_pulses_arrays"],
                }
            for idx_pb, (item_pa, item_pb) in enumerate(zip(p_a, p_b)):
                fr_pa = _safe_frac(item_pa)
                fr_pb = _safe_frac(item_pb)
                max_sec_f = _to_exact_frac(MAX_TAIL_GAP_US) if (idx_pb == len(p_b) - 1 and len(p_b) >= 4 and (len(p_b) % 2) == 0) else _to_exact_frac(MAX_ACTIVE_PULSE_US)
                if (
                    fr_pa is None
                    or fr_pb is None
                    or fr_pb < _to_exact_frac(MIN_PULSE_FLOOR_US)
                    or fr_pb > max_sec_f
                    or abs(fr_pa - fr_pb) > max(Fraction(5), Fraction(1, 50) * abs(fr_pa))
                ):
                    return {
                        "pulse_count": len(p_b),
                        "violations": [f"INVALID_OR_OVERFLOW_PULSE_CAPTURE:contradictory_or_invalid_secondary_pulses_at_{idx_pb}"],
                    }
    else:
        return {
            "pulse_count": 0,
            "violations": ["INVALID_OR_OVERFLOW_PULSE_CAPTURE:expected_json_list_or_object"],
        }

    if not isinstance(raw_list, list) or len(raw_list) == 0:
        return {
            "pulse_count": 0,
            "violations": ["INVALID_OR_OVERFLOW_PULSE_CAPTURE:empty_pulse_burst"],
        }

    candidate_raw_lists: list[list[Any]] = []
    if isinstance(raw_list, list):
        candidate_raw_lists.append(raw_list)
    if isinstance(parsed, dict):
        for sec_k in ("pulses_us", "pulses"):
            sec_l = parsed.get(sec_k)
            if isinstance(sec_l, list) and all(sec_l is not ex_l for ex_l in candidate_raw_lists):
                candidate_raw_lists.append(sec_l)

    pulses: list[float] = []
    pulses_exact: list[Fraction] = []
    min_floor_f = _to_exact_frac(MIN_PULSE_FLOOR_US)
    max_tail_f = _to_exact_frac(MAX_TAIL_GAP_US)
    max_act_f = _to_exact_frac(MAX_ACTIVE_PULSE_US)
    n_raw = len(raw_list)
    for idx, item in enumerate(raw_list):
        fr_val = _safe_frac(item)
        fval = _safe_float(item)
        if fr_val is None or fval is None:
            violations.append(f"INVALID_OR_OVERFLOW_PULSE_CAPTURE:non_numeric_or_overflow_pulse_at_{idx}")
            continue
        max_allowed_f = max_tail_f if (idx == n_raw - 1 and n_raw >= 6 and (n_raw % 2) == 0) else max_act_f
        if fr_val < min_floor_f or fr_val > max_allowed_f:
            violations.append(f"INVALID_OR_OVERFLOW_PULSE_CAPTURE:sub_carrier_or_out_of_range_us_at_{idx}")
            continue
        pulses.append(fval)
        pulses_exact.append(fr_val)

    if len(raw_list) < 4:
        violations.append(f"INVALID_OR_OVERFLOW_PULSE_CAPTURE:too_few_pulses={len(raw_list)}<4")
    if len(raw_list) % 2 != 0:
        violations.append(f"INVALID_OR_OVERFLOW_PULSE_CAPTURE:odd_pulse_count={len(raw_list)}")
    if len(raw_list) > MAX_CLONE_PULSES:
        violations.append(
            f"INVALID_OR_OVERFLOW_PULSE_CAPTURE:pulse_overflow={len(raw_list)}>max={MAX_CLONE_PULSES}"
        )

    if not violations and len(pulses_exact) >= 4:
        has_tail = _apply_tail_check_idx(pulses_exact, len(pulses_exact) - 1)
        if pulses_exact[-1] > max_act_f and not has_tail:
            violations.append(
                f"INVALID_OR_OVERFLOW_PULSE_CAPTURE:sub_carrier_or_out_of_range_us_at_{len(pulses_exact) - 1}"
            )
        active_pulses = pulses_exact[:-1] if has_tail else pulses_exact
        active_pairs = [
            (pulses_exact[k], pulses_exact[k + 1])
            for k in range(0, len(pulses_exact) - (2 if has_tail else 0), 2)
        ]
        is_valid_manchester_1t = (
            has_tail
            and len(pulses_exact) >= 14
            and Fraction(350) <= min(active_pulses)
            and max(active_pulses) <= Fraction(1500)
        )
        if not is_valid_manchester_1t:
            if max(active_pulses) < Fraction(27, 20) * min(active_pulses):
                violations.append("INVALID_OR_OVERFLOW_PULSE_CAPTURE:flatlined_zero_contrast_pulse_burst")
            elif len(active_pairs) >= 2:
                p_sums = [m_p + s_p for m_p, s_p in active_pairs]
                p_marks = [m_p for m_p, _ in active_pairs]
                p_spaces = [s_p for _, s_p in active_pairs]
                if (
                    max(p_sums) < Fraction(23, 20) * min(p_sums)
                    and max(p_marks) < Fraction(23, 20) * min(p_marks)
                    and max(p_spaces) < Fraction(23, 20) * min(p_spaces)
                ):
                    violations.append("INVALID_OR_OVERFLOW_PULSE_CAPTURE:flatlined_zero_contrast_pulse_burst")

    if violations:
        return {
            "pulse_count": len(raw_list),
            "pair_count": len(raw_list) // 2,
            "violations": violations,
        }

    # Physical stress test: ±15% coin-cell RC oscillator drift + -120 us sunlight TSOP mark shrinkage
    golden_bits = _classify_pairs_leader_normalized(pulses_exact)
    if not golden_bits:
        return {
            "pulse_count": len(pulses),
            "pair_count": len(pulses) // 2,
            "violations": ["INVALID_OR_OVERFLOW_PULSE_CAPTURE:zero_decoded_data_bits"],
        }
    norm_hits = 0
    fixed_hits = 0
    norm_total_bits = 0
    fixed_total_bits = 0
    for drift_pct in (Fraction(-15), Fraction(15)):
        impaired_exact = _apply_drift_and_sunlight_exact(
            pulses_exact,
            clock_drift_pct=drift_pct,
            mark_shrink_us=Fraction(-120),
        )
        norm_pred = _classify_pairs_leader_normalized(impaired_exact)
        fixed_pred = _classify_pairs_fixed_window(impaired_exact, pulses_exact, tolerance_pct=tol_exact)
        trial_n = max(len(golden_bits), len(norm_pred))
        trial_f = max(len(golden_bits), len(fixed_pred))
        norm_total_bits += trial_n
        fixed_total_bits += trial_f
        for idx_b in range(min(len(golden_bits), len(norm_pred))):
            if norm_pred[idx_b] == golden_bits[idx_b]:
                norm_hits += 1
        for idx_b in range(min(len(golden_bits), len(fixed_pred))):
            if fixed_pred[idx_b] == golden_bits[idx_b]:
                fixed_hits += 1

    norm_rec = round(norm_hits / float(max(1, norm_total_bits)), 4)
    fixed_rec = round(fixed_hits / float(max(1, fixed_total_bits)), 4)
    if slicer_mode not in _ALL_VALID_SLICER_MODES:
        return {
            "pulse_count": len(pulses),
            "pair_count": len(pulses) // 2,
            "slicer_mode": slicer_mode,
            "leader_normalized_recovery": norm_rec,
            "fixed_window_recovery": fixed_rec,
            "violations": [*violations, f"INVALID_OR_OVERFLOW_PULSE_CAPTURE:unknown_slicer_mode:{slicer_mode}"],
        }
    active_mode = "fixed_window" if slicer_mode in _FIXED_WINDOW_SLICER_ALIASES else "leader_normalized"
    if len(candidate_raw_lists) > 1:
        for alt_list in candidate_raw_lists[1:]:
            alt_exact: list[Fraction] = []
            alt_bad = False
            n_alt = len(alt_list)
            for idx_a, item_a in enumerate(alt_list):
                fr_a = _safe_frac(item_a)
                max_a = max_tail_f if (idx_a == n_alt - 1 and n_alt >= 6 and (n_alt % 2) == 0) else max_act_f
                if fr_a is None or fr_a < min_floor_f or fr_a > max_a:
                    violations.append(f"INVALID_OR_OVERFLOW_PULSE_CAPTURE:sub_carrier_or_out_of_range_us_at_{idx_a}")
                    alt_bad = True
                    break
                alt_exact.append(fr_a)
            if alt_bad or len(alt_exact) < 4 or (len(alt_exact) % 2) != 0 or len(alt_exact) > MAX_CLONE_PULSES:
                if not alt_bad:
                    violations.append("INVALID_OR_OVERFLOW_PULSE_CAPTURE:secondary_pulses_bounds_invalid")
                continue
            alt_has_tail = _apply_tail_check_idx(alt_exact, len(alt_exact) - 1)
            if alt_exact[-1] > max_act_f and not alt_has_tail:
                violations.append(
                    f"INVALID_OR_OVERFLOW_PULSE_CAPTURE:sub_carrier_or_out_of_range_us_at_{len(alt_exact) - 1}"
                )
                continue
            alt_act = alt_exact[:-1] if alt_has_tail else alt_exact
            alt_pairs = [
                (alt_exact[k_a], alt_exact[k_a + 1])
                for k_a in range(0, len(alt_exact) - (2 if alt_has_tail else 0), 2)
            ]
            alt_is_manchester_1t = (
                alt_has_tail
                and len(alt_exact) >= 14
                and Fraction(350) <= min(alt_act)
                and max(alt_act) <= Fraction(1500)
            )
            if not alt_is_manchester_1t:
                if max(alt_act) < Fraction(27, 20) * min(alt_act):
                    violations.append("INVALID_OR_OVERFLOW_PULSE_CAPTURE:flatlined_zero_contrast_pulse_burst")
                    continue
                if len(alt_pairs) >= 2:
                    ap_sums = [m_p + s_p for m_p, s_p in alt_pairs]
                    ap_marks = [m_p for m_p, _ in alt_pairs]
                    ap_spaces = [s_p for _, s_p in alt_pairs]
                    if (
                        max(ap_sums) < Fraction(23, 20) * min(ap_sums)
                        and max(ap_marks) < Fraction(23, 20) * min(ap_marks)
                        and max(ap_spaces) < Fraction(23, 20) * min(ap_spaces)
                    ):
                        violations.append("INVALID_OR_OVERFLOW_PULSE_CAPTURE:flatlined_zero_contrast_pulse_burst")
                        continue
            alt_golden = _classify_pairs_leader_normalized(alt_exact)
            if not alt_golden:
                violations.append("INVALID_OR_OVERFLOW_PULSE_CAPTURE:zero_decoded_data_bits")
                continue
            a_nh = a_fh = a_nt = a_ft = 0
            for d_pct in (Fraction(-15), Fraction(15)):
                imp_a = _apply_drift_and_sunlight_exact(
                    alt_exact,
                    clock_drift_pct=d_pct,
                    mark_shrink_us=Fraction(-120),
                )
                np_a = _classify_pairs_leader_normalized(imp_a)
                fp_a = _classify_pairs_fixed_window(imp_a, alt_exact, tolerance_pct=tol_exact)
                a_nt += max(len(alt_golden), len(np_a))
                a_ft += max(len(alt_golden), len(fp_a))
                for ib_a in range(min(len(alt_golden), len(np_a))):
                    if np_a[ib_a] == alt_golden[ib_a]:
                        a_nh += 1
                for ib_a in range(min(len(alt_golden), len(fp_a))):
                    if fp_a[ib_a] == alt_golden[ib_a]:
                        a_fh += 1
            norm_rec = min(norm_rec, round(a_nh / float(max(1, a_nt)), 4))
            fixed_rec = min(fixed_rec, round(a_fh / float(max(1, a_ft)), 4))

    active_rec = fixed_rec if active_mode == "fixed_window" else norm_rec

    if active_rec < DRIFT_RECOVERY_FLOOR:
        violations.append(
            f"INVALID_OR_OVERFLOW_PULSE_CAPTURE:drift_sunlight_recovery_collapse={active_rec:.2f}<{DRIFT_RECOVERY_FLOOR:.2f}:mode={active_mode}"
        )
    violations = list(dict.fromkeys(violations))

    return {
        "pulse_count": len(pulses),
        "pair_count": len(pulses) // 2,
        "slicer_mode": active_mode,
        "leader_normalized_recovery": norm_rec,
        "fixed_window_recovery": fixed_rec,
        "violations": violations,
    }


def evaluate_protocol_dsp_gate(
    *,
    sv_text: str | None = None,
    require_guards: bool = False,
    pulses_json_text: str | None = None,
    slicer_mode: str = "",
) -> dict[str, Any]:
    """Run streaming RF/IR DSP RTL and microsecond pulse-capture gates."""
    violations: list[str] = []
    prescriptions: list[str] = []
    report: dict[str, Any] = {}

    clean_mode = str(slicer_mode or "").strip().lower()
    if clean_mode not in _ALL_VALID_SLICER_MODES:
        violations.append(f"INVALID_OR_OVERFLOW_PULSE_CAPTURE:unknown_slicer_mode:{clean_mode}")

    if sv_text is not None:
        sv_res = audit_streaming_dsp_sv(sv_text, require_guards=require_guards)
        report["streaming_dsp_audit"] = sv_res
        violations.extend(sv_res["violations"])

    if pulses_json_text is not None:
        p_res = audit_pulse_capture_payload(pulses_json_text, force_slicer_mode=clean_mode)
        report["pulse_capture_audit"] = p_res
        violations.extend(p_res["violations"])

    dedup = list(dict.fromkeys(violations))
    if any(v.startswith("MULTIPLIER_IN_STREAMING_DSP") for v in dedup):
        prescriptions.append(
            "Eliminate *, /, %, and ** in streaming DSP; use unrolled shift-add CORDIC (`x - (y >>> i)`) and power-of-two boxcar/leader shifts."
        )
    if any(v.startswith("MISSING_GLITCH_OR_INTEGRITY_GUARD") for v in dedup):
        prescriptions.append(
            "Precede edge/symbol capture with a 3-tap majority or blanking glitch filter and gate `frame_valid` on CRC-8 or byte-complement (`^ == 8'hFF`) integrity."
        )
    if any(v.startswith("INVALID_OR_OVERFLOW_PULSE_CAPTURE") for v in dedup):
        prescriptions.append(
            "Supply an even 2..136-element (<=68-pair) array of finite positive microsecond pulses and normalize thresholds against the captured leader (`leader_sum >>> 3`) rather than fixed windows."
        )
    if any(v.startswith("STRUCTURAL_RTL_SYNTAX_DEFECT") for v in dedup):
        prescriptions.append(
            "Ensure every SystemVerilog file contains balanced module ... endmodule declarations with valid headers."
        )

    regime = "TAPEOUT_READY"
    if any(v.startswith("MULTIPLIER_IN_STREAMING_DSP") for v in dedup):
        regime = "DSP_MULTIPLIER_TRAP"
    elif any(
        v.startswith("INVALID_OR_OVERFLOW_PULSE_CAPTURE")
        or v.startswith("MISSING_GLITCH_OR_INTEGRITY_GUARD")
        for v in dedup
    ):
        regime = "BIT_EXACT_PARITY_DRIFT"
    elif any(v.startswith("STRUCTURAL_RTL_SYNTAX_DEFECT") for v in dedup):
        regime = "PHYSICAL_DRC_LVS_VIOLATION"
    elif dedup:
        regime = "BIT_EXACT_PARITY_DRIFT"

    return {
        "passed": len(dedup) == 0,
        "regime": regime,
        "violations": dedup,
        "prescriptions": prescriptions,
        **report,
    }


def _demo_nec_pulses_us(addr: int = 0x00, cmd: int = 0x45) -> list[float]:
    pulses: list[float] = [9000.0, 4500.0]
    for byte_val in (addr, (~addr) & 0xFF, cmd, (~cmd) & 0xFF):
        for bit_idx in range(8):
            bit = (byte_val >> bit_idx) & 1
            pulses.append(562.0)
            pulses.append(1687.5 if bit else 562.0)
    pulses.extend((562.0, 8000.0))
    return pulses


def run_demo() -> dict[str, Any]:
    """Run built-in positive and negative streaming DSP & 38 kHz pulse-cloner self-tests."""
    clean_sv = """`timescale 1ns/1ps
module demo_ir_front_end (
  input  wire        clk,
  input  wire        ir_rx_n,
  input  wire [31:0] frame_bits,
  output wire        maj_rx_n,
  output wire [11:0] nec_ref,
  output wire        integrity_ok
);
  reg rx_tap0, rx_tap1, rx_tap2;
  always @(posedge clk) begin
    rx_tap0 <= ir_rx_n;
    rx_tap1 <= rx_tap0;
    rx_tap2 <= rx_tap1;
  end
  assign maj_rx_n = (rx_tap0 & rx_tap1) | (rx_tap1 & rx_tap2) | (rx_tap0 & rx_tap2);
  wire [11:0] leader_sum = 12'd844;
  assign nec_ref = leader_sum >> 3;
  assign integrity_ok = ((frame_bits[7:0] ^ frame_bits[15:8]) == 8'hFF) &&
                        ((frame_bits[23:16] ^ frame_bits[31:24]) == 8'hFF);
endmodule
"""
    nec_pulses = _demo_nec_pulses_us()
    clean_res = evaluate_protocol_dsp_gate(
        sv_text=clean_sv,
        require_guards=True,
        pulses_json_text=json.dumps({"pulses_us": nec_pulses}, allow_nan=False),
    )

    bad_mul_res = evaluate_protocol_dsp_gate(
        sv_text="module bad_dsp(input wire [9:0] x, output wire [19:0] y); assign y = x * 10'd3; endmodule\n"
    )
    bad_guard_res = evaluate_protocol_dsp_gate(
        sv_text="module bare_dec(input wire ir_rx_n, output wire valid); assign valid = ~ir_rx_n; endmodule\n",
        require_guards=True,
    )
    bad_nan_res = evaluate_protocol_dsp_gate(pulses_json_text='{"pulses_us": [9000.0, NaN]}')
    bad_overflow_res = evaluate_protocol_dsp_gate(
        pulses_json_text=json.dumps({"pulses_us": [560.0] * 200}, allow_nan=False)
    )
    bad_fixed_win_res = evaluate_protocol_dsp_gate(
        pulses_json_text=json.dumps({"pulses_us": nec_pulses, "threshold_mode": "fixed_window"}, allow_nan=False)
    )

    ok = (
        clean_res["passed"]
        and any(v.startswith("MULTIPLIER_IN_STREAMING_DSP") for v in bad_mul_res["violations"])
        and any(v.startswith("MISSING_GLITCH_OR_INTEGRITY_GUARD") for v in bad_guard_res["violations"])
        and any(v.startswith("INVALID_OR_OVERFLOW_PULSE_CAPTURE") for v in bad_nan_res["violations"])
        and any(v.startswith("INVALID_OR_OVERFLOW_PULSE_CAPTURE") for v in bad_overflow_res["violations"])
        and any(v.startswith("INVALID_OR_OVERFLOW_PULSE_CAPTURE") for v in bad_fixed_win_res["violations"])
    )
    return {
        "passed": ok,
        "clean_dsp_and_capture_passed": clean_res["passed"],
        "leader_normalized_recovery": clean_res["pulse_capture_audit"]["leader_normalized_recovery"],
        "fixed_window_recovery": clean_res["pulse_capture_audit"]["fixed_window_recovery"],
        "multiplier_trap_caught": not bad_mul_res["passed"],
        "missing_guards_caught": not bad_guard_res["passed"],
        "nan_capture_caught": not bad_nan_res["passed"],
        "overflow_200_pulses_caught": not bad_overflow_res["passed"],
        "fixed_window_drift_collapse_caught": not bad_fixed_win_res["passed"],
    }


class _JsonArgumentParser(argparse.ArgumentParser):
    """Fail-closed ArgumentParser emitting structured exit-2 JSON on stdout for CLI errors."""

    def error(self, message: str) -> NoReturn:
        err_payload = {
            "passed": False,
            "regime": "BIT_EXACT_PARITY_DRIFT",
            "violations": [f"CLI_USAGE_ERROR:{message}"],
            "prescriptions": [
                "Pass valid CLI flags (--sv <file.sv>, --pulses-json <capture.json>, or --demo). Run with --help for usage."
            ],
        }
        print(json.dumps(err_payload, indent=2, sort_keys=True, allow_nan=False))
        self.exit(status=2)


def build_parser() -> argparse.ArgumentParser:
    parser = _JsonArgumentParser(
        description="Standalone streaming RF/IR protocol DSP & 38 kHz cloner pulse gate (exits 2 on any defect)."
    )
    parser.add_argument("--sv", default=None, help="Path to streaming RF/IR DSP or cloner SystemVerilog (.sv)")
    parser.add_argument(
        "--require-guards",
        action="store_true",
        help="Require explicit glitch majority/blanking filter and frame CRC/complement integrity guard",
    )
    parser.add_argument(
        "--pulses-json",
        default=None,
        help="Optional microsecond pulse array or Pronto Hex capture JSON file",
    )
    parser.add_argument(
        "--slicer-mode",
        default="",
        help="Optional slicer mode override for --pulses-json: leader_normalized or fixed_window",
    )
    parser.add_argument("--out", default=None, help="Optional path to write JSON audit report")
    parser.add_argument("--demo", action="store_true", help="Run built-in positive and negative self-tests")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.demo:
        if args.sv is not None or args.pulses_json is not None:
            parser.error("--demo cannot be combined with audit inputs")
        summary = run_demo()
        print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
        return 0 if summary["passed"] else 2

    if args.sv is None and args.pulses_json is None:
        parser.error("provide at least one of --sv, --pulses-json, or --demo")

    pre_violations: list[str] = []
    pre_prescriptions: list[str] = []
    sv_text: str | None = None
    if args.sv is not None:
        if not str(args.sv).strip():
            pre_violations.append("SV_FILE_NOT_FOUND:empty_sv_path")
            pre_prescriptions.append("Pass a non-empty readable SystemVerilog file path to --sv.")
        else:
            sp = Path(args.sv).resolve()
            if not sp.is_file():
                pre_violations.append(f"SV_FILE_NOT_FOUND:{sp}")
                pre_prescriptions.append("Pass a valid readable SystemVerilog file path to --sv.")
            else:
                try:
                    sv_text = sp.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError) as exc:
                    pre_violations.append(f"SV_FILE_UNREADABLE:{exc}")
                    pre_prescriptions.append("Pass a valid UTF-8 SystemVerilog file path to --sv.")

    pulses_text: str | None = None
    if args.pulses_json is not None:
        if not str(args.pulses_json).strip():
            pre_violations.append("INVALID_OR_OVERFLOW_PULSE_CAPTURE:empty_pulses_json_path")
            pre_prescriptions.append("Pass a non-empty readable pulse capture JSON file path to --pulses-json.")
        else:
            pp = Path(args.pulses_json).resolve()
            if not pp.is_file():
                pre_violations.append(f"INVALID_OR_OVERFLOW_PULSE_CAPTURE:file_not_found:{pp}")
                pre_prescriptions.append("Pass a valid readable pulse capture JSON file path to --pulses-json.")
            else:
                try:
                    pulses_text = pp.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError) as exc:
                    pre_violations.append(f"INVALID_OR_OVERFLOW_PULSE_CAPTURE:unreadable_json:{exc}")
                    pre_prescriptions.append("Pass a valid UTF-8 JSON file path to --pulses-json.")

    try:
        res = evaluate_protocol_dsp_gate(
            sv_text=sv_text,
            require_guards=bool(args.require_guards),
            pulses_json_text=pulses_text,
            slicer_mode=args.slicer_mode,
        )
    except (ValueError, TypeError, KeyError, OverflowError, RuntimeError, RecursionError, OSError) as exc:
        fast_mul_dsp = False
        if sv_text is not None:
            try:
                fast_mul_dsp = audit_streaming_dsp_sv(sv_text)["dsp_operator_count"] > 0
            except (ValueError, TypeError, RecursionError):
                fast_mul_dsp = False
        err_v_dsp = [*pre_violations]
        if fast_mul_dsp:
            err_v_dsp.insert(0, "MULTIPLIER_IN_STREAMING_DSP:operator_detected")
        err_v_dsp.append(f"PROTOCOL_DSP_GATE_FAILED:{exc}")
        err = {
            "passed": False,
            "regime": "DSP_MULTIPLIER_TRAP" if fast_mul_dsp else "BIT_EXACT_PARITY_DRIFT",
            "violations": err_v_dsp,
            "prescriptions": [*pre_prescriptions, "Inspect --sv and --pulses-json inputs for malformed syntax or values."],
        }
        print(json.dumps(err, indent=2, sort_keys=True, allow_nan=False))
        return 2

    if pre_violations:
        merged_v = list(dict.fromkeys([*res["violations"], *pre_violations]))
        merged_p = list(dict.fromkeys([*res["prescriptions"], *pre_prescriptions]))
        res["violations"] = merged_v
        res["prescriptions"] = merged_p
        res["passed"] = False
        if any(v.startswith("MULTIPLIER_IN_STREAMING_DSP") for v in merged_v):
            res["regime"] = "DSP_MULTIPLIER_TRAP"
        else:
            res["regime"] = "BIT_EXACT_PARITY_DRIFT"

    if args.out is not None:
        if not str(args.out).strip():
            keep_p1_dsp = res.get("regime") == "DSP_MULTIPLIER_TRAP"
            err = {
                "passed": False,
                "regime": "DSP_MULTIPLIER_TRAP" if keep_p1_dsp else "BIT_EXACT_PARITY_DRIFT",
                "violations": [*res.get("violations", ()), "CLI_OUTPUT_WRITE_FAILED:empty_out_path"],
                "prescriptions": [*res.get("prescriptions", ()), "Pass a non-empty writable output path to --out."],
            }
            print(json.dumps(err, indent=2, sort_keys=True, allow_nan=False))
            return 2
        try:
            out_p = Path(args.out).resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        except OSError as exc:
            keep_p1_dsp = res.get("regime") == "DSP_MULTIPLIER_TRAP"
            err = {
                "passed": False,
                "regime": "DSP_MULTIPLIER_TRAP" if keep_p1_dsp else "BIT_EXACT_PARITY_DRIFT",
                "violations": [*res.get("violations", ()), f"CLI_OUTPUT_WRITE_FAILED:{exc}"],
                "prescriptions": [*res.get("prescriptions", ()), "Pass a writable output path to --out."],
            }
            print(json.dumps(err, indent=2, sort_keys=True, allow_nan=False))
            return 2
    print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
    return 0 if res["passed"] else 2


if __name__ == "__main__":
    _cli_parser = build_parser()
    _rc = main()
    _cli_parser.exit(status=_rc)
