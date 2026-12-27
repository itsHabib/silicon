#!/usr/bin/env python3
"""Standalone Zero-Dependency Gate for K=6 LUT-LogicNet SystemVerilog & Feature Datasets.

Works 100% standalone using only the Python standard library (plus optional `yosys` when
`--verify-yosys` is passed), even when copied outside the repository into `$HOME/.claude/skills/`
or `$HOME/.codex/skills/`. Exits 0 with a JSON audit report when clean, and exits 2 with
machine-readable JSON violation codes on any hardware or split-hygiene defect.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, NoReturn

TRIVIAL_GROUP_KEYS: frozenset[str] = frozenset(
    {
        "",
        "class",
        "cohort",
        "dataset_split",
        "features",
        "fold",
        "id",
        "idx",
        "index",
        "label",
        "line",
        "line_no",
        "line_number",
        "partition",
        "rand",
        "random",
        "random_split",
        "record_id",
        "row",
        "row_id",
        "sample_id",
        "sample_index",
        "split",
        "subset",
        "target",
        "y",
    }
)

_UNSIGNED_SIZED_LIT_RE = re.compile(
    r"(?:\b\d+\s*'|(?<!\w)')[bBoOdDhH]\s*[0-9a-fA-FxXzZ_?]+\b|(?<!\w)'[01xXzZ]\b"
)
_NEG_THRESHOLD_RE = re.compile(
    r"(?:<=|<|>=|>)\s*-\s*(?:(?:\d+\s*'|')[sS]?[bBoOdDhH]\s*[0-9a-fA-FxXzZ_]+|\d+)\b"
)
_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
_SV_KEYWORDS: frozenset[str] = frozenset(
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


def strip_sv_non_code(
    sv_text: str,
    initial_defines: dict[str, str | None] | None = None,
) -> str:
    """Strip comments, strings, timescale lines, sensitivity `@*`/`@(*)`, attributes, `.*` ports, and escaped IDs.

    Preserves exact newline positions so line numbers remain 1-to-1 with source.
    """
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
            elif re.fullmatch(r"\\[A-Za-z_][A-Za-z0-9_]*", raw_esc) and raw_esc[1:] not in _SV_KEYWORDS:
                out.append(raw_esc[1:])
            elif re.match(
                r"^\\(?:\$_?(?:mul|div|mod|pow|macc)\w*|SB_MAC16|DSP48[A-Z0-9_]*|MULT18X18[A-Z0-9_]*)",
                raw_esc,
                flags=re.I,
            ):
                m_hd_l = re.match(r"^\\(\$?[A-Za-z0-9_]+)", raw_esc)
                out.append(m_hd_l.group(1) if m_hd_l else raw_esc[1:])
            elif "latch" in raw_esc.lower():
                out.append(esc_map.setdefault(raw_esc, f"DLATCH_ESC_{len(esc_map)}"))
            else:
                out.append(esc_map.setdefault(raw_esc, f"__sv_esc_{len(esc_map)}__"))
            i = j
        else:
            out.append(ch)
            i += 1

    cleaned = "".join(out)
    # Strip compiler directives that legitimately contain `/` (such as `timescale 1ns/1ps)
    cleaned = re.sub(r"(?m)^([ \t]*)`timescale\b[^\n]*", r"\1", cleaned)
    # Neutralize combinational sensitivity wildcards BEFORE `(* ... *)` attribute stripping, preserving newlines
    cleaned = re.sub(
        r"@\s*\(\s*\*\s*\)",
        lambda m: "@(__sv_wild_star__)" + ("\n" * m.group(0).count("\n")),
        cleaned,
    )
    cleaned = re.sub(r"@(\s*)\*", r"@\1(__sv_wild_star__)", cleaned)
    # Strip SystemVerilog `(* attr *)` synthesis attributes preserving newlines
    cleaned = re.sub(
        r"\(\*[\s\S]*?\*\)",
        lambda m: "".join("\n" if c == "\n" else " " for c in m.group(0)),
        cleaned,
    )
    # Strip package wildcard imports `import pkg::*;` and preserve wildcard named port connections `(.*)` as `.__sv_wildcard_ports__`
    cleaned = re.sub(r"::\s*\*", lambda m: m.group(0).replace("*", " "), cleaned)
    cleaned = re.sub(
        r"([,(]\s*)\.\s*\*(\s*(?=[,)]))",
        lambda m: f"{m.group(1)}.__sv_wildcard_ports__{m.group(2)}",
        cleaned,
    )
    return _preprocess_sv_conditionals_lut(cleaned, initial_defines=initial_defines)


def _preprocess_sv_conditionals_lut(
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


def _skip_balanced_parens(text: str, open_idx: int) -> int:
    """Given `text[open_idx] == '('`, return index immediately after matching `')'`."""
    n = len(text)
    depth = 0
    k = open_idx
    while k < n:
        ch = text[k]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return k + 1
        k += 1
    return n


def _extract_lvalue_signals(lhs_text: str, _depth: int = 0) -> set[str]:
    """Extract L-value targets (`a`, `a[0]`, `a[0][1]`, `a[idx[0]]`, `{a, {b, c}}`) with balanced multi-brackets."""
    if _depth > 32:
        return set()
    s = lhs_text.strip()
    if s.startswith("{") and s.endswith("}"):
        parts: list[str] = []
        b_dep = 0
        c_dep = 0
        cur_start = 1
        inner_end = len(s) - 1
        for k_i in range(1, inner_end):
            ch = s[k_i]
            if ch == "[":
                b_dep += 1
            elif ch == "]":
                b_dep = max(0, b_dep - 1)
            elif ch == "{":
                c_dep += 1
            elif ch == "}":
                c_dep = max(0, c_dep - 1)
            elif ch == "," and b_dep == 0 and c_dep == 0:
                seg = s[cur_start:k_i].strip()
                if seg:
                    parts.append(seg)
                cur_start = k_i + 1
        tail_seg = s[cur_start:inner_end].strip()
        if tail_seg:
            parts.append(tail_seg)
        nested_targets: set[str] = set()
        for part in parts:
            nested_targets |= _extract_lvalue_signals(part, _depth + 1)
        return nested_targets

    parts = [s]

    targets: set[str] = set()
    for part in parts:
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)", part)
        if not m or m.group(1) in _SV_KEYWORDS:
            continue
        base = m.group(1)
        pos = m.end()
        sels: list[str] = []
        n_p = len(part)
        while pos < n_p:
            while pos < n_p and part[pos].isspace():
                pos += 1
            if pos >= n_p or part[pos] != "[":
                break
            b_start = pos
            b_dep = 0
            while pos < n_p:
                if part[pos] == "[":
                    b_dep += 1
                elif part[pos] == "]":
                    b_dep -= 1
                    if b_dep == 0:
                        pos += 1
                        break
                pos += 1
            sels.append(re.sub(r"\s+", "", part[b_start:pos]))
        sel_joined = "".join(sels)
        targets.add(f"{base}{sel_joined}" if sel_joined else base)
    return targets


def _find_leaf_stmt_end_and_assign(
    text: str,
    start_idx: int,
) -> tuple[int, str | None, int, set[str]]:
    """Scan one leaf procedural statement `start_idx .. ;` at depth 0.

    Returns `(end_pos, assign_op, op_abs_offset, assigned_lvalue_signals)`.
    """
    n = len(text)
    p_dep = 0
    b_dep = 0
    c_dep = 0
    k = start_idx
    first_op: str | None = None
    first_op_pos = -1

    while k < n:
        ch = text[k]
        if ch == "(":
            p_dep += 1
        elif ch == ")":
            p_dep = max(0, p_dep - 1)
        elif ch == "[":
            b_dep += 1
        elif ch == "]":
            b_dep = max(0, b_dep - 1)
        elif ch == "{":
            c_dep += 1
        elif ch == "}":
            c_dep = max(0, c_dep - 1)
        elif p_dep == 0 and b_dep == 0 and c_dep == 0:
            if ch == ";":
                k += 1
                break
            if first_op is None:
                nxt = text[k + 1] if k + 1 < n else ""
                prv = text[k - 1] if k > start_idx else ""
                if ch == "<" and nxt == "=" and (k + 2 >= n or text[k + 2] != "=") and prv != "<":
                    first_op = "<="
                    first_op_pos = k
                elif (
                    ch == "="
                    and nxt != "="
                    and prv not in ("!", "<", ">", "=", "~")
                ):
                    if prv in ("+", "-", "&", "|", "^", "*", "/", "%"):
                        first_op = "op="
                        first_op_pos = k - 1
                    else:
                        first_op = "="
                        first_op_pos = k
                elif (
                    ch == "="
                    and nxt != "="
                    and k >= start_idx + 2
                    and text[k - 2 : k] in ("<<", ">>")
                    and (k < start_idx + 3 or text[k - 3] not in ("<", ">"))
                ):
                    first_op = "op="
                    first_op_pos = k - 2
                elif (
                    ch == "="
                    and nxt != "="
                    and k >= start_idx + 3
                    and text[k - 3 : k] in ("<<<", ">>>")
                ):
                    first_op = "op="
                    first_op_pos = k - 3
        k += 1

    if first_op is None or first_op_pos < 0:
        return k, None, -1, set()

    lhs_raw = text[start_idx:first_op_pos].strip()
    lhs_no_idx = re.sub(r"\[[^\]]*\]", " ", lhs_raw)
    # Guard that LHS is a genuine procedural L-value (no logical/ternary/keyword operators before `<=`/`=`)
    if not lhs_raw or re.search(r"(?:&&|\|\||\?|:|\b(?:assign|if|return|case|while|for)\b)", lhs_no_idx):
        return k, None, -1, set()
    sigs = _extract_lvalue_signals(lhs_raw)
    if not sigs:
        return k, None, -1, set()
    return k, first_op, first_op_pos, sigs


def _find_case_colon(text: str, pos: int) -> int:
    """Find the `:` terminating a case item label list at depth 0, or `-1` if none."""
    n = len(text)
    p_dep = 0
    b_dep = 0
    c_dep = 0
    q_dep = 0
    k = pos
    while k < n:
        ch = text[k]
        nxt = text[k + 1] if k + 1 < n else ""
        if ch == "(":
            p_dep += 1
        elif ch == ")":
            p_dep = max(0, p_dep - 1)
        elif ch == "[":
            b_dep += 1
        elif ch == "]":
            b_dep = max(0, b_dep - 1)
        elif ch == "{":
            c_dep += 1
        elif ch == "}":
            c_dep = max(0, c_dep - 1)
        elif p_dep == 0 and b_dep == 0 and c_dep == 0:
            if ch == "?":
                # Ignore `?` don't-care bit digits inside `casez`/`casex` based literals (`2'b1?:`, `4'h?:`)
                if not re.search(r"'[sS]?[bBoOdDhH]\s*[0-9a-fA-FxXzZ?_]*$", text[pos:k]):
                    q_dep += 1
            elif ch == ":":
                if nxt == ":":
                    k += 2
                    continue
                if q_dep > 0:
                    q_dep -= 1
                else:
                    return k
            elif ch == ";":
                return -1
        k += 1
    return -1


def _fmt_bit_idx(n_v: int) -> str:
    return str(n_v) if -1_000_000 <= n_v <= 1_000_000 else (f"-0x{-n_v:x}" if n_v < 0 else f"0x{n_v:x}")


def _split_top_default_eq_lut(text_s: str) -> tuple[str, str | None]:
    pd = bd = cd = 0
    n_s = len(text_s)
    for idx_s, ch_s in enumerate(text_s):
        if ch_s == "(":
            pd += 1
        elif ch_s == ")":
            pd = max(0, pd - 1)
        elif ch_s == "[":
            bd += 1
        elif ch_s == "]":
            bd = max(0, bd - 1)
        elif ch_s == "{":
            cd += 1
        elif ch_s == "}":
            cd = max(0, cd - 1)
        elif ch_s == "=" and pd == 0 and bd == 0 and cd == 0:
            prev_c = text_s[idx_s - 1] if idx_s > 0 else ""
            next_c = text_s[idx_s + 1] if (idx_s + 1) < n_s else ""
            if prev_c in ("=", "!", "<", ">") or next_c == "=":
                continue
            return text_s[:idx_s], text_s[idx_s + 1 :]
    return text_s, None


def _parse_const_bracket_spans(br_s: str, kc: dict[str, int] | None = None) -> list[tuple[int, int]] | None:
    s_clean = re.sub(r"\s+", "", br_s)
    if not s_clean.startswith("[") or not s_clean.endswith("]"):
        return None
    chunks = re.findall(r"\[[^\[\]]+\]", s_clean)
    if not chunks or "".join(chunks) != s_clean:
        return None
    kc_map = kc or {}
    spans: list[tuple[int, int]] = []
    for ch_b in chunks:
        inner = ch_b[1:-1]
        if "+:" in inner:
            base_s, w_s = inner.split("+:", 1)
            base_v = _eval_const_int(base_s, kc_map)
            w_v = _eval_const_int(w_s, kc_map)
            if base_v is None or w_v is None or w_v <= 0:
                return None
            spans.append((base_v, base_v + w_v - 1))
        elif "-:" in inner:
            base_s, w_s = inner.split("-:", 1)
            base_v = _eval_const_int(base_s, kc_map)
            w_v = _eval_const_int(w_s, kc_map)
            if base_v is None or w_v is None or w_v <= 0:
                return None
            spans.append((base_v - w_v + 1, base_v))
        elif ":" in inner:
            hi_s, lo_s = inner.split(":", 1)
            hi_v = _eval_const_int(hi_s, kc_map)
            lo_v = _eval_const_int(lo_s, kc_map)
            if hi_v is None or lo_v is None:
                return None
            spans.append((min(hi_v, lo_v), max(hi_v, lo_v)))
        else:
            ix_v = _eval_const_int(inner, kc_map)
            if ix_v is None:
                return None
            spans.append((ix_v, ix_v))
    return spans


def _spans_overlap_lut(
    sp_a: list[tuple[int, int]] | None,
    sp_b: list[tuple[int, int]] | None,
) -> bool:
    if sp_a is None or sp_b is None:
        return True
    return all(max(a0, b0) <= min(a1, b1) for (a0, a1), (b0, b1) in zip(sp_a, sp_b))


def _parse_const_bracket_span(br_s: str, kc: dict[str, int] | None = None) -> tuple[int, int] | None:
    sps = _parse_const_bracket_spans(br_s, kc)
    return sps[0] if (sps is not None and len(sps) == 1) else None


def _expand_dep_nodes(token_str: str, known_consts: dict[str, int] | None = None) -> list[str]:
    t = re.sub(r"\s+", "", token_str)
    if not t:
        return []
    if "[" not in t:
        return [t] if (t not in _SV_KEYWORDS and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", t)) else []
    base = t.split("[", 1)[0]
    if not base or base in _SV_KEYWORDS or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", base):
        return []
    spans = _parse_const_bracket_spans(t[len(base) :], known_consts)
    if spans is not None:
        prod = 1
        for lo_s, hi_s in spans:
            prod *= hi_s - lo_s + 1
            if prod > 128:
                return [base]
        acc_nodes = [base]
        for lo_s, hi_s in spans:
            acc_nodes = [f"{pfx}[{_fmt_bit_idx(b_v)}]" for pfx in acc_nodes for b_v in range(lo_s, hi_s + 1)]
        return acc_nodes
    return [base]


def _extract_rhs_dep_nodes(
    rhs_txt: str,
    known_consts: dict[str, int] | None = None,
    fn_ext_reads: dict[str, set[str]] | None = None,
) -> set[str]:
    no_sys = re.sub(r"\$[A-Za-z_][A-Za-z0-9_]*", " ", rhs_txt)
    no_lits = re.sub(r"(?:\b\d+\s*'|(?<!\w)')[sS]?[bBoOdDhH]\s*[0-9a-fA-F_xXzZ?]+\b", " ", no_sys)
    kc = known_consts or {}
    out_nodes: set[str] = set()
    for m_ref in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\b((?:\s*\[[^\[\]]+\])+)?", no_lits):
        ident = m_ref.group(1)
        if ident in _SV_KEYWORDS or ident in kc:
            continue
        if fn_ext_reads is not None and ident in fn_ext_reads:
            out_nodes.update(fn_ext_reads[ident])
            br_fn = m_ref.group(2) or ""
            for inner_id in _IDENT_RE.findall(br_fn):
                if inner_id not in _SV_KEYWORDS and inner_id not in kc:
                    if inner_id in fn_ext_reads:
                        out_nodes.update(fn_ext_reads[inner_id])
                    else:
                        out_nodes.add(inner_id)
            continue
        br = m_ref.group(2) or ""
        br_nospace = re.sub(r"\s+", "", br)
        out_nodes.update(_expand_dep_nodes(ident + br_nospace, kc))
        if br_nospace and _parse_const_bracket_spans(br_nospace, kc) is None:
            for inner_id in _IDENT_RE.findall(br):
                if inner_id not in _SV_KEYWORDS and inner_id not in kc:
                    if fn_ext_reads is not None and inner_id in fn_ext_reads:
                        out_nodes.update(fn_ext_reads[inner_id])
                    else:
                        out_nodes.add(inner_id)
    return out_nodes


def _lookup_env_deps(
    env_map: dict[str, set[str]],
    ek: str,
    sig_ranges: dict[str, tuple[int, int]] | None = None,
) -> set[str]:
    if ek in env_map:
        return set(env_map[ek])
    if "[" in ek:
        cur_p = ek
        while "[" in cur_p:
            cur_p = cur_p.rsplit("[", 1)[0]
            if cur_p in env_map:
                return set(env_map[cur_p])
    elif sig_ranges and ek in sig_ranges:
        lo_r, hi_r = sig_ranges[ek]
        if 0 < (hi_r - lo_r + 1) <= 128 and all(f"{ek}[{bi}]" in env_map for bi in range(lo_r, hi_r + 1)):
            acc_b: set[str] = set()
            for bi in range(lo_r, hi_r + 1):
                acc_b |= env_map[f"{ek}[{bi}]"]
            return acc_b
    return {ek}


def _compute_rhs_uninit_deps(
    rhs_txt: str,
    must_before: frozenset[str],
    uninit_env: dict[str, set[str]],
    sig_ranges: dict[str, tuple[int, int]] | None = None,
    known_consts: dict[str, int] | None = None,
    fn_ext_reads: dict[str, set[str]] | None = None,
) -> set[str]:
    raw_refs = _extract_rhs_dep_nodes(rhs_txt, known_consts, fn_ext_reads)
    ext_deps: set[str] = set()
    for ref in raw_refs:
        base_r = ref.split("[", 1)[0]
        if ref in must_before:
            ext_deps.update(_lookup_env_deps(uninit_env, ref, sig_ranges))
        elif base_r in must_before:
            ext_deps.update(_lookup_env_deps(uninit_env, base_r, sig_ranges))
        else:
            if ref in uninit_env or base_r in uninit_env:
                ext_deps.update(_lookup_env_deps(uninit_env, ref, sig_ranges))
            matching_sub = [k for k in uninit_env if k.startswith(ref + "[")]
            for mb in matching_sub:
                ext_deps.update(uninit_env.get(mb, set()))
            ext_deps.add(ref)
    return ext_deps


def _target_overlaps_deps(sg: str, dep_set: set[str], known_consts: dict[str, int] | None = None) -> bool:
    for node in _expand_dep_nodes(sg, known_consts) or [sg]:
        base_n = node.split("[", 1)[0]
        if node in dep_set or base_n in dep_set:
            return True
        if any(d.startswith(node + "[") or node.startswith(d + "[") for d in dep_set):
            return True
        if "[" not in node and any(d.split("[", 1)[0] == base_n for d in dep_set):
            return True
    return False


def _split_top_packed_colon_lut(inner_s: str) -> tuple[str, str] | None:
    p_d = b_d = c_d = q_d = 0
    n_i = len(inner_s)
    k_i = 0
    while k_i < n_i:
        ch = inner_s[k_i]
        if ch == "(":
            p_d += 1
        elif ch == ")":
            p_d = max(0, p_d - 1)
        elif ch == "[":
            b_d += 1
        elif ch == "]":
            b_d = max(0, b_d - 1)
        elif ch == "{":
            c_d += 1
        elif ch == "}":
            c_d = max(0, c_d - 1)
        elif p_d == 0 and b_d == 0 and c_d == 0:
            if ch == "?":
                if not re.search(r"'[sS]?[bBoOdDhH]\s*[0-9a-fA-FxXzZ?_]*$", inner_s[:k_i]):
                    q_d += 1
            elif ch == ":":
                if k_i + 1 < n_i and inner_s[k_i + 1] == ":":
                    k_i += 2
                    continue
                if k_i > 0 and inner_s[k_i - 1] in ("+", "-"):
                    return None
                if q_d > 0:
                    q_d -= 1
                else:
                    return inner_s[:k_i], inner_s[k_i + 1 :]
        k_i += 1
    return None


def _iter_top_brackets_lut(src_s: str) -> list[str]:
    out_b: list[str] = []
    n_s = len(src_s)
    i_s = 0
    while i_s < n_s:
        if src_s[i_s] != "[":
            i_s += 1
            continue
        st_b = i_s
        bd = 0
        while i_s < n_s:
            if src_s[i_s] == "[":
                bd += 1
            elif src_s[i_s] == "]":
                bd -= 1
                if bd == 0:
                    out_b.append(src_s[st_b + 1 : i_s])
                    i_s += 1
                    break
            i_s += 1
        if bd != 0:
            break
    return out_b


def _normalize_must_with_widths(
    s_set: set[str],
    sig_ranges: dict[str, tuple[int, int]] | None,
    known_consts: dict[str, int] | None = None,
) -> set[str]:
    if not s_set:
        return s_set
    out = set(s_set)
    kc = known_consts or {}
    for item in list(out):
        if "[" not in item or "+:" in item or "-:" in item:
            continue
        base_it = item.split("[", 1)[0]
        if _parse_const_bracket_spans(item[len(base_it) :], kc) is not None:
            exp_it = _expand_dep_nodes(item, kc)
            if exp_it and exp_it != [base_it]:
                out.discard(item)
                out.update(exp_it)
    if not sig_ranges:
        return out
    for sig_nm, (lo_b, hi_b) in sorted(sig_ranges.items(), key=lambda kv: kv[0].count("[")):
        if sig_nm in out:
            for b_i in range(lo_b, hi_b + 1):
                out.add(f"{sig_nm}[{_fmt_bit_idx(b_i)}]")
    for sig_nm, (lo_b, hi_b) in sorted(sig_ranges.items(), key=lambda kv: -kv[0].count("[")):
        if sig_nm not in out and all(f"{sig_nm}[{_fmt_bit_idx(b_i)}]" in out for b_i in range(lo_b, hi_b + 1)):
            out.add(sig_nm)
    for sig_nm, (lo_b, hi_b) in sorted(sig_ranges.items(), key=lambda kv: kv[0].count("[")):
        if sig_nm in out:
            for b_i in range(lo_b, hi_b + 1):
                out.add(f"{sig_nm}[{_fmt_bit_idx(b_i)}]")
    return out


def _unroll_for_var_sig(
    sg_s: str,
    lv_name: str,
    const_vals: list[int],
    known_consts: dict[str, int] | None = None,
) -> set[str]:
    if "[" not in sg_s or "+:" in sg_s or "-:" in sg_s or sg_s.count("[") != 1:
        return {sg_s}
    if not re.search(rf"\b{re.escape(lv_name)}\b", sg_s):
        return {sg_s}
    base = sg_s.split("[", 1)[0]
    inner = sg_s[len(base) + 1 : -1]
    kc_base = dict(known_consts or {})
    expanded: set[str] = set()
    if ":" in inner:
        hi_e, lo_e = inner.split(":", 1)
        for iv in const_vals:
            kc_iter = {**kc_base, lv_name: int(iv)}
            hi_v = _eval_const_int(hi_e, kc_iter)
            lo_v = _eval_const_int(lo_e, kc_iter)
            if hi_v is None or lo_v is None or abs(hi_v - lo_v) > 128:
                return set()
            for b_i in range(min(hi_v, lo_v), max(hi_v, lo_v) + 1):
                expanded.add(f"{base}[{_fmt_bit_idx(b_i)}]")
    else:
        for iv in const_vals:
            kc_iter = {**kc_base, lv_name: int(iv)}
            ix_v = _eval_const_int(inner, kc_iter)
            if ix_v is None:
                return set()
            expanded.add(f"{base}[{_fmt_bit_idx(ix_v)}]")
    return expanded


def _parse_static_for_range(
    for_hdr_inner: str,
    known_consts: dict[str, int] | None = None,
) -> tuple[str | None, list[int] | None, str]:
    parts = [p.strip() for p in for_hdr_inner.split(";")]
    norm_sig = re.sub(r"\s+", "", for_hdr_inner)
    if len(parts) != 3:
        return None, None, norm_sig
    init_p, cond_p, step_p = parts
    m_lv = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)\s*(.+)$", init_p)
    if not m_lv:
        return None, None, norm_sig
    lv = m_lv.group(1)
    kc = known_consts or {}
    start_v = _eval_const_int(m_lv.group(2).strip(), kc)
    m_cond = re.fullmatch(rf"{re.escape(lv)}\s*(<|<=|>|>=)\s*(.+)", cond_p)
    if start_v is None or not m_cond:
        return lv, None, norm_sig
    op_c = m_cond.group(1)
    bound_v = _eval_const_int(m_cond.group(2).strip(), kc)
    if bound_v is None:
        return lv, None, norm_sig
    asc_ok = bool(
        re.fullmatch(
            rf"(?:{re.escape(lv)}\s*=\s*{re.escape(lv)}\s*\+\s*1|{re.escape(lv)}\s*\+=\s*1|{re.escape(lv)}\s*\+\+|\+\+\s*{re.escape(lv)})",
            step_p,
        )
    )
    desc_ok = bool(
        re.fullmatch(
            rf"(?:{re.escape(lv)}\s*=\s*{re.escape(lv)}\s*-\s*1|{re.escape(lv)}\s*-=\s*1|{re.escape(lv)}\s*--|--\s*{re.escape(lv)})",
            step_p,
        )
    )
    if asc_ok and op_c in ("<", "<="):
        end_incl = bound_v - 1 if op_c == "<" else bound_v
        cnt = end_incl - start_v + 1
        if cnt <= 0:
            return lv, [], norm_sig
        if cnt <= 64:
            return lv, list(range(start_v, end_incl + 1)), norm_sig
    elif desc_ok and op_c in (">", ">="):
        end_incl = bound_v + 1 if op_c == ">" else bound_v
        cnt = start_v - end_incl + 1
        if cnt <= 0:
            return lv, [], norm_sig
        if cnt <= 64:
            return lv, list(range(start_v, end_incl - 1, -1)), norm_sig
    return lv, None, norm_sig


def _mask_inner_loops(stmt_txt: str) -> str:
    chars = list(stmt_txt)
    n_c = len(stmt_txt)
    i_c = 0
    while i_c < n_c:
        m_lp = re.search(r"\b(for|foreach|while|repeat|do|forever)\b", stmt_txt[i_c:])
        if not m_lp:
            break
        kw_l = m_lp.group(1)
        st_l = i_c + m_lp.start()
        k_l = i_c + m_lp.end()
        while k_l < n_c and stmt_txt[k_l].isspace():
            k_l += 1
        if kw_l in ("for", "foreach", "while", "repeat") and k_l < n_c and stmt_txt[k_l] == "(":
            k_l = _skip_balanced_parens(stmt_txt, k_l)
        end_l, _, _ = _walk_proc_stmt(stmt_txt, k_l, set(), _depth=240)
        if kw_l == "do":
            j_l = end_l
            while j_l < n_c and stmt_txt[j_l].isspace():
                j_l += 1
            m_dw = re.match(r"^while\s*\(", stmt_txt[j_l:])
            if m_dw:
                j_l = _skip_balanced_parens(stmt_txt, j_l + m_dw.end() - 1)
                while j_l < n_c and stmt_txt[j_l].isspace():
                    j_l += 1
                if j_l < n_c and stmt_txt[j_l] == ";":
                    j_l += 1
                end_l = j_l
        end_l = max(end_l, k_l + 1)
        for p_i in range(st_l, min(end_l, n_c)):
            if chars[p_i] != "\n":
                chars[p_i] = " "
        i_c = end_l
    return "".join(chars)


def _rhs_reads_uninitialized_target(
    sg: str,
    rhs_txt: str,
    must_before: frozenset[str],
    uninit_env: dict[str, set[str]] | None = None,
    known_consts: dict[str, int] | None = None,
    fn_ext_reads: dict[str, set[str]] | None = None,
) -> bool:
    """Check whether combinational `rhs_txt` reads `sg` before `sg` was unconditionally assigned in `must_before`."""
    if uninit_env is not None:
        ext_deps = _compute_rhs_uninit_deps(
            rhs_txt, must_before, uninit_env, known_consts=known_consts, fn_ext_reads=fn_ext_reads
        )
        if _target_overlaps_deps(sg, ext_deps, known_consts):
            return True
    elif fn_ext_reads:
        if _target_overlaps_deps(sg, _extract_rhs_dep_nodes(rhs_txt, known_consts, fn_ext_reads), known_consts):
            return True
    base_sg = sg.split("[", 1)[0]
    exp_sg = _expand_dep_nodes(sg, known_consts)
    if sg in must_before or base_sg in must_before or (exp_sg and all(e in must_before for e in exp_sg)):
        return False
    if "[" not in sg:
        return base_sg in (set(_IDENT_RE.findall(rhs_txt)) - _SV_KEYWORDS)
    lhs_br = sg[len(base_sg) :]
    l_sps = _parse_const_bracket_spans(lhs_br, known_consts)
    norm_rhs = re.sub(r"\s+", "", rhs_txt)
    for m_hit in re.finditer(
        r"(?<![A-Za-z0-9_$])" + re.escape(base_sg) + r"(?![A-Za-z0-9_$])((?:\[[^\[\]]+\])+)?",
        norm_rhs,
    ):
        r_br = m_hit.group(1)
        if r_br is None:
            return True
        r_exp = _expand_dep_nodes(base_sg + r_br, known_consts)
        if (base_sg + r_br) in must_before or (r_exp and all(e in must_before for e in r_exp)):
            continue
        if r_br == lhs_br:
            return True
        r_sps = _parse_const_bracket_spans(r_br, known_consts)
        if _spans_overlap_lut(l_sps, r_sps):
            return True
    return False


def _assign_env_target_lut(
    env: dict[str, set[str]],
    sg: str,
    ext_deps: set[str],
    known_consts: dict[str, int] | None,
) -> None:
    for exp_n in _expand_dep_nodes(sg, known_consts) or [sg]:
        if "[" not in sg and "[" not in exp_n:
            env[exp_n] = set(ext_deps)
            for k_ex in [k_e for k_e in env if k_e.startswith(exp_n + "[")]:
                env[k_ex] = set(ext_deps)
        elif "[" in sg and "[" not in exp_n:
            existing_bit_deps: set[str] = set(env.get(exp_n, set()))
            for k_e, v_e in env.items():
                if k_e.startswith(exp_n + "["):
                    existing_bit_deps |= v_e
            env[exp_n] = existing_bit_deps | set(ext_deps)
        else:
            env[exp_n] = set(ext_deps)
            for k_ex in [k_e for k_e in env if k_e.startswith(exp_n + "[")]:
                env[k_ex] = set(ext_deps)
            cur_anc = exp_n
            while "[" in cur_anc:
                cur_anc = cur_anc.rsplit("[", 1)[0]
                if cur_anc in env:
                    env[cur_anc] = env[cur_anc] | set(ext_deps)


def _walk_proc_stmt(
    text: str,
    pos: int,
    nba_offsets: set[int],
    _depth: int = 0,
    _loop_vars: frozenset[str] = frozenset(),
    _must_before: frozenset[str] = frozenset(),
    _is_comb: bool = False,
    _comb_nba_latches: set[str] | None = None,
    _uninit_env: dict[str, set[str]] | None = None,
    _known_consts: dict[str, int] | None = None,
    _sig_ranges: dict[str, tuple[int, int]] | None = None,
    _depth_errors: list[str] | None = None,
    _typedef_names: frozenset[str] = frozenset(),
    _fn_ext_reads: dict[str, set[str]] | None = None,
    _nba_env: dict[str, set[str]] | None = None,
    _active_out: set[str] | None = None,
    _task_summaries: dict[str, dict[str, Any]] | None = None,
) -> tuple[int, set[str], set[str]]:
    """Recursively walk one SystemVerilog procedural statement starting at `pos`."""
    if _depth > 256:
        if _depth_errors is not None and not _depth_errors:
            _depth_errors.append("excessive_procedural_nesting_depth")
        elif _comb_nba_latches is not None:
            _comb_nba_latches.add("__excessive_nesting_depth__")
        return len(text), set(), set()
    n = len(text)
    i = pos

    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            return n, set(), set()
        m_mod = re.match(r"^(?:unique0|unique|priority)\b", text[i:])
        if m_mod:
            i += m_mod.end()
            continue
        m_lbl = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:(?![=:])", text[i:])
        if m_lbl and m_lbl.group(1) not in _SV_KEYWORDS:
            i += m_lbl.end()
            continue
        if text[i] == "#":
            k = i + 1
            while k < n and text[k].isspace():
                k += 1
            if k < n and text[k] == "(":
                i = _skip_balanced_parens(text, k)
            else:
                m_d = re.match(r"^[0-9._]+[A-Za-z]*", text[k:])
                i = k + (m_d.end() if m_d else 1)
            continue
        if text[i] == "@":
            k = i + 1
            while k < n and text[k].isspace():
                k += 1
            if k < n and text[k] == "(":
                i = _skip_balanced_parens(text, k)
            else:
                m_ev = re.match(r"^[A-Za-z_*][A-Za-z0-9_]*", text[k:])
                i = k + (m_ev.end() if m_ev else 0)
            continue
        break

    if i >= n:
        return n, set(), set()
    if text[i] == ";":
        return i + 1, set(), set()

    # 1. `begin [: label] ... end [: label]`
    m_beg = re.match(r"^begin\b(?:\s*:\s*[A-Za-z_][A-Za-z0-9_]*)?", text[i:])
    if m_beg:
        i += m_beg.end()
        seq_may: set[str] = set()
        seq_must: set[str] = set()
        seq_active_must: set[str] = set()
        saw_jump = False
        while i < n:
            while i < n and text[i].isspace():
                i += 1
            if i >= n:
                break
            m_end = re.match(r"^end\b(?:\s*:\s*[A-Za-z_][A-Za-z0-9_]*)?", text[i:])
            if m_end:
                if _active_out is not None:
                    _active_out.update(_normalize_must_with_widths(seq_active_must, _sig_ranges, _known_consts))
                return i + m_end.end(), seq_may, _normalize_must_with_widths(seq_must, _sig_ranges, _known_consts)
            td_decl_alt = (
                "|" + "|".join(re.escape(tn) for tn in sorted(_typedef_names, key=len, reverse=True))
                if _typedef_names
                else ""
            )
            decl_type_pat = (
                r"logic|reg|wire|uwire|tri|tri0|tri1|wand|wor|trior|triand|var|int|integer|bit|byte|shortint|longint"
                + td_decl_alt
            )
            m_decl = re.match(
                rf"^(?:(?:automatic|static|const)\s+)*(?:{decl_type_pat}|localparam|parameter)\b",
                text[i:],
            )
            if m_decl:
                semi = text.find(";", i)
                end_decl = (semi + 1) if semi >= 0 else n
                decl_stmt = text[i : max(i, semi if semi >= 0 else n)]
                is_lp_decl = bool(re.search(r"^\s*(?:(?:automatic|static)\s+)*(?:localparam|parameter)\b", decl_stmt))
                if not is_lp_decl and "=" in decl_stmt:
                    decl_tail = re.sub(
                        rf"^\s*(?:(?:automatic|static|const)\s+)*(?:{decl_type_pat})\b\s*(?:signed|unsigned)?\s*(?:\[[^\]]*\]\s*)*",
                        "",
                        decl_stmt,
                    )
                    for d_item in _split_top_level_commas(decl_tail):
                        if "=" not in d_item:
                            continue
                        dlhs, drhs = d_item.split("=", 1)
                        d_ids = [
                            t
                            for t in _IDENT_RE.findall(re.sub(r"\[[^\]]*\]", " ", dlhs))
                            if t not in _SV_KEYWORDS and t not in _typedef_names
                        ]
                        if not d_ids:
                            continue
                        v_nm = d_ids[-1]
                        cur_mb = _must_before | frozenset(seq_active_must)
                        if _is_comb and _rhs_reads_uninitialized_target(v_nm, drhs, cur_mb, _uninit_env, _known_consts, _fn_ext_reads):
                            if _comb_nba_latches is not None:
                                _comb_nba_latches.add(v_nm)
                            continue
                        if _uninit_env is not None:
                            _uninit_env[v_nm] = _compute_rhs_uninit_deps(drhs, cur_mb, _uninit_env, _sig_ranges, _known_consts, _fn_ext_reads)
                        if not saw_jump:
                            seq_must.add(v_nm)
                            seq_active_must.add(v_nm)
                i = end_decl
                continue
            child_active: set[str] = set()
            nxt_i, c_may, c_must = _walk_proc_stmt(
                text, i, nba_offsets, _depth + 1, _loop_vars, _must_before | frozenset(seq_active_must), _is_comb, _comb_nba_latches, _uninit_env, _known_consts, _sig_ranges, _depth_errors, _typedef_names, _fn_ext_reads, _nba_env, child_active, _task_summaries
            )
            if nxt_i <= i:
                nxt_i = i + 1
            seq_may |= c_may
            if not saw_jump:
                seq_must = _normalize_must_with_widths(seq_must | c_must, _sig_ranges, _known_consts)
                seq_active_must = _normalize_must_with_widths(seq_active_must | child_active, _sig_ranges, _known_consts)
                seg_stmt = text[i:nxt_i]
                if re.search(r"\b(?:return|disable)\b", seg_stmt) or re.search(
                    r"\b(?:continue|break)\b", _mask_inner_loops(seg_stmt)
                ):
                    saw_jump = True
            i = nxt_i
        if _active_out is not None:
            _active_out.update(_normalize_must_with_widths(seq_active_must, _sig_ranges, _known_consts))
        return i, seq_may, _normalize_must_with_widths(seq_must, _sig_ranges, _known_consts)

    # 2. `if (...) S_then [else S_else]`
    m_if = re.match(r"^if\s*\(", text[i:])
    if m_if:
        open_if_p = i + m_if.end() - 1
        after_cond = _skip_balanced_parens(text, open_if_p)
        if_cond_txt = text[open_if_p + 1 : max(open_if_p + 1, after_cond - 1)]
        if_cond_deps = (
            _compute_rhs_uninit_deps(if_cond_txt, _must_before, _uninit_env, _sig_ranges, _known_consts, _fn_ext_reads)
            if (_is_comb and _uninit_env is not None)
            else set()
        )
        then_env = {k: set(v) for k, v in _uninit_env.items()} if _uninit_env is not None else None
        then_nba = {k: set(v) for k, v in _nba_env.items()} if _nba_env is not None else None
        then_act: set[str] = set()
        end_then, then_may, then_must = _walk_proc_stmt(
            text, after_cond, nba_offsets, _depth + 1, _loop_vars, _must_before, _is_comb, _comb_nba_latches, then_env, _known_consts, _sig_ranges, _depth_errors, _typedef_names, _fn_ext_reads, then_nba, then_act, _task_summaries
        )
        j = end_then
        while j < n and text[j].isspace():
            j += 1
        m_else = re.match(r"^else\b", text[j:])
        if m_else:
            else_env = {k: set(v) for k, v in _uninit_env.items()} if _uninit_env is not None else None
            else_nba = {k: set(v) for k, v in _nba_env.items()} if _nba_env is not None else None
            else_act: set[str] = set()
            end_else, else_may, else_must = _walk_proc_stmt(
                text, j + m_else.end(), nba_offsets, _depth + 1, _loop_vars, _must_before, _is_comb, _comb_nba_latches, else_env, _known_consts, _sig_ranges, _depth_errors, _typedef_names, _fn_ext_reads, else_nba, else_act, _task_summaries
            )
            mod_if_nodes = {
                exp_i for m_sg in (then_may | else_may) for exp_i in (_expand_dep_nodes(m_sg, _known_consts) or [m_sg])
            }
            for tgt_env, t_br, e_br in ((_uninit_env, then_env, else_env), (_nba_env, then_nba, else_nba)):
                if tgt_env is not None and t_br is not None and e_br is not None:
                    br_keys = set(t_br) | set(e_br)
                    for ek in br_keys:
                        merged_if_d = _lookup_env_deps(t_br, ek, _sig_ranges) | _lookup_env_deps(
                            e_br, ek, _sig_ranges
                        )
                        ek_b = ek.split("[", 1)[0]
                        if if_cond_deps and (
                            ek in mod_if_nodes
                            or ek_b in mod_if_nodes
                            or ("[" not in ek and any(mn.startswith(ek + "[") for mn in mod_if_nodes))
                        ):
                            merged_if_d |= if_cond_deps
                        tgt_env[ek] = merged_if_d
            norm_tm = _normalize_must_with_widths(then_must, _sig_ranges, _known_consts)
            norm_em = _normalize_must_with_widths(else_must, _sig_ranges, _known_consts)
            comb_if_must = _normalize_must_with_widths(norm_tm & norm_em, _sig_ranges, _known_consts)
            comb_if_act = _normalize_must_with_widths(
                _normalize_must_with_widths(then_act, _sig_ranges, _known_consts)
                & _normalize_must_with_widths(else_act, _sig_ranges, _known_consts),
                _sig_ranges,
                _known_consts,
            )
            if if_cond_deps:
                comb_if_must = {
                    sg_i for sg_i in comb_if_must if not _target_overlaps_deps(sg_i, if_cond_deps, _known_consts)
                }
                comb_if_act = {
                    sg_i for sg_i in comb_if_act if not _target_overlaps_deps(sg_i, if_cond_deps, _known_consts)
                }
            if _active_out is not None:
                _active_out.update(comb_if_act)
            return end_else, (then_may | else_may), comb_if_must
        mod_th_nodes = {
            exp_t for m_sg in then_may for exp_t in (_expand_dep_nodes(m_sg, _known_consts) or [m_sg])
        }
        for tgt_env, t_br in ((_uninit_env, then_env), (_nba_env, then_nba)):
            if tgt_env is not None and t_br is not None:
                for ek in set(t_br):
                    ev = _lookup_env_deps(t_br, ek, _sig_ranges)
                    ek_b = ek.split("[", 1)[0]
                    extra_c = (
                        if_cond_deps
                        if (
                            ek in mod_th_nodes
                            or ek_b in mod_th_nodes
                            or ("[" not in ek and any(mn.startswith(ek + "[") for mn in mod_th_nodes))
                        )
                        else set()
                    )
                    prev_d = _lookup_env_deps(tgt_env, ek, _sig_ranges) | ev
                    tgt_env[ek] = prev_d | extra_c
        return end_then, then_may, set()

    # 3. `case[zx]? (...) ... endcase`
    m_case = re.match(r"^case[zx]?\s*\(", text[i:])
    if m_case:
        open_cs_p = i + m_case.end() - 1
        k = _skip_balanced_parens(text, open_cs_p)
        cs_sel_txt = text[open_cs_p + 1 : max(open_cs_p + 1, k - 1)]
        case_ctrl_deps: set[str] = (
            _compute_rhs_uninit_deps(cs_sel_txt, _must_before, _uninit_env, _sig_ranges, _known_consts, _fn_ext_reads)
            if (_is_comb and _uninit_env is not None)
            else set()
        )
        case_may: set[str] = set()
        branch_musts: list[set[str]] = []
        branch_acts: list[set[str]] = []
        branch_envs: list[dict[str, set[str]]] = []
        branch_nbas: list[dict[str, set[str]]] = []
        saw_default = False
        while k < n:
            while k < n and text[k].isspace():
                k += 1
            if k >= n:
                break
            m_ec = re.match(r"^endcase\b", text[k:])
            if m_ec:
                k += m_ec.end()
                break
            m_def_item = re.match(r"^default\b(?:\s*:)?", text[k:])
            if m_def_item:
                saw_default = True
                after_def = k + m_def_item.end()
                b_env = {ek: set(ev) for ek, ev in _uninit_env.items()} if _uninit_env is not None else None
                b_nba = {ek: set(ev) for ek, ev in _nba_env.items()} if _nba_env is not None else None
                b_act: set[str] = set()
                item_end, i_may, i_must = _walk_proc_stmt(
                    text, after_def, nba_offsets, _depth + 1, _loop_vars, _must_before, _is_comb, _comb_nba_latches, b_env, _known_consts, _sig_ranges, _depth_errors, _typedef_names, _fn_ext_reads, b_nba, b_act, _task_summaries
                )
                case_may |= i_may
                branch_musts.append(_normalize_must_with_widths(i_must, _sig_ranges, _known_consts))
                branch_acts.append(_normalize_must_with_widths(b_act, _sig_ranges, _known_consts))
                if b_env is not None:
                    branch_envs.append(b_env)
                if b_nba is not None:
                    branch_nbas.append(b_nba)
                k = item_end if item_end > after_def else (after_def + 1)
                continue
            colon_idx = _find_case_colon(text, k)
            if colon_idx < 0:
                semi = text.find(";", k)
                k = (semi + 1) if semi >= 0 else n
                continue
            lbl_txt = text[k:colon_idx]
            if re.search(r"\bdefault\b", lbl_txt):
                saw_default = True
            elif _is_comb and _uninit_env is not None:
                case_ctrl_deps |= _compute_rhs_uninit_deps(
                    lbl_txt, _must_before, _uninit_env, _sig_ranges, _known_consts, _fn_ext_reads
                )
            b_env = {ek: set(ev) for ek, ev in _uninit_env.items()} if _uninit_env is not None else None
            b_nba = {ek: set(ev) for ek, ev in _nba_env.items()} if _nba_env is not None else None
            b_act = set()
            item_end, i_may, i_must = _walk_proc_stmt(
                text, colon_idx + 1, nba_offsets, _depth + 1, _loop_vars, _must_before, _is_comb, _comb_nba_latches, b_env, _known_consts, _sig_ranges, _depth_errors, _typedef_names, _fn_ext_reads, b_nba, b_act, _task_summaries
            )
            case_may |= i_may
            branch_musts.append(_normalize_must_with_widths(i_must, _sig_ranges, _known_consts))
            branch_acts.append(_normalize_must_with_widths(b_act, _sig_ranges, _known_consts))
            if b_env is not None:
                branch_envs.append(b_env)
            if b_nba is not None:
                branch_nbas.append(b_nba)
            k = item_end if item_end > colon_idx else (colon_idx + 1)
        mod_cs_nodes = {
            exp_c for m_sg in case_may for exp_c in (_expand_dep_nodes(m_sg, _known_consts) or [m_sg])
        }
        for tgt_env, b_list in ((_uninit_env, branch_envs), (_nba_env, branch_nbas)):
            if tgt_env is not None and b_list:
                b_keys = {ek for be in b_list for ek in be}
                for ek in b_keys:
                    ek_b = ek.split("[", 1)[0]
                    if saw_default and all(ek in be or ek_b in be for be in b_list):
                        acc_e: set[str] = set()
                    else:
                        acc_e = set(_lookup_env_deps(tgt_env, ek, _sig_ranges))
                    for be in b_list:
                        acc_e |= _lookup_env_deps(be, ek, _sig_ranges)
                    if case_ctrl_deps and (
                        ek in mod_cs_nodes
                        or ek_b in mod_cs_nodes
                        or ("[" not in ek and any(mn.startswith(ek + "[") for mn in mod_cs_nodes))
                    ):
                        acc_e |= case_ctrl_deps
                    tgt_env[ek] = acc_e
        if saw_default and branch_musts:
            case_must: set[str] = _normalize_must_with_widths(set.intersection(*branch_musts), _sig_ranges, _known_consts)
            case_act = _normalize_must_with_widths(set.intersection(*branch_acts), _sig_ranges, _known_consts) if branch_acts else set()
            if case_ctrl_deps:
                case_must = {
                    sg_c for sg_c in case_must if not _target_overlaps_deps(sg_c, case_ctrl_deps, _known_consts)
                }
                case_act = {
                    sg_c for sg_c in case_act if not _target_overlaps_deps(sg_c, case_ctrl_deps, _known_consts)
                }
            if _active_out is not None:
                _active_out.update(case_act)
        else:
            case_must = set()
        return k, case_may, case_must

    # 4. Loop constructs (`do ... while`, `for`, vs 0-trip `while` / `repeat`, `forever`)
    m_do = re.match(r"^do\b", text[i:])
    if m_do:
        d_act: set[str] = set()
        end_body, d_may, d_must = _walk_proc_stmt(
            text, i + m_do.end(), nba_offsets, _depth + 1, _loop_vars, _must_before, _is_comb, _comb_nba_latches, _uninit_env, _known_consts, _sig_ranges, _depth_errors, _typedef_names, _fn_ext_reads, _nba_env, d_act, _task_summaries
        )
        j_d = end_body
        while j_d < n and text[j_d].isspace():
            j_d += 1
        m_dw = re.match(r"^while\s*\(", text[j_d:])
        if m_dw:
            j_d = _skip_balanced_parens(text, j_d + m_dw.end() - 1)
            while j_d < n and text[j_d].isspace():
                j_d += 1
            if j_d < n and text[j_d] == ";":
                j_d += 1
        if _active_out is not None:
            _active_out.update(_normalize_must_with_widths(d_act, _sig_ranges, _known_consts))
        return j_d, d_may, _normalize_must_with_widths(d_must, _sig_ranges, _known_consts)

    m_for = re.match(r"^for\s*\(", text[i:])
    if m_for:
        open_f = i + m_for.end() - 1
        after_hdr = _skip_balanced_parens(text, open_f)
        for_hdr_inner = text[open_f + 1 : max(open_f + 1, after_hdr - 1)]
        lv_name, const_vals, _ = _parse_static_for_range(for_hdr_inner, _known_consts)
        next_lvars = (_loop_vars | {lv_name}) if lv_name else _loop_vars
        for_body_mb = _must_before
        for_init_ext: set[str] = set()
        if lv_name:
            parts_fh = [p_f.strip() for p_f in for_hdr_inner.split(";")]
            lhs_fh0 = parts_fh[0].split("=", 1)[0].strip() if (len(parts_fh) == 3 and "=" in parts_fh[0]) else ""
            is_local_for_decl = bool(
                re.search(r"\b(?:int|integer|shortint|longint|byte|bit|logic|reg|var|genvar)\b", lhs_fh0)
                or any(re.search(rf"\b{re.escape(td_n)}\b", lhs_fh0) for td_n in _typedef_names)
            )
            init_rhs_f = parts_fh[0].split("=", 1)[1].strip() if (len(parts_fh) == 3 and "=" in parts_fh[0]) else ""
            cond_rhs_f = parts_fh[1] if len(parts_fh) == 3 else ""
            if init_rhs_f and not _rhs_reads_uninitialized_target(
                lv_name, init_rhs_f, _must_before, _uninit_env, _known_consts, _fn_ext_reads
            ):
                for_body_mb = _must_before | {lv_name}
                if not is_local_for_decl:
                    for_init_ext.add(lv_name)
                if _uninit_env is not None:
                    lv_deps = _compute_rhs_uninit_deps(init_rhs_f, _must_before, _uninit_env, _sig_ranges, _known_consts, _fn_ext_reads)
                    cond_deps = (
                        _compute_rhs_uninit_deps(
                            cond_rhs_f, for_body_mb, {**_uninit_env, lv_name: lv_deps}, _sig_ranges, _known_consts, _fn_ext_reads
                        )
                        - {lv_name}
                        if cond_rhs_f
                        else set()
                    )
                    _uninit_env[lv_name] = lv_deps | cond_deps
        f_env = {k: set(v) for k, v in _uninit_env.items()} if _uninit_env is not None else None
        f_nba = {k: set(v) for k, v in _nba_env.items()} if _nba_env is not None else None
        f_act: set[str] = set()
        end_f, f_may, f_must = _walk_proc_stmt(
            text, after_hdr, nba_offsets, _depth + 1, next_lvars, for_body_mb, _is_comb, _comb_nba_latches, f_env, _known_consts, _sig_ranges, _depth_errors, _typedef_names, _fn_ext_reads, f_nba, f_act, _task_summaries
        )
        if const_vals is None or len(const_vals) == 0:
            if _uninit_env is not None and f_env is not None:
                for ek, ev in f_env.items():
                    _uninit_env[ek] = _lookup_env_deps(_uninit_env, ek, _sig_ranges) | ev
            if _nba_env is not None and f_nba is not None:
                for ek, ev in f_nba.items():
                    _nba_env[ek] = _lookup_env_deps(_nba_env, ek, _sig_ranges) | ev | ({ek} if ek not in _nba_env else set())
            return end_f, (f_may | for_init_ext), _normalize_must_with_widths(for_init_ext, _sig_ranges, _known_consts)
        if _uninit_env is not None and f_env is not None:
            _uninit_env.clear()
            _uninit_env.update(f_env)
        if _nba_env is not None and f_nba is not None:
            _nba_env.clear()
            _nba_env.update(f_nba)
        for_body_txt = text[after_hdr:end_f]
        can_exit_early = bool(re.search(r"\b(?:return|disable)\b", for_body_txt)) or bool(
            re.search(r"\bbreak\b", _mask_inner_loops(for_body_txt))
        )
        must_vals = const_vals[:1] if can_exit_early else const_vals
        if lv_name:
            exp_may: set[str] = set()
            exp_must: set[str] = set()
            exp_act: set[str] = set()
            for sg_m in f_may:
                unr_m = _unroll_for_var_sig(sg_m, lv_name, const_vals, _known_consts)
                exp_may.update(unr_m if unr_m else {sg_m})
            for sg_u in f_must:
                exp_must.update(_unroll_for_var_sig(sg_u, lv_name, must_vals, _known_consts))
            for sg_a in f_act:
                exp_act.update(_unroll_for_var_sig(sg_a, lv_name, must_vals, _known_consts))
            if _active_out is not None:
                _active_out.update(_normalize_must_with_widths(exp_act | for_init_ext, _sig_ranges, _known_consts))
            return end_f, (exp_may | for_init_ext), _normalize_must_with_widths(exp_must | for_init_ext, _sig_ranges, _known_consts)
        if _active_out is not None:
            _active_out.update(_normalize_must_with_widths(f_act, _sig_ranges, _known_consts))
        return end_f, f_may, _normalize_must_with_widths(f_must, _sig_ranges, _known_consts)
    m_foreach = re.match(r"^foreach\s*\(", text[i:])
    if m_foreach:
        open_fe = i + m_foreach.end() - 1
        after_fe = _skip_balanced_parens(text, open_fe)
        fe_inner = text[open_fe + 1 : max(open_fe + 1, after_fe - 1)].strip()
        m_fe_1d = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]", fe_inner)
        fe_lv = m_fe_1d.group(2) if m_fe_1d else None
        fe_vals: list[int] | None = None
        if m_fe_1d and _sig_ranges and m_fe_1d.group(1) in _sig_ranges:
            lo_fe, hi_fe = _sig_ranges[m_fe_1d.group(1)]
            if 0 < (hi_fe - lo_fe + 1) <= 64:
                fe_vals = list(range(lo_fe, hi_fe + 1))
        fe_idx_vars = (
            {
                t_fe
                for t_fe in _IDENT_RE.findall(fe_inner.split("[", 1)[1])
                if t_fe not in _SV_KEYWORDS
            }
            if "[" in fe_inner
            else set()
        )
        fe_lvars = _loop_vars | fe_idx_vars
        fe_mb = _must_before | fe_idx_vars
        fe_env = {k: set(v) for k, v in _uninit_env.items()} if _uninit_env is not None else None
        if fe_env is not None:
            for fv_e in fe_idx_vars:
                fe_env[fv_e] = set()
        fe_nba = {k: set(v) for k, v in _nba_env.items()} if _nba_env is not None else None
        if fe_nba is not None:
            for fv_n in fe_idx_vars:
                fe_nba[fv_n] = set()
        fe_act: set[str] = set()
        end_fe, fe_may, fe_must = _walk_proc_stmt(
            text, after_fe, nba_offsets, _depth + 1, fe_lvars, fe_mb, _is_comb, _comb_nba_latches, fe_env, _known_consts, _sig_ranges, _depth_errors, _typedef_names, _fn_ext_reads, fe_nba, fe_act, _task_summaries
        )
        for d_fe in (fe_env, fe_nba):
            if d_fe is not None:
                for fv_rm in fe_idx_vars:
                    d_fe.pop(fv_rm, None)
                for ek_fe in list(d_fe.keys()):
                    d_fe[ek_fe] = {dv for dv in d_fe[ek_fe] if dv.split("[", 1)[0] not in fe_idx_vars}
        if fe_vals is None or len(fe_vals) == 0 or fe_lv is None:
            if _uninit_env is not None and fe_env is not None:
                for ek, ev in fe_env.items():
                    _uninit_env[ek] = _lookup_env_deps(_uninit_env, ek, _sig_ranges) | ev
            if _nba_env is not None and fe_nba is not None:
                for ek, ev in fe_nba.items():
                    _nba_env[ek] = _lookup_env_deps(_nba_env, ek, _sig_ranges) | ev | ({ek} if ek not in _nba_env else set())
            return end_fe, fe_may, set()
        if _uninit_env is not None and fe_env is not None:
            _uninit_env.clear()
            _uninit_env.update(fe_env)
        if _nba_env is not None and fe_nba is not None:
            _nba_env.clear()
            _nba_env.update(fe_nba)
        fe_body_txt = text[after_fe:end_fe]
        fe_early = bool(re.search(r"\b(?:return|disable)\b", fe_body_txt)) or bool(
            re.search(r"\bbreak\b", _mask_inner_loops(fe_body_txt))
        )
        fe_must_vals = fe_vals[:1] if fe_early else fe_vals
        exp_fe_may: set[str] = set()
        exp_fe_must: set[str] = set()
        exp_fe_act: set[str] = set()
        for sg_m in fe_may:
            unr_m = _unroll_for_var_sig(sg_m, fe_lv, fe_vals, _known_consts)
            exp_fe_may.update(unr_m if unr_m else {sg_m})
        for sg_u in fe_must:
            exp_fe_must.update(_unroll_for_var_sig(sg_u, fe_lv, fe_must_vals, _known_consts))
        for sg_a in fe_act:
            exp_fe_act.update(_unroll_for_var_sig(sg_a, fe_lv, fe_must_vals, _known_consts))
        if _active_out is not None:
            _active_out.update(_normalize_must_with_widths(exp_fe_act, _sig_ranges, _known_consts))
        return end_fe, exp_fe_may, _normalize_must_with_widths(exp_fe_must, _sig_ranges, _known_consts)
    m_while = re.match(r"^(?:while|repeat)\s*\(", text[i:])
    if m_while:
        after_hdr = _skip_balanced_parens(text, i + m_while.end() - 1)
        w_env = {k: set(v) for k, v in _uninit_env.items()} if _uninit_env is not None else None
        w_nba = {k: set(v) for k, v in _nba_env.items()} if _nba_env is not None else None
        end_w, w_may, _ = _walk_proc_stmt(text, after_hdr, nba_offsets, _depth + 1, _loop_vars, _must_before, _is_comb, _comb_nba_latches, w_env, _known_consts, _sig_ranges, _depth_errors, _typedef_names, _fn_ext_reads, w_nba, None, _task_summaries)
        if _uninit_env is not None and w_env is not None:
            for ek, ev in w_env.items():
                _uninit_env[ek] = _lookup_env_deps(_uninit_env, ek, _sig_ranges) | ev
        if _nba_env is not None and w_nba is not None:
            for ek, ev in w_nba.items():
                _nba_env[ek] = _lookup_env_deps(_nba_env, ek, _sig_ranges) | ev | ({ek} if ek not in _nba_env else set())
        return end_w, w_may, set()
    m_fev = re.match(r"^forever\b", text[i:])
    if m_fev:
        return _walk_proc_stmt(text, i + m_fev.end(), nba_offsets, _depth + 1, _loop_vars, _must_before, _is_comb, _comb_nba_latches, _uninit_env, _known_consts, _sig_ranges, _depth_errors, _typedef_names, _fn_ext_reads, _nba_env, _active_out, _task_summaries)

    # 5. Leaf `;`-terminated procedural statement
    end_k, op_kind, op_pos, sigs = _find_leaf_stmt_end_and_assign(text, i)
    if op_kind == "<=" and op_pos >= 0:
        nba_offsets.add(op_pos)
    if op_kind in ("=", "<=", "op=") and sigs:
        if op_kind == "<=":
            rhs_txt = text[op_pos + 2 : end_k] if op_pos >= 0 else ""
        elif op_kind == "op=":
            eq_idx = text.find("=", op_pos)
            lhs_txt = text[i:op_pos]
            rhs_part = text[eq_idx + 1 : end_k] if eq_idx >= 0 else ""
            rhs_txt = f"{lhs_txt} {rhs_part}"
        else:
            rhs_txt = text[op_pos + 1 : end_k] if op_pos >= 0 else ""
        # Under IEEE 1800 §10.4.2, `_must_before` and `_uninit_env` reflect ONLY Active-region blocking `=`
        # assignments, so any Active-region read (in `if (q)`, `tmp = q`, or `q <= rhs`) sees old `q` unless
        # `q` was updated by blocking `=`!
        ext_deps = (
            _compute_rhs_uninit_deps(rhs_txt, _must_before, _uninit_env, _sig_ranges, _known_consts, _fn_ext_reads)
            if _uninit_env is not None
            else set()
        )
        must_filtered: set[str] = set()
        active_filtered: set[str] = set()
        for sg in sigs:
            if _is_comb and op_kind == "<=" and (
                _rhs_reads_uninitialized_target(sg, rhs_txt, _must_before, _uninit_env, _known_consts, _fn_ext_reads)
                or _target_overlaps_deps(sg, ext_deps, _known_consts)
            ):
                if _comb_nba_latches is not None:
                    _comb_nba_latches.add(sg)
                continue
            if op_kind in ("=", "op=") and _rhs_reads_uninitialized_target(sg, rhs_txt, _must_before, _uninit_env, _known_consts, _fn_ext_reads):
                continue
            if _is_comb and op_kind == "<=":
                if _nba_env is not None:
                    _assign_env_target_lut(_nba_env, sg, ext_deps, _known_consts)
            elif _uninit_env is not None and op_kind in ("=", "<=", "op="):
                _assign_env_target_lut(_uninit_env, sg, ext_deps, _known_consts)
            is_coverable = False
            if "[" not in sg:
                is_coverable = True
            else:
                br_part = sg[sg.index("[") :]
                if "+:" not in br_part and "-:" not in br_part:
                    idx_ids = (
                        set(_IDENT_RE.findall(br_part))
                        - _SV_KEYWORDS
                        - set((_known_consts or {}).keys())
                    )
                    if idx_ids.issubset(_loop_vars) or _parse_const_bracket_spans(br_part, _known_consts) is not None:
                        is_coverable = True
            if is_coverable:
                must_filtered.add(sg)
                if not (_is_comb and op_kind == "<="):
                    active_filtered.add(sg)
        if _active_out is not None and active_filtered:
            _active_out.update(_normalize_must_with_widths(active_filtered, _sig_ranges, _known_consts))
        return end_k, sigs, _normalize_must_with_widths(must_filtered, _sig_ranges, _known_consts)
    if op_kind is None and _task_summaries:
        stmt_call_s = text[i:end_k].strip().rstrip(";").strip()
        m_tcall = re.match(r"^(?:void'\s*\(\s*)?([A-Za-z_][A-Za-z0-9_]*)(?:\s*\(([\s\S]*)\))?$", stmt_call_s)
        if m_tcall and m_tcall.group(1) in _task_summaries:
            tsum = _task_summaries[m_tcall.group(1)]
            raw_targs = m_tcall.group(2)
            if stmt_call_s.startswith("void'") and raw_targs is not None and raw_targs.endswith(")"):
                raw_targs = raw_targs[:-1].strip()
            arg_list = _split_top_level_commas(raw_targs) if (raw_targs is not None and raw_targs.strip()) else []
            ord_ports: list[tuple[str, str]] = list(tsum.get("ordered_ports", ()))
            formal_to_actual: dict[str, str] = {}
            for idx_ta, raw_ta in enumerate(arg_list):
                ta_s = raw_ta.strip()
                if not ta_s:
                    continue
                m_na = re.match(r"^\.\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(([\s\S]*)\)$", ta_s)
                if m_na:
                    formal_to_actual[m_na.group(1)] = m_na.group(2).strip()
                elif idx_ta < len(ord_ports):
                    formal_to_actual[ord_ports[idx_ta][0]] = ta_s
            in_port_deps: dict[str, set[str]] = {}
            for fp_nm, fp_dir in ord_ports:
                if fp_dir in ("input", "inout") and fp_nm in formal_to_actual:
                    in_port_deps[fp_nm] = (
                        _compute_rhs_uninit_deps(
                            formal_to_actual[fp_nm], _must_before, _uninit_env, _sig_ranges, _known_consts, _fn_ext_reads
                        )
                        if _uninit_env is not None
                        else _extract_rhs_dep_nodes(formal_to_actual[fp_nm], _known_consts, _fn_ext_reads)
                    )
            call_may: set[str] = set(tsum.get("ext_may", set()))
            call_must: set[str] = set()
            t_dep_map: dict[str, set[str]] = tsum.get("dep_map", {})

            def _subst_task_deps_lut(raw_dset: set[str]) -> set[str]:
                sub_d: set[str] = set()
                for d_item in raw_dset:
                    b_d = d_item.split("[", 1)[0]
                    if b_d in in_port_deps:
                        sub_d.update(in_port_deps[b_d])
                    else:
                        if _uninit_env is not None:
                            sub_d.update(
                                _compute_rhs_uninit_deps(
                                    d_item, _must_before, _uninit_env, _sig_ranges, _known_consts, _fn_ext_reads
                                )
                            )
                        else:
                            sub_d.add(d_item)
                return sub_d

            for ext_m in tsum.get("ext_may", set()):
                ext_d = _subst_task_deps_lut(set(t_dep_map.get(ext_m, set())))
                reads_self = (
                    ext_m not in _must_before
                    and ext_m.split("[", 1)[0] not in _must_before
                    and _target_overlaps_deps(ext_m, ext_d, _known_consts)
                )
                if _uninit_env is not None:
                    _assign_env_target_lut(_uninit_env, ext_m, ext_d, _known_consts)
                if ext_m in tsum.get("ext_must", set()) and not reads_self:
                    call_must.add(ext_m)

            out_must_ports: set[str] = set(tsum.get("out_port_must", set()))
            for fp_nm, fp_dir in ord_ports:
                if fp_dir in ("output", "inout") and fp_nm in formal_to_actual:
                    act_lvals = _extract_lhs_signals(formal_to_actual[fp_nm])
                    fp_deps = _subst_task_deps_lut(set(t_dep_map.get(fp_nm, set())))
                    for act_lv in act_lvals:
                        call_may.add(act_lv)
                        reads_lv = (
                            act_lv not in _must_before
                            and act_lv.split("[", 1)[0] not in _must_before
                            and _target_overlaps_deps(act_lv, fp_deps, _known_consts)
                        )
                        if _uninit_env is not None:
                            _assign_env_target_lut(_uninit_env, act_lv, fp_deps, _known_consts)
                        if fp_nm in out_must_ports and not reads_lv:
                            call_must.add(act_lv)
                        elif not tsum.get("is_automatic", True) and _comb_nba_latches is not None:
                            _comb_nba_latches.add(act_lv)
            if _comb_nba_latches is not None:
                _comb_nba_latches.update(tsum.get("comb_nba_latches", set()))
            norm_cmust = _normalize_must_with_widths(call_must, _sig_ranges, _known_consts)
            if _active_out is not None and norm_cmust:
                _active_out.update(norm_cmust)
            return end_k, call_may, norm_cmust
    return end_k, set(), set()


def _analyze_procedural_blocks(cleaned_sv_in: str) -> tuple[set[int], list[str]]:
    """Walk all procedural blocks in `cleaned_sv`, collecting exact NBA offsets & latch violations."""
    from bisect import bisect_right

    pp_stk_pre_l: list[tuple[int, int]] = []
    next_pp_id_pre_l = 1
    pp_event_offsets_l: list[int] = [0]
    pp_event_paths_l: list[tuple[tuple[int, int], ...]] = [()]
    pp_dir_re_l = re.compile(r"`(?:(ifdef|ifndef|elsif)\s+([A-Za-z_][A-Za-z0-9_$]*)|(else|endif)\b)")
    cleaned_chars_l = list(cleaned_sv_in)
    for m_pp_dl in pp_dir_re_l.finditer(cleaned_sv_in):
        kw_pl = m_pp_dl.group(1) or m_pp_dl.group(3) or ""
        if kw_pl in ("ifdef", "ifndef"):
            pp_stk_pre_l.append((next_pp_id_pre_l, 0))
            next_pp_id_pre_l += 1
        elif kw_pl in ("elsif", "else") and pp_stk_pre_l:
            pp_stk_pre_l[-1] = (pp_stk_pre_l[-1][0], pp_stk_pre_l[-1][1] + 1)
        elif kw_pl == "endif" and pp_stk_pre_l:
            pp_stk_pre_l.pop()
        pp_event_offsets_l.append(m_pp_dl.end())
        pp_event_paths_l.append(tuple(pp_stk_pre_l))
        for k_cl in range(m_pp_dl.start(), m_pp_dl.end()):
            if cleaned_chars_l[k_cl] != "\n":
                cleaned_chars_l[k_cl] = " "
    cleaned_sv = "".join(cleaned_chars_l)

    nba_offsets: set[int] = set()
    latch_violations: list[str] = []
    mod_spans = list(re.finditer(r"\bmodule\b[\s\S]*?\bendmodule\b", cleaned_sv))
    unit_scope_sv = re.sub(r"\bmodule\b[\s\S]*?\bendmodule\b", " ", cleaned_sv)
    mod_ranges = [(mm.start(), mm.end()) for mm in mod_spans] if mod_spans else [(0, len(cleaned_sv))]
    mod_texts_list = [mm.group(0) for mm in mod_spans] if mod_spans else [cleaned_sv]
    mod_harvest_cache = [_harvest_signed_and_unsigned_identifiers(mt, unit_scope_sv) for mt in mod_texts_list]
    mod_callable_cache = [
        _build_module_callable_and_port_specs_lut(mt, hc) for mt, hc in zip(mod_texts_list, mod_harvest_cache)
    ]
    comb_graphs_by_mod: list[dict[str, tuple[int, set[str]]]] = [{} for _ in mod_ranges]

    def _mod_idx_at(pos_q: int) -> int:
        for idx_mr, (ms, me) in enumerate(mod_ranges):
            if ms <= pos_q < me:
                return idx_mr
        return 0

    def _rec_comb_edge(mod_idx: int, lhs_n: str, rhs_ns: set[str], ln_n: int) -> None:
        gm = comb_graphs_by_mod[mod_idx]
        if lhs_n in gm:
            p_ln, p_s = gm[lhs_n]
            p_s.update(rhs_ns)
            gm[lhs_n] = (min(p_ln, ln_n), p_s)
        else:
            gm[lhs_n] = (ln_n, set(rhs_ns))

    proc_hdr_re = re.compile(r"\b(always_comb|always_latch|always_ff|always|initial)\b")
    drv_exact_lut: list[dict[str, list[tuple[str, tuple[tuple[int, int], ...]]]]] = [{} for _ in mod_ranges]
    drv_prefix_lut: list[dict[str, list[tuple[str, tuple[tuple[int, int], ...]]]]] = [{} for _ in mod_ranges]
    var_init_lut: list[dict[str, list[tuple[int, tuple[tuple[int, int], ...]]]]] = [{} for _ in mod_ranges]
    init_bases_lut: list[set[str]] = [set() for _ in mod_ranges]
    param_names_lut: list[set[str]] = [set() for _ in mod_ranges]
    struct_in_uses_lut: list[list[tuple[str, int, str]]] = [[] for _ in mod_ranges]
    unit_consts_lut: set[str] = set()
    unit_scope_lut = re.sub(r"\bmodule\b[\s\S]*?\bendmodule\b", " ", cleaned_sv)
    for m_upnl in re.finditer(r"\b(?:parameter|localparam|genvar)\b([^;)]*)", unit_scope_lut, flags=re.S):
        for t_upnl in _IDENT_RE.findall(re.sub(r"\[[^\]]*\]", " ", m_upnl.group(1))):
            if t_upnl not in _SV_KEYWORDS:
                unit_consts_lut.add(t_upnl)
    for m_uenl in re.finditer(r"\benum\b[^{;]*\{([^}]*)\}", unit_scope_lut, flags=re.S):
        for t_uenl in _IDENT_RE.findall(re.sub(r"=[^,}]+", " ", m_uenl.group(1))):
            if t_uenl not in _SV_KEYWORDS:
                unit_consts_lut.add(t_uenl)
    for idx_pml, mt_pml in enumerate(mod_texts_list):
        param_names_lut[idx_pml].update(unit_consts_lut)
        for m_pnl in re.finditer(r"\b(?:parameter|localparam|genvar)\b([^;)]*)", mt_pml, flags=re.S):
            for t_pnl in _IDENT_RE.findall(re.sub(r"\[[^\]]*\]", " ", m_pnl.group(1))):
                if t_pnl not in _SV_KEYWORDS:
                    param_names_lut[idx_pml].add(t_pnl)
        for m_enl in re.finditer(r"\benum\b[^{;]*\{([^}]*)\}", mt_pml, flags=re.S):
            for t_enl in _IDENT_RE.findall(re.sub(r"=[^,}]+", " ", m_enl.group(1))):
                if t_enl not in _SV_KEYWORDS:
                    param_names_lut[idx_pml].add(t_enl)
        for m_supl in re.finditer(r"\b(?:supply0|supply1|tri0|tri1)\b([^;]*);", mt_pml, flags=re.S):
            for t_supl in _IDENT_RE.findall(re.sub(r"\[[^\]]*\]", " ", m_supl.group(1))):
                if t_supl not in _SV_KEYWORDS:
                    init_bases_lut[idx_pml].add(t_supl)
    wired_nets_lut: list[set[str]] = [set() for _ in mod_ranges]
    line_start_offs_l: list[int] = [0, 0]
    for idx_chl, ch_nll in enumerate(cleaned_sv):
        if ch_nll == "\n":
            line_start_offs_l.append(idx_chl + 1)

    def _lut_pp_at_pos(pos_q: int) -> tuple[tuple[int, int], ...]:
        ix_pl = bisect_right(pp_event_offsets_l, max(0, pos_q)) - 1
        return pp_event_paths_l[ix_pl] if 0 <= ix_pl < len(pp_event_paths_l) else ()

    def _lut_pp_at(ln_q: int) -> tuple[tuple[int, int], ...]:
        off_ql = line_start_offs_l[ln_q] if 0 <= ln_q < len(line_start_offs_l) else 0
        return _lut_pp_at_pos(off_ql)

    def _lut_pp_coexist(
        pa: tuple[tuple[int, int], ...],
        pb: tuple[tuple[int, int], ...],
    ) -> bool:
        if not pa or not pb:
            return True
        ma = dict(pa)
        return not any(ma.get(fb, bb) != bb for fb, bb in pb)

    for idx_wl, mt_wl in enumerate(mod_texts_list):
        for m_wnl in re.finditer(r"\b(?:wand|wor|trior|triand)\b([^;)]*)", mt_wl, flags=re.S):
            wnl_c = re.sub(r"\[[^\]]*\]", " ", m_wnl.group(1))
            for ch_wl in _split_top_level_commas(wnl_c):
                lhs_wl = ch_wl.split("=", 1)[0]
                toks_wl = [t for t in _IDENT_RE.findall(lhs_wl) if t not in _SV_KEYWORDS]
                if toks_wl:
                    wired_nets_lut[idx_wl].add(toks_wl[-1])

    def _expand_lut_driver_keys(mod_idx: int, raw_target: str) -> list[str]:
        t_str = raw_target.strip()
        if not t_str:
            return []
        _, _, mod_fns_l, mod_kc_l, mod_sr_l, mod_unp_l, _, _, _ = mod_harvest_cache[mod_idx]
        wired_s_l = wired_nets_lut[mod_idx]
        out_keys_l: list[str] = []
        for leaf_t in _split_top_level_commas(t_str.replace("{", " ").replace("}", " ")):
            lt = leaf_t.strip()
            if not lt:
                continue
            for nd in _expand_dep_nodes(lt, mod_kc_l):
                b_nm = nd.split("[", 1)[0].lstrip("\\").strip()
                if (
                    not b_nm
                    or b_nm.startswith("__")
                    or b_nm in _SV_KEYWORDS
                    or b_nm in mod_kc_l
                    or b_nm in mod_fns_l
                    or b_nm in wired_s_l
                ):
                    continue
                if b_nm not in mod_unp_l and nd in mod_sr_l:
                    pend_l = [nd]
                    while pend_l:
                        cur_kl = pend_l.pop(0)
                        if cur_kl in mod_sr_l:
                            lo_l, hi_l = mod_sr_l[cur_kl]
                            if abs(hi_l - lo_l) <= 1024:
                                for bi_l in range(min(lo_l, hi_l), max(lo_l, hi_l) + 1):
                                    pend_l.append(f"{cur_kl}[{bi_l}]")
                                continue
                        out_keys_l.append(cur_kl)
                    continue
                out_keys_l.append(nd)
        return out_keys_l

    def _register_lut_net_keys(
        mod_idx: int,
        keys_list: list[str],
        drv_tag: str,
        line_n: int,
        *,
        is_var_init: bool = False,
        char_pos: int = -1,
    ) -> None:
        if not keys_list:
            return
        cur_pp_l = _lut_pp_at_pos(char_pos) if char_pos >= 0 else _lut_pp_at(line_n)
        if is_var_init:
            v_map_l = var_init_lut[mod_idx]
            for nk in keys_list:
                prev_inits_l = v_map_l.setdefault(nk, [])
                if any(_lut_pp_coexist(pp_p, cur_pp_l) for _, pp_p in prev_inits_l):
                    latch_violations.append(
                        f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={line_n}:duplicate_var_init_driver={nk}"
                    )
                prev_inits_l.append((line_n, cur_pp_l))
            return
        d_ex_l = drv_exact_lut[mod_idx]
        d_pr_l = drv_prefix_lut[mod_idx]
        rep_l: set[str] = set()
        seen_same_call_l: set[str] = set()
        check_intra_l = not drv_tag.startswith("proc")
        for nk in keys_list:
            conflict = False
            if check_intra_l:
                if nk in seen_same_call_l or any(
                    sk.startswith(nk + "[") or nk.startswith(sk + "[") for sk in seen_same_call_l
                ):
                    conflict = True
                seen_same_call_l.add(nk)
            for prev_t, prev_pp in d_ex_l.get(nk, ()):
                if prev_t != drv_tag and _lut_pp_coexist(prev_pp, cur_pp_l):
                    conflict = True
                    break
            if not conflict and "[" in nk:
                anc = nk
                while "[" in anc and not conflict:
                    anc = anc.rsplit("[", 1)[0]
                    for anc_t, anc_pp in d_ex_l.get(anc, ()):
                        if anc_t != drv_tag and _lut_pp_coexist(anc_pp, cur_pp_l):
                            conflict = True
                            break
            if not conflict:
                for desc_t, desc_pp in d_pr_l.get(nk, ()):
                    if desc_t != drv_tag and _lut_pp_coexist(desc_pp, cur_pp_l):
                        conflict = True
                        break
            if conflict and nk not in rep_l:
                rep_l.add(nk)
                latch_violations.append(
                    f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={line_n}:multi_driver_signal_short={nk}"
                )
            ex_l = d_ex_l.setdefault(nk, [])
            if (drv_tag, cur_pp_l) not in ex_l:
                ex_l.append((drv_tag, cur_pp_l))
            if "[" in nk:
                anc_r = nk
                while "[" in anc_r:
                    anc_r = anc_r.rsplit("[", 1)[0]
                    pr_l = d_pr_l.setdefault(anc_r, [])
                    if (drv_tag, cur_pp_l) not in pr_l:
                        pr_l.append((drv_tag, cur_pp_l))

    for idx_mi_l, mc_l in enumerate(mod_callable_cache):
        mod_ln_l = cleaned_sv.count("\n", 0, mod_ranges[idx_mi_l][0]) + 1
        for pn_l, pd_l, _ in mc_l[1]:
            if pd_l == "input":
                _register_lut_net_keys(
                    idx_mi_l,
                    _expand_lut_driver_keys(idx_mi_l, pn_l),
                    f"input:{pn_l}",
                    mod_ln_l,
                )
    n = len(cleaned_sv)
    scan_from = 0

    for pm in proc_hdr_re.finditer(cleaned_sv):
        if pm.start() < scan_from:
            continue
        kw = pm.group(1)
        start_line = cleaned_sv.count("\n", 0, pm.start()) + 1
        k = pm.end()
        while k < n and cleaned_sv[k].isspace():
            k += 1

        is_comb = False
        explicit_sens_sigs: set[str] | None = None
        if kw == "always_latch":
            latch_violations.append(
                f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={start_line}:explicit_always_latch"
            )
        elif kw == "always_comb":
            is_comb = True
        elif kw in ("always", "always_ff"):
            if k < n and cleaned_sv[k] == "@":
                k += 1
                while k < n and cleaned_sv[k].isspace():
                    k += 1
                if k < n and cleaned_sv[k] == "(":
                    end_sens = _skip_balanced_parens(cleaned_sv, k)
                    sens_inner = cleaned_sv[k + 1 : max(k + 1, end_sens - 1)]
                    sens_items = [s_it.strip() for s_it in re.split(r"\bor\b|,", sens_inner) if s_it.strip()]
                    has_any_edge = any(re.search(r"^(?:posedge|negedge|edge)\b", s_it) for s_it in sens_items)
                    has_non_edge = (not sens_items) or any(
                        not re.search(r"^(?:posedge|negedge|edge)\b", s_it) for s_it in sens_items
                    )
                    if kw == "always_ff":
                        if has_non_edge:
                            latch_violations.append(
                                f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={start_line}:non_edge_sensitive_always_ff"
                            )
                    elif has_any_edge or re.search(r"\b(?:posedge|negedge|edge)\b", sens_inner):
                        if has_non_edge:
                            latch_violations.append(
                                f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={start_line}:mixed_edge_and_level_sensitivity_list"
                            )
                    else:
                        is_comb = True
                        if sens_inner.strip() != "__sv_wild_star__":
                            explicit_sens_sigs = {
                                t_s
                                for t_s in _IDENT_RE.findall(re.sub(r"\[[^\]]*\]", " ", sens_inner))
                                if t_s not in _SV_KEYWORDS
                            }
                    k = end_sens
                else:
                    m_ev = re.match(r"^[A-Za-z_*][A-Za-z0-9_]*", cleaned_sv[k:])
                    ev_tok = ""
                    if m_ev:
                        ev_tok = m_ev.group(0)
                        k += m_ev.end()
                    if kw == "always_ff":
                        latch_violations.append(
                            f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={start_line}:non_edge_sensitive_always_ff"
                        )
                    else:
                        is_comb = True
                        if ev_tok not in ("*", "__sv_wild_star__"):
                            explicit_sens_sigs = {ev_tok} if ev_tok else set()
            elif kw == "always_ff":
                latch_violations.append(
                    f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={start_line}:non_edge_sensitive_always_ff"
                )
            else:
                is_comb = True
                explicit_sens_sigs = set()

        comb_nba_latches: set[str] = set()
        depth_errs: list[str] = []
        track_proc_reads_l = is_comb or kw in ("always_ff", "always")
        blk_env: dict[str, set[str]] | None = {} if track_proc_reads_l else None
        blk_nba_env: dict[str, set[str]] | None = {} if track_proc_reads_l else None
        mi_p = _mod_idx_at(pm.start())
        _, _, mod_fns, mod_kc, mod_sr, _, mod_td_map, _, mod_fn_reads = mod_harvest_cache[mi_p]
        mod_task_sums = mod_callable_cache[mi_p][3]
        end_stmt, may_sigs, must_sigs = _walk_proc_stmt(
            cleaned_sv,
            k,
            nba_offsets,
            _is_comb=is_comb,
            _comb_nba_latches=comb_nba_latches,
            _uninit_env=blk_env,
            _known_consts=mod_kc,
            _sig_ranges=mod_sr,
            _depth_errors=depth_errs,
            _typedef_names=frozenset(mod_td_map.keys()),
            _fn_ext_reads=mod_fn_reads,
            _nba_env=blk_nba_env,
            _task_summaries=mod_task_sums,
        )
        for d_err in depth_errs:
            latch_violations.append(f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={start_line}:{d_err}")
        scan_from = max(scan_from, end_stmt)
        if kw == "initial" and may_sigs:
            for sg_il in may_sigs:
                init_bases_lut[mi_p].add(sg_il.split("[", 1)[0])
        if kw in ("always_comb", "always_latch", "always_ff", "always") and may_sigs:
            proc_tag_l = f"proc_ff@{start_line}:{pm.start()}" if (not is_comb and kw != "always_latch") else f"proc_comb@{start_line}:{pm.start()}"
            proc_keys_l: list[str] = []
            for sg_drv_l in sorted(may_sigs):
                proc_keys_l.extend(_expand_lut_driver_keys(mi_p, sg_drv_l))
            _register_lut_net_keys(mi_p, proc_keys_l, proc_tag_l, start_line, char_pos=pm.start())
        if track_proc_reads_l:
            for env_map_l in (blk_env, blk_nba_env):
                if env_map_l:
                    for _, dep_set_pl in env_map_l.items():
                        for dep_nd_pl in sorted(dep_set_pl):
                            struct_in_uses_lut[mi_p].append((dep_nd_pl, start_line, kw))
        if is_comb:
            combined_env_deps: list[tuple[str, set[str]]] = []
            if blk_env:
                combined_env_deps.extend(blk_env.items())
            if blk_nba_env:
                combined_env_deps.extend(blk_nba_env.items())
            if explicit_sens_sigs is not None and combined_env_deps:
                ext_reads = {
                    dep_s.split("[", 1)[0]
                    for _, dep_set in combined_env_deps
                    for dep_s in dep_set
                } - set(mod_kc.keys()) - set(mod_fns) - _SV_KEYWORDS
                missing_sens = sorted(ext_reads - explicit_sens_sigs)
                if missing_sens:
                    latch_violations.append(
                        f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={start_line}:incomplete_sensitivity_list_missing={','.join(missing_sens)}"
                    )
            for u_l, u_d in combined_env_deps:
                _rec_comb_edge(mi_p, u_l, u_d, start_line)
            expanded_may = _normalize_must_with_widths(set(may_sigs), None, mod_kc)
            for sg_m in list(expanded_may):
                b_nm = sg_m.split("[", 1)[0]
                if "[" in sg_m and b_nm in mod_sr:
                    lo_r, hi_r = mod_sr[b_nm]
                    for bi_r in range(lo_r, hi_r + 1):
                        expanded_may.add(f"{b_nm}[{bi_r}]")
            norm_must = _normalize_must_with_widths(must_sigs, mod_sr, mod_kc)
            latched = sorted(
                {sig for sig in (expanded_may - norm_must) if sig.split("[", 1)[0] not in norm_must}
                | comb_nba_latches
            )
            if latched:
                latch_violations.append(
                    f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={start_line}:incomplete_comb_assignment_for={','.join(latched)}"
                )

    all_td_names_ca = sorted({td_k for hc in mod_harvest_cache for td_k in hc[6]}, key=len, reverse=True)
    td_ca_alt = ("|" + "|".join(re.escape(tn) for tn in all_td_names_ca)) if all_td_names_ca else ""
    ca_pre_re = re.compile(
        r"^(?:"
        rf"(?:input|output|inout|var|wire|uwire|tri|tri0|tri1|wand|wor|trior|triand|supply0|supply1|logic|reg|bit|byte|shortint|int|longint|integer|signed|unsigned|scalared|vectored|automatic|static|const{td_ca_alt})\b\s*"
        r"|\(\s*(?:supply0|strong0|pull0|weak0|highz0|supply1|strong1|pull1|weak1|highz1)\s*"
        r"(?:,\s*(?:supply0|strong0|pull0|weak0|highz0|supply1|strong1|pull1|weak1|highz1)\s*)?\)\s*"
        r"|#\s*(?:\([^;()]*\)|[0-9._]+[A-Za-z]*)\s*"
        r"|\[[^\]]*\]\s*"
        r")"
    )

    def _find_cont_feedback_sig(
        ca_lhs: str,
        ca_rhs: str,
        kc_ca: dict[str, int] | None = None,
        fn_reads_ca: dict[str, set[str]] | None = None,
    ) -> str | None:
        lhs_expr = ca_lhs.strip()
        while lhs_expr:
            m_pre = ca_pre_re.match(lhs_expr)
            if not m_pre:
                break
            lhs_expr = lhs_expr[m_pre.end() :].strip()
        if not lhs_expr:
            return None
        flat_lhs = lhs_expr.replace("{", " ").replace("}", " ")
        targets = [t.strip() for t in _split_top_level_commas(flat_lhs) if t.strip()]
        norm_rhs = re.sub(r"\s+", "", ca_rhs)
        rhs_fn_deps = _extract_rhs_dep_nodes(ca_rhs, kc_ca, fn_reads_ca) if fn_reads_ca else set()
        for tgt in targets:
            norm_tgt = re.sub(r"\s+", "", tgt)
            if rhs_fn_deps and _target_overlaps_deps(norm_tgt, rhs_fn_deps, kc_ca):
                return norm_tgt
            if "[" not in norm_tgt:
                if norm_tgt and norm_tgt not in _SV_KEYWORDS and re.search(r"\b" + re.escape(norm_tgt) + r"\b", ca_rhs):
                    return norm_tgt
            else:
                base_id = norm_tgt.split("[", 1)[0]
                if not base_id or base_id in _SV_KEYWORDS:
                    continue
                lhs_br = norm_tgt[len(base_id) :]
                l_sps = _parse_const_bracket_spans(lhs_br, kc_ca)
                for m_hit in re.finditer(
                    r"(?<![A-Za-z0-9_$])" + re.escape(base_id) + r"(?![A-Za-z0-9_$])((?:\[[^\[\]]+\])+)?",
                    norm_rhs,
                ):
                    rhs_br = m_hit.group(1)
                    if rhs_br is None or rhs_br == lhs_br:
                        return norm_tgt
                    r_sps = _parse_const_bracket_spans(rhs_br, kc_ca)
                    if _spans_overlap_lut(l_sps, r_sps):
                        return norm_tgt
        return None

    def _strip_ca_lhs_prefix(ca_lhs: str) -> str:
        lhs_expr = ca_lhs.strip()
        while lhs_expr:
            m_pre = ca_pre_re.match(lhs_expr)
            if not m_pre:
                break
            lhs_expr = lhs_expr[m_pre.end() :].strip()
        return lhs_expr

    def _rec_ca_graph(mod_idx: int, ca_lhs: str, ca_rhs: str, ln_n: int) -> None:
        lhs_expr = _strip_ca_lhs_prefix(ca_lhs)
        if not lhs_expr:
            return
        kc_g = mod_harvest_cache[mod_idx][3]
        fn_r_g = mod_harvest_cache[mod_idx][8]
        rhs_ns = _extract_rhs_dep_nodes(ca_rhs, kc_g, fn_r_g)
        for r_nd_ca in sorted(rhs_ns):
            struct_in_uses_lut[mod_idx].append((r_nd_ca, ln_n, "assign"))
        for tr in _split_top_level_commas(lhs_expr.replace("{", " ").replace("}", " ")):
            for ln_node in _expand_dep_nodes(tr, kc_g):
                _rec_comb_edge(mod_idx, ln_node, rhs_ns, ln_n)

    # Also detect continuous `assign` / `wire` / `logic` / ANSI port combinational feedback loops (including `#delay`, strengths & multi-hop cycles)
    ca_hdr_re = re.compile(
        r"\bmodule\s+(?:(?:automatic|static)\s+)?[A-Za-z_][A-Za-z0-9_]*\s*"
        r"(?:import\s+[^;]+;\s*)*"
        r"(?:#\s*\(([^;]*?)\)\s*)?\(([^;]*?)\)\s*;",
        flags=re.S,
    )
    for m_chdr in ca_hdr_re.finditer(cleaned_sv):
        hdr_line = cleaned_sv.count("\n", 0, m_chdr.start()) + 1
        mi_h = _mod_idx_at(m_chdr.start())
        kc_h = mod_harvest_cache[mi_h][3]
        fn_r_h = mod_harvest_cache[mi_h][8]
        for idx_pcl, p_chunk in enumerate(_split_top_level_commas(m_chdr.group(2) or "")):
            p_lhs, p_rhs_opt = _split_top_default_eq_lut(p_chunk)
            if p_rhs_opt is None or re.search(r"^\s*(?:parameter|localparam)\b", p_chunk):
                continue
            p_rhs = p_rhs_opt
            _rec_ca_graph(mi_h, p_lhs, p_rhs, hdr_line)
            _register_lut_net_keys(
                mi_h,
                _expand_lut_driver_keys(mi_h, _strip_ca_lhs_prefix(p_lhs)),
                f"hdr_ca@{hdr_line}:{m_chdr.start()}:{idx_pcl}",
                hdr_line,
                char_pos=m_chdr.start(),
            )
            fb_p = _find_cont_feedback_sig(p_lhs, p_rhs, kc_h, fn_r_h)
            if fb_p is not None:
                latch_violations.append(
                    f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={hdr_line}:combinational_feedback_loop_for={fb_p}"
                )

    cleaned_ca_body = ca_hdr_re.sub(
        lambda m: "".join("\n" if c == "\n" else " " for c in m.group(0)[:-1]) + ";",
        cleaned_sv,
    )
    cleaned_ca_body = re.sub(r"\btypedef\b[^;]*;", lambda m: "".join("\n" if c == "\n" else " " for c in m.group(0)), cleaned_ca_body, flags=re.S)
    for m_ca in re.finditer(
        rf"\b(assign|output|inout|wire|uwire|tri|tri0|tri1|wand|wor|trior|triand|supply0|supply1|var|logic|reg|bit|byte|shortint|int|longint|integer{td_ca_alt})\b([^;]*);",
        cleaned_ca_body,
        flags=re.S,
    ):
        ca_kw_l = m_ca.group(1)
        ca_line = cleaned_ca_body.count("\n", 0, m_ca.start()) + 1
        mi_ca = _mod_idx_at(m_ca.start())
        kc_ca = mod_harvest_cache[mi_ca][3]
        fn_r_ca = mod_harvest_cache[mi_ca][8]
        is_var_init_l = ca_kw_l not in (
            "assign",
            "output",
            "inout",
            "wire",
            "uwire",
            "tri",
            "tri0",
            "tri1",
            "wand",
            "wor",
            "trior",
            "triand",
            "supply0",
            "supply1",
        ) and not bool(
            re.search(
                r"\b(?:wire|uwire|tri|tri0|tri1|wand|wor|trior|triand|supply0|supply1)\b",
                _split_top_default_eq_lut(m_ca.group(2))[0],
            )
        )
        for idx_dcl, d_chunk in enumerate(_split_top_level_commas(m_ca.group(2))):
            ca_lhs, ca_rhs_opt = _split_top_default_eq_lut(d_chunk)
            if ca_rhs_opt is None:
                continue
            ca_rhs = ca_rhs_opt
            _rec_ca_graph(mi_ca, ca_lhs, ca_rhs, ca_line)
            _register_lut_net_keys(
                mi_ca,
                _expand_lut_driver_keys(mi_ca, _strip_ca_lhs_prefix(ca_lhs)),
                f"ca@{ca_line}:{m_ca.start()}:{idx_dcl}",
                ca_line,
                is_var_init=is_var_init_l,
                char_pos=m_ca.start(),
            )
            fb_sig = _find_cont_feedback_sig(ca_lhs, ca_rhs, kc_ca, fn_r_ca)
            if fb_sig is not None:
                latch_violations.append(
                    f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={ca_line}:combinational_feedback_loop_for={fb_sig}"
                )

    # Also record combinational gate-instance & built-in combinational Verilog primitive dependency edges
    # (both named `.PIN(...)` and positional `(arg0, ...)` ports), enforce CMOS130 pin completeness & single-driver
    # electrical rules, and reject IEEE 1800 switch-level pass-transistor latches (`tranif1`, `cmos`, `nmos`, etc.)
    cmos130_std_pins: dict[str, tuple[tuple[str, str], ...]] = {
        "BUF_X1": (("A", "input"), ("Y", "output")),
        "INV_X1": (("A", "input"), ("Y", "output")),
        "NAND2_X1": (("A", "input"), ("B", "input"), ("Y", "output")),
        "NOR2_X1": (("A", "input"), ("B", "input"), ("Y", "output")),
        "NAND3_X1": (("A", "input"), ("B", "input"), ("C", "input"), ("Y", "output")),
        "NOR3_X1": (("A", "input"), ("B", "input"), ("C", "input"), ("Y", "output")),
        "AOI21_X1": (("A1", "input"), ("A2", "input"), ("B", "input"), ("Y", "output")),
        "OAI21_X1": (("A1", "input"), ("A2", "input"), ("B", "input"), ("Y", "output")),
        "AOI22_X1": (("A1", "input"), ("A2", "input"), ("B1", "input"), ("B2", "input"), ("Y", "output")),
        "OAI22_X1": (("A1", "input"), ("A2", "input"), ("B1", "input"), ("B2", "input"), ("Y", "output")),
        "XOR2_X1": (("A", "input"), ("B", "input"), ("Y", "output")),
        "MUX2_X1": (("A", "input"), ("B", "input"), ("S", "input"), ("Y", "output")),
        "DFF_P": (("CLK", "input"), ("D", "input"), ("Q", "output")),
        "DFF_PN0": (("CLK", "input"), ("RST_N", "input"), ("D", "input"), ("Q", "output")),
        "TIEHI_X1": (("Y", "output"),),
        "TIELO_X1": (("Y", "output"),),
        "FILL_X1": (),
    }
    cmos130_alt = "|".join(re.escape(ck) for ck in sorted(cmos130_std_pins, key=len, reverse=True))
    comb_cell_hdr_re = re.compile(
        rf"\b({cmos130_alt}|INV_X\d+|BUF_X\d+|NAND\d+_X\d+|NOR\d+_X\d+|AND\d+_X\d+|OR\d+_X\d+|XOR\d+_X\d+|XNOR\d+_X\d+|AOI\d+_X\d+|OAI\d+_X\d+|MUX\d+_X\d+)"
        r"(?:\s*#\s*(?:\([^;]*?\)|[0-9._]+[A-Za-z]*)\s*|\s+)"
        r"(?:\\\S+\s+|[A-Za-z_][A-Za-z0-9_$]*\s*)"
        r"(?:\[[^\]]*\]\s*)*\(",
        flags=re.S,
    )
    cell_chain_hdr_re = re.compile(
        r"\s*,\s*(?:\\\S+\s+|[A-Za-z_][A-Za-z0-9_$]*\s*)(?:\[[^\]]*\]\s*)*\(",
        flags=re.S,
    )
    const_cell_lit_re = re.compile(r"^(?:\d+\s*'[sS]?[bBoOdDhH]\s*[0-9a-fA-FxXzZ_]+|'[01xXzZ]|\d+)$")
    driven_cell_nets_by_mod: list[set[str]] = [set() for _ in range(len(mod_harvest_cache))]
    pos_gc = 0
    while True:
        m_gc = comb_cell_hdr_re.search(cleaned_ca_body, pos_gc)
        if not m_gc:
            break
        ctype_gc = m_gc.group(1)
        mi_gc = _mod_idx_at(m_gc.start())
        kc_gc = mod_harvest_cache[mi_gc][3]
        fn_r_gc = mod_harvest_cache[mi_gc][8]
        cur_open_gc = m_gc.end() - 1
        cur_start_gc = m_gc.start()
        while True:
            end_gc = _skip_balanced_parens(cleaned_ca_body, cur_open_gc)
            pos_gc = end_gc
            if ctype_gc != "FILL_X1":
                gc_line = cleaned_ca_body.count("\n", 0, cur_start_gc) + 1
                p_blob_gc = cleaned_ca_body[cur_open_gc + 1 : max(cur_open_gc + 1, end_gc - 1)].strip()
                raw_gc_args = _split_top_level_commas(p_blob_gc) if p_blob_gc else []
                std_pin_list = cmos130_std_pins.get(ctype_gc)
                std_pin_map = dict(std_pin_list) if std_pin_list is not None else None
                wc_cnt_gc = sum(1 for a_wg in raw_gc_args if a_wg.strip() == ".__sv_wildcard_ports__")
                if wc_cnt_gc > 0:
                    if wc_cnt_gc > 1:
                        latch_violations.append(
                            f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={gc_line}:duplicate_wildcard_ports_on_{ctype_gc}"
                        )
                    explicit_p_gc = {
                        m_eg.group(1)
                        for a_wg in raw_gc_args
                        for m_eg in (re.match(r"^\.\s*([A-Za-z0-9_]+)\b", a_wg.strip()),)
                        if m_eg and m_eg.group(1) != "__sv_wildcard_ports__"
                    }
                    expanded_gc_args: list[str] = []
                    for a_wg in raw_gc_args:
                        if a_wg.strip() == ".__sv_wildcard_ports__":
                            if std_pin_list is not None:
                                for fp_wg, _ in std_pin_list:
                                    if fp_wg not in explicit_p_gc:
                                        expanded_gc_args.append(f".{fp_wg}({fp_wg})")
                        else:
                            expanded_gc_args.append(a_wg)
                    raw_gc_args = expanded_gc_args
                out_exprs_gc: list[str] = []
                in_nodes_gc: set[str] = set()
                seen_gc_pins: set[str] = set()
                saw_named_gc = wc_cnt_gc > 0
                saw_pos_gc = False
                for idx_ga, arg_ga in enumerate(raw_gc_args):
                    a_trim = arg_ga.strip()
                    if not a_trim:
                        latch_violations.append(
                            f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={gc_line}:empty_port_arg_on_{ctype_gc}"
                        )
                        continue
                    m_np_gc = re.match(r"^\.\s*([A-Za-z0-9_]+)(?:\s*\(([\s\S]*)\))?$", a_trim)
                    if m_np_gc:
                        saw_named_gc = True
                        gp_raw = m_np_gc.group(1)
                        gp_expr = m_np_gc.group(2).strip() if m_np_gc.group(2) is not None else gp_raw
                        if gp_raw in seen_gc_pins:
                            latch_violations.append(
                                f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={gc_line}:duplicate_cell_pin={ctype_gc}.{gp_raw}"
                            )
                        seen_gc_pins.add(gp_raw)
                        if std_pin_map is not None and gp_raw not in std_pin_map:
                            latch_violations.append(
                                f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={gc_line}:unknown_cell_pin={ctype_gc}.{gp_raw}"
                            )
                            continue
                        if not gp_expr:
                            latch_violations.append(
                                f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={gc_line}:unconnected_cell_pin={ctype_gc}.{gp_raw}"
                            )
                            continue
                        is_out_gp = (
                            std_pin_map[gp_raw] == "output"
                            if (std_pin_map is not None and gp_raw in std_pin_map)
                            else (gp_raw.upper() in ("Y", "Q", "QN", "Z", "ZN", "O", "OUT"))
                        )
                    else:
                        saw_pos_gc = True
                        gp_expr = a_trim
                        if std_pin_list is not None:
                            if idx_ga >= len(std_pin_list):
                                latch_violations.append(
                                    f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={gc_line}:excess_positional_pins_on_{ctype_gc}"
                                )
                                continue
                            gp_raw, p_dir_s = std_pin_list[idx_ga]
                            seen_gc_pins.add(gp_raw)
                            is_out_gp = p_dir_s == "output"
                        else:
                            gp_raw = f"pos_{idx_ga}"
                            is_out_gp = idx_ga == len(raw_gc_args) - 1
                    if is_out_gp:
                        if const_cell_lit_re.fullmatch(gp_expr):
                            latch_violations.append(
                                f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={gc_line}:constant_tied_cell_output={ctype_gc}.{gp_raw}"
                            )
                        else:
                            out_exprs_gc.append(gp_expr)
                            _register_lut_net_keys(
                                mi_gc,
                                _expand_lut_driver_keys(mi_gc, gp_expr),
                                f"cell:{ctype_gc}@{gc_line}:{cur_open_gc}:{gp_raw}",
                                gc_line,
                                char_pos=cur_open_gc,
                            )
                    else:
                        in_nodes_gc.update(_extract_rhs_dep_nodes(gp_expr, kc_gc, fn_r_gc))
                if saw_named_gc and saw_pos_gc:
                    latch_violations.append(
                        f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={gc_line}:mixed_named_and_positional_pins_on_{ctype_gc}"
                    )
                if std_pin_map is not None and seen_gc_pins != set(std_pin_map.keys()):
                    miss_gc = sorted(set(std_pin_map.keys()) - seen_gc_pins)
                    if miss_gc:
                        latch_violations.append(
                            f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={gc_line}:missing_cell_pins={ctype_gc}:{','.join(miss_gc)}"
                        )
                for in_nd_chk_l in sorted(in_nodes_gc):
                    struct_in_uses_lut[mi_gc].append((in_nd_chk_l, gc_line, ctype_gc))
                if ctype_gc not in ("DFF_P", "DFF_PN0", "TIEHI_X1", "TIELO_X1", "FILL_X1"):
                    for o_ex in out_exprs_gc:
                        for o_nd in _expand_dep_nodes(o_ex.replace("{", " ").replace("}", " "), kc_gc):
                            _rec_comb_edge(mi_gc, o_nd, in_nodes_gc, gc_line)
            m_next_gc = cell_chain_hdr_re.match(cleaned_ca_body, pos_gc)
            if not m_next_gc:
                m_alt_gc = re.match(
                    r"\s*(?:\\\S+\s+|[A-Za-z_][A-Za-z0-9_$]*\s*)(?:\[[^\]]*\]\s*)*\(",
                    cleaned_ca_body[pos_gc:],
                    flags=re.S,
                )
                if m_alt_gc and not _lut_pp_coexist(
                    _lut_pp_at_pos(cur_open_gc),
                    _lut_pp_at_pos(pos_gc + m_alt_gc.end() - 1),
                ):
                    cur_start_gc = pos_gc
                    cur_open_gc = pos_gc + m_alt_gc.end() - 1
                    continue
                break
            cur_start_gc = m_next_gc.start()
            cur_open_gc = m_next_gc.end() - 1

    for m_sw in re.finditer(
        r"\b(tranif0|tranif1|rtranif0|rtranif1|tran|rtran|cmos|rcmos|nmos|pmos|rnmos|rpmos|trireg)\b",
        cleaned_ca_body,
    ):
        sw_ln = cleaned_ca_body.count("\n", 0, m_sw.start()) + 1
        latch_violations.append(
            f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={sw_ln}:switch_level_pass_gate={m_sw.group(1)}"
        )

    prim_comb_re = re.compile(
        r"\b(and|nand|or|nor|xor|xnor|buf|not|bufif0|bufif1|notif0|notif1)\b\s*"
        r"(?:\([^;()]*\)\s*)?(?:#\s*(?:\([^;]*?\)|[0-9._]+)\s*)?"
        r"(?:(?:\\\S+\s+|[A-Za-z_][A-Za-z0-9_$]*\s*)(?:\[[^\]]*\]\s*)*)?\(",
        flags=re.S,
    )
    prim_chain_re = re.compile(
        r"\s*,\s*(?:(?:\\\S+\s+|[A-Za-z_][A-Za-z0-9_$]*\s*)(?:\[[^\]]*\]\s*)*)?\(",
        flags=re.S,
    )
    pos_pr = 0
    while True:
        m_pr = prim_comb_re.search(cleaned_ca_body, pos_pr)
        if not m_pr:
            break
        prim_kw = m_pr.group(1)
        mi_pr = _mod_idx_at(m_pr.start())
        kc_pr = mod_harvest_cache[mi_pr][3]
        fn_r_pr = mod_harvest_cache[mi_pr][8]
        cur_open_pr = m_pr.end() - 1
        cur_start_pr = m_pr.start()
        while True:
            end_pr = _skip_balanced_parens(cleaned_ca_body, cur_open_pr)
            pos_pr = end_pr
            pr_line = cleaned_ca_body.count("\n", 0, cur_start_pr) + 1
            pr_args = [
                a_p.strip()
                for a_p in _split_top_level_commas(cleaned_ca_body[cur_open_pr + 1 : max(cur_open_pr + 1, end_pr - 1)])
                if a_p.strip()
            ]
            if len(pr_args) >= 2:
                # IEEE 1800-2017 §28.4: `buf` and `not` have 1..N-1 output terminals (`pr_args[:-1]`) and 1 input (`pr_args[-1]`)!
                if prim_kw in ("buf", "not"):
                    out_pr_terms = pr_args[:-1]
                    in_pr_terms = [pr_args[-1]]
                else:
                    out_pr_terms = [pr_args[0]]
                    in_pr_terms = pr_args[1:]
                in_pr: set[str] = set()
                for in_a_p in in_pr_terms:
                    in_pr.update(_extract_rhs_dep_nodes(in_a_p, kc_pr, fn_r_pr))
                for in_pr_chk_l in sorted(in_pr):
                    struct_in_uses_lut[mi_pr].append((in_pr_chk_l, pr_line, prim_kw))
                for idx_opl, out_a_p in enumerate(out_pr_terms):
                    if prim_kw in ("and", "nand", "or", "nor", "xor", "xnor", "buf", "not", "bufif0", "bufif1", "notif0", "notif1"):
                        if const_cell_lit_re.fullmatch(out_a_p):
                            latch_violations.append(
                                f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={pr_line}:constant_tied_primitive_output={prim_kw}"
                            )
                        else:
                            _register_lut_net_keys(
                                mi_pr,
                                _expand_lut_driver_keys(mi_pr, out_a_p),
                                f"prim:{prim_kw}@{pr_line}:{cur_open_pr}:{idx_opl}",
                                pr_line,
                                char_pos=cur_open_pr,
                            )
                    for o_nd_p in _expand_dep_nodes(out_a_p, kc_pr):
                        _rec_comb_edge(mi_pr, o_nd_p, in_pr, pr_line)
            m_next_pr = prim_chain_re.match(cleaned_ca_body, pos_pr)
            if not m_next_pr:
                break
            cur_start_pr = m_next_pr.start()
            cur_open_pr = m_next_pr.end() - 1

    user_mod_specs_lut: dict[str, tuple[int, list[tuple[str, str, bool]]]] = {
        mc[0]: (idx_mc, mc[1])
        for idx_mc, mc in enumerate(mod_callable_cache)
        if mc[0] and mc[0] not in cmos130_std_pins
    }
    submod_insts_lut: list[list[tuple[str, dict[str, str], int]]] = [[] for _ in mod_ranges]
    if user_mod_specs_lut:
        umod_alt_l = "|".join(re.escape(umn) for umn in sorted(user_mod_specs_lut, key=len, reverse=True))
        umod_inst_re_l = re.compile(
            rf"(?:^|[;:\n)]|\bendmodule\b|\bbegin\b(?:\s*:\s*[A-Za-z_][A-Za-z0-9_]*)?|\bend\b(?:\s*:\s*[A-Za-z_][A-Za-z0-9_]*)?|\bendgenerate\b|\bgenerate\b|\belse\b)\s*"
            rf"\b({umod_alt_l})"
            r"(?:\s*#\s*(?:\([^;]*?\)|[0-9._]+[A-Za-z]*)\s*|\s+)"
            r"([A-Za-z_\\][A-Za-z0-9_$]*)\s*(?:\[[^\]]*\]\s*)*\(",
            flags=re.S,
        )
        masked_inst_chars_l = list(cleaned_ca_body)
        for idx_mm, (mr_sm, _) in enumerate(mod_ranges):
            mt_mm = mod_texts_list[idx_mm]
            for fs_m, fe_m, _, _, _ in _iter_sv_functions_lut(mt_mm):
                for ck_i in range(mr_sm + fs_m, min(mr_sm + fe_m, len(masked_inst_chars_l))):
                    if masked_inst_chars_l[ck_i] != "\n":
                        masked_inst_chars_l[ck_i] = " "
            for ts_m, te_m, _, _, _, _ in _iter_sv_tasks_lut(mt_mm):
                for ck_i in range(mr_sm + ts_m, min(mr_sm + te_m, len(masked_inst_chars_l))):
                    if masked_inst_chars_l[ck_i] != "\n":
                        masked_inst_chars_l[ck_i] = " "
        masked_inst_body_l = "".join(masked_inst_chars_l)
        umod_chain_re_l = re.compile(
            r"\s*,\s*([A-Za-z_\\][A-Za-z0-9_$]*)\s*(?:\[[^\]]*\]\s*)*\(",
            flags=re.S,
        )
        pos_uml = 0
        while True:
            m_uml = umod_inst_re_l.search(masked_inst_body_l, pos_uml)
            if not m_uml:
                break
            sub_mn_l = m_uml.group(1)
            caller_mi_l = _mod_idx_at(m_uml.start(1))
            caller_mn_l = mod_callable_cache[caller_mi_l][0]
            _, sub_pspec_l = user_mod_specs_lut[sub_mn_l]
            cur_inst_nm_l = m_uml.group(2)
            cur_open_uml = m_uml.end() - 1
            cur_start_uml = m_uml.start(1)
            while True:
                end_uml = _skip_balanced_parens(masked_inst_body_l, cur_open_uml)
                pos_uml = end_uml
                if cur_inst_nm_l not in _SV_KEYWORDS:
                    inst_ln_l = masked_inst_body_l.count("\n", 0, cur_start_uml) + 1
                    if sub_mn_l == caller_mn_l:
                        latch_violations.append(
                            f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={inst_ln_l}:recursive_module_instantiation={sub_mn_l}"
                        )
                    else:
                        p_blob_uml = masked_inst_body_l[cur_open_uml + 1 : max(cur_open_uml + 1, end_uml - 1)].strip()
                        raw_uml_args = _split_top_level_commas(p_blob_uml) if p_blob_uml else []
                        conn_map_l: dict[str, str] = {}
                        has_wc_uml = False
                        for idx_ul, ul_raw in enumerate(raw_uml_args):
                            ul_s = ul_raw.strip()
                            if not ul_s:
                                continue
                            if ul_s == ".__sv_wildcard_ports__":
                                has_wc_uml = True
                                continue
                            m_np_l = re.match(r"^\.\s*([A-Za-z_][A-Za-z0-9_]*)(?:\s*\(([\s\S]*)\))?$", ul_s)
                            if m_np_l:
                                fp_l = m_np_l.group(1)
                                act_l = m_np_l.group(2).strip() if m_np_l.group(2) is not None else fp_l
                                conn_map_l[fp_l] = act_l
                            elif idx_ul < len(sub_pspec_l):
                                conn_map_l[sub_pspec_l[idx_ul][0]] = ul_s
                        if has_wc_uml:
                            for fp_wcl, _, _ in sub_pspec_l:
                                conn_map_l.setdefault(fp_wcl, fp_wcl)
                        if conn_map_l:
                            submod_insts_lut[caller_mi_l].append((sub_mn_l, conn_map_l, inst_ln_l))
                            kc_sub_in_l = mod_harvest_cache[caller_mi_l][3]
                            fn_r_sub_in_l = mod_harvest_cache[caller_mi_l][8]
                            for fp_sub_l, fp_dir_l, _ in sub_pspec_l:
                                if fp_dir_l == "input":
                                    act_in_l = conn_map_l.get(fp_sub_l, "").strip()
                                    if act_in_l:
                                        for in_nd_sl in sorted(_extract_rhs_dep_nodes(act_in_l, kc_sub_in_l, fn_r_sub_in_l)):
                                            struct_in_uses_lut[caller_mi_l].append((in_nd_sl, inst_ln_l, sub_mn_l))
                                if fp_dir_l in ("output", "inout"):
                                    act_sub_l = conn_map_l.get(fp_sub_l, "").strip()
                                    if act_sub_l:
                                        if const_cell_lit_re.fullmatch(act_sub_l):
                                            latch_violations.append(
                                                f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={inst_ln_l}:constant_tied_submodule_output={sub_mn_l}.{fp_sub_l}"
                                            )
                                        else:
                                            _register_lut_net_keys(
                                                caller_mi_l,
                                                _expand_lut_driver_keys(caller_mi_l, act_sub_l),
                                                f"submod:{sub_mn_l}@{inst_ln_l}:{cur_open_uml}:{fp_sub_l}",
                                                inst_ln_l,
                                                char_pos=cur_open_uml,
                                            )
                m_next_uml = umod_chain_re_l.match(masked_inst_body_l, pos_uml)
                if not m_next_uml:
                    m_alt_uml = re.match(
                        r"\s*([A-Za-z_\\][A-Za-z0-9_$]*)\s*(?:\[[^\]]*\]\s*)*\(",
                        masked_inst_body_l[pos_uml:],
                        flags=re.S,
                    )
                    if (
                        m_alt_uml
                        and m_alt_uml.group(1) not in _SV_KEYWORDS
                        and m_alt_uml.group(1) not in user_mod_specs_lut
                        and not _lut_pp_coexist(
                            _lut_pp_at_pos(cur_open_uml),
                            _lut_pp_at_pos(pos_uml + m_alt_uml.end() - 1),
                        )
                    ):
                        cur_inst_nm_l = m_alt_uml.group(1)
                        cur_start_uml = pos_uml + m_alt_uml.start(1)
                        cur_open_uml = pos_uml + m_alt_uml.end() - 1
                        continue
                    break
                cur_inst_nm_l = m_next_uml.group(1)
                cur_start_uml = m_next_uml.start(1)
                cur_open_uml = m_next_uml.end() - 1

        if any(submod_insts_lut):
            for _ in range(len(mod_ranges) + 1):
                changed_sub_l = False
                port_reach_l: dict[str, dict[str, set[str]]] = {}
                for sub_mn_k, (sub_mi_k, sub_ps_k) in user_mod_specs_lut.items():
                    g_sub_k = comb_graphs_by_mod[sub_mi_k]
                    if not g_sub_k or not sub_ps_k:
                        continue
                    base_adj_l: dict[str, set[str]] = {}
                    for u_s, (_, d_s) in g_sub_k.items():
                        base_adj_l.setdefault(u_s.split("[", 1)[0], set()).update(dv_s.split("[", 1)[0] for dv_s in d_s)
                    in_ps_l = {pn for pn, pd, _ in sub_ps_k if pd in ("input", "inout")}
                    out_ps_l = [pn for pn, pd, _ in sub_ps_k if pd in ("output", "inout")]
                    pr_map_l: dict[str, set[str]] = {}
                    for opn_l in out_ps_l:
                        if opn_l not in base_adj_l:
                            continue
                        vis_l: set[str] = {opn_l}
                        q_l: list[str] = [opn_l]
                        hit_in_l: set[str] = set()
                        while q_l:
                            cur_l = q_l.pop()
                            for nxt_l in base_adj_l.get(cur_l, ()):
                                if nxt_l in in_ps_l and nxt_l != opn_l:
                                    hit_in_l.add(nxt_l)
                                if nxt_l not in vis_l:
                                    vis_l.add(nxt_l)
                                    q_l.append(nxt_l)
                        if hit_in_l:
                            pr_map_l[opn_l] = hit_in_l
                    if pr_map_l:
                        port_reach_l[sub_mn_k] = pr_map_l

                for caller_mi_l, inst_list_l in enumerate(submod_insts_lut):
                    if not inst_list_l:
                        continue
                    kc_cl = mod_harvest_cache[caller_mi_l][3]
                    fn_r_cl = mod_harvest_cache[caller_mi_l][8]
                    g_cl = comb_graphs_by_mod[caller_mi_l]
                    for sub_mn_i, conn_i, inst_ln_i in inst_list_l:
                        pr_i = port_reach_l.get(sub_mn_i)
                        if not pr_i:
                            continue
                        for out_pn, dep_in_pns in pr_i.items():
                            out_ex_l = conn_i.get(out_pn, "").strip()
                            if not out_ex_l:
                                continue
                            in_deps_l: set[str] = set()
                            for in_pn in dep_in_pns:
                                in_ex_l = conn_i.get(in_pn, "").strip()
                                if in_ex_l:
                                    in_deps_l.update(_extract_rhs_dep_nodes(in_ex_l, kc_cl, fn_r_cl))
                            if not in_deps_l:
                                continue
                            for out_nd_l in _expand_dep_nodes(out_ex_l.replace("{", " ").replace("}", " "), kc_cl):
                                prev_s_l = g_cl.get(out_nd_l, (inst_ln_i, set()))[1]
                                if not in_deps_l.issubset(prev_s_l):
                                    _rec_comb_edge(caller_mi_l, out_nd_l, in_deps_l, inst_ln_i)
                                    changed_sub_l = True
                if not changed_sub_l:
                    break

    for idx_vil, v_init_map_l in enumerate(var_init_lut):
        if not v_init_map_l:
            continue
        d_ex_vil = drv_exact_lut[idx_vil]
        d_pr_vil = drv_prefix_lut[idx_vil]
        for v_nk_l, v_entries_l in v_init_map_l.items():
            for v_ln_l, v_pp_l in v_entries_l:
                tags_t_l: set[str] = set()
                for dt_el, pp_el in d_ex_vil.get(v_nk_l, ()):
                    if _lut_pp_coexist(pp_el, v_pp_l):
                        tags_t_l.add(dt_el)
                if "[" in v_nk_l:
                    anc_vl = v_nk_l
                    while "[" in anc_vl:
                        anc_vl = anc_vl.rsplit("[", 1)[0]
                        for dt_al, pp_al in d_ex_vil.get(anc_vl, ()):
                            if _lut_pp_coexist(pp_al, v_pp_l):
                                tags_t_l.add(dt_al)
                for dt_pl, pp_pl in d_pr_vil.get(v_nk_l, ()):
                    if _lut_pp_coexist(pp_pl, v_pp_l):
                        tags_t_l.add(dt_pl)
                if any(not tg.startswith("proc_ff@") for tg in tags_t_l) or len(tags_t_l) > 1:
                    latch_violations.append(
                        f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={v_ln_l}:var_init_conflicts_with_driver={v_nk_l}"
                    )

    for idx_io_l, mc_io_l in enumerate(mod_callable_cache):
        mod_ln_io_l = cleaned_sv.count("\n", 0, mod_ranges[idx_io_l][0]) + 1
        for pn_iol, pd_iol, _ in mc_io_l[1]:
            if pd_iol == "inout":
                init_bases_lut[idx_io_l].add(pn_iol)
            elif pd_iol == "output":
                struct_in_uses_lut[idx_io_l].append((pn_iol, mod_ln_io_l, "output"))

    for idx_ul_m, in_uses_l in enumerate(struct_in_uses_lut):
        if not in_uses_l:
            continue
        _, _, mod_fns_ul, mod_kc_ul, mod_sr_ul, mod_unp_ul, mod_td_ul, _, _ = mod_harvest_cache[idx_ul_m]
        mod_tasks_ul = set(mod_callable_cache[idx_ul_m][3].keys())
        d_ex_ul = drv_exact_lut[idx_ul_m]
        v_in_ul = var_init_lut[idx_ul_m]
        whole_driven_ul = (
            init_bases_lut[idx_ul_m]
            | set(mod_kc_ul.keys())
            | set(mod_fns_ul)
            | mod_tasks_ul
            | set(mod_td_ul.keys())
            | param_names_lut[idx_ul_m]
            | _SV_KEYWORDS
        )
        driven_bases_ul = (
            {k_u.split("[", 1)[0] for k_u in d_ex_ul}
            | {k_u.split("[", 1)[0] for k_u in v_in_ul}
            | whole_driven_ul
        )

        def _is_fully_drv_l(nd_q: str, _d: int = 0) -> bool:
            if _d > 8:
                return True
            bq = nd_q.split("[", 1)[0].lstrip("\\").strip()
            if bq not in driven_bases_ul:
                return False
            if bq in whole_driven_ul or bq in d_ex_ul or bq in v_in_ul or nd_q in d_ex_ul or nd_q in v_in_ul:
                return True
            if "[" in nd_q:
                anc_q = nd_q
                while "[" in anc_q:
                    anc_q = anc_q.rsplit("[", 1)[0]
                    if anc_q in d_ex_ul or anc_q in v_in_ul:
                        return True
            if bq not in mod_unp_ul and nd_q in mod_sr_ul:
                lo_q, hi_q = mod_sr_ul[nd_q]
                return all(_is_fully_drv_l(f"{nd_q}[{bi_q}]", _d + 1) for bi_q in range(lo_q, hi_q + 1))
            if "[" in nd_q and _parse_const_bracket_spans(nd_q[len(bq) :], mod_kc_ul) is None:
                return True if bq in mod_unp_ul else _is_fully_drv_l(bq, _d + 1)
            return bq in mod_unp_ul

        seen_undrv_l: set[str] = set()
        for nd_ul, ln_ul, lbl_ul in in_uses_l:
            b_ul = nd_ul.split("[", 1)[0].lstrip("\\").strip()
            if not b_ul or b_ul.startswith("__") or "::" in nd_ul or "." in nd_ul:
                continue
            is_drv_ul = _is_fully_drv_l(nd_ul)
            if not is_drv_ul and nd_ul not in seen_undrv_l:
                seen_undrv_l.add(nd_ul)
                latch_violations.append(
                    f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={ln_ul}:undriven_floating_input={lbl_ul}:{nd_ul}"
                )

    for g_mod in comb_graphs_by_mod:
        if not g_mod:
            continue
        adj: dict[str, set[str]] = {u: set(info[1]) for u, info in g_mod.items()}
        all_nodes = set(adj.keys()) | {v for deps in adj.values() for v in deps}
        sub_by_prefix: dict[str, list[str]] = {}
        for nd in all_nodes:
            cur_pf = nd
            while "[" in cur_pf:
                cur_pf = cur_pf.rsplit("[", 1)[0]
                if cur_pf in all_nodes:
                    sub_by_prefix.setdefault(cur_pf, []).append(nd)
        for pfx_v, sub_nodes in sub_by_prefix.items():
            if pfx_v in g_mod:
                for bn in sub_nodes:
                    if bn not in g_mod:
                        adj.setdefault(bn, set()).add(pfx_v)
            else:
                adj.setdefault(pfx_v, set()).update(bn for bn in sub_nodes if bn in g_mod)
        for u_adj, dep_s in list(adj.items()):
            extra_b: set[str] = set()
            for dep_v in dep_s:
                if dep_v in sub_by_prefix:
                    for bn in sub_by_prefix[dep_v]:
                        if bn != u_adj and bn in g_mod:
                            extra_b.add(bn)
            if extra_b:
                dep_s.update(extra_b)

        color: dict[str, int] = {}
        reported_cyc: set[str] = set()
        for start_n in sorted(g_mod.keys()):
            if color.get(start_n, 0) != 0:
                continue
            stack_dfs: list[tuple[str, list[str], int]] = [(start_n, sorted(adj.get(start_n, ())), 0)]
            color[start_n] = 1
            while stack_dfs:
                u_n, nbrs, idx_nb = stack_dfs[-1]
                if idx_nb >= len(nbrs):
                    color[u_n] = 2
                    stack_dfs.pop()
                    continue
                stack_dfs[-1] = (u_n, nbrs, idx_nb + 1)
                v_n = nbrs[idx_nb]
                st_v = color.get(v_n, 0)
                if st_v == 1:
                    if v_n not in reported_cyc:
                        reported_cyc.add(v_n)
                        ln_c = g_mod.get(v_n, g_mod.get(u_n, (1, set())))[0]
                        latch_violations.append(
                            f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={ln_c}:combinational_feedback_cycle_for={v_n}"
                        )
                elif st_v == 0 and v_n in adj:
                    color[v_n] = 1
                    stack_dfs.append((v_n, sorted(adj.get(v_n, ())), 0))

    return nba_offsets, latch_violations


def _split_top_level_commas(text: str) -> list[str]:
    """Split `text` on commas only at depth 0 outside `(...)`, `[...]`, and `{...}`."""
    parts: list[str] = []
    p_dep = 0
    b_dep = 0
    c_dep = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch == "(":
            p_dep += 1
        elif ch == ")":
            p_dep = max(0, p_dep - 1)
        elif ch == "[":
            b_dep += 1
        elif ch == "]":
            b_dep = max(0, b_dep - 1)
        elif ch == "{":
            c_dep += 1
        elif ch == "}":
            c_dep = max(0, c_dep - 1)
        elif ch == "," and p_dep == 0 and b_dep == 0 and c_dep == 0:
            parts.append(text[start:idx])
            start = idx + 1
    parts.append(text[start:])
    return parts


def _sv_const_expr_to_py_lut(expr_s: str, _depth: int = 0) -> str:
    """Convert SV `!`, `&&`, `||`, `===`/`!==`, and balanced `cond ? a : b` ternaries into valid Python AST syntax."""
    if _depth > 32:
        return " __NONCONST__ "
    s = expr_s.strip()
    if not s:
        return s
    # 1. Recursively rewrite balanced `(...)` interiors first
    buf: list[str] = []
    n = len(s)
    i = 0
    while i < n:
        if s[i] == "(":
            end_p = _skip_balanced_parens(s, i)
            if end_p <= i + 1 or s[end_p - 1] != ")":
                return " __NONCONST__ "
            inner_py = _sv_const_expr_to_py_lut(s[i + 1 : end_p - 1], _depth + 1)
            buf.append(f"({inner_py})")
            i = end_p
        else:
            buf.append(s[i])
            i += 1
    s = "".join(buf)

    # 2. Rewrite top-level unary logical `!atom` -> `__sv_not__(atom)` (not `!=` / `!==`)
    while True:
        m_not = re.search(r"!(?!=)", s)
        if not m_not:
            break
        j = m_not.end()
        while j < len(s) and s[j].isspace():
            j += 1
        if j >= len(s):
            return " __NONCONST__ "
        if s[j] == "(":
            end_a = _skip_balanced_parens(s, j)
        else:
            m_at = re.match(r"^[+~-]*\s*[A-Za-z0-9_$']+(?:\s*\([^()]*\))?", s[j:])
            if not m_at:
                return " __NONCONST__ "
            end_a = j + m_at.end()
            if end_a < len(s) and s[end_a] == "(":
                end_a = _skip_balanced_parens(s, end_a)
        atom_s = s[j:end_a]
        s = f"{s[:m_not.start()]} __sv_not__({atom_s}) {s[end_a:]}"

    # 3. Rewrite top-level SV ternary `cond ? then_e : else_e` (right-associative)
    p_dep = 0
    q_idx = -1
    for idx_c, ch in enumerate(s):
        if ch == "(":
            p_dep += 1
        elif ch == ")":
            p_dep = max(0, p_dep - 1)
        elif ch == "?" and p_dep == 0:
            q_idx = idx_c
            break
    if q_idx >= 0:
        p_dep = 0
        q_nest = 0
        c_idx = -1
        for idx_c in range(q_idx + 1, len(s)):
            ch = s[idx_c]
            if ch == "(":
                p_dep += 1
            elif ch == ")":
                p_dep = max(0, p_dep - 1)
            elif p_dep == 0:
                if ch == "?":
                    q_nest += 1
                elif ch == ":":
                    if q_nest == 0:
                        c_idx = idx_c
                        break
                    q_nest -= 1
        if c_idx < 0:
            return " __NONCONST__ "
        cond_py = _sv_const_expr_to_py_lut(s[:q_idx], _depth + 1)
        then_py = _sv_const_expr_to_py_lut(s[q_idx + 1 : c_idx], _depth + 1)
        else_py = _sv_const_expr_to_py_lut(s[c_idx + 1 :], _depth + 1)
        s = f"(({then_py}) if (({cond_py}) != 0) else ({else_py}))"

    s = s.replace("===", "==").replace("!==", "!=")
    s = s.replace("&&", " and ").replace("||", " or ")
    return s


def _eval_const_int(rhs_expr: str, known_consts: dict[str, int]) -> int | None:
    try:
        s = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*::", "", rhs_expr.strip())
        if not s or "{" in s:
            return None
        s = re.sub(r"\$(?:signed|unsigned)\s*\(", "(", s)
        s = re.sub(r"\b(?:signed|unsigned)'\s*\(", "(", s)
        s = re.sub(r"\$clog2\s*\(", "__sv_clog2__(", s)

        def _rep_based(m_b: re.Match[str]) -> str:
            w_str, s_flag, base_ch, digits = (
                m_b.group(1),
                m_b.group(2),
                m_b.group(3).lower(),
                m_b.group(4).replace("_", ""),
            )
            if not digits or any(c in digits.lower() for c in ("x", "z")):
                return " __NONCONST__ "
            base_n = {"b": 2, "o": 8, "d": 10, "h": 16}[base_ch]
            try:
                val = int(digits, base_n)
            except ValueError:
                return " __NONCONST__ "
            if w_str:
                w = int(w_str)
                if 0 < w <= 128:
                    val &= (1 << w) - 1
                    if s_flag and (val & (1 << (w - 1))):
                        val -= 1 << w
            return f"(-0x{-val:x})" if val < 0 else f"(0x{val:x})"

        s = re.sub(r"(\d+)?\s*'([sS])?([bBoOdDhH])\s*([0-9a-fA-F_xXzZ]+)", _rep_based, s)
        s = re.sub(r"(?<!\w)'0\b", "0", s)
        s = re.sub(r"(?<!\w)'1\b", "(-1)", s)
        s = s.replace(">>>", ">>").replace("<<<", "<<")
        if "__NONCONST__" in s:
            return None
        s = _sv_const_expr_to_py_lut(s)
        if "__NONCONST__" in s:
            return None
        tree = ast.parse(s, mode="eval")

        def _ev(node: ast.AST, depth: int = 0) -> int | None:
            if depth > 32:
                return None
            if isinstance(node, ast.Expression):
                return _ev(node.body, depth + 1)
            if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
                return int(node.value)
            if isinstance(node, ast.Name):
                return known_consts.get(node.id)
            if isinstance(node, ast.IfExp):
                tv = _ev(node.test, depth + 1)
                if tv is None:
                    return None
                return _ev(node.body if tv != 0 else node.orelse, depth + 1)
            if isinstance(node, ast.BoolOp):
                bvals = [_ev(v_n, depth + 1) for v_n in node.values]
                if any(bv is None for bv in bvals):
                    return None
                if isinstance(node.op, ast.And):
                    return 1 if all((bv or 0) != 0 for bv in bvals) else 0
                if isinstance(node.op, ast.Or):
                    return 1 if any((bv or 0) != 0 for bv in bvals) else 0
                return None
            if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
                lv_c = _ev(node.left, depth + 1)
                rv_c = _ev(node.comparators[0], depth + 1)
                if lv_c is None or rv_c is None:
                    return None
                op_c = node.ops[0]
                if isinstance(op_c, ast.Eq):
                    return 1 if lv_c == rv_c else 0
                if isinstance(op_c, ast.NotEq):
                    return 1 if lv_c != rv_c else 0
                if isinstance(op_c, ast.Lt):
                    return 1 if lv_c < rv_c else 0
                if isinstance(op_c, ast.LtE):
                    return 1 if lv_c <= rv_c else 0
                if isinstance(op_c, ast.Gt):
                    return 1 if lv_c > rv_c else 0
                if isinstance(op_c, ast.GtE):
                    return 1 if lv_c >= rv_c else 0
                return None
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and len(node.args) == 1
                and not node.keywords
            ):
                if node.func.id == "__sv_clog2__":
                    av = _ev(node.args[0], depth + 1)
                    if av is None or av < 0:
                        return None
                    return 0 if av <= 1 else (av - 1).bit_length()
                if node.func.id == "__sv_not__":
                    av_n = _ev(node.args[0], depth + 1)
                    return None if av_n is None else (1 if av_n == 0 else 0)
            if isinstance(node, ast.UnaryOp):
                v = _ev(node.operand, depth + 1)
                if v is None:
                    return None
                if isinstance(node.op, ast.UAdd):
                    return +v
                if isinstance(node.op, ast.USub):
                    return -v
                if isinstance(node.op, ast.Invert):
                    return ~v
                return None
            if isinstance(node, ast.BinOp):
                lv = _ev(node.left, depth + 1)
                rv = _ev(node.right, depth + 1)
                if lv is None or rv is None:
                    return None
                if isinstance(node.op, ast.Add):
                    return lv + rv
                if isinstance(node.op, ast.Sub):
                    return lv - rv
                if isinstance(node.op, ast.Mult):
                    return lv * rv
                if isinstance(node.op, (ast.FloorDiv, ast.Div)):
                    return int(lv // rv) if rv != 0 else None
                if isinstance(node.op, ast.Mod):
                    return int(lv % rv) if rv != 0 else None
                if isinstance(node.op, ast.LShift):
                    return (lv << rv) if 0 <= rv <= 256 else None
                if isinstance(node.op, ast.RShift):
                    return (lv >> rv) if 0 <= rv <= 256 else None
                if isinstance(node.op, ast.BitOr):
                    return lv | rv
                if isinstance(node.op, ast.BitAnd):
                    return lv & rv
                if isinstance(node.op, ast.BitXor):
                    return lv ^ rv
            return None

        return _ev(tree)
    except (
        ValueError,
        SyntaxError,
        TypeError,
        ZeroDivisionError,
        OverflowError,
        RecursionError,
        MemoryError,
    ):
        return None


def _strip_balanced_brackets_lut(s_txt: str) -> str:
    chars = list(s_txt)
    bd = 0
    for idx_c, ch_c in enumerate(chars):
        if ch_c == "[":
            bd += 1
            chars[idx_c] = " "
        elif ch_c == "]":
            bd = max(0, bd - 1)
            chars[idx_c] = " "
        elif bd > 0 and ch_c != "\n":
            chars[idx_c] = " "
    return "".join(chars)


def _iter_sv_functions_lut(mod_txt: str) -> list[tuple[int, int, str, str, str]]:
    """Scan ANSI, non-ANSI, and parenthesized-range `function ... endfunction` blocks."""
    out_fns: list[tuple[int, int, str, str, str]] = []
    n_m = len(mod_txt)
    pos_m = 0
    while pos_m < n_m:
        m_fn = re.search(r"\bfunction\b", mod_txt[pos_m:])
        if not m_fn:
            break
        fn_start = pos_m + m_fn.start()
        k_f = pos_m + m_fn.end()
        m_life = re.match(r"^\s+(?:automatic|static)\b", mod_txt[k_f:])
        if m_life:
            k_f += m_life.end()
        hdr_s = k_f
        b_dep = 0
        fn_ret_head = ""
        fn_ports = ""
        body_s = -1
        while k_f < n_m:
            ch_f = mod_txt[k_f]
            if ch_f == "[":
                b_dep += 1
                k_f += 1
            elif ch_f == "]":
                b_dep = max(0, b_dep - 1)
                k_f += 1
            elif b_dep > 0:
                k_f += 1
            elif ch_f == "(":
                fn_ret_head = mod_txt[hdr_s:k_f]
                end_p = _skip_balanced_parens(mod_txt, k_f)
                fn_ports = mod_txt[k_f + 1 : max(k_f + 1, end_p - 1)]
                j_s = end_p
                while j_s < n_m and mod_txt[j_s].isspace():
                    j_s += 1
                if j_s < n_m and mod_txt[j_s] == ";":
                    j_s += 1
                body_s = j_s
                break
            elif ch_f == ";":
                fn_ret_head = mod_txt[hdr_s:k_f]
                fn_ports = ""
                body_s = k_f + 1
                break
            else:
                k_f += 1
        if body_s < 0:
            break
        m_endf = re.search(r"\bendfunction\b(?:\s*:\s*[A-Za-z_][A-Za-z0-9_]*)?", mod_txt[body_s:])
        if not m_endf:
            break
        fn_body = mod_txt[body_s : body_s + m_endf.start()]
        fn_end = body_s + m_endf.end()
        out_fns.append((fn_start, fn_end, fn_ret_head, fn_ports, fn_body))
        pos_m = fn_end
    return out_fns


def _iter_sv_tasks_lut(mod_txt: str) -> list[tuple[int, int, str, bool, str, str]]:
    """Scan `task [automatic|static] <name> [(ports)]; ... endtask` blocks."""
    out_tasks: list[tuple[int, int, str, bool, str, str]] = []
    n_m = len(mod_txt)
    pos_m = 0
    while pos_m < n_m:
        m_tk = re.search(r"\btask\b", mod_txt[pos_m:])
        if not m_tk:
            break
        tk_start = pos_m + m_tk.start()
        k_t = pos_m + m_tk.end()
        is_auto = False
        m_life = re.match(r"^\s+(automatic|static)\b", mod_txt[k_t:])
        if m_life:
            is_auto = m_life.group(1) == "automatic"
            k_t += m_life.end()
        m_nm = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)", mod_txt[k_t:])
        if not m_nm:
            pos_m = k_t + 1
            continue
        tk_name = m_nm.group(1)
        k_t += m_nm.end()
        while k_t < n_m and mod_txt[k_t].isspace():
            k_t += 1
        tk_ports = ""
        if k_t < n_m and mod_txt[k_t] == "(":
            end_p = _skip_balanced_parens(mod_txt, k_t)
            tk_ports = mod_txt[k_t + 1 : max(k_t + 1, end_p - 1)]
            k_t = end_p
            while k_t < n_m and mod_txt[k_t].isspace():
                k_t += 1
        if k_t < n_m and mod_txt[k_t] == ";":
            k_t += 1
        m_endt = re.search(r"\bendtask\b(?:\s*:\s*[A-Za-z_][A-Za-z0-9_]*)?", mod_txt[k_t:])
        if not m_endt:
            break
        tk_body = mod_txt[k_t : k_t + m_endt.start()]
        tk_end = k_t + m_endt.end()
        out_tasks.append((tk_start, tk_end, tk_name, is_auto, tk_ports, tk_body))
        pos_m = tk_end
    return out_tasks


def _classify_param_polarity(
    head_before_eq: str,
    rhs_expr: str,
    signed_ids: set[str],
    unsigned_ids: set[str],
    known_consts: dict[str, int] | None = None,
    sig_name: str = "",
    typedef_map: dict[str, tuple[bool, int]] | None = None,
) -> str:
    """Classify IEEE 1800-2017 §6.20.2 `parameter`/`localparam` polarity (`'signed'`, `'unsigned'`, or `'neutral_pos'`)."""
    c_val = _eval_const_int(rhs_expr, known_consts or {}) if rhs_expr.strip() else None
    if c_val is not None and known_consts is not None and sig_name:
        known_consts[sig_name] = c_val
    if re.search(r"\b(?:unsigned|bit)\b", head_before_eq):
        return "unsigned"
    if re.search(r"\b(?:signed|integer|int|shortint|longint|byte)\b", head_before_eq):
        return "signed"
    if typedef_map:
        head_no_br = _strip_balanced_brackets_lut(head_before_eq)
        head_toks = [t for t in _IDENT_RE.findall(head_no_br) if t not in _SV_KEYWORDS and t != sig_name]
        td_p = next((typedef_map[tk] for tk in head_toks if tk in typedef_map), None)
        if td_p is not None:
            if "[" in head_no_br or "[" in head_before_eq:
                return "unsigned"
            return "signed" if td_p[0] else "unsigned"
    if "[" in head_before_eq or re.search(r"\b(?:logic|reg|wire|uwire|tri|tri0|tri1|wand|wor|trior|triand|var)\b", head_before_eq):
        return "unsigned"
    r_trim = _strip_ternary_conditions(_strip_shift_rhs(rhs_expr.strip())).strip()
    if not r_trim:
        return "neutral_pos"
    scrub_s = _scrub_balanced_call(_scrub_balanced_call(r_trim, "$signed"), "signed'")
    if re.search(r"(?:\$unsigned|\bunsigned')\s*\(", scrub_s) or "{" in scrub_s or _UNSIGNED_SIZED_LIT_RE.search(scrub_s):
        return "unsigned"
    rhs_toks = [t for t in _IDENT_RE.findall(scrub_s) if t not in _SV_KEYWORDS]
    if any(t in unsigned_ids for t in rhs_toks):
        return "unsigned"
    if (
        (c_val is not None and c_val < 0)
        or re.search(r"(?:\$signed|\bsigned')\s*\(", r_trim)
        or re.search(r"(?:\b\d+\s*'|(?<!\w)')[sS][bBoOdDhH]\s*[0-9a-fA-FxXzZ_]+\b", r_trim)
        or re.match(r"^[(+\s]*-\s*(?:(?:\d+\s*'|')[sS]?[bBoOdDhH]\s*[0-9a-fA-FxXzZ_]+|\d+|[A-Za-z_][A-Za-z0-9_]*)", r_trim)
        or any(t in signed_ids for t in rhs_toks)
    ):
        return "signed"
    return "neutral_pos"


def _harvest_typedef_map_lut(
    scope_txt: str,
    inherited: dict[str, tuple[bool, int]] | None = None,
) -> dict[str, tuple[bool, int]]:
    td_map: dict[str, tuple[bool, int]] = dict(inherited or {})
    for m_td in re.finditer(r"\btypedef\b([^;]*);", scope_txt, flags=re.S):
        td_body = m_td.group(1).strip()
        if "{" in td_body and "}" in td_body:
            head_td, tail_td = td_body.split("{", 1)[0], td_body.rsplit("}", 1)[-1]
        else:
            head_td, tail_td = td_body, td_body
        m_tnm = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*((?:\[[^\]]*\]\s*)*)$", tail_td)
        if not m_tnm or m_tnm.group(1) in _SV_KEYWORDS:
            continue
        t_nm = m_tnm.group(1)
        t_unp = m_tnm.group(2).count("[")
        hb_nm = td_body[: td_body.rfind(t_nm)] if "{" not in td_body else head_td
        hb_no_br = _strip_balanced_brackets_lut(hb_nm)
        base_td = next((td_map[tk] for tk in _IDENT_RE.findall(hb_no_br) if tk != t_nm and tk in td_map), None)
        explicit_sig = bool(re.search(r"\b(?:signed|integer|int|shortint|longint|byte)\b", hb_nm))
        explicit_unsig = bool(re.search(r"\b(?:unsigned|bit)\b", hb_nm))
        is_default_enum = bool(re.search(r"\benum\b", hb_nm)) and not bool(
            re.search(r"\b(?:unsigned|bit|logic|reg|wire)\b|\[", hb_nm)
        )
        if "[" in hb_nm:
            t_sig = explicit_sig and not explicit_unsig
        else:
            t_sig = (explicit_sig or is_default_enum or (base_td[0] if base_td is not None else False)) and not explicit_unsig
        td_map[t_nm] = (t_sig, t_unp + (base_td[1] if base_td is not None else 0))
    return td_map


def _harvest_enums_and_structs_lut(
    scope_txt: str,
    td_map: dict[str, tuple[bool, int]],
    signed_sink: set[str],
    unsigned_sink: set[str],
    known_consts: dict[str, int],
) -> None:
    """Harvest IEEE 1800 `enum` constants/vars and `struct`/`union` member signedness tags."""
    if not scope_txt.strip():
        return
    for m_en in re.finditer(r"(\btypedef\s+)?\benum\b([^{;]*)\{([^}]*)\}([^;]*);", scope_txt, flags=re.S):
        is_td_en = bool(m_en.group(1))
        base_spec = (m_en.group(2) or "").strip()
        members_blob = m_en.group(3) or ""
        tail_vars = (m_en.group(4) or "").strip()
        base_no_br = _strip_balanced_brackets_lut(base_spec)
        base_td = next((td_map[tk] for tk in _IDENT_RE.findall(base_no_br) if tk in td_map), None)
        if re.search(r"\bunsigned\b", base_spec):
            en_is_sig = False
        elif re.search(r"\b(?:signed|integer|int|shortint|longint|byte)\b", base_spec):
            en_is_sig = True
        elif "[" in base_spec or re.search(r"\b(?:bit|logic|reg|wire)\b", base_spec):
            en_is_sig = False
        elif base_td is not None:
            en_is_sig = bool(base_td[0])
        else:
            en_is_sig = True

        next_val: int | None = 0
        for mem_raw in _split_top_level_commas(members_blob):
            lr_m = mem_raw.split("=", 1)
            m_id_e = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)", lr_m[0])
            if not m_id_e or m_id_e.group(1) in _SV_KEYWORDS:
                continue
            en_const = m_id_e.group(1)
            if len(lr_m) > 1 and lr_m[1].strip():
                ev_v = _eval_const_int(lr_m[1].strip(), known_consts)
                if ev_v is not None:
                    known_consts[en_const] = ev_v
                    next_val = ev_v + 1
                else:
                    next_val = None
            elif next_val is not None:
                known_consts[en_const] = next_val
                next_val += 1
            if en_is_sig:
                signed_sink.add(en_const)
                unsigned_sink.discard(en_const)
            else:
                unsigned_sink.add(en_const)
                signed_sink.discard(en_const)
        if not is_td_en and tail_vars:
            for tv_chunk in _split_top_level_commas(tail_vars):
                tv_lhs = _strip_balanced_brackets_lut(tv_chunk.split("=", 1)[0]).strip()
                m_tv = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*$", tv_lhs)
                if m_tv and m_tv.group(1) not in _SV_KEYWORDS:
                    v_en = m_tv.group(1)
                    if en_is_sig:
                        signed_sink.add(v_en)
                        unsigned_sink.discard(v_en)
                    else:
                        unsigned_sink.add(v_en)
                        signed_sink.discard(v_en)

    for m_st in re.finditer(r"(\btypedef\s+)?\b(?:struct|union)\b([^{;]*)\{([^{}]*)\}([^;]*);", scope_txt, flags=re.S):
        is_td_st = bool(m_st.group(1))
        st_fields_blob = m_st.group(3) or ""
        st_tail = (m_st.group(4) or "").strip()
        st_type_nm: str | None = None
        if is_td_st:
            m_st_tn = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\]\s*)*$", st_tail)
            if m_st_tn and m_st_tn.group(1) not in _SV_KEYWORDS:
                st_type_nm = m_st_tn.group(1)
        field_pols: list[tuple[str, bool]] = []
        for f_stmt in st_fields_blob.split(";"):
            f_s = f_stmt.strip()
            if not f_s:
                continue
            f_head = f_s.split("=", 1)[0]
            f_no_br = _strip_balanced_brackets_lut(f_head)
            f_toks = [t for t in _IDENT_RE.findall(f_no_br) if t not in _SV_KEYWORDS]
            if not f_toks:
                continue
            f_td = next((td_map[tk] for tk in f_toks[:-1] if tk in td_map), None)
            f_sig = (
                bool(re.search(r"\b(?:signed|integer|int|shortint|longint|byte)\b", f_no_br))
                or (f_td[0] if f_td is not None else False)
            ) and not bool(re.search(r"\bunsigned\b", f_no_br))
            if "," not in f_s:
                f_names = [f_toks[-1]]
            else:
                f_names = []
                for ch_f in f_s.split(","):
                    c_nb = _strip_balanced_brackets_lut(ch_f.split("=", 1)[0])
                    c_ts = [t for t in _IDENT_RE.findall(c_nb) if t not in _SV_KEYWORDS and t not in td_map]
                    if c_ts:
                        f_names.append(c_ts[-1])
            for fn_m in f_names:
                if not fn_m:
                    continue
                field_pols.append((fn_m, f_sig))
                if f_sig:
                    signed_sink.add(f"__sf__.{fn_m}")
                    unsigned_sink.discard(f"__sf__.{fn_m}")
                    if st_type_nm:
                        signed_sink.add(f"__sft__.{st_type_nm}.{fn_m}")
                else:
                    unsigned_sink.add(f"__sf__.{fn_m}")
                    signed_sink.discard(f"__sf__.{fn_m}")
                    if st_type_nm:
                        unsigned_sink.add(f"__sft__.{st_type_nm}.{fn_m}")
        if not is_td_st and st_tail:
            anon_st_nm = f"__anon_st_{m_st.start()}__"
            for fn_m, f_sig in field_pols:
                if f_sig:
                    signed_sink.add(f"__sft__.{anon_st_nm}.{fn_m}")
                else:
                    unsigned_sink.add(f"__sft__.{anon_st_nm}.{fn_m}")
            for sv_chunk in _split_top_level_commas(st_tail):
                sv_nb = _strip_balanced_brackets_lut(sv_chunk.split("=", 1)[0]).strip()
                m_sv = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*$", sv_nb)
                if m_sv and m_sv.group(1) not in _SV_KEYWORDS:
                    unsigned_sink.add(f"__vtype__.{m_sv.group(1)}={anon_st_nm}")


def _has_top_level_slice_colon_lut(inner_s: str) -> bool:
    pd = bd = cd = qd = 0
    n_i = len(inner_s)
    k_i = 0
    while k_i < n_i:
        ch = inner_s[k_i]
        if ch == "(":
            pd += 1
        elif ch == ")":
            pd = max(0, pd - 1)
        elif ch == "[":
            bd += 1
        elif ch == "]":
            bd = max(0, bd - 1)
        elif ch == "{":
            cd += 1
        elif ch == "}":
            cd = max(0, cd - 1)
        elif pd == 0 and bd == 0 and cd == 0:
            if ch == "?":
                if not re.search(r"'[sS]?[bBoOdDhH]\s*[0-9a-fA-FxXzZ?_]*$", inner_s[:k_i]):
                    qd += 1
            elif ch == ":":
                if k_i + 1 < n_i and inner_s[k_i + 1] == ":":
                    k_i += 2
                    continue
                if k_i > 0 and inner_s[k_i - 1] in ("+", "-"):
                    return True
                if qd > 0:
                    qd -= 1
                else:
                    return True
        k_i += 1
    return False


def _unwrap_unpacked_dims_lut(s_in: str, unp_map: dict[str, int] | None) -> str:
    if not unp_map or "[" not in s_in:
        return s_in
    out_p: list[str] = []
    pos_u = 0
    n_u = len(s_in)
    for m_id in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", s_in):
        if m_id.start() < pos_u:
            continue
        id_u = m_id.group(1)
        u_d = unp_map.get(id_u, 0)
        if u_d <= 0:
            continue
        k_u = m_id.end()
        cons = 0
        last_e = m_id.end()
        while cons < u_d:
            while k_u < n_u and s_in[k_u].isspace():
                k_u += 1
            if k_u >= n_u or s_in[k_u] != "[":
                break
            b_s = k_u
            bd_u = 0
            while k_u < n_u:
                if s_in[k_u] == "[":
                    bd_u += 1
                elif s_in[k_u] == "]":
                    bd_u -= 1
                    if bd_u == 0:
                        k_u += 1
                        break
                k_u += 1
            if _has_top_level_slice_colon_lut(s_in[b_s + 1 : max(b_s + 1, k_u - 1)]):
                break
            cons += 1
            last_e = k_u
        if cons == u_d and last_e > m_id.end():
            out_p.append(s_in[pos_u : m_id.start()])
            out_p.append(id_u)
            pos_u = last_e
    if not out_p:
        return s_in
    out_p.append(s_in[pos_u:])
    return "".join(out_p)


def _harvest_signed_and_unsigned_identifiers(
    module_text: str,
    unit_scope_text: str = "",
) -> tuple[
    set[str],
    set[str],
    set[str],
    dict[str, int],
    dict[str, tuple[int, int]],
    dict[str, int],
    dict[str, tuple[bool, int]],
    list[tuple[int, int, set[str], set[str], dict[str, int]]],
    dict[str, set[str]],
]:
    """Collect `(signed_ids, unsigned_ids, fn_names, known_consts, sig_ranges, unpacked_dims, typedef_map, fn_scopes, fn_ext_reads)`."""
    signed_ids: set[str] = set()
    unsigned_ids: set[str] = set()
    neutral_params: set[str] = set()
    fn_names: set[str] = set()
    known_consts: dict[str, int] = {}
    sig_ranges: dict[str, tuple[int, int]] = {}
    unpacked_dims: dict[str, int] = {}
    unit_clean_scope = re.sub(
        r"\bpackage\s+[A-Za-z_][A-Za-z0-9_]*\s*;|\bendpackage\b(?:\s*:\s*[A-Za-z_][A-Za-z0-9_]*)?",
        " ",
        unit_scope_text,
    )
    unit_td_map = _harvest_typedef_map_lut(unit_clean_scope)
    typedef_map = _harvest_typedef_map_lut(module_text, inherited=unit_td_map)
    _harvest_enums_and_structs_lut(unit_clean_scope, typedef_map, signed_ids, unsigned_ids, known_consts)
    fn_scopes: list[tuple[int, int, set[str], set[str], dict[str, int]]] = []
    fn_ext_reads: dict[str, set[str]] = {}
    hdr_re = re.compile(
        r"\bmodule\s+(?:(?:automatic|static)\s+)?[A-Za-z_][A-Za-z0-9_]*\s*"
        r"(?:import\s+[^;]+;\s*)*"
        r"(?:#\s*\(([^;]*?)\)\s*)?\(([^;]*?)\)\s*;",
        flags=re.S,
    )

    def _extract_packed_dims_l(decl_head: str) -> list[tuple[int, int]] | None:
        brs = _iter_top_brackets_lut(decl_head)
        if not brs:
            return None
        dims_out: list[tuple[int, int]] = []
        prod_w = 1
        for br_in in brs:
            sp_lr = _split_top_packed_colon_lut(br_in)
            if sp_lr is None:
                return None
            msb_v = _eval_const_int(sp_lr[0], known_consts)
            lsb_v = _eval_const_int(sp_lr[1], known_consts)
            if msb_v is None or lsb_v is None or abs(msb_v - lsb_v) > 64:
                return None
            lo_d, hi_d = min(msb_v, lsb_v), max(msb_v, lsb_v)
            prod_w *= hi_d - lo_d + 1
            if prod_w > 256:
                return None
            dims_out.append((lo_d, hi_d))
        return dims_out

    def _record_sig_dims_l(sig_nm: str, dims_in: list[tuple[int, int]] | None) -> None:
        if not dims_in:
            return
        prefixes = [sig_nm]
        for lo_d, hi_d in dims_in[:-1]:
            nxt_p: list[str] = []
            for pf in prefixes:
                sig_ranges[pf] = (lo_d, hi_d)
                for bi in range(lo_d, hi_d + 1):
                    nxt_p.append(f"{pf}[{bi}]")
            prefixes = nxt_p
        last_lo, last_hi = dims_in[-1]
        for pf in prefixes:
            sig_ranges[pf] = (last_lo, last_hi)

    def _harvest_port_group(
        grp: str,
        *,
        default_param_mode: bool = False,
        target_signed: set[str] | None = None,
        target_unsigned: set[str] | None = None,
        target_unpacked: dict[str, int] | None = None,
    ) -> None:
        s_sink = signed_ids if target_signed is None else target_signed
        u_sink = unsigned_ids if target_unsigned is None else target_unsigned
        unp_sink = unpacked_dims if target_unpacked is None else target_unpacked
        cur_kind = "param" if default_param_mode else "port"
        cur_head = "parameter" if default_param_mode else ""
        cur_is_signed = False
        cur_td_unp = 0
        cur_dims: list[tuple[int, int]] | None = None
        for part in _split_top_level_commas(grp):
            seg_raw, rhs_opt = _split_top_default_eq_lut(part)
            seg = seg_raw.strip()
            rhs_p = rhs_opt.strip() if rhs_opt is not None else ""
            if not seg:
                continue
            seg_no_range = re.sub(r"\[[^\]]*\]", " ", seg)
            toks_all = [t for t in _IDENT_RE.findall(seg_no_range) if t not in _SV_KEYWORDS]
            td_hit = next((typedef_map[tk] for tk in toks_all[:-1] if tk in typedef_map), None) if len(toks_all) >= 2 else None
            if re.search(r"\b(?:parameter|localparam)\b", seg):
                cur_kind = "param"
                cur_head = seg
                cur_dims = None
                cur_td_unp = 0
            elif td_hit is not None or re.search(
                r"\b(?:input|output|inout|wire|uwire|tri|tri0|tri1|wand|wor|trior|triand|reg|logic|var|int|integer|shortint|longint|byte|bit|signed|unsigned)\b",
                seg,
            ):
                if not default_param_mode:
                    cur_kind = "port"
                    explicit_s = bool(re.search(r"\b(?:signed|int|integer|shortint|longint|byte)\b", seg))
                    explicit_u = bool(re.search(r"\bunsigned\b", seg))
                    cur_is_signed = (explicit_s or (td_hit[0] if td_hit is not None else False)) and not explicit_u
                    cur_td_unp = td_hit[1] if td_hit is not None else 0
                    cur_dims = _extract_packed_dims_l(seg[: seg.rfind(toks_all[-1])] if toks_all else seg)
                else:
                    cur_head = seg
            elif "[" in seg and cur_kind == "port":
                if not toks_all or seg.find("[") < seg.rfind(toks_all[-1]):
                    cur_is_signed = False
                    cur_td_unp = 0
                    maybe_d = _extract_packed_dims_l(seg[: seg.rfind(toks_all[-1])] if toks_all else seg)
                    if maybe_d is not None:
                        cur_dims = maybe_d
            toks = [t for t in toks_all if t not in typedef_map] or toks_all
            if toks:
                sig = toks[-1]
                if cur_kind == "param":
                    eff_head = (
                        seg
                        if (
                            td_hit is not None
                            or re.search(
                                r"\b(?:parameter|localparam|signed|unsigned|int|integer|shortint|longint|byte|bit|logic|reg|wire)\b|\[",
                                seg,
                            )
                        )
                        else cur_head
                    )
                    pol = _classify_param_polarity(eff_head, rhs_p, s_sink, u_sink, known_consts, sig, typedef_map)
                    if pol == "signed":
                        s_sink.add(sig)
                        u_sink.discard(sig)
                        if target_signed is None:
                            neutral_params.discard(sig)
                    elif pol == "unsigned":
                        u_sink.add(sig)
                        s_sink.discard(sig)
                        if target_signed is None:
                            neutral_params.discard(sig)
                    elif target_signed is None:
                        neutral_params.add(sig)
                        u_sink.discard(sig)
                        s_sink.discard(sig)
                else:
                    td_name_hit = next((tk for tk in toks_all[:-1] if tk in typedef_map), None) if len(toks_all) >= 2 else None
                    if td_name_hit is not None:
                        u_sink.add(f"__vtype__.{sig}={td_name_hit}")
                    after_sig = seg[seg.rfind(sig) + len(sig) :]
                    unp_cnt = after_sig.count("[") + cur_td_unp
                    if unp_cnt > 0:
                        unp_sink[sig] = unp_cnt
                    elif cur_dims is not None and target_signed is None:
                        _record_sig_dims_l(sig, cur_dims)
                    if cur_is_signed:
                        s_sink.add(sig)
                        u_sink.discard(sig)
                    else:
                        u_sink.add(sig)
                        s_sink.discard(sig)

    if unit_clean_scope.strip():
        unit_no_td = re.sub(r"\btypedef\b[^;]*;", " ", unit_clean_scope, flags=re.S)
        for m_up in re.finditer(r"\b(?:parameter|localparam)\b([^;]*);", unit_no_td, flags=re.S):
            _harvest_port_group("parameter " + m_up.group(1), default_param_mode=True)

    _harvest_enums_and_structs_lut(module_text, typedef_map, signed_ids, unsigned_ids, known_consts)

    for m_hdr in hdr_re.finditer(module_text):
        if m_hdr.group(1):
            _harvest_port_group(m_hdr.group(1), default_param_mode=True)
        if m_hdr.group(2):
            _harvest_port_group(m_hdr.group(2), default_param_mode=False)

    parsed_fns = _iter_sv_functions_lut(module_text)
    parsed_tasks = _iter_sv_tasks_lut(module_text)
    raw_fn_bodies_for_reads: list[tuple[str, str, set[str]]] = []
    for fn_start_i, fn_end_i, fn_ret_head, fn_ports_str, fn_body_raw in parsed_fns:
        fn_ret_no_br = _strip_balanced_brackets_lut(fn_ret_head)
        fn_toks_all = [t for t in _IDENT_RE.findall(fn_ret_no_br) if t not in _SV_KEYWORDS]
        fn_nm = ""
        if fn_toks_all:
            fn_nm = fn_toks_all[-1]
            fn_names.add(fn_nm)
            td_fn = next((typedef_map[tk] for tk in fn_toks_all[:-1] if tk in typedef_map), None)
            fn_is_sig = (
                bool(re.search(r"\b(?:signed|int|integer|shortint|longint|byte)\b", fn_ret_no_br))
                or (td_fn[0] if td_fn is not None else False)
            ) and not bool(re.search(r"\bunsigned\b", fn_ret_no_br))
            if fn_is_sig:
                signed_ids.add(fn_nm)
                unsigned_ids.discard(fn_nm)
            elif fn_nm not in signed_ids:
                unsigned_ids.add(fn_nm)
        loc_s: set[str] = set()
        loc_u: set[str] = set()
        loc_unp: dict[str, int] = {}
        if fn_ports_str.strip():
            _harvest_port_group(
                fn_ports_str,
                default_param_mode=False,
                target_signed=loc_s,
                target_unsigned=loc_u,
                target_unpacked=loc_unp,
            )
        _harvest_enums_and_structs_lut(fn_body_raw, typedef_map, loc_s, loc_u, known_consts)
        fn_body_clean = re.sub(r"\btypedef\b[^;]*;", " ", fn_body_raw, flags=re.S)
        fn_body_clean = re.sub(r"\b(?:enum|struct|union)\b[^{;]*\{[^{}]*\}[^;]*;", " ", fn_body_clean, flags=re.S)
        fn_td_alt = "|".join(re.escape(k_t) for k_t in sorted(typedef_map, key=len, reverse=True))
        fn_decl_kw = (
            r"input|output|inout|wire|uwire|tri|tri0|tri1|wand|wor|trior|triand|var|reg|logic|localparam|parameter|integer|int|shortint|longint|byte|bit"
            + (f"|{fn_td_alt}" if fn_td_alt else "")
        )
        for m_fdecl in re.finditer(rf"\b({fn_decl_kw})\b([^;]*);", fn_body_clean, flags=re.S):
            f_lead = m_fdecl.group(1)
            f_head = _split_top_default_eq_lut(m_fdecl.group(0))[0]
            f_head_no_br = _strip_balanced_brackets_lut(f_head)
            f_is_param = bool(re.search(r"^\s*(?:parameter|localparam)\b", f_head))
            f_td = typedef_map.get(f_lead)
            if f_td is None:
                for tk_f in _IDENT_RE.findall(f_head_no_br)[:-1]:
                    if tk_f in typedef_map:
                        f_td = typedef_map[tk_f]
                        break
            f_is_sig = (
                bool(re.search(r"\b(?:signed|integer|int|shortint|longint|byte)\b", f_head_no_br))
                or (f_td[0] if f_td is not None else False)
            ) and not bool(re.search(r"\bunsigned\b", f_head_no_br))
            f_unp_b = f_td[1] if f_td is not None else 0
            f_rest = re.sub(
                r"^\s*(?:wire|uwire|tri|tri0|tri1|wand|wor|trior|triand|reg|logic|var)?\s*(?:signed|unsigned)?\s*(?:\[[^\]]*\])?",
                " ",
                m_fdecl.group(2),
            )
            for f_chunk in _split_top_level_commas(f_rest):
                f_lhs, f_rhs_opt = _split_top_default_eq_lut(f_chunk)
                f_rhs = f_rhs_opt.strip() if f_rhs_opt is not None else ""
                f_toks = [t for t in _IDENT_RE.findall(_strip_balanced_brackets_lut(f_lhs)) if t not in _SV_KEYWORDS and t not in typedef_map]
                if f_toks:
                    f_sig = f_toks[-1]
                    f_unp_c = f_lhs[f_lhs.rfind(f_sig) + len(f_sig) :].count("[") + f_unp_b
                    if f_is_param:
                        f_pol = _classify_param_polarity(f_head, f_rhs, loc_s, loc_u, known_consts, f_sig, typedef_map)
                        if f_pol == "signed":
                            loc_s.add(f_sig)
                            loc_u.discard(f_sig)
                        elif f_pol == "unsigned" and f_sig not in loc_s:
                            loc_u.add(f_sig)
                    else:
                        if f_unp_c > 0:
                            loc_unp[f_sig] = f_unp_c
                        if f_is_sig:
                            loc_s.add(f_sig)
                            loc_u.discard(f_sig)
                        elif f_sig not in loc_s:
                            loc_u.add(f_sig)
        fn_scopes.append((fn_start_i, fn_end_i, loc_s, loc_u, loc_unp))
        if fn_nm:
            raw_fn_bodies_for_reads.append((fn_nm, fn_body_clean, loc_s | loc_u | {fn_nm}))

    body_chars = list(hdr_re.sub(lambda m: "".join("\n" if c == "\n" else " " for c in m.group(0)), module_text))
    for fn_start_i, fn_end_i, _, _, _ in parsed_fns:
        for idx_fc in range(fn_start_i, min(fn_end_i, len(body_chars))):
            if body_chars[idx_fc] != "\n":
                body_chars[idx_fc] = " "
    for tk_start_i, tk_end_i, _, _, _, _ in parsed_tasks:
        for idx_tc in range(tk_start_i, min(tk_end_i, len(body_chars))):
            if body_chars[idx_tc] != "\n":
                body_chars[idx_tc] = " "
    body_text = "".join(body_chars)

    body_text = re.sub(r"\btypedef\b[^;]*;", lambda m: "".join("\n" if c == "\n" else " " for c in m.group(0)), body_text, flags=re.S)
    body_text = re.sub(
        r"\b(?:enum|struct|union)\b[^{;]*\{[^{}]*\}[^;]*;",
        lambda m: "".join("\n" if c == "\n" else " " for c in m.group(0)),
        body_text,
        flags=re.S,
    )
    td_alt = "|".join(re.escape(k_t) for k_t in sorted(typedef_map, key=len, reverse=True))
    decl_kw_pat = (
        r"input|output|inout|wire|uwire|tri|tri0|tri1|wand|wor|trior|triand|var|reg|logic|localparam|parameter|integer|int|shortint|longint|byte|bit"
        + (f"|{td_alt}" if td_alt else "")
    )
    decl_re = re.compile(rf"\b({decl_kw_pat})\b([^;]*);", flags=re.S)
    for m_decl in decl_re.finditer(body_text):
        lead_kw = m_decl.group(1)
        full_decl = m_decl.group(0)
        head_before_eq = _split_top_default_eq_lut(full_decl)[0]
        is_param_decl = bool(re.search(r"^\s*(?:parameter|localparam)\b", head_before_eq))
        td_nm_decl: str | None = lead_kw if lead_kw in typedef_map else None
        td_b = typedef_map.get(lead_kw)
        if td_b is None:
            for tk_h in _IDENT_RE.findall(re.sub(r"\[[^\]]*\]", " ", head_before_eq))[:-1]:
                if tk_h in typedef_map:
                    td_b = typedef_map[tk_h]
                    td_nm_decl = tk_h
                    break
        is_sig = (
            bool(re.search(r"\b(?:signed|integer|int|shortint|longint|byte)\b", head_before_eq))
            or (td_b[0] if td_b is not None else False)
        ) and not bool(re.search(r"\bunsigned\b", head_before_eq))
        td_unp_b = td_b[1] if td_b is not None else 0
        decl_dims = None if is_param_decl else _extract_packed_dims_l(head_before_eq)
        body = re.sub(
            r"^\s*(?:wire|uwire|tri|tri0|tri1|wand|wor|trior|triand|reg|logic|var)?\s*(?:signed|unsigned)?\s*(?:\[[^\]]*\]\s*)*",
            " ",
            m_decl.group(2),
        )
        for chunk in _split_top_level_commas(body):
            lhs, rhs_c_opt = _split_top_default_eq_lut(chunk)
            rhs_c = rhs_c_opt.strip() if rhs_c_opt is not None else ""
            lhs_no_arr = re.sub(r"\[[^\]]*\]", " ", lhs)
            toks_raw = [t for t in _IDENT_RE.findall(lhs_no_arr) if t not in _SV_KEYWORDS and t not in typedef_map]
            if toks_raw:
                sig = toks_raw[-1]
                after_s = lhs[lhs.rfind(sig) + len(sig) :]
                unp_c = after_s.count("[") + td_unp_b
                if is_param_decl:
                    pol = _classify_param_polarity(head_before_eq, rhs_c, signed_ids, unsigned_ids, known_consts, sig, typedef_map)
                    if pol == "signed":
                        signed_ids.add(sig)
                        unsigned_ids.discard(sig)
                        neutral_params.discard(sig)
                    elif pol == "unsigned":
                        unsigned_ids.add(sig)
                        signed_ids.discard(sig)
                        neutral_params.discard(sig)
                    else:
                        neutral_params.add(sig)
                        unsigned_ids.discard(sig)
                        signed_ids.discard(sig)
                else:
                    if td_nm_decl is not None:
                        unsigned_ids.add(f"__vtype__.{sig}={td_nm_decl}")
                    if unp_c > 0:
                        unpacked_dims[sig] = unp_c
                    elif decl_dims is not None:
                        _record_sig_dims_l(sig, decl_dims)
                    if is_sig:
                        signed_ids.add(sig)
                        unsigned_ids.discard(sig)
                    elif sig not in signed_ids and sig not in neutral_params:
                        unsigned_ids.add(sig)

    for m_imp in re.finditer(r"\bassign\b([^;]*);", body_text, flags=re.S):
        for imp_c in _split_top_level_commas(m_imp.group(1)):
            if "=" not in imp_c:
                continue
            imp_lhs = re.sub(r"\[[^\]]*\]", " ", imp_c.split("=", 1)[0].replace("{", " ").replace("}", " "))
            for imp_id in _IDENT_RE.findall(imp_lhs):
                if imp_id not in _SV_KEYWORDS and imp_id not in signed_ids and imp_id not in neutral_params:
                    unsigned_ids.add(imp_id)

    for fn_nm_r, fn_b_txt, fn_loc_set in raw_fn_bodies_for_reads:
        no_lbls = re.sub(r"\b(?:begin|end)\s*:\s*[A-Za-z_][A-Za-z0-9_]*", " ", fn_b_txt)
        raw_deps_f = _extract_rhs_dep_nodes(no_lbls, known_consts)
        fn_ext_reads[fn_nm_r] = {
            d_f
            for d_f in raw_deps_f
            if d_f.split("[", 1)[0] not in fn_loc_set
            and d_f.split("[", 1)[0] not in typedef_map
            and d_f.split("[", 1)[0] not in known_consts
        }
    if fn_ext_reads:
        for _ in range(len(fn_ext_reads) + 1):
            changed_f = False
            for fn_k, f_deps in list(fn_ext_reads.items()):
                extra_f: set[str] = set()
                for d_tok in list(f_deps):
                    b_tok = d_tok.split("[", 1)[0]
                    if b_tok in fn_ext_reads:
                        extra_f.update(fn_ext_reads[b_tok] - f_deps)
                if extra_f:
                    f_deps.update(extra_f)
                    changed_f = True
            if not changed_f:
                break
        for fn_k in list(fn_ext_reads.keys()):
            fn_ext_reads[fn_k] = {d_f for d_f in fn_ext_reads[fn_k] if d_f.split("[", 1)[0] not in fn_names}

    return signed_ids, unsigned_ids, fn_names, known_consts, sig_ranges, unpacked_dims, typedef_map, fn_scopes, fn_ext_reads


def _parse_port_dir_and_sign_list_lut(
    ports_header: str,
    body_txt: str,
    typedef_map: dict[str, tuple[bool, int]],
    *,
    allow_body_io_decls: bool = True,
) -> tuple[list[tuple[str, str, bool]], set[str]]:
    ordered_names: list[str] = []
    dir_map: dict[str, str] = {}
    sig_map: dict[str, bool] = {}
    local_vars: set[str] = set()
    cur_dir = "input"
    cur_sig = False
    if ports_header.strip():
        for raw_p in _split_top_level_commas(ports_header):
            seg_p = _split_top_default_eq_lut(raw_p)[0].strip()
            if not seg_p or re.search(r"^\s*(?:parameter|localparam)\b", seg_p):
                continue
            seg_nb = _strip_balanced_brackets_lut(seg_p)
            m_d = re.search(r"\b(input|output|inout|ref)\b", seg_nb)
            toks_p = [t for t in _IDENT_RE.findall(seg_nb) if t not in _SV_KEYWORDS and t not in ("ref", "const")]
            td_p = next((typedef_map[tk] for tk in toks_p[:-1] if tk in typedef_map), None) if len(toks_p) >= 2 else None
            has_type_kw = td_p is not None or bool(
                re.search(
                    r"\b(?:input|output|inout|ref|wire|uwire|tri|reg|logic|var|int|integer|shortint|longint|byte|bit|signed|unsigned)\b",
                    seg_nb,
                )
            )
            if m_d:
                cur_dir = "inout" if m_d.group(1) == "ref" else m_d.group(1)
            if has_type_kw:
                exp_s = bool(re.search(r"\b(?:signed|int|integer|shortint|longint|byte)\b", seg_nb))
                exp_u = bool(re.search(r"\bunsigned\b", seg_nb))
                cur_sig = (exp_s or (td_p[0] if td_p is not None else False)) and not exp_u
            elif "[" in seg_p and (not toks_p or seg_p.find("[") < seg_p.rfind(toks_p[-1])):
                cur_sig = False
            cand_toks = [t for t in toks_p if t not in typedef_map] or toks_p
            if cand_toks:
                p_nm = cand_toks[-1]
                if p_nm not in dir_map:
                    ordered_names.append(p_nm)
                dir_map[p_nm] = cur_dir
                sig_map[p_nm] = cur_sig
                local_vars.add(p_nm)

    clean_b = re.sub(r"\btypedef\b[^;]*;", " ", body_txt, flags=re.S)
    clean_b = re.sub(r"\b(?:enum|struct|union)\b[^{;]*\{[^{}]*\}[^;]*;", " ", clean_b, flags=re.S)
    td_alt_b = "|".join(re.escape(k_t) for k_t in sorted(typedef_map, key=len, reverse=True))
    decl_kw_b = (
        r"input|output|inout|wire|uwire|tri|var|reg|logic|integer|int|shortint|longint|byte|bit"
        + (f"|{td_alt_b}" if td_alt_b else "")
    )
    for m_bd in re.finditer(rf"\b({decl_kw_b})\b([^;]*);", clean_b, flags=re.S):
        lead_b = m_bd.group(1)
        head_b = _split_top_default_eq_lut(m_bd.group(0))[0]
        head_nb = _strip_balanced_brackets_lut(head_b)
        td_b = typedef_map.get(lead_b)
        if td_b is None:
            for tk_b in _IDENT_RE.findall(head_nb)[:-1]:
                if tk_b in typedef_map:
                    td_b = typedef_map[tk_b]
                    break
        b_sig = (
            bool(re.search(r"\b(?:signed|integer|int|shortint|longint|byte)\b", head_nb))
            or (td_b[0] if td_b is not None else False)
        ) and not bool(re.search(r"\bunsigned\b", head_nb))
        rest_b = re.sub(
            r"^\s*(?:wire|uwire|tri|reg|logic|var)?\s*(?:signed|unsigned)?\s*(?:\[[^\]]*\])?",
            " ",
            m_bd.group(2),
        )
        for ch_b in _split_top_level_commas(rest_b):
            lhs_b = _strip_balanced_brackets_lut(_split_top_default_eq_lut(ch_b)[0])
            ts_b = [t for t in _IDENT_RE.findall(lhs_b) if t not in _SV_KEYWORDS and t not in typedef_map]
            if not ts_b:
                continue
            v_nm = ts_b[-1]
            local_vars.add(v_nm)
            if allow_body_io_decls and lead_b in ("input", "output", "inout"):
                if v_nm not in dir_map:
                    ordered_names.append(v_nm)
                dir_map[v_nm] = lead_b
                sig_map[v_nm] = b_sig
            elif v_nm in sig_map and b_sig:
                sig_map[v_nm] = True

    return [(nm, dir_map[nm], sig_map.get(nm, False)) for nm in ordered_names], local_vars


def _build_module_callable_and_port_specs_lut(
    mod_text: str,
    harvest_entry: tuple[Any, ...],
) -> tuple[
    str,
    list[tuple[str, str, bool]],
    dict[str, tuple[int, int, list[tuple[str, str, bool]]]],
    dict[str, dict[str, Any]],
]:
    seg_signed, _, _, mod_kc, mod_sr, _, mod_td_map, _, mod_fn_reads = harvest_entry
    hdr_m = re.search(
        r"\bmodule\s+(?:(?:automatic|static)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*"
        r"(?:import\s+[^;]+;\s*)*"
        r"(?:#\s*\(([^;]*?)\)\s*)?(?:\(([^;]*?)\)\s*)?;",
        mod_text,
        flags=re.S,
    )
    mod_name = hdr_m.group(1) if hdr_m else ""
    raw_mod_ports = (hdr_m.group(3) or "") if hdr_m else ""

    parsed_fns = _iter_sv_functions_lut(mod_text)
    parsed_tasks = _iter_sv_tasks_lut(mod_text)
    body_mask = list(mod_text)
    if hdr_m:
        for i_c in range(hdr_m.start(), hdr_m.end()):
            if body_mask[i_c] != "\n":
                body_mask[i_c] = " "
    for fs_i, fe_i, _, _, _ in parsed_fns:
        for i_c in range(fs_i, min(fe_i, len(body_mask))):
            if body_mask[i_c] != "\n":
                body_mask[i_c] = " "
    for ts_i, te_i, _, _, _, _ in parsed_tasks:
        for i_c in range(ts_i, min(te_i, len(body_mask))):
            if body_mask[i_c] != "\n":
                body_mask[i_c] = " "
    mod_ports, _ = _parse_port_dir_and_sign_list_lut(raw_mod_ports, "".join(body_mask), mod_td_map, allow_body_io_decls=True)
    mod_ports = [(pn, pd, ps or (pn in seg_signed)) for pn, pd, ps in mod_ports]

    callable_specs: dict[str, tuple[int, int, list[tuple[str, str, bool]]]] = {}
    raw_callables: list[tuple[str, bool, list[tuple[str, str]], set[str], str]] = []
    for fs_i, fe_i, fn_ret_head, fn_p_str, fn_b_raw in parsed_fns:
        fn_ret_nb = _strip_balanced_brackets_lut(fn_ret_head)
        fn_ts = [t for t in _IDENT_RE.findall(fn_ret_nb) if t not in _SV_KEYWORDS and t != "void"]
        if not fn_ts:
            continue
        fn_nm = fn_ts[-1]
        is_auto_fn = bool(re.search(r"\bfunction\s+automatic\b", mod_text[fs_i : min(len(mod_text), fs_i + 40)]))
        f_ports, f_locals = _parse_port_dir_and_sign_list_lut(fn_p_str, fn_b_raw, mod_td_map, allow_body_io_decls=True)
        f_locals.add(fn_nm)
        callable_specs[fn_nm] = (fs_i, fe_i, f_ports)
        raw_callables.append((fn_nm, is_auto_fn, [(pn, pd) for pn, pd, _ in f_ports], f_locals, fn_b_raw))

    for ts_i, te_i, tk_nm, tk_auto, tk_p_str, tk_b_raw in parsed_tasks:
        t_ports, t_locals = _parse_port_dir_and_sign_list_lut(tk_p_str, tk_b_raw, mod_td_map, allow_body_io_decls=True)
        callable_specs[tk_nm] = (ts_i, te_i, t_ports)
        raw_callables.append((tk_nm, tk_auto, [(pn, pd) for pn, pd, _ in t_ports], t_locals, tk_b_raw))

    task_summaries: dict[str, dict[str, Any]] = {}
    if raw_callables:
        td_names_f = frozenset(mod_td_map.keys())
        for _ in range(len(raw_callables) + 1):
            next_summaries: dict[str, dict[str, Any]] = {}
            for c_nm, c_auto, c_ord_ports, c_locals, c_body in raw_callables:
                wrapped_body = f"begin\n{c_body}\nend"
                dummy_nba: set[int] = set()
                c_nba_latches: set[str] = set()
                c_uninit: dict[str, set[str]] = {}
                c_nba_env: dict[str, set[str]] = {}
                in_formal_set = frozenset(pn for pn, pd in c_ord_ports if pd in ("input", "inout"))
                sub_summaries = {k: v for k, v in task_summaries.items() if k != c_nm}
                _, c_may, c_must = _walk_proc_stmt(
                    wrapped_body,
                    0,
                    dummy_nba,
                    _must_before=in_formal_set,
                    _is_comb=True,
                    _comb_nba_latches=c_nba_latches,
                    _uninit_env=c_uninit,
                    _known_consts=mod_kc,
                    _sig_ranges=mod_sr,
                    _typedef_names=td_names_f,
                    _fn_ext_reads=mod_fn_reads,
                    _nba_env=c_nba_env,
                    _task_summaries=sub_summaries,
                )
                ext_may = {s for s in c_may if s.split("[", 1)[0] not in c_locals}
                ext_must = {s for s in c_must if s.split("[", 1)[0] not in c_locals}
                out_port_must = {
                    pn
                    for pn, pd in c_ord_ports
                    if pd in ("output", "inout") and (pn in c_must or any(m_s.split("[", 1)[0] == pn for m_s in c_must))
                }
                dep_map: dict[str, set[str]] = {}
                for env_src in (c_uninit, c_nba_env):
                    for k_e, v_e in env_src.items():
                        kb = k_e.split("[", 1)[0]
                        if kb not in c_locals or any(pn == kb and pd in ("output", "inout") for pn, pd in c_ord_ports):
                            clean_ds = {
                                d_e
                                for d_e in v_e
                                if d_e.split("[", 1)[0] not in c_locals or d_e.split("[", 1)[0] in in_formal_set
                            }
                            dep_map.setdefault(k_e, set()).update(clean_ds)
                            if kb != k_e:
                                dep_map.setdefault(kb, set()).update(clean_ds)
                ext_latches = {s for s in c_nba_latches if s.split("[", 1)[0] not in c_locals}
                next_summaries[c_nm] = {
                    "is_automatic": c_auto,
                    "ordered_ports": c_ord_ports,
                    "ext_may": ext_may,
                    "ext_must": ext_must,
                    "out_port_must": out_port_must,
                    "dep_map": dep_map,
                    "comb_nba_latches": ext_latches,
                }
            if next_summaries == task_summaries:
                break
            task_summaries = next_summaries

    return mod_name, mod_ports, callable_specs, task_summaries


def _scrub_balanced_call(expr: str, call_name: str = "$signed") -> str:
    """Replace every balanced `call_name(...)` span in `expr` with spaces regardless of paren nesting."""
    chars = list(expr)
    pat = re.compile(r"(?<![A-Za-z0-9_$])" + re.escape(call_name) + r"\s*\(")
    pos = 0
    while True:
        m = pat.search("".join(chars), pos)
        if not m:
            break
        open_p = m.end() - 1
        end_p = _skip_balanced_parens("".join(chars), open_p)
        for k in range(m.start(), min(end_p, len(chars))):
            if chars[k] != "\n":
                chars[k] = " "
        pos = end_p
    return "".join(chars)


def _replace_fn_calls_with_ident(expr: str, fn_names: set[str]) -> str:
    if not fn_names:
        return expr
    out = expr
    for fn_nm in fn_names:
        pat = re.compile(r"\b" + re.escape(fn_nm) + r"\s*\(")
        pos = 0
        while True:
            m = pat.search(out, pos)
            if not m:
                break
            open_p = m.end() - 1
            end_p = _skip_balanced_parens(out, open_p)
            out = out[: m.start()] + f" {fn_nm} " + out[end_p:]
            pos = m.start() + len(fn_nm) + 2
    return out


def _strip_shift_rhs(expr: str) -> str:
    """Blank out self-determined shift-amount RHS operands (`>>> B`, `<<< B`, `>> B`, `<< B`) per IEEE 1800 §11.8.1."""
    chars = list(expr)
    n = len(chars)
    i = 0
    while i < n:
        op_len = 0
        if i + 3 <= n and expr[i : i + 3] in ("<<<", ">>>"):
            op_len = 3
        elif i + 2 <= n and expr[i : i + 2] in ("<<", ">>"):
            op_len = 2
        if op_len == 0:
            i += 1
            continue
        for c_i in range(i, i + op_len):
            if chars[c_i] != "\n":
                chars[c_i] = " "
        k = i + op_len
        while k < n and chars[k].isspace():
            k += 1
        while k < n and chars[k] in "+-~!":
            if chars[k] != "\n":
                chars[k] = " "
            k += 1
            while k < n and chars[k].isspace():
                k += 1
        p_d = b_d = c_d = 0
        while k < n:
            ch = chars[k]
            if ch == "(":
                p_d += 1
            elif ch == ")":
                if p_d == 0:
                    break
                p_d -= 1
            elif ch == "[":
                b_d += 1
            elif ch == "]":
                if b_d == 0:
                    break
                b_d -= 1
            elif ch == "{":
                c_d += 1
            elif ch == "}":
                if c_d == 0:
                    break
                c_d -= 1
            elif p_d == 0 and b_d == 0 and c_d == 0:
                if ch in ("&", "|", "^", "?", ":", ",", ";", "="):
                    break
                if k + 2 <= n and expr[k : k + 2] in ("<<", ">>", "==", "!="):
                    break
            if chars[k] != "\n":
                chars[k] = " "
            k += 1
        i = k
    return "".join(chars)


def _scrub_outer_casts(
    expr: str,
    typedef_map: dict[str, tuple[bool, int]] | None = None,
) -> tuple[str, bool, bool]:
    """Scrub outermost `$signed`/`signed'`/signed-type`'` and `$unsigned`/`unsigned'`/unsigned-type`'` calls left-to-right."""
    chars = list(expr)
    signed_cast_types = {"signed", "int", "integer", "shortint", "longint", "byte"}
    unsigned_cast_types = {"unsigned", "bit", "logic", "reg", "wire", "uwire"}
    if typedef_map:
        for td_nm, (td_is_s, _) in typedef_map.items():
            if td_is_s:
                signed_cast_types.add(td_nm)
            else:
                unsigned_cast_types.add(td_nm)
    all_cast_alts = "|".join(
        re.escape(ct) + "'"
        for ct in sorted(signed_cast_types | unsigned_cast_types, key=len, reverse=True)
    )
    pat = re.compile(rf"(?<![A-Za-z0-9_$])(\$signed|\$unsigned|\b(?:{all_cast_alts}))\s*\(")
    saw_outer_signed = False
    saw_outer_unsigned = False
    pos = 0
    while True:
        cur_s = "".join(chars)
        m = pat.search(cur_s, pos)
        if not m:
            break
        tok = m.group(1)
        cast_base = tok[:-1] if tok.endswith("'") else ""
        if tok == "$unsigned" or cast_base in unsigned_cast_types:
            saw_outer_unsigned = True
        else:
            saw_outer_signed = True
        open_p = m.end() - 1
        end_p = _skip_balanced_parens(cur_s, open_p)
        for k in range(m.start(), min(end_p, len(chars))):
            if chars[k] != "\n":
                chars[k] = " "
        pos = end_p
    return "".join(chars), saw_outer_signed, saw_outer_unsigned


def _strip_ternary_conditions(expr: str) -> str:
    """Blank out self-determined ternary `cond ?` operands right-to-left per IEEE 1800 Table 11-21."""
    if "?" not in expr:
        return expr
    chars = list(expr)
    i = len(chars) - 1
    while i >= 0:
        if chars[i] != "?" or re.search(r"'[sS]?[bBoOdDhH]\s*[0-9a-fA-FxXzZ?_]*$", "".join(chars[:i])):
            i -= 1
            continue
        p_d = b_d = c_d = 0
        j = i - 1
        while j >= 0:
            ch = chars[j]
            if ch == ")":
                p_d += 1
            elif ch == "(":
                if p_d == 0:
                    break
                p_d -= 1
            elif ch == "]":
                b_d += 1
            elif ch == "[":
                if b_d == 0:
                    break
                b_d -= 1
            elif ch == "}":
                c_d += 1
            elif ch == "{":
                if c_d == 0:
                    break
                c_d -= 1
            elif p_d == 0 and b_d == 0 and c_d == 0 and ch in (",", ";", ":", "?"):
                if ch == ":" and j > 0 and chars[j - 1] == ":":
                    j -= 2
                    continue
                break
            j -= 1
        for k_c in range(j + 1, i + 1):
            if chars[k_c] != "\n":
                chars[k_c] = " "
        i = j
    return "".join(chars)


def _rewrite_struct_member_expr_lut(
    expr_s: str,
    signed_ids: set[str],
    unsigned_ids: set[str],
) -> str:
    if "." not in expr_s:
        return expr_s
    vtype_map: dict[str, str] = {}
    for s_tag in unsigned_ids | signed_ids:
        if s_tag.startswith("__vtype__."):
            rest_vt = s_tag[len("__vtype__.") :]
            if "=" in rest_vt:
                vn_k, vt_k = rest_vt.split("=", 1)
                vtype_map[vn_k] = vt_k

    def _rep_dot_l(m_d: re.Match[str]) -> str:
        chain_s = m_d.group(0)
        parts_d = [p_d.strip() for p_d in chain_s.split(".") if p_d.strip()]
        if len(parts_d) < 2:
            return chain_s
        base_v = parts_d[0]
        last_f = parts_d[-1]
        vt_nm = vtype_map.get(base_v)
        if vt_nm is not None:
            if f"__sft__.{vt_nm}.{last_f}" in signed_ids:
                return "__sf_signed_tok__"
            if f"__sft__.{vt_nm}.{last_f}" in unsigned_ids:
                return "__sf_unsigned_tok__"
        if f"__sf__.{last_f}" in signed_ids:
            return "__sf_signed_tok__"
        if f"__sf__.{last_f}" in unsigned_ids:
            return "__sf_unsigned_tok__"
        return chain_s

    return re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\s*\.\s*[A-Za-z_][A-Za-z0-9_]*)+", _rep_dot_l, expr_s)


def _classify_rel_operand(
    expr: str,
    signed_ids: set[str],
    unsigned_ids: set[str],
    fn_names: set[str] | None = None,
    known_consts: dict[str, int] | None = None,
    unpacked_dims: dict[str, int] | None = None,
    typedef_map: dict[str, tuple[bool, int]] | None = None,
) -> tuple[bool, bool, list[str], bool]:
    """Return `(has_signed_token, has_unsigned_contaminant, uncast_unsigned_lits, has_unary_neg_lit)`."""
    e_raw = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*::", "", expr.strip())
    const_eval = _eval_const_int(e_raw, known_consts or {})
    e_unp = _rewrite_struct_member_expr_lut(
        _unwrap_unpacked_dims_lut(e_raw, unpacked_dims),
        signed_ids,
        unsigned_ids,
    )
    if fn_names:
        e_unp = _replace_fn_calls_with_ident(e_unp, fn_names)
    e_trim = _strip_ternary_conditions(_strip_shift_rhs(e_unp)).strip()
    scrubbed, saw_dollar_signed, saw_dollar_unsigned = _scrub_outer_casts(e_trim, typedef_map)

    uncast_ulits = _UNSIGNED_SIZED_LIT_RE.findall(scrubbed)
    has_signed_base_lit = bool(
        re.search(r"(?:\b\d+\s*'|(?<!\w)')[sS][bBoOdDhH]\s*[0-9a-fA-FxXzZ_]+\b", scrubbed)
    )
    has_unary_neg = (
        bool(
            re.search(
                r"(?:^|[(?:,\s])-\s*(?:(?:\d+\s*'|')[sS]?[bBoOdDhH]\s*[0-9a-fA-FxXzZ_]+|\d+|[A-Za-z_][A-Za-z0-9_]*)\b",
                e_trim,
            )
        )
        and not bool(
            re.search(
                r"[A-Za-z0-9_)\]}]\s*-\s*(?:(?:\d+\s*'|')[sS]?[bBoOdDhH]\s*[0-9a-fA-FxXzZ_]+|\d+|[A-Za-z_][A-Za-z0-9_]*)\b",
                e_trim,
            )
        )
    ) or (const_eval is not None and const_eval < 0 and not uncast_ulits and not saw_dollar_unsigned)

    unwrapped_scrub = scrubbed
    has_slice_or_concat = bool(
        re.search(r"\b[A-Za-z_][A-Za-z0-9_]*\s*\[[^\]]+\]|\{[^{}]*\}", unwrapped_scrub)
    )
    no_slices = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\s*\[[^\]]+\]|\{[^{}]*\}", " ", unwrapped_scrub)
    no_sys = re.sub(r"\$[A-Za-z_][A-Za-z0-9_]*", " ", no_slices)
    no_lits = re.sub(r"(?:\b\d+\s*'|(?<!\w)')[sS]?[bBoOdDhH]\s*[0-9a-fA-FxXzZ_]+\b", " ", no_sys)
    idents = [t for t in _IDENT_RE.findall(no_lits) if t not in _SV_KEYWORDS]

    has_signed_id = any(t == "__sf_signed_tok__" or t in signed_ids for t in idents)
    has_unsigned_id = any(t == "__sf_unsigned_tok__" or t in unsigned_ids for t in idents)
    has_signed = saw_dollar_signed or has_signed_id or has_signed_base_lit
    has_unsigned_contam = (
        bool(uncast_ulits)
        or has_unsigned_id
        or has_slice_or_concat
        or saw_dollar_unsigned
    )
    return has_signed, has_unsigned_contam, uncast_ulits, has_unary_neg


def _clean_rel_lhs_prefix(cand: str) -> str:
    out = cand.strip()
    out = re.sub(r"^.*\b(?:assign|return|else|begin|end|always_comb|always_ff|always)\b(?:\s*:\s*[A-Za-z_][A-Za-z0-9_]*)?", "", out, flags=re.S).strip()
    while True:
        m_hdr = re.match(r"^(?:@\s*\(|(?:if|while|for|case|casez|casex|wait)\s*\()", out)
        if not m_hdr:
            break
        open_p = out.find("(", m_hdr.start())
        after_p = _skip_balanced_parens(out, open_p)
        out = out[after_p:].strip()
        out = re.sub(r"^.*\b(?:assign|return|else|begin|end)\b(?:\s*:\s*[A-Za-z_][A-Za-z0-9_]*)?", "", out, flags=re.S).strip()
    return out


def _extract_rel_lhs(
    text: str,
    op_start: int,
    nba_offsets: set[int] | None = None,
) -> str:
    """Walk backward from `op_start` across newlines and balanced `(...)` to extract relational LHS."""
    p_dep = 0
    b_dep = 0
    c_dep = 0
    i = op_start - 1
    while i >= 0:
        ch = text[i]
        if ch == ")":
            p_dep += 1
        elif ch == "(":
            if p_dep == 0:
                return _clean_rel_lhs_prefix(text[i + 1 : op_start])
            p_dep -= 1
        elif ch == "]":
            b_dep += 1
        elif ch == "[":
            if b_dep == 0:
                return _clean_rel_lhs_prefix(text[i + 1 : op_start])
            b_dep -= 1
        elif ch == "}":
            c_dep += 1
        elif ch == "{":
            if c_dep == 0:
                return _clean_rel_lhs_prefix(text[i + 1 : op_start])
            c_dep -= 1
        elif p_dep == 0 and b_dep == 0 and c_dep == 0:
            if ch == ":" and i > 0 and text[i - 1] == ":":
                i -= 2
                continue
            if ch in (";", ",", "?", ":"):
                return _clean_rel_lhs_prefix(text[i + 1 : op_start])
            if ch in ("&", "|", "^"):
                if i > 0 and text[i - 1] == ch:
                    return _clean_rel_lhs_prefix(text[i + 1 : op_start])
                j_prev = i - 1
                while j_prev >= 0 and text[j_prev].isspace():
                    j_prev -= 1
                if j_prev >= 0 and (text[j_prev].isalnum() or text[j_prev] in "_)]}'"):
                    return _clean_rel_lhs_prefix(text[i + 1 : op_start])
            if ch == "=":
                prv = text[i - 1] if i > 0 else ""
                nxt = text[i + 1] if i + 1 < op_start else ""
                if prv == "<" and nba_offsets is not None and (i - 1) in nba_offsets:
                    return _clean_rel_lhs_prefix(text[i + 1 : op_start])
                if prv in ("=", "!") or nxt == "=":
                    return _clean_rel_lhs_prefix(text[i + 1 : op_start])
                if prv not in ("!", "<", ">", "=") and nxt != "=":
                    return _clean_rel_lhs_prefix(text[i + 1 : op_start])
        i -= 1
    return _clean_rel_lhs_prefix(text[:op_start])


def _extract_rel_rhs(text: str, op_end: int) -> str:
    """Walk forward from `op_end` across newlines and balanced `(...)` to extract relational RHS."""
    n = len(text)
    p_dep = 0
    b_dep = 0
    c_dep = 0
    i = op_end
    while i < n:
        ch = text[i]
        if ch == "(":
            p_dep += 1
        elif ch == ")":
            if p_dep == 0:
                return text[op_end:i].strip()
            p_dep -= 1
        elif ch == "[":
            b_dep += 1
        elif ch == "]":
            if b_dep == 0:
                return text[op_end:i].strip()
            b_dep -= 1
        elif ch == "{":
            c_dep += 1
        elif ch == "}":
            if c_dep == 0:
                return text[op_end:i].strip()
            c_dep -= 1
        elif p_dep == 0 and b_dep == 0 and c_dep == 0:
            if ch == ":" and i + 1 < n and text[i + 1] == ":":
                i += 2
                continue
            if ch in (";", ",", "?", ":"):
                return text[op_end:i].strip()
            if ch in ("&", "|", "^"):
                if i + 1 < n and text[i + 1] == ch:
                    return text[op_end:i].strip()
                j_prev = i - 1
                while j_prev >= op_end and text[j_prev].isspace():
                    j_prev -= 1
                if j_prev >= op_end and (text[j_prev].isalnum() or text[j_prev] in "_)]}'"):
                    return text[op_end:i].strip()
            if ch in ("=", "!") and i + 1 < n and text[i + 1] == "=":
                return text[op_end:i].strip()
        i += 1
    return text[op_end:].strip()


def _audit_signed_comparators_in_module(
    module_text: str,
    base_line: int,
    module_nba_offsets: set[int] | None = None,
    unit_scope_text: str = "",
    peer_mod_port_specs: dict[str, list[tuple[str, str, bool]]] | None = None,
) -> list[str]:
    """Detect IEEE-1800 signed/unsigned relational contamination & negative thresholds on unsigned wires."""
    violations: list[str] = []
    harvest_res = _harvest_signed_and_unsigned_identifiers(module_text, unit_scope_text)
    signed_ids, unsigned_ids, fn_names, known_consts, _, unp_dims, td_map, fn_scopes, _ = harvest_res
    cur_mod_nm, _, callable_specs_m, _ = _build_module_callable_and_port_specs_lut(module_text, harvest_res)
    if module_nba_offsets is None:
        module_nba_offsets, _ = _analyze_procedural_blocks(module_text)

    masked = (
        module_text.replace("<<<", "   ")
        .replace(">>>", "   ")
        .replace("<<", "  ")
        .replace(">>", "  ")
        .replace("<->", "   ")
        .replace("->", "  ")
    )

    for m_cmp in re.finditer(r"(<=|>=|<|>)", masked):
        op = m_cmp.group(1)
        pos = m_cmp.start()
        if op == "<=" and pos in module_nba_offsets:
            continue
        lineno = base_line + masked.count("\n", 0, pos)

        lhs = _extract_rel_lhs(module_text, pos, nba_offsets=module_nba_offsets)
        rhs = _extract_rel_rhs(module_text, m_cmp.end())
        if not lhs or not rhs:
            continue

        eff_signed = signed_ids
        eff_unsigned = unsigned_ids
        eff_unp = unp_dims
        for fs_s, fs_e, loc_s, loc_u, loc_unp in fn_scopes:
            if fs_s <= pos < fs_e:
                eff_signed = (signed_ids - loc_u) | loc_s
                eff_unsigned = (unsigned_ids - loc_s) | loc_u
                eff_unp = {**unp_dims, **loc_unp}
                break

        l_sig, l_ucontam, l_ulits, l_neg = _classify_rel_operand(
            lhs, eff_signed, eff_unsigned, fn_names, known_consts, eff_unp, td_map
        )
        r_sig, r_ucontam, r_ulits, r_neg = _classify_rel_operand(
            rhs, eff_signed, eff_unsigned, fn_names, known_consts, eff_unp, td_map
        )

        if (l_sig or r_sig) and (l_ucontam or r_ucontam):
            bad_lits = l_ulits + r_ulits
            if bad_lits:
                for lit in bad_lits:
                    violations.append(
                        f"UNSIGNED_LITERAL_ON_SIGNED_COMPARATOR:line={lineno}:literal={lit}"
                    )
            else:
                violations.append(
                    f"UNSIGNED_LITERAL_ON_SIGNED_COMPARATOR:line={lineno}:mixed_signed_unsigned_operands"
                )
        elif (l_ucontam and not l_sig and r_neg) or (r_ucontam and not r_sig and l_neg):
            violations.append(
                f"UNSIGNED_LITERAL_ON_SIGNED_COMPARATOR:line={lineno}:unsigned_signal_vs_negative_threshold"
            )

    if callable_specs_m:
        c_alt_m = "|".join(re.escape(cn_k) for cn_k in sorted(callable_specs_m, key=len, reverse=True))
        call_re_m = re.compile(rf"\b({c_alt_m})\s*\(")
        pos_cm = 0
        while True:
            m_cm = call_re_m.search(module_text, pos_cm)
            if not m_cm:
                break
            open_cm = m_cm.end() - 1
            end_cm = _skip_balanced_parens(module_text, open_cm)
            pos_cm = end_cm
            cn_m = m_cm.group(1)
            def_sm, def_em, c_pspec_m = callable_specs_m[cn_m]
            pref_chk = module_text[max(0, m_cm.start() - 80) : m_cm.start()]
            if def_sm <= m_cm.start() < def_em and re.search(r"\b(?:function|task)\b[^;()]*$", pref_chk, flags=re.S):
                continue
            eff_sm = signed_ids
            eff_um = unsigned_ids
            eff_unpm = unp_dims
            for fs_s, fs_e, loc_s, loc_u, loc_unp in fn_scopes:
                if fs_s <= m_cm.start() < fs_e:
                    eff_sm = (signed_ids - loc_u) | loc_s
                    eff_um = (unsigned_ids - loc_s) | loc_u
                    eff_unpm = {**unp_dims, **loc_unp}
                    break
            args_blob_m = module_text[open_cm + 1 : max(open_cm + 1, end_cm - 1)].strip()
            raw_args_m = _split_top_level_commas(args_blob_m) if args_blob_m else []
            p_by_nm_m = {pn_m: (pd_m, ps_m) for pn_m, pd_m, ps_m in c_pspec_m}
            ln_cm = base_line + module_text.count("\n", 0, m_cm.start())
            for idx_am, ca_raw_m in enumerate(raw_args_m):
                ca_sm = ca_raw_m.strip()
                if not ca_sm:
                    continue
                m_nam = re.match(r"^\.\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(([\s\S]*)\)$", ca_sm)
                if m_nam:
                    fp_nm_m = m_nam.group(1)
                    act_ex_m = m_nam.group(2).strip()
                    if fp_nm_m not in p_by_nm_m:
                        continue
                    fp_dir_m, fp_sig_m = p_by_nm_m[fp_nm_m]
                elif idx_am < len(c_pspec_m):
                    fp_nm_m, fp_dir_m, fp_sig_m = c_pspec_m[idx_am]
                    act_ex_m = ca_sm
                else:
                    continue
                if fp_dir_m not in ("input", "inout") or not act_ex_m:
                    continue
                a_sig_m, a_ucont_m, _, a_neg_m = _classify_rel_operand(
                    act_ex_m, eff_sm, eff_um, fn_names, known_consts, eff_unpm, td_map
                )
                if (not fp_sig_m and (a_sig_m or a_neg_m) and not a_ucont_m) or (
                    fp_sig_m and a_ucont_m and not a_sig_m
                ):
                    violations.append(
                        f"UNSIGNED_LITERAL_ON_SIGNED_COMPARATOR:line={ln_cm}:port_signedness_coercion={cn_m}.{fp_nm_m}"
                    )

    if peer_mod_port_specs:
        peer_names = [pmn for pmn in peer_mod_port_specs if pmn and pmn != cur_mod_nm]
        if peer_names:
            pm_alt = "|".join(re.escape(pmn) for pmn in sorted(peer_names, key=len, reverse=True))
            pm_inst_re = re.compile(
                rf"(?:^|[;:\n)]|\bbegin\b(?:\s*:\s*[A-Za-z_][A-Za-z0-9_]*)?|\bend\b(?:\s*:\s*[A-Za-z_][A-Za-z0-9_]*)?|\bendgenerate\b|\bgenerate\b|\belse\b)\s*"
                rf"\b({pm_alt})\s+"
                r"(?:#\s*\([^;]*?\)\s*)?"
                r"([A-Za-z_\\][A-Za-z0-9_$]*)\s*(?:\[[^\]]*\]\s*)*\(",
                flags=re.S,
            )
            masked_m_chars = list(module_text)
            hdr_m_c = re.search(
                r"\bmodule\s+(?:(?:automatic|static)\s+)?[A-Za-z_][A-Za-z0-9_]*\s*(?:import\s+[^;]+;\s*)*(?:#\s*\([^;]*?\)\s*)?(?:\([^;]*?\)\s*)?;",
                module_text,
                flags=re.S,
            )
            if hdr_m_c:
                for ck_m in range(hdr_m_c.start(), hdr_m_c.end()):
                    if masked_m_chars[ck_m] != "\n":
                        masked_m_chars[ck_m] = " "
            for fs_m, fe_m, _, _, _ in _iter_sv_functions_lut(module_text):
                for ck_m in range(fs_m, min(fe_m, len(masked_m_chars))):
                    if masked_m_chars[ck_m] != "\n":
                        masked_m_chars[ck_m] = " "
            for ts_m, te_m, _, _, _, _ in _iter_sv_tasks_lut(module_text):
                for ck_m in range(ts_m, min(te_m, len(masked_m_chars))):
                    if masked_m_chars[ck_m] != "\n":
                        masked_m_chars[ck_m] = " "
            masked_m_txt = "".join(masked_m_chars)
            pos_pm = 0
            while True:
                m_pm = pm_inst_re.search(masked_m_txt, pos_pm)
                if not m_pm:
                    break
                open_pm = m_pm.end() - 1
                end_pm = _skip_balanced_parens(masked_m_txt, open_pm)
                pos_pm = end_pm
                sub_nm_p = m_pm.group(1)
                if m_pm.group(2) in _SV_KEYWORDS:
                    continue
                sub_ps_p = peer_mod_port_specs[sub_nm_p]
                p_by_nm_p = {pn_p: (pd_p, ps_p) for pn_p, pd_p, ps_p in sub_ps_p}
                ln_pm = base_line + masked_m_txt.count("\n", 0, m_pm.start(1))
                p_blob_pm = masked_m_txt[open_pm + 1 : max(open_pm + 1, end_pm - 1)].strip()
                raw_pm_args = _split_top_level_commas(p_blob_pm) if p_blob_pm else []
                for idx_pa, pa_raw in enumerate(raw_pm_args):
                    pa_s = pa_raw.strip()
                    if not pa_s:
                        continue
                    m_npa = re.match(r"^\.\s*([A-Za-z_][A-Za-z0-9_]*)(?:\s*\(([\s\S]*)\))?$", pa_s)
                    if m_npa:
                        fp_nm_p = m_npa.group(1)
                        act_ex_p = m_npa.group(2).strip() if m_npa.group(2) is not None else fp_nm_p
                        if fp_nm_p not in p_by_nm_p:
                            continue
                        fp_dir_p, fp_sig_p = p_by_nm_p[fp_nm_p]
                    elif idx_pa < len(sub_ps_p):
                        fp_nm_p, fp_dir_p, fp_sig_p = sub_ps_p[idx_pa]
                        act_ex_p = pa_s
                    else:
                        continue
                    if fp_dir_p not in ("input", "inout") or not act_ex_p:
                        continue
                    a_sig_p, a_ucont_p, _, a_neg_p = _classify_rel_operand(
                        act_ex_p, signed_ids, unsigned_ids, fn_names, known_consts, unp_dims, td_map
                    )
                    if (not fp_sig_p and (a_sig_p or a_neg_p) and not a_ucont_p) or (
                        fp_sig_p and a_ucont_p and not a_sig_p
                    ):
                        violations.append(
                            f"UNSIGNED_LITERAL_ON_SIGNED_COMPARATOR:line={ln_pm}:submodule_port_signedness_coercion={sub_nm_p}.{fp_nm_p}"
                        )

    return violations


def _audit_combinational_case_defaults(cleaned_sv: str) -> list[str]:
    """Verify combinational blocks (`always_comb`, `always @*`, `always @(a or b)`) infer zero latches."""
    _, latch_violations = _analyze_procedural_blocks(cleaned_sv)
    return latch_violations


def _strip_sv_param_headers_and_decls(sv_s: str) -> str:
    cur = sv_s
    for _ in range(4):
        nxt = re.sub(r"#\s*\((?:[^()]+|\([^()]*\))*\)", " ", cur)
        if nxt == cur:
            break
        cur = nxt
    return re.sub(r"\b(?:parameter|localparam)\b[^;)]*;", " ", cur)


def _count_rtl_carry_adders(cleaned_sv: str) -> int:
    """Count binary `+` and `-` carry-chain operations in signal expressions (including RAM/ROM index arithmetic)."""
    # Strip `#(parameter ...)` port lists, statement-level parameter/localparam decls, and constant `[MSB:LSB]` ranges
    scrubbed = _strip_sv_param_headers_and_decls(cleaned_sv)
    scrubbed = re.sub(
        r"\[\s*[^\[\];?:]+?(?<![+\-]):(?!=)[^\[\];?:]+?\]",
        " ",
        scrubbed,
    )
    scrubbed = re.sub(
        r"\bfor\s*\(\s*(?:(?:int|integer|genvar)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\d+\s*;\s*"
        r"\1\s*(?:<|<=|>|>=)\s*[A-Za-z0-9_]+\s*;\s*"
        r"(?:\1\s*=\s*\1\s*[+-]\s*\d+|\1\s*[+-]=\s*\d+|\1\s*(?:\+\+|--)|(?:\+\+|--)\s*\1)\s*\)",
        " ",
        scrubbed,
    )
    inc_dec_hits = len(re.findall(r"\+\+|--", scrubbed))
    scrubbed = scrubbed.replace("++", "  ").replace("--", "  ")
    compound_sub_hits = len(re.findall(r"[+-]=", scrubbed))
    scrubbed = scrubbed.replace("+=", "  ").replace("-=", "  ").replace("+:", " :").replace("-:", " :")
    scrubbed = re.sub(
        r"(?:(?<=[=(?:,+\-[{;~!<>&|^])|\breturn)\s*-\s*(?:(?:\d+\s*'|')[sS]?[bBoOdDhH]\s*[0-9a-fA-FxXzZ_]+|'[01xXzZ]|\d+)\b",
        " 0 ",
        scrubbed,
    )
    unary_neg_var_hits = len(
        re.findall(
            r"(?:(?<=[=(?:,+\-[{;~!<>&|^])|\breturn)\s*-\s*(?=(?:(?:~&|~\||~\^|\^~|[~!|&^+])\s*)*[A-Za-z_($\{])",
            scrubbed,
        )
    )
    plus_hits = len(re.findall(r"\+", scrubbed))
    minus_hits = len(
        re.findall(
            r"(?:[A-Za-z0-9_$)\]}])\s*-\s*(?:(?:~&|~\||~\^|\^~|[~!|&^+-])\s*)*(?=[A-Za-z0-9_'($\{])",
            scrubbed,
        )
    )
    yosys_carry_cells = len(
        re.findall(
            r"\$(?:add|sub|neg|alu|fa|lcu)\b(?:\s*#\s*\([^;]*?\)\s*|\s+#\s*[0-9._]+[A-Za-z]*\s+|\s+)[A-Za-z_\\]",
            cleaned_sv,
            flags=re.I | re.S,
        )
    )
    return plus_hits + minus_hits + compound_sub_hits + inc_dec_hits + unary_neg_var_hits + yosys_carry_cells


def _resolve_yosys_binary() -> str | None:
    hb = Path("/opt/homebrew/bin/yosys")
    if hb.is_file() and os.access(hb, os.X_OK):
        return str(hb)
    return shutil.which("yosys")


def _run_yosys_audit(sv_path: Path, top_module: str | None = None) -> dict[str, Any]:
    """Run Yosys `proc; opt_clean; stat -json` to inspect inferred `$dlatch` and `$mul`/`$div` cells."""
    if top_module is not None and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", top_module) is None:
        return {
            "executed": False,
            "violations": [f"INFERRED_LATCH_OR_UNMAPPED_CELL:invalid_top_module_identifier:{top_module!r}"],
            "cell_counts": {},
        }
    if any(ch in str(sv_path) for ch in ('"', ";", "\n", "\r")):
        return {
            "executed": False,
            "violations": ["INFERRED_LATCH_OR_UNMAPPED_CELL:unsafe_sv_path_for_yosys"],
            "cell_counts": {},
        }
    yosys_bin = _resolve_yosys_binary()
    if yosys_bin is None:
        return {
            "executed": False,
            "violations": ["INFERRED_LATCH_OR_UNMAPPED_CELL:yosys_binary_not_found"],
            "cell_counts": {},
        }

    hier_cmd = f"hierarchy -check -top {top_module}" if top_module else "hierarchy -auto-top"
    script = f'read_verilog -sv "{sv_path}"; {hier_cmd}; proc; opt_clean; check -assert; stat -json'
    env = {**os.environ, "TMPDIR": "/tmp"}
    try:
        proc = subprocess.run([yosys_bin, "-Q", "-T", "-p", script], capture_output=True, text=True, env=env)
    except OSError as exc:
        return {
            "executed": False,
            "violations": [f"INFERRED_LATCH_OR_UNMAPPED_CELL:yosys_exec_error:{exc}"],
            "cell_counts": {},
        }
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["elaboration_error"]
        return {
            "executed": True,
            "violations": [f"INFERRED_LATCH_OR_UNMAPPED_CELL:yosys_failed:{tail[0][:120]}"],
            "cell_counts": {},
        }

    raw_out = proc.stdout
    decoder = json.JSONDecoder()
    stat_obj: dict[str, Any] | None = None
    search_idx = 0
    while True:
        bpos = raw_out.find("{", search_idx)
        if bpos < 0:
            break
        try:
            cand_obj, end_idx = decoder.raw_decode(raw_out, bpos)
            if isinstance(cand_obj, dict) and "modules" in cand_obj:
                stat_obj = cand_obj
            search_idx = max(bpos + 1, end_idx)
        except json.JSONDecodeError:
            search_idx = bpos + 1

    if stat_obj is None:
        return {
            "executed": True,
            "violations": ["INFERRED_LATCH_OR_UNMAPPED_CELL:yosys_missing_json_stat"],
            "cell_counts": {},
        }
    agg_cells: dict[str, int] = {}
    for mod_info in stat_obj.get("modules", {}).values():
        for ctype, cnt in mod_info.get("num_cells_by_type", {}).items():
            agg_cells[ctype] = agg_cells.get(ctype, 0) + int(cnt)

    yosys_violations: list[str] = []
    dsp_tokens = ("$mul", "$div", "$mod", "$pow", "$macc", "$_mul", "$_div", "sb_mac16", "dsp48", "mult18")
    for ctype, cnt in sorted(agg_cells.items()):
        if cnt <= 0:
            continue
        low = ctype.lower()
        if "latch" in low:
            yosys_violations.append(f"INFERRED_LATCH_OR_UNMAPPED_CELL:yosys_cell={ctype}:{cnt}")
        if any(tok in low for tok in dsp_tokens):
            yosys_violations.append(f"MULTIPLIER_OR_DIVIDER_IN_RTL:yosys_cell={ctype}:{cnt}")

    return {
        "executed": True,
        "violations": yosys_violations,
        "cell_counts": agg_cells,
    }


def _normalize_dollar_identifiers(text: str) -> str:
    """Keep valid identifier tails atomic in scanners that use word boundaries."""
    if "$" not in text:
        return text
    marker = "_sv_dollar_"
    while marker in text:
        marker += "_"
    return re.sub(r"(?<![\w$])[A-Za-z_]\w*\$[\w$]*", lambda m: m[0].replace("$", marker), text)


def audit_sv_text(
    sv_text: str,
    *,
    max_carry_adders: int | None = None,
    sv_path_for_yosys: Path | None = None,
    verify_yosys: bool = False,
    top_module: str | None = None,
    _initial_defines: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    """Audit SystemVerilog decision-core text for multipliers, signed comparator traps, latches & bloat."""
    if _initial_defines is None and "`" in sv_text:
        syn_res = audit_sv_text(
            sv_text,
            max_carry_adders=max_carry_adders,
            sv_path_for_yosys=sv_path_for_yosys,
            verify_yosys=verify_yosys,
            top_module=top_module,
            _initial_defines={"SYNTHESIS": "1", "YOSYS": "1"},
        )
        sim_res = audit_sv_text(
            sv_text,
            max_carry_adders=max_carry_adders,
            sv_path_for_yosys=None,
            verify_yosys=False,
            top_module=top_module,
            _initial_defines={},
        )
        merged_v = list(dict.fromkeys([*syn_res["violations"], *sim_res["violations"]]))
        return {
            "dsp_operator_count": max(int(syn_res["dsp_operator_count"]), int(sim_res["dsp_operator_count"])),
            "carry_adder_count": max(int(syn_res["carry_adder_count"]), int(sim_res["carry_adder_count"])),
            "yosys_audit": syn_res["yosys_audit"],
            "violations": merged_v,
        }
    cleaned = _normalize_dollar_identifiers(strip_sv_non_code(sv_text, initial_defines=_initial_defines))
    violations: list[str] = []

    # 0. Verify >= 1 strictly paired `module <name> ... endmodule` block (reject empty, stray endmodule, or truncated RTL!)
    mod_depth = 0
    paired_mod_count = 0
    pairing_valid = True
    last_mod_pos = 0
    for m_kw in re.finditer(r"\b(module|endmodule)\b", cleaned):
        if m_kw.group(1) == "module":
            if mod_depth != 0:
                pairing_valid = False
                break
            m_nm = re.match(r"^\s+(?:(?:automatic|static)\s+)?([A-Za-z_][A-Za-z0-9_]*)\b", cleaned[m_kw.end() :])
            if not m_nm or m_nm.group(1) in _SV_KEYWORDS:
                pairing_valid = False
                break
            mod_depth = 1
            paired_mod_count += 1
            last_mod_pos = m_kw.end() + m_nm.end()
        else:
            if mod_depth != 1 or ";" not in cleaned[last_mod_pos : m_kw.start()]:
                pairing_valid = False
                break
            mod_depth = 0
    if not pairing_valid or mod_depth != 0 or paired_mod_count == 0:
        violations.append("INFERRED_LATCH_OR_UNMAPPED_CELL:missing_or_unclosed_module")

    # 1. Non-comment `*`, `/`, `%`, `**` & explicit `$mul` / hard DSP cell check
    dsp_op_hits: list[dict[str, Any]] = []
    hard_dsp_re = re.compile(
        r"(?:\$_?(?:mul|div|mod|pow|macc)\w*|\b(?:SB_MAC16|DSP48[A-Z0-9_]*|MULT18X18[A-Z0-9_]*)\b)",
        flags=re.I,
    )
    for lineno, line in enumerate(cleaned.split("\n"), start=1):
        for m_op in re.finditer(r"\*\*|[*/%]", line):
            op = m_op.group(0)
            dsp_op_hits.append({"line": lineno, "op": op})
            violations.append(f"MULTIPLIER_OR_DIVIDER_IN_RTL:line={lineno}:op={op}")
        for m_cell in hard_dsp_re.finditer(line):
            ctok = m_cell.group(0)
            dsp_op_hits.append({"line": lineno, "op": ctok})
            violations.append(f"MULTIPLIER_OR_DIVIDER_IN_RTL:line={lineno}:hard_dsp_cell={ctok}")

    # 2. Signed vs unsigned comparator check per module (or whole snippet if module-less)
    mod_matches = list(re.finditer(r"\bmodule\b[\s\S]*?\bendmodule\b", cleaned))
    unit_scope_clean = re.sub(r"\bmodule\b[\s\S]*?\bendmodule\b", " ", cleaned)
    if mod_matches:
        peer_port_specs_all: dict[str, list[tuple[str, str, bool]]] = {}
        for mm_p in mod_matches:
            mt_p = mm_p.group(0)
            hc_p = _harvest_signed_and_unsigned_identifiers(mt_p, unit_scope_clean)
            mn_p, mp_p, _, _ = _build_module_callable_and_port_specs_lut(mt_p, hc_p)
            if mn_p:
                peer_port_specs_all[mn_p] = mp_p
        for mm in mod_matches:
            base_ln = cleaned.count("\n", 0, mm.start()) + 1
            violations.extend(
                _audit_signed_comparators_in_module(
                    mm.group(0),
                    base_ln,
                    unit_scope_text=unit_scope_clean,
                    peer_mod_port_specs=peer_port_specs_all,
                )
            )
    else:
        violations.extend(_audit_signed_comparators_in_module(cleaned, 1))

    # 3. Combinational case default & raw latch/unmapped Yosys `$` cell check
    violations.extend(_audit_combinational_case_defaults(cleaned))
    for lineno, line in enumerate(cleaned.split("\n"), start=1):
        if re.search(
            r"(?:\$dlatch|\$_DLATCH|\bDLATCH\w*\b|\$_[A-Z0-9_]+|\b[A-Za-z0-9_]*LATCH[A-Za-z0-9_$]*\s+(?:#\s*\([^;]*?\)\s*)?[A-Za-z_\\][A-Za-z0-9_$]*\s*\()",
            line,
            flags=re.I,
        ):
            violations.append(f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={lineno}:primitive_detected")
    for m_uc in re.finditer(
        r"(\$[A-Za-z_][A-Za-z0-9_$]*)(?:\s*#\s*\([^;]*?\)\s*|\s+#\s*[0-9._]+[A-Za-z]*\s+|\s+)[A-Za-z_\\]",
        cleaned,
        flags=re.S,
    ):
        uc_name = m_uc.group(1)
        if not uc_name.startswith(("$signed", "$unsigned", "$display", "$fopen", "$fscanf", "$fclose", "$finish", "$readmem", "$clog2", "$bits")):
            ln_uc = cleaned.count("\n", 0, m_uc.start()) + 1
            violations.append(f"INFERRED_LATCH_OR_UNMAPPED_CELL:line={ln_uc}:unmapped_yosys_cell={uc_name}")

    # 4. Optional carry-adder budget check
    carry_adder_count = _count_rtl_carry_adders(cleaned)
    if max_carry_adders is not None and carry_adder_count > int(max_carry_adders):
        violations.append(f"CARRY_CHAIN_BLOAT:adders={carry_adder_count}>max={int(max_carry_adders)}")

    yosys_report: dict[str, Any] | None = None
    if verify_yosys and sv_path_for_yosys is not None:
        yosys_report = _run_yosys_audit(sv_path_for_yosys, top_module=top_module)
        violations.extend(yosys_report["violations"])
        if max_carry_adders is not None and yosys_report.get("executed"):
            y_adders = sum(
                int(yosys_report["cell_counts"].get(ck, 0))
                for ck in ("$add", "$sub", "$neg", "$alu", "$fa", "$lcu")
            )
            if y_adders > int(max_carry_adders):
                violations.append(
                    f"CARRY_CHAIN_BLOAT:yosys_add_sub={y_adders}>max={int(max_carry_adders)}"
                )

    return {
        "dsp_operator_count": len(dsp_op_hits),
        "carry_adder_count": carry_adder_count,
        "yosys_audit": yosys_report,
        "violations": violations,
    }


def _reject_nonfinite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON token {token!r}")


def _parse_finite_float(num_str: str) -> float:
    val = float(num_str)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite JSON float {num_str!r}")
    return val


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON object key {k!r}")
        out[k] = v
    return out


def _validate_dict_rows(items: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Dataset element {idx} must be a JSON object, got {type(item).__name__}")
        out.append(dict(item))
    return out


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


def load_dataset_rows(dataset_path: Path) -> list[dict[str, Any]]:
    """Load integer feature dataset rows from JSONL or JSON array/object."""
    raw = dataset_path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    _check_json_nesting_depth(raw)
    if raw.startswith("["):
        parsed = json.loads(
            raw,
            parse_constant=_reject_nonfinite_constant,
            parse_float=_parse_finite_float,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
        if not isinstance(parsed, list):
            raise ValueError("Expected JSON array of object records")
        return _validate_dict_rows(parsed)
    if raw.startswith("{"):
        try:
            parsed_obj = json.loads(
                raw,
                parse_constant=_reject_nonfinite_constant,
                parse_float=_parse_finite_float,
                object_pairs_hook=_reject_duplicate_json_keys,
            )
        except json.JSONDecodeError:
            parsed_obj = None
        if isinstance(parsed_obj, dict):
            if "rows" in parsed_obj and isinstance(parsed_obj["rows"], list):
                return _validate_dict_rows(parsed_obj["rows"])
            if "records" in parsed_obj and isinstance(parsed_obj["records"], list):
                return _validate_dict_rows(parsed_obj["records"])
            if "\n" not in raw:
                return [dict(parsed_obj)]
            raise ValueError("Single JSON object dataset must expose a 'rows' or 'records' array")
    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(raw.splitlines(), start=1):
        ln = line.strip()
        if not ln:
            continue
        obj = json.loads(
            ln,
            parse_constant=_reject_nonfinite_constant,
            parse_float=_parse_finite_float,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
        if not isinstance(obj, dict):
            raise ValueError(f"Dataset line {idx} must be a JSON object")
        rows.append(obj)
    return rows


def audit_dataset_splits(rows: list[dict[str, Any]], group_key: str = "group_id") -> dict[str, Any]:
    """Verify non-trivial `group_key` and pairwise-disjoint `train` / `val` / `holdout` group cohorts."""
    violations: list[str] = []
    key_clean = group_key.strip()
    if key_clean.lower() in TRIVIAL_GROUP_KEYS:
        violations.append(f"GROUP_SPLIT_LEAKAGE:trivial_group_key={key_clean!r}")

    if not rows:
        violations.append("GROUP_SPLIT_LEAKAGE:empty_dataset")
        return {
            "row_count": 0,
            "group_key": key_clean,
            "split_group_counts": {"train": 0, "val": 0, "holdout": 0},
            "leaking_group_ids": [],
            "violations": violations,
        }

    split_aliases = {
        "train": "train",
        "val": "val",
        "valid": "val",
        "validation": "val",
        "cal": "val",
        "calibration": "val",
        "holdout": "holdout",
        "test": "holdout",
        "eval": "holdout",
    }
    by_split: dict[str, set[str]] = {"train": set(), "val": set(), "holdout": set()}
    missing_group_rows = 0
    invalid_split_rows = 0
    trivial_row_id_vals = 0
    valid_g_strings: list[str] = []

    for idx, row in enumerate(rows):
        if "group_key" in row and str(row["group_key"]).strip().lower() in TRIVIAL_GROUP_KEYS:
            violations.append(f"GROUP_SPLIT_LEAKAGE:trivial_record_group_key:row={idx}")
        raw_g = row.get(key_clean)
        if raw_g is None or isinstance(raw_g, bool) or not isinstance(raw_g, (str, int)):
            missing_group_rows += 1
            continue
        g_str = str(raw_g).strip()
        if not g_str or g_str.lower() in {
            "none",
            "null",
            "nan",
            "inf",
            "-inf",
            "+inf",
            "infinity",
            "-infinity",
            "+infinity",
            "true",
            "false",
        }:
            missing_group_rows += 1
            continue
        valid_g_strings.append(g_str)
        m_cg = re.fullmatch(r"([+-]?)0*(\d+)", g_str)
        if m_cg is not None:
            canon_g = "0" if m_cg.group(2) == "0" else (f"-{m_cg.group(2)}" if m_cg.group(1) == "-" else m_cg.group(2))
        else:
            canon_g = g_str
        if (
            re.match(r"^(?:row|idx|index|id|line|sample)[_-]?\d+$", g_str, flags=re.I)
            or canon_g == str(idx)
            or canon_g == str(idx + 1)
        ):
            trivial_row_id_vals += 1

        raw_sp_val = row.get("split", row.get("cohort", ""))
        if not isinstance(raw_sp_val, str):
            invalid_split_rows += 1
            continue
        norm_sp = split_aliases.get(raw_sp_val.strip().lower())
        if norm_sp is None:
            invalid_split_rows += 1
            continue
        by_split[norm_sp].add(canon_g)

    if missing_group_rows > 0:
        violations.append(f"GROUP_SPLIT_LEAKAGE:missing_or_invalid_group_id_rows={missing_group_rows}")
    if invalid_split_rows > 0:
        violations.append(f"GROUP_SPLIT_LEAKAGE:invalid_or_missing_split_rows={invalid_split_rows}")
    def _canon_int_str_lut(g_raw: str) -> tuple[str, bool]:
        m_ci = re.fullmatch(r"([+-]?)0*(\d+)", g_raw)
        if m_ci is None:
            return g_raw, False
        if m_ci.group(2) == "0":
            return "0", True
        return (f"-{m_ci.group(2)}" if m_ci.group(1) == "-" else m_ci.group(2)), True

    def _are_consecutive_canon_ints_lut(c_ints: list[str]) -> bool:
        if len(c_ints) < 4:
            return False
        if all(len(x) <= 1000 for x in c_ints):
            s_vals = sorted(int(x) for x in c_ints)
            return all(s_vals[i] - s_vals[0] == i for i in range(len(s_vals)))
        if any(x.startswith("-") for x in c_ints):
            if any(not x.startswith("-") for x in c_ints):
                return False
            pos_mag = [x[1:] for x in c_ints]
        else:
            pos_mag = list(c_ints)
        lens_s = {len(x) for x in pos_mag}
        if len(lens_s) != 1:
            return False
        p_keep = max(0, min(lens_s) - 18)
        lead_pref = pos_mag[0][:p_keep]
        if not all(x.startswith(lead_pref) for x in pos_mag):
            return False
        tails = sorted(int(x[p_keep:]) for x in pos_mag)
        return all(tails[i] - tails[0] == i for i in range(len(tails)))

    canon_pairs_lut = [_canon_int_str_lut(g) for g in valid_g_strings]
    canon_valid_gs = [cp[0] for cp in canon_pairs_lut]
    is_seq_ints = (
        len(canon_valid_gs) == len(rows)
        and len(set(canon_valid_gs)) == len(rows)
        and len(rows) >= 4
        and all(cp[1] for cp in canon_pairs_lut)
        and _are_consecutive_canon_ints_lut(canon_valid_gs)
    )
    if (trivial_row_id_vals == len(rows) and len(rows) >= 4) or is_seq_ints:
        violations.append("GROUP_SPLIT_LEAKAGE:per_row_index_disguised_as_group_id")
    if valid_g_strings and all(g_s.strip().lower() in split_aliases for g_s in valid_g_strings):
        violations.append(f"GROUP_SPLIT_LEAKAGE:group_values_equal_split_labels:{key_clean}")

    # Cross-check canonical & `*_id` / `*_cohort` keys present in rows so an artificial split-aligned column cannot mask leaking cohorts
    non_cohort_cols = {"split", "cohort", "label", "target", "y", "class", "features", "label_id", "class_id", "mod_id", "proto_id", "button_id", key_clean}
    cand_alt_keys = sorted(
        {
            "group_id",
            "episode_id",
            "burst_id",
            "session_id",
            "capture_id",
            "wafer_id",
            "lot_id",
            *(
                str(k_r)
                for r_it in rows
                if isinstance(r_it, dict)
                for k_r in r_it.keys()
                if str(k_r) not in non_cohort_cols
                and str(k_r).lower().endswith(("_id", "_group", "_cohort", "_episode", "_session", "_burst"))
            ),
        }
        - {key_clean}
    )
    for alt_ck in cand_alt_keys:
        if not rows or not any(alt_ck in r and r.get(alt_ck) is not None for r in rows):
            continue
        alt_by_sp: dict[str, set[str]] = {"train": set(), "val": set(), "holdout": set()}
        bad_alt_val = False
        for r_a in rows:
            sp_a = split_aliases.get(str(r_a.get("split", r_a.get("cohort", ""))).strip().lower())
            gv_a = r_a.get(alt_ck)
            if gv_a is None:
                continue
            if isinstance(gv_a, bool) or isinstance(gv_a, (list, tuple, dict, set)):
                bad_alt_val = True
                continue
            if isinstance(gv_a, float):
                if not math.isfinite(gv_a):
                    bad_alt_val = True
                    continue
                gv_str = str(int(gv_a)) if gv_a.is_integer() else str(gv_a)
            elif isinstance(gv_a, (str, int)):
                gv_str = str(gv_a).strip()
            else:
                bad_alt_val = True
                continue
            if not gv_str:
                bad_alt_val = True
                continue
            if sp_a:
                alt_by_sp[sp_a].add(_canon_int_str_lut(gv_str)[0])
        if bad_alt_val:
            violations.append(f"GROUP_SPLIT_LEAKAGE:invalid_secondary_cohort_value:{alt_ck}")
        alt_leak = sorted(
            (alt_by_sp["train"] & alt_by_sp["val"])
            | (alt_by_sp["train"] & alt_by_sp["holdout"])
            | (alt_by_sp["val"] & alt_by_sp["holdout"])
        )
        if alt_leak:
            violations.append(f"GROUP_SPLIT_LEAKAGE:secondary_cohort_overlap:{alt_ck}={','.join(alt_leak[:6])}")

    leaking = sorted(
        (by_split["train"] & by_split["val"])
        | (by_split["train"] & by_split["holdout"])
        | (by_split["val"] & by_split["holdout"])
    )
    if leaking:
        violations.append(f"GROUP_SPLIT_LEAKAGE:overlapping_groups={','.join(leaking[:8])}")

    return {
        "row_count": len(rows),
        "group_key": key_clean,
        "split_group_counts": {k: len(v) for k, v in by_split.items()},
        "leaking_group_ids": leaking,
        "violations": violations,
    }


def evaluate_lut_compiler_gate(
    *,
    sv_text: str | None = None,
    sv_path: Path | None = None,
    dataset_rows: list[dict[str, Any]] | None = None,
    group_key: str = "group_id",
    max_carry_adders: int | None = None,
    verify_yosys: bool = False,
    top_module: str | None = None,
) -> dict[str, Any]:
    """Run all configured LUT-LogicNet RTL and dataset split gates."""
    violations: list[str] = []
    prescriptions: list[str] = []
    report: dict[str, Any] = {}

    if sv_text is not None:
        rtl_res = audit_sv_text(
            sv_text,
            max_carry_adders=max_carry_adders,
            sv_path_for_yosys=sv_path,
            verify_yosys=verify_yosys,
            top_module=top_module,
        )
        report["rtl_audit"] = rtl_res
        violations.extend(rtl_res["violations"])

    if dataset_rows is not None:
        ds_res = audit_dataset_splits(dataset_rows, group_key=group_key)
        report["dataset_split_audit"] = ds_res
        violations.extend(ds_res["violations"])

    dedup = list(dict.fromkeys(violations))
    if any(v.startswith("MULTIPLIER_OR_DIVIDER_IN_RTL") for v in dedup):
        prescriptions.append(
            "Replace *, /, %, and ** operators with shift-add expressions (e.g. CORDIC shifts >>> i or power-of-two window shifts)."
        )
    if any(v.startswith("UNSIGNED_LITERAL_ON_SIGNED_COMPARATOR") for v in dedup):
        prescriptions.append(
            "Declare signed ports `input wire signed [W-1:0]` and use signed literals (`14'sd50`, `-14'sd145`) with `$signed(...)` casts."
        )
    if any(v.startswith("INFERRED_LATCH_OR_UNMAPPED_CELL") for v in dedup):
        prescriptions.append(
            "Add an explicit `default:` assignment to every `case` block inside `always_comb` / `always @*` so zero `$dlatch` cells infer."
        )
    if any(v.startswith("CARRY_CHAIN_BLOAT") for v in dedup):
        prescriptions.append(
            "Evaporate leaf adder trees into a shared binary threshold comparator bank feeding direct K<=6 truth-table LUT minterms."
        )
    if any(v.startswith("GROUP_SPLIT_LEAKAGE") for v in dedup):
        prescriptions.append(
            "Partition train, val, and holdout cohorts by a non-trivial episode/burst `group_id` with zero cross-split overlap."
        )

    regime = "TAPEOUT_READY"
    if any(v.startswith("MULTIPLIER_OR_DIVIDER_IN_RTL") for v in dedup):
        regime = "DSP_MULTIPLIER_TRAP"
    elif any(
        v.startswith("UNSIGNED_LITERAL_ON_SIGNED_COMPARATOR") or v.startswith("GROUP_SPLIT_LEAKAGE")
        for v in dedup
    ):
        regime = "BIT_EXACT_PARITY_DRIFT"
    elif any(v.startswith("INFERRED_LATCH_OR_UNMAPPED_CELL") for v in dedup):
        regime = "PHYSICAL_DRC_LVS_VIOLATION"
    elif any(v.startswith("CARRY_CHAIN_BLOAT") for v in dedup):
        regime = "CARRY_CHAIN_BLOAT"

    return {
        "passed": len(dedup) == 0,
        "regime": regime,
        "violations": dedup,
        "prescriptions": prescriptions,
        **report,
    }


def run_demo() -> dict[str, Any]:
    """Execute built-in positive and negative self-tests verifying clean pass + 4 trap catches."""
    clean_sv = """`timescale 1ns/1ps
/* Clean K=6 LUT-LogicNet Decision Core (0 adders, 0 multipliers) */
module demo_k6_lut_core (
  input  wire signed [13:0] f0_env,
  input  wire signed [13:0] f1_margin,
  output wire               class_vote
);
  wire s0 = ($signed(f0_env) <= 14'sd120);
  wire s1 = ($signed(f1_margin) <= -14'sd32);
  wire [5:0] lut_addr = {4'b0000, s1, s0};
  reg y_lut;
  always_comb begin
    case (lut_addr)
      6'd1: y_lut = 1'b1;
      6'd2: y_lut = 1'b1;
      default: y_lut = 1'b0;
    endcase
  end
  assign class_vote = y_lut;
endmodule
"""
    clean_rows = [
        {"group_id": "burst_fam_a", "split": "train", "f0_env": 90, "f1_margin": -40, "label": 1},
        {"group_id": "burst_fam_b", "split": "val", "f0_env": 180, "f1_margin": 10, "label": 0},
        {"group_id": "burst_fam_c", "split": "holdout", "f0_env": 110, "f1_margin": -10, "label": 1},
    ]
    clean_res = evaluate_lut_compiler_gate(
        sv_text=clean_sv,
        dataset_rows=clean_rows,
        max_carry_adders=0,
    )

    bad_mul_res = evaluate_lut_compiler_gate(
        sv_text="module bad_m(input wire [7:0] a, b, output wire [15:0] y); assign y = a * b; endmodule\n"
    )
    bad_cmp_res = evaluate_lut_compiler_gate(
        sv_text="module bad_c(input wire signed [13:0] feat, output wire y); assign y = (feat <= 14'd50); endmodule\n"
    )
    bad_latch_res = evaluate_lut_compiler_gate(
        sv_text=(
            "module bad_l(input wire [1:0] sel, output reg y);\n"
            "  always_comb begin\n"
            "    case (sel)\n"
            "      2'd0: y = 1'b0;\n"
            "      2'd1: y = 1'b1;\n"
            "    endcase\n"
            "  end\n"
            "endmodule\n"
        )
    )
    bad_leak_res = evaluate_lut_compiler_gate(
        dataset_rows=[
            {"group_id": "shared_ep_01", "split": "train", "label": 0},
            {"group_id": "shared_ep_01", "split": "holdout", "label": 0},
        ]
    )

    checks_ok = (
        clean_res["passed"]
        and any(v.startswith("MULTIPLIER_OR_DIVIDER_IN_RTL") for v in bad_mul_res["violations"])
        and any(v.startswith("UNSIGNED_LITERAL_ON_SIGNED_COMPARATOR") for v in bad_cmp_res["violations"])
        and any(v.startswith("INFERRED_LATCH_OR_UNMAPPED_CELL") for v in bad_latch_res["violations"])
        and any(v.startswith("GROUP_SPLIT_LEAKAGE") for v in bad_leak_res["violations"])
    )
    return {
        "passed": checks_ok,
        "clean_core_passed": clean_res["passed"],
        "clean_regime": clean_res["regime"],
        "multiplier_trap_caught": not bad_mul_res["passed"],
        "unsigned_comparator_trap_caught": not bad_cmp_res["passed"],
        "inferred_latch_trap_caught": not bad_latch_res["passed"],
        "group_leakage_trap_caught": not bad_leak_res["passed"],
    }


class _JsonArgumentParser(argparse.ArgumentParser):
    """Fail-closed ArgumentParser emitting structured exit-2 JSON on stdout for CLI errors."""

    def error(self, message: str) -> NoReturn:
        err_payload = {
            "passed": False,
            "regime": "BIT_EXACT_PARITY_DRIFT",
            "violations": [f"CLI_USAGE_ERROR:{message}"],
            "prescriptions": [
                "Pass valid CLI flags (--sv <core.sv>, --dataset <rows.jsonl>, or --demo). Run with --help for usage."
            ],
        }
        print(json.dumps(err_payload, indent=2, sort_keys=True, allow_nan=False))
        self.exit(status=2)


def build_parser() -> argparse.ArgumentParser:
    parser = _JsonArgumentParser(
        description="Standalone fail-closed gate for K=6 LUT-LogicNet SystemVerilog cores and feature splits (exits 2 on any violation)."
    )
    parser.add_argument("--sv", default=None, help="Path to SystemVerilog (.sv/.v) decision core")
    parser.add_argument("--top", default="", help="Optional top module name for --verify-yosys")
    parser.add_argument("--dataset", default=None, help="Optional training/evaluation JSONL or JSON dataset")
    parser.add_argument("--group-key", default="group_id", help="Group split key in --dataset (default: group_id)")
    parser.add_argument(
        "--max-carry-adders",
        type=int,
        default=None,
        help="Optional upper bound on carry-ripple `+`/`-` operators (use 0 for pure LUT fabrics)",
    )
    parser.add_argument(
        "--verify-yosys",
        action="store_true",
        help="Run Yosys `proc; stat -json` to assert 0 inferred `$dlatch` latches and 0 DSP cells",
    )
    parser.add_argument("--out", default=None, help="Optional output path for JSON gate report")
    parser.add_argument("--demo", action="store_true", help="Run built-in positive and negative self-tests")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.demo:
        if args.sv is not None or args.dataset is not None:
            parser.error("--demo cannot be combined with audit inputs")
        demo_summary = run_demo()
        print(json.dumps(demo_summary, indent=2, sort_keys=True, allow_nan=False))
        return 0 if demo_summary["passed"] else 2

    if args.sv is None and args.dataset is None:
        parser.error("provide at least one of --sv, --dataset, or --demo")

    pre_violations: list[str] = []
    pre_prescriptions: list[str] = []
    sv_path: Path | None = None
    sv_text: str | None = None
    if args.sv is not None:
        if not str(args.sv).strip():
            pre_violations.append("SV_FILE_NOT_FOUND:empty_sv_path")
            pre_prescriptions.append("Provide a non-empty readable SystemVerilog file path to --sv.")
        else:
            sv_path = Path(args.sv).resolve()
            if not sv_path.is_file():
                pre_violations.append(f"SV_FILE_NOT_FOUND:{sv_path}")
                pre_prescriptions.append("Provide an existing readable SystemVerilog file path to --sv.")
            else:
                try:
                    sv_text = sv_path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError) as exc:
                    pre_violations.append(f"SV_FILE_UNREADABLE:{exc}")
                    pre_prescriptions.append("Provide a valid UTF-8 SystemVerilog source file to --sv.")

    dataset_rows: list[dict[str, Any]] | None = None
    if args.dataset is not None:
        if not str(args.dataset).strip():
            pre_violations.append("GROUP_SPLIT_LEAKAGE:empty_dataset_path")
            pre_prescriptions.append("Provide a non-empty JSONL/JSON dataset file path to --dataset.")
        else:
            ds_path = Path(args.dataset).resolve()
            if not ds_path.is_file():
                pre_violations.append(f"GROUP_SPLIT_LEAKAGE:dataset_not_found:{ds_path}")
                pre_prescriptions.append("Provide an existing JSONL/JSON dataset file path to --dataset.")
            else:
                try:
                    dataset_rows = load_dataset_rows(ds_path)
                except (ValueError, RecursionError, OSError, UnicodeDecodeError) as exc:
                    pre_violations.append(f"GROUP_SPLIT_LEAKAGE:malformed_dataset:{exc}")
                    pre_prescriptions.append("Fix malformed JSON or non-finite NaN/Infinity tokens in --dataset.")

    try:
        res = evaluate_lut_compiler_gate(
            sv_text=sv_text,
            sv_path=sv_path if sv_text is not None else None,
            dataset_rows=dataset_rows,
            group_key=args.group_key,
            max_carry_adders=args.max_carry_adders,
            verify_yosys=bool(args.verify_yosys),
            top_module=args.top.strip() or None,
        )
    except (ValueError, TypeError, KeyError, OverflowError, RuntimeError, RecursionError, OSError) as exc:
        fast_mul = False
        if sv_text is not None:
            try:
                stripped_f = re.sub(r"@\s*\(\s*\*\s*\)|@\s*\*", " ", strip_sv_non_code(sv_text))
                fast_mul = bool(
                    re.search(
                        r"[*/%]|(?<![\w$])\$_?(?:mul|div|mod|pow|macc)\w*|\b(?:SB_MAC16|DSP48[A-Z0-9_]*|MULT18X18[A-Z0-9_]*)\b",
                        stripped_f,
                        flags=re.I,
                    )
                )
            except (ValueError, TypeError, RecursionError):
                fast_mul = False
        err_v = [*pre_violations]
        if fast_mul:
            err_v.insert(0, "MULTIPLIER_OR_DIVIDER_IN_RTL:operator_detected")
        err_v.append(f"LUT_GATE_EVALUATION_FAILED:{exc}")
        err_res = {
            "passed": False,
            "regime": "DSP_MULTIPLIER_TRAP" if fast_mul else "BIT_EXACT_PARITY_DRIFT",
            "violations": err_v,
            "prescriptions": [*pre_prescriptions, "Inspect --sv, --dataset, and --top arguments for malformed inputs."],
        }
        print(json.dumps(err_res, indent=2, sort_keys=True, allow_nan=False))
        return 2

    if pre_violations:
        merged_v = list(dict.fromkeys([*res["violations"], *pre_violations]))
        merged_p = list(dict.fromkeys([*res["prescriptions"], *pre_prescriptions]))
        res["violations"] = merged_v
        res["prescriptions"] = merged_p
        res["passed"] = False
        if any(v.startswith("MULTIPLIER_OR_DIVIDER_IN_RTL") for v in merged_v):
            res["regime"] = "DSP_MULTIPLIER_TRAP"
        elif any(
            v.startswith("UNSIGNED_LITERAL_ON_SIGNED_COMPARATOR")
            or v.startswith("GROUP_SPLIT_LEAKAGE")
            or v.startswith("SV_FILE_")
            for v in merged_v
        ):
            res["regime"] = "BIT_EXACT_PARITY_DRIFT"
        elif any(v.startswith("INFERRED_LATCH_OR_UNMAPPED_CELL") for v in merged_v):
            res["regime"] = "PHYSICAL_DRC_LVS_VIOLATION"
        elif any(v.startswith("CARRY_CHAIN_BLOAT") for v in merged_v):
            res["regime"] = "CARRY_CHAIN_BLOAT"
        else:
            res["regime"] = "BIT_EXACT_PARITY_DRIFT"
    if args.out is not None:
        if not str(args.out).strip():
            keep_p1 = res.get("regime") == "DSP_MULTIPLIER_TRAP"
            err_res = {
                "passed": False,
                "regime": "DSP_MULTIPLIER_TRAP" if keep_p1 else "BIT_EXACT_PARITY_DRIFT",
                "violations": [*res.get("violations", ()), "CLI_OUTPUT_WRITE_FAILED:empty_out_path"],
                "prescriptions": [*res.get("prescriptions", ()), "Pass a non-empty writable file path to --out."],
            }
            print(json.dumps(err_res, indent=2, sort_keys=True, allow_nan=False))
            return 2
        try:
            out_p = Path(args.out).resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        except OSError as exc:
            keep_p1 = res.get("regime") == "DSP_MULTIPLIER_TRAP"
            err_res = {
                "passed": False,
                "regime": "DSP_MULTIPLIER_TRAP" if keep_p1 else "BIT_EXACT_PARITY_DRIFT",
                "violations": [*res.get("violations", ()), f"CLI_OUTPUT_WRITE_FAILED:{exc}"],
                "prescriptions": [*res.get("prescriptions", ()), "Pass a writable file path to --out."],
            }
            print(json.dumps(err_res, indent=2, sort_keys=True, allow_nan=False))
            return 2
    print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
    return 0 if res["passed"] else 2


if __name__ == "__main__":
    _cli_parser = build_parser()
    _rc = main()
    _cli_parser.exit(status=_rc)
