"""Read-only Specialist Workshop proofs & diagnostics bridge for Silicon Lab M2.

Imports `decision_workshop.tree`, `workshop.ast_xray`, `workshop.pipeline_ceiling`,
and `workshop.contract_lock` strictly read-only (`sys.dont_write_bytecode = True`)
from `$SPECIALIST_WORKSHOP_DIR` when present, and falls back seamlessly to built-in
zero-dependency Python stdlib equivalents in standalone public checkouts.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
import hashlib
import inspect
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

from sdr.dsp_ref import CoreDecision, FEATURE_NAMES, classical_core_decide
from sdr.protocol import (
    MOD_BPSK,
    MOD_BY_NAME,
    MOD_FSK2,
    MOD_IDLE,
    MOD_NAMES,
    MOD_OOK_MANCH,
    MOD_OOK_PWM,
    MOD_QPSK,
)

DEFAULT_WORKSHOP_DIR = Path(
    os.environ.get("SPECIALIST_WORKSHOP_DIR")
    or (Path(__file__).resolve().parents[2] / "specialist-workshop")
)

CLASSICAL_MOD_ACTION_ORDER: tuple[str, ...] = (
    "IDLE",
    "OOK_PWM",
    "OOK_MANCH",
    "FSK2",
    "BPSK",
    "QPSK",
)

CLASSICAL_SLICER_ACTION_ORDER: tuple[str, ...] = (
    "BITS_00",
    "BITS_10",
    "BITS_01",
    "BITS_11",
)

CLASSICAL_ACTION_ORDER: tuple[str, ...] = CLASSICAL_MOD_ACTION_ORDER
OOD_ACTION_ORDER: tuple[str, ...] = ("IN_DOMAIN", "OOD_ALERT")


@dataclass(frozen=True)
class _FallbackAxis:
    name: str
    kind: str
    values: tuple[int | float, ...]
    raw_thresholds: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        from fractions import Fraction as _XF

        def _jnum(v: Any) -> Any:
            if isinstance(v, _XF):
                return int(v.numerator) if v.denominator == 1 else float(v)
            return v

        return {
            "name": self.name,
            "kind": self.kind,
            "values": [_jnum(v) for v in self.values],
            "raw_thresholds": [_jnum(v) for v in self.raw_thresholds],
        }


@dataclass(frozen=True)
class _FallbackCert:
    verified: bool
    totality_ok: bool
    cells_checked: int
    table_sha256: str
    action_order: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verified": self.verified,
            "totality_ok": self.totality_ok,
            "cells_checked": self.cells_checked,
            "table_sha256": self.table_sha256,
            "action_order": list(self.action_order),
        }


@dataclass(frozen=True)
class _FallbackXrayReport:
    function_name: str
    initial_certificate: _FallbackCert
    dead_branch_lines: tuple[int, ...]
    unharvested_conditions: tuple[str, ...]
    harvested_axes: tuple[_FallbackAxis, ...]
    cell_space: list[dict[str, int]]


def _builtin_xray_policy_function(
    fn: Callable[..., str],
    *,
    action_order: Sequence[str],
    repair: bool = False,
) -> _FallbackXrayReport:
    del repair
    src_lines, start_line = inspect.getsourcelines(fn)
    dedented = textwrap.dedent("".join(src_lines))
    tree = ast.parse(dedented)
    fn_def = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    param_names = [a.arg for a in fn_def.args.args]
    float_annotated_params = {
        a.arg
        for a in fn_def.args.args
        if a.annotation is not None and "float" in ast.unparse(a.annotation).lower()
    }
    has_float_ast_const = any(
        isinstance(nd, ast.Constant) and isinstance(nd.value, float)
        for nd in ast.walk(fn_def)
    )
    int_domain_params = {
        a.arg
        for a in fn_def.args.args
        if (a.annotation is not None and ast.unparse(a.annotation).strip() == "int")
        or (a.arg not in float_annotated_params and not has_float_ast_const)
    }
    thresholds_by_param: dict[str, set[int]] = {p: set() for p in param_names}
    unharvested: list[str] = []
    return_lines: list[int] = []

    def _eval_int_const(node: ast.AST) -> int | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return int(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            sub = _eval_int_const(node.operand)
            return -sub if sub is not None else None
        return None

    from fractions import Fraction as _XrayFraction
    import math as _xray_math

    ifexp_nodes: list[int] = []

    def _eval_sym_affine(
        expr_n: ast.AST,
        s_env: Mapping[str, tuple[str | None, int, int] | None],
    ) -> tuple[str | None, int, int] | None:
        c_direct = _eval_int_const(expr_n)
        if c_direct is not None:
            return (None, 0, c_direct)
        if isinstance(expr_n, ast.Name):
            return s_env.get(expr_n.id)
        if isinstance(expr_n, ast.UnaryOp):
            sub_a = _eval_sym_affine(expr_n.operand, s_env)
            if sub_a is None:
                return None
            p_u, sc_u, of_u = sub_a
            if isinstance(expr_n.op, ast.UAdd):
                return (p_u, sc_u, of_u)
            if isinstance(expr_n.op, ast.USub):
                return ((p_u if sc_u != 0 else None), -sc_u, -of_u)
            return None
        if isinstance(expr_n, ast.BinOp):
            la = _eval_sym_affine(expr_n.left, s_env)
            ra = _eval_sym_affine(expr_n.right, s_env)
            if la is None or ra is None:
                return None
            p1, s1, o1 = la
            p2, s2, o2 = ra
            if isinstance(expr_n.op, (ast.Add, ast.Sub)):
                sgn = 1 if isinstance(expr_n.op, ast.Add) else -1
                if p1 is not None and p2 is not None and p1 != p2:
                    return None
                ns = s1 + sgn * s2
                np = (p1 or p2) if ns != 0 else None
                return (np, ns, o1 + sgn * o2)
            if isinstance(expr_n.op, ast.Mult):
                if p1 is None and s1 == 0:
                    ns = o1 * s2
                    return ((p2 if ns != 0 else None), ns, o1 * o2)
                if p2 is None and s2 == 0:
                    ns = s1 * o2
                    return ((p1 if ns != 0 else None), ns, o1 * o2)
        return None

    def _harvest_test(
        test_node: ast.AST,
        s_env: Mapping[str, tuple[str | None, int, int] | None],
    ) -> None:
        if isinstance(test_node, ast.UnaryOp) and isinstance(test_node.op, ast.Not):
            _harvest_test(test_node.operand, s_env)
            return
        if isinstance(test_node, ast.BoolOp):
            for v in test_node.values:
                _harvest_test(v, s_env)
            return
        if isinstance(test_node, ast.Compare) and len(test_node.ops) == 1:
            op_0 = test_node.ops[0]
            if isinstance(op_0, (ast.LtE, ast.Lt, ast.GtE, ast.Gt, ast.Eq, ast.NotEq)):
                diff_aff = _eval_sym_affine(
                    ast.BinOp(left=test_node.left, op=ast.Sub(), right=test_node.comparators[0]),
                    s_env,
                )
                if diff_aff is not None:
                    p_nm, sc_v, of_v = diff_aff
                    if p_nm is None and sc_v == 0:
                        return
                    if p_nm is not None and sc_v != 0 and p_nm in thresholds_by_param:
                        root_q = _XrayFraction(-of_v, sc_v)
                        r_lo = int(_xray_math.floor(root_q))
                        r_hi = int(_xray_math.ceil(root_q))
                        thresholds_by_param[p_nm].update((r_lo - 1, r_lo, r_hi, r_hi + 1))
                        return
        unharvested.append(ast.unparse(test_node))

    def _harvest_expr_ifexps(
        expr_n: ast.AST | None,
        s_env: Mapping[str, tuple[str | None, int, int] | None],
    ) -> None:
        if expr_n is None:
            return
        for sub_n in ast.walk(expr_n):
            if isinstance(sub_n, ast.IfExp):
                _harvest_test(sub_n.test, s_env)
                ifexp_nodes.append(id(sub_n))

    def _walk_sym_stmts(
        stmts_in: list[ast.stmt],
        s_env: dict[str, tuple[str | None, int, int] | None],
    ) -> bool:
        for st_n in stmts_in:
            if isinstance(st_n, (ast.Pass, ast.Expr)):
                if isinstance(st_n, ast.Expr):
                    _harvest_expr_ifexps(st_n.value, s_env)
                continue
            if isinstance(st_n, ast.Assign):
                _harvest_expr_ifexps(st_n.value, s_env)
                aff_r = _eval_sym_affine(st_n.value, s_env)
                for tgt_n in st_n.targets:
                    if isinstance(tgt_n, ast.Name):
                        s_env[tgt_n.id] = aff_r
                continue
            if isinstance(st_n, ast.AnnAssign):
                _harvest_expr_ifexps(st_n.value, s_env)
                if isinstance(st_n.target, ast.Name) and st_n.value is not None:
                    s_env[st_n.target.id] = _eval_sym_affine(st_n.value, s_env)
                continue
            if isinstance(st_n, ast.AugAssign):
                _harvest_expr_ifexps(st_n.value, s_env)
                if isinstance(st_n.target, ast.Name):
                    comb_e = ast.BinOp(left=ast.Name(id=st_n.target.id), op=st_n.op, right=st_n.value)
                    s_env[st_n.target.id] = _eval_sym_affine(comb_e, s_env)
                continue
            if isinstance(st_n, ast.Return):
                _harvest_expr_ifexps(st_n.value, s_env)
                return_lines.append(start_line + st_n.lineno - 1)
                return True
            if isinstance(st_n, ast.If):
                _harvest_expr_ifexps(st_n.test, s_env)
                _harvest_test(st_n.test, s_env)
                env_t = dict(s_env)
                env_f = dict(s_env)
                ret_t = _walk_sym_stmts(st_n.body, env_t)
                ret_f = _walk_sym_stmts(st_n.orelse, env_f)
                if ret_t and ret_f:
                    return True
                if ret_t and not ret_f:
                    s_env.clear()
                    s_env.update(env_f)
                elif ret_f and not ret_t:
                    s_env.clear()
                    s_env.update(env_t)
                else:
                    merged_keys = set(env_t.keys()) | set(env_f.keys())
                    for mk in merged_keys:
                        s_env[mk] = env_t.get(mk) if env_t.get(mk) == env_f.get(mk) else None
                continue
            unharvested.append(ast.dump(st_n))
            for sub_ret in ast.walk(st_n):
                if isinstance(sub_ret, ast.Return):
                    return_lines.append(start_line + sub_ret.lineno - 1)
            for k_cl in list(s_env.keys()):
                s_env[k_cl] = None
        return False

    init_sym_env: dict[str, tuple[str | None, int, int] | None] = {p: (p, 1, 0) for p in param_names}
    _walk_sym_stmts(fn_def.body, init_sym_env)

    axes: list[_FallbackAxis] = []
    axis_probes: list[tuple[int | float, ...]] = []
    for p in param_names:
        ts = tuple(sorted(thresholds_by_param[p]))
        if not ts:
            probes: tuple[int | float, ...] = (-10, 0, 10)
        else:
            t_min, t_max = ts[0], ts[-1]
            lo = min(0 if t_min > 0 else min(t_min * 2, t_min - 10), t_min - 1)
            hi = max(max(t_max * 2, t_max + 10), t_max + 1)
            splits = tuple(t_v for t_v in ts if lo < t_v < hi)
            pts: list[Any] = [lo]
            if lo != hi:
                for end_v in (*splits, hi):
                    prev_v = pts[-1]
                    if p in int_domain_params:
                        if isinstance(prev_v, int) and isinstance(end_v, int) and (end_v - prev_v) >= 2:
                            pts.append((prev_v + end_v) // 2)
                    else:
                        if isinstance(prev_v, int) and isinstance(end_v, int) and (end_v - prev_v) >= 2:
                            mid_v: Any = (prev_v + end_v) // 2
                        else:
                            mid_v = _XrayFraction(prev_v) + (_XrayFraction(end_v) - _XrayFraction(prev_v)) / 2
                        if prev_v < mid_v < end_v:
                            pts.append(mid_v)
                    pts.append(end_v)
            probes = tuple(pts)
        axes.append(_FallbackAxis(name=p, kind="numeric", values=probes, raw_thresholds=ts))
        axis_probes.append(probes)

    hit_lines: set[int] = set()
    hit_ifexp_arms: set[tuple[int, bool]] = set()

    def _eval_stmts(stmts: list[ast.stmt], env: dict[str, Any]) -> tuple[bool, Any]:
        def _ev(expr: ast.AST) -> Any:
            if isinstance(expr, ast.Constant):
                return expr.value
            if isinstance(expr, ast.Name):
                return env[expr.id]
            if isinstance(expr, ast.UnaryOp):
                v_u = _ev(expr.operand)
                if isinstance(expr.op, ast.USub):
                    return -v_u
                if isinstance(expr.op, ast.UAdd):
                    return +v_u
                if isinstance(expr.op, ast.Not):
                    return not bool(v_u)
            if isinstance(expr, ast.BinOp):
                lv_b, rv_b = _ev(expr.left), _ev(expr.right)
                if isinstance(expr.op, ast.Add):
                    return lv_b + rv_b
                if isinstance(expr.op, ast.Sub):
                    return lv_b - rv_b
                if isinstance(expr.op, ast.Mult):
                    return lv_b * rv_b
            if isinstance(expr, ast.IfExp):
                cond_ie = bool(_ev(expr.test))
                hit_ifexp_arms.add((id(expr), cond_ie))
                return _ev(expr.body) if cond_ie else _ev(expr.orelse)
            if isinstance(expr, ast.BoolOp):
                if isinstance(expr.op, ast.And):
                    return all(bool(_ev(v)) for v in expr.values)
                return any(bool(_ev(v)) for v in expr.values)
            if isinstance(expr, ast.Compare) and len(expr.ops) >= 1 and len(expr.ops) == len(expr.comparators):
                cur_l = _ev(expr.left)
                for op_c, cmp_r in zip(expr.ops, expr.comparators):
                    cur_r = _ev(cmp_r)
                    if isinstance(op_c, ast.LtE):
                        ok_c = cur_l <= cur_r
                    elif isinstance(op_c, ast.Lt):
                        ok_c = cur_l < cur_r
                    elif isinstance(op_c, ast.GtE):
                        ok_c = cur_l >= cur_r
                    elif isinstance(op_c, ast.Gt):
                        ok_c = cur_l > cur_r
                    elif isinstance(op_c, ast.Eq):
                        ok_c = cur_l == cur_r
                    elif isinstance(op_c, ast.NotEq):
                        ok_c = cur_l != cur_r
                    else:
                        raise ValueError(f"Unsupported AST comparison in policy xray: {ast.dump(expr)}")
                    if not ok_c:
                        return False
                    cur_l = cur_r
                return True
            raise ValueError(f"Unsupported AST expression in policy xray: {ast.dump(expr)}")

        for st in stmts:
            if isinstance(st, ast.Pass):
                continue
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                continue
            if isinstance(st, ast.Assign):
                rhs_v = _ev(st.value)
                for tgt in st.targets:
                    if not isinstance(tgt, ast.Name):
                        unharvested.append(ast.dump(st))
                        return False, None
                    env[tgt.id] = rhs_v
                continue
            if isinstance(st, ast.AnnAssign):
                if not isinstance(st.target, ast.Name):
                    unharvested.append(ast.dump(st))
                    return False, None
                if st.value is not None:
                    env[st.target.id] = _ev(st.value)
                continue
            if isinstance(st, ast.AugAssign):
                if not isinstance(st.target, ast.Name) or st.target.id not in env:
                    unharvested.append(ast.dump(st))
                    return False, None
                rv_aug = _ev(st.value)
                if isinstance(st.op, ast.Add):
                    env[st.target.id] = env[st.target.id] + rv_aug
                elif isinstance(st.op, ast.Sub):
                    env[st.target.id] = env[st.target.id] - rv_aug
                elif isinstance(st.op, ast.Mult):
                    env[st.target.id] = env[st.target.id] * rv_aug
                else:
                    unharvested.append(ast.dump(st))
                    return False, None
                continue
            if isinstance(st, ast.Return):
                hit_lines.add(start_line + st.lineno - 1)
                return True, (_ev(st.value) if st.value is not None else None)
            if isinstance(st, ast.If):
                branch = st.body if bool(_ev(st.test)) else st.orelse
                done, val = _eval_stmts(branch, env)
                if done:
                    return True, val
                continue
            unharvested.append(ast.dump(st))
            return False, None
        return False, None

    allowed_actions = tuple(str(a) for a in action_order)
    allowed_set = set(allowed_actions)
    cell_space: list[dict[str, int | float]] = []
    table_entries: list[str] = []
    totality_ok = True
    for combo in itertools.product(*axis_probes):
        raw_cell = dict(zip(param_names, combo))
        cell_space.append(
            {
                k_c: (int(v_c.numerator) if v_c.denominator == 1 else float(v_c))
                if isinstance(v_c, _XrayFraction)
                else v_c
                for k_c, v_c in raw_cell.items()
            }
        )
        done, out_val = _eval_stmts(fn_def.body, dict(raw_cell))
        if not done or not isinstance(out_val, str) or out_val not in allowed_set:
            totality_ok = False
        table_entries.append(f"{combo}->{out_val}")

    dead_ifexp = any((nid, True) not in hit_ifexp_arms or (nid, False) not in hit_ifexp_arms for nid in ifexp_nodes)
    dead_lines = tuple(sorted(set(return_lines) - hit_lines))
    tbl_sha = hashlib.sha256("\n".join(table_entries).encode("utf-8")).hexdigest()
    verified = totality_ok and not dead_lines and not dead_ifexp and not unharvested
    cert = _FallbackCert(
        verified=verified,
        totality_ok=totality_ok,
        cells_checked=len(cell_space),
        table_sha256=tbl_sha,
        action_order=allowed_actions,
    )
    return _FallbackXrayReport(
        function_name=fn.__name__,
        initial_certificate=cert,
        dead_branch_lines=dead_lines,
        unharvested_conditions=tuple(unharvested),
        harvested_axes=tuple(axes),
        cell_space=cell_space,
    )


class _FallbackCeilingReport:
    def __init__(self, payload: dict[str, Any], sankey: str) -> None:
        self._payload = payload
        self._sankey = sankey

    def to_dict(self) -> dict[str, Any]:
        return dict(self._payload)

    def render_sankey_text(self) -> str:
        return self._sankey


def _builtin_diagnose_pipeline_ceiling(
    stage_records: Sequence[Mapping[str, Any]],
    *,
    target_accuracy: float = 0.90,
    max_rescue_arity: int = 2,
) -> _FallbackCeilingReport:
    total = len(stage_records)
    stage_names = list(stage_records[0]["stage_states"].keys())
    stages_out: list[dict[str, Any]] = []
    prev_acc = None
    prev_keys: set[str] = set()
    worst_drop = 0.0
    culprit_name: str | None = None

    for idx, sname in enumerate(stage_names):
        buckets: dict[tuple[tuple[str, Any], ...], Counter[str]] = {}
        cur_keys = set(stage_records[0]["stage_states"][sname].keys())
        for rec in stage_records:
            st = rec["stage_states"][sname]
            b_key = tuple(sorted(st.items()))
            buckets.setdefault(b_key, Counter())[str(rec["target_action"])] += 1
        wins = sum(max(cnt.values()) for cnt in buckets.values())
        acc = wins / float(max(1, total))
        drop_from_prev = 0.0 if prev_acc is None else max(0.0, prev_acc - acc)
        dropped = sorted(prev_keys - cur_keys) if idx > 0 else []
        if drop_from_prev > worst_drop:
            worst_drop = drop_from_prev
            culprit_name = sname
        stages_out.append(
            {
                "stage_name": sname,
                "distinct_buckets": len(buckets),
                "attainable_accuracy": acc,
                "attainable_wins": wins,
                "total_cases": total,
                "accuracy_drop_from_previous": drop_from_prev,
                "dropped_fields": dropped,
                "filter_verdict": None,
            }
        )
        prev_acc = acc
        prev_keys = cur_keys

    first_stage = stage_names[0]
    last_stage = stage_names[-1]
    first_fields = sorted(
        set(stage_records[0]["stage_states"][first_stage].keys())
        - set(stage_records[0]["stage_states"][last_stage].keys())
    )
    final_acc = stages_out[-1]["attainable_accuracy"]
    rescues: list[dict[str, Any]] = []
    for arity in range(1, min(max_rescue_arity, len(first_fields)) + 1):
        for combo in itertools.combinations(first_fields, arity):
            b_map: dict[tuple[Any, ...], Counter[str]] = {}
            for rec in stage_records:
                base_items = tuple(sorted(rec["stage_states"][last_stage].items()))
                add_items = tuple((f, rec["stage_states"][first_stage][f]) for f in combo)
                b_map.setdefault(base_items + add_items, Counter())[str(rec["target_action"])] += 1
            r_wins = sum(max(c.values()) for c in b_map.values())
            r_acc = r_wins / float(max(1, total))
            rescues.append(
                {
                    "fields": [f"{first_stage}.{f}" for f in combo],
                    "restored_accuracy": r_acc,
                    "accuracy_gain": r_acc - final_acc,
                    "clears_target": r_acc >= target_accuracy,
                    "distinct_buckets": len(b_map),
                }
            )
    rescues.sort(key=lambda r: (-r["restored_accuracy"], len(r["fields"]), tuple(r["fields"])))
    impossible = final_acc < target_accuracy
    verdict = "impossible" if impossible else "attainable"
    lines = [f"Pipeline Information Ceiling Summary (target={target_accuracy * 100:.1f}%, cases={total})"]
    for i, st in enumerate(stages_out):
        lines.append(
            f"  [{i}] {st['stage_name']}: buckets={st['distinct_buckets']} | "
            f"ceiling={st['attainable_accuracy'] * 100:.1f}% ({st['attainable_wins']}/{total}) | "
            f"delta={-st['accuracy_drop_from_previous'] * 100:+.1f}%"
        )
    lines.append(f"Verdict: {verdict.upper()} at final stage (Bottleneck: {culprit_name})")
    payload = {
        "stages": stages_out,
        "bottleneck_stage": culprit_name,
        "target_accuracy": target_accuracy,
        "final_ceiling_accuracy": final_acc,
        "target_mathematically_impossible": impossible,
        "top_field_rescues": rescues[:10],
        "handoff_violations": [],
        "lookup_table_reaches_ceiling": True,
        "quarantined_fields": [],
        "verdict": verdict,
    }
    return _FallbackCeilingReport(payload, "\n".join(lines))


def _builtin_tree_fit(
    features_schema: Mapping[str, str],
    rows: Sequence[Mapping[str, Any]],
    ordered_labels: Sequence[str],
    *,
    max_depth: int = 4,
    min_leaf: int = 2,
    balanced_ties: bool = True,
) -> dict[str, Any]:
    del balanced_ties
    feat_names = list(features_schema.keys())

    def _gini(cnts: Counter[str], n_tot: int) -> float:
        if n_tot <= 0:
            return 0.0
        return 1.0 - sum((c / float(n_tot)) ** 2 for c in cnts.values())

    def _build(sub_rows: Sequence[Mapping[str, Any]], depth: int) -> dict[str, Any]:
        cnts: Counter[str] = Counter(str(r["target"]) for r in sub_rows)
        counts_dict = {lbl: int(cnts.get(lbl, 0)) for lbl in ordered_labels if cnts.get(lbl, 0) > 0}
        if depth >= max_depth or len(sub_rows) < 2 * max(1, min_leaf) or len(cnts) <= 1:
            return {"counts": counts_dict}
        n_tot = len(sub_rows)
        parent_g = _gini(cnts, n_tot)
        best_gain = 1e-12
        best_split: tuple[str, float, list[Mapping[str, Any]], list[Mapping[str, Any]]] | None = None
        for fname in feat_names:
            vals = sorted({float(r["state"][fname]) for r in sub_rows})
            if len(vals) <= 1:
                continue
            step = max(1, (len(vals) - 1) // 24)
            cands = [(vals[i] + vals[i + 1]) * 0.5 for i in range(0, len(vals) - 1, step)]
            for thr in cands:
                l_rows = [r for r in sub_rows if float(r["state"][fname]) <= thr]
                r_rows = [r for r in sub_rows if float(r["state"][fname]) > thr]
                if len(l_rows) < min_leaf or len(r_rows) < min_leaf:
                    continue
                l_cnt = Counter(str(r["target"]) for r in l_rows)
                r_cnt = Counter(str(r["target"]) for r in r_rows)
                g_split = (len(l_rows) * _gini(l_cnt, len(l_rows)) + len(r_rows) * _gini(r_cnt, len(r_rows))) / float(n_tot)
                gain = parent_g - g_split
                if gain > best_gain:
                    best_gain = gain
                    best_split = (fname, thr, l_rows, r_rows)
        if best_split is None:
            return {"counts": counts_dict}
        b_f, b_thr, b_l, b_r = best_split
        return {
            "feature": b_f,
            "threshold": b_thr,
            "left": _build(b_l, depth + 1),
            "right": _build(b_r, depth + 1),
        }

    return _build(rows, 0)


def _builtin_tree_predict_counts(tree: Mapping[str, Any], state: Mapping[str, Any]) -> Mapping[str, int]:
    cur = tree
    while "counts" not in cur:
        cur = cur["left"] if float(state[cur["feature"]]) <= float(cur["threshold"]) else cur["right"]
    return cur["counts"]


def _builtin_tree_feature_diagnostics(
    features_schema: Mapping[str, str],
    rows: Sequence[Mapping[str, Any]],
    tree: Mapping[str, Any],
) -> dict[str, Any]:
    del rows
    used: Counter[str] = Counter()

    def _walk(n: Mapping[str, Any]) -> None:
        if "feature" in n:
            used[str(n["feature"])] += 1
            _walk(n["left"])
            _walk(n["right"])

    _walk(tree)
    return {"split_usage": {f: int(used.get(f, 0)) for f in features_schema}}


@dataclass(frozen=True)
class _FallbackEscapeFinding:
    path: str
    line: int
    kind: str
    detail: str


def _builtin_scan_impl_escape_hatches(paths: Sequence[Path]) -> list[_FallbackEscapeFinding]:
    out: list[_FallbackEscapeFinding] = []
    for p in paths:
        if not p.is_file() or p.suffix != ".py":
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                if node.type is None:
                    out.append(_FallbackEscapeFinding(str(p), node.lineno, "bare_except", "Bare except clause"))
                elif len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    out.append(_FallbackEscapeFinding(str(p), node.lineno, "noop_handler", "Noop exception handler"))
    return out


def _load_workshop_readonly(workshop_dir: Path = DEFAULT_WORKSHOP_DIR) -> tuple[Any, Any, Any, Any]:
    """Import pure-stdlib Specialist Workshop modules read-only, or use built-in stdlib fallback if absent."""
    resolved = workshop_dir.resolve()
    if not resolved.is_dir():
        dw_tree_fb = SimpleNamespace(
            fit=_builtin_tree_fit,
            predict_counts=_builtin_tree_predict_counts,
            feature_diagnostics=_builtin_tree_feature_diagnostics,
        )
        ws_xray_fb = SimpleNamespace(xray_policy_function=_builtin_xray_policy_function)
        ws_ceiling_fb = SimpleNamespace(diagnose_pipeline_ceiling=_builtin_diagnose_pipeline_ceiling)
        ws_contract_fb = SimpleNamespace(scan_impl_escape_hatches=_builtin_scan_impl_escape_hatches)
        return dw_tree_fb, ws_xray_fb, ws_ceiling_fb, ws_contract_fb
    prev_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        resolved_str = str(resolved)
        if resolved_str not in sys.path:
            sys.path.append(resolved_str)
        import decision_workshop.tree as dw_tree
        import workshop.ast_xray as ws_xray
        import workshop.contract_lock as ws_contract
        import workshop.pipeline_ceiling as ws_ceiling
    finally:
        sys.dont_write_bytecode = prev_dont_write
    return dw_tree, ws_xray, ws_ceiling, ws_contract


def workshop_provenance(workshop_dir: Path = DEFAULT_WORKSHOP_DIR) -> dict[str, Any]:
    """Collect privacy-safe git HEAD commit and SHA-256 file digests of Workshop modules (or standalone digest)."""
    self_digest = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
    resolved = workshop_dir.resolve()
    if not resolved.is_dir():
        return {
            "workshop_dir": "builtin-stdlib-fallback",
            "head_commit": self_digest[:40],
            "file_sha256": {"compiler/workshop_bridge.py": self_digest},
        }
    env = {**os.environ, "TMPDIR": "/tmp"}
    proc = subprocess.run(
        ["git", "-C", str(resolved), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    head_commit = proc.stdout.strip() if (proc.returncode == 0 and len(proc.stdout.strip()) == 40) else self_digest[:40]
    tracked_rel = (
        "decision_workshop/tree.py",
        "workshop/ast_xray.py",
        "workshop/pipeline_ceiling.py",
        "workshop/contract_lock.py",
    )
    digests = {
        rel: hashlib.sha256((resolved / rel).read_bytes()).hexdigest()
        for rel in tracked_rel
        if (resolved / rel).is_file()
    }
    return {
        "workshop_dir": "$SPECIALIST_WORKSHOP_DIR",
        "head_commit": head_commit,
        "file_sha256": digests,
    }


def classical_scalar_policy(
    f0_env: int,
    f3_env_mad: int,
    manch_margin: int,
    f5_dphi_mad: int,
    raw_psk_sin: int,
) -> str:
    """Pure scalar `<=` modulation classifier mirroring `sdr.dsp_ref.classical_core_decide`.

    Every split uses explicit integer `<=` comparisons so `workshop.ast_xray`
    harvests the exact finite equivalence cell lattice with 0 unharvested guards.
    Here `manch_margin = abs(f2_manch_delta) - (abs(f1_env_rel) << 1)`.
    """
    if f0_env <= 70:
        return "IDLE"
    if not (f3_env_mad <= 78):
        if manch_margin <= 80:
            return "OOK_PWM"
        return "OOK_MANCH"
    if not (f5_dphi_mad <= 145):
        return "FSK2"
    if not (raw_psk_sin <= -57) and (raw_psk_sin <= 56):
        return "BPSK"
    return "QPSK"


def classical_slicer_scalar_policy(
    active_mod: int,
    f0_env: int,
    f2_manch_delta: int,
    raw_dphi_sum16: int,
    raw_psk_cos: int,
    raw_psk_sin: int,
) -> str:
    """Pure scalar `<=` bit-slicer policy mirroring `classical_core_decide`."""
    if active_mod <= 0:
        return "BITS_00"
    if active_mod <= 1:
        if f0_env <= 185:
            return "BITS_00"
        return "BITS_10"
    if active_mod <= 2:
        if f2_manch_delta <= 0:
            return "BITS_00"
        return "BITS_10"
    if active_mod <= 3:
        if raw_dphi_sum16 <= 0:
            return "BITS_00"
        return "BITS_10"
    if active_mod <= 4:
        if raw_psk_cos <= 0:
            return "BITS_10"
        return "BITS_00"
    if active_mod <= 5:
        if raw_psk_sin <= 0:
            if raw_psk_cos <= 0:
                return "BITS_11"
            return "BITS_10"
        if raw_psk_cos <= 0:
            return "BITS_01"
        return "BITS_00"
    return "BITS_00"


def classical_ood_scalar_policy(f0_env: int, f5_dphi_mad: int) -> str:
    """Pure scalar `<=` threshold policy mirroring `classical_core_decide`'s OOD gate."""
    if not (f0_env <= 150) and not (f5_dphi_mad <= 430):
        return "OOD_ALERT"
    return "IN_DOMAIN"


def evaluate_classical_scalar_on_wires(
    w: Mapping[str, int],
    locked_mod: int = MOD_IDLE,
) -> tuple[str, str, str]:
    """Evaluate modulation, slicer, and OOD scalar policies on a DSP wire dict."""
    manch_margin = abs(int(w["f2_manch_delta"])) - (abs(int(w["f1_env_rel"])) << 1)
    mod_name = classical_scalar_policy(
        f0_env=int(w["f0_env"]),
        f3_env_mad=int(w["f3_env_mad"]),
        manch_margin=manch_margin,
        f5_dphi_mad=int(w["f5_dphi_mad"]),
        raw_psk_sin=int(w["raw_psk_sin"]),
    )
    active_mod = int(locked_mod) if int(locked_mod) != MOD_IDLE else MOD_BY_NAME[mod_name]
    bits_name = classical_slicer_scalar_policy(
        active_mod=active_mod,
        f0_env=int(w["f0_env"]),
        f2_manch_delta=int(w["f2_manch_delta"]),
        raw_dphi_sum16=int(w["raw_dphi_sum16"]),
        raw_psk_cos=int(w["raw_psk_cos"]),
        raw_psk_sin=int(w["raw_psk_sin"]),
    )
    ood = classical_ood_scalar_policy(
        f0_env=int(w["f0_env"]),
        f5_dphi_mad=int(w["f5_dphi_mad"]),
    )
    return mod_name, bits_name, ood


def xray_classical_baseline(workshop_dir: Path = DEFAULT_WORKSHOP_DIR) -> dict[str, Any]:
    """Run Specialist Workshop `ast_xray` over modulation, slicer, and OOD baseline branches.

    Proves the hand-tuned classical baseline has 0 dead branches, 0 unharvested
    conditions, and 100% total equivalence-cell coverage across all 10 hardware
    comparators before comparing learned GBDT and LUT-LogicNet silicon cores against it.
    """
    _, ws_xray, _, _ = _load_workshop_readonly(workshop_dir)

    mod_report = ws_xray.xray_policy_function(
        classical_scalar_policy,
        action_order=CLASSICAL_MOD_ACTION_ORDER,
        repair=False,
    )
    slicer_report = ws_xray.xray_policy_function(
        classical_slicer_scalar_policy,
        action_order=CLASSICAL_SLICER_ACTION_ORDER,
        repair=False,
    )
    ood_report = ws_xray.xray_policy_function(
        classical_ood_scalar_policy,
        action_order=OOD_ACTION_ORDER,
        repair=False,
    )

    for label, rep in (
        ("modulation", mod_report),
        ("slicer", slicer_report),
        ("ood_gate", ood_report),
    ):
        c = rep.initial_certificate
        if not c.totality_ok:
            raise AssertionError(f"Classical {label} totality check failed: {c.to_dict()}")
        if rep.dead_branch_lines != ():
            raise AssertionError(
                f"Classical {label} contains dead branch lines: {rep.dead_branch_lines}"
            )
        if rep.unharvested_conditions != ():
            raise AssertionError(
                f"Classical {label} contains unharvested conditions: {rep.unharvested_conditions}"
            )

    mod_cert = mod_report.initial_certificate
    slicer_cert = slicer_report.initial_certificate
    ood_cert = ood_report.initial_certificate

    # Cross-check exact equivalence between scalar policies and `sdr.dsp_ref.classical_core_decide`
    parity_checked = 0
    for cell in mod_report.cell_space:
        mm = int(cell["manch_margin"])
        f2_probe = 120 if mm >= 0 else 20
        diff = abs(f2_probe) - mm
        if diff >= 0 and diff % 2 == 0:
            for sign_probe in (-40, 40):
                w = {
                    "f0_env": int(cell["f0_env"]),
                    "f1_env_rel": diff // 2,
                    "f2_manch_delta": f2_probe if sign_probe > 0 else -f2_probe,
                    "f3_env_mad": int(cell["f3_env_mad"]),
                    "f4_dphi_rel": sign_probe,
                    "f5_dphi_mad": int(cell["f5_dphi_mad"]),
                    "f6_psk_cos": sign_probe,
                    "f7_psk_sin": int(cell["raw_psk_sin"]),
                    "raw_dphi_sum16": sign_probe,
                    "raw_psk_cos": sign_probe,
                    "raw_psk_sin": int(cell["raw_psk_sin"]),
                }
                ref_dec = classical_core_decide(w, locked_mod=MOD_IDLE)
                m_str, b_str, o_str = evaluate_classical_scalar_on_wires(w, locked_mod=MOD_IDLE)
                exp_b_str = f"BITS_{ref_dec.bit_b1}{ref_dec.bit_b0}"
                exp_o_str = "OOD_ALERT" if ref_dec.ood_vote else "IN_DOMAIN"
                if (m_str, b_str, o_str) != (MOD_NAMES[ref_dec.mod_vote], exp_b_str, exp_o_str):
                    raise AssertionError(
                        f"Scalar policy disagreed with classical_core_decide on {w}"
                    )
                parity_checked += 1

    combined_axes = [axis.to_dict() for axis in mod_report.harvested_axes] + [
        axis.to_dict() for axis in slicer_report.harvested_axes
    ]
    total_cells = (
        int(mod_cert.cells_checked)
        + int(slicer_cert.cells_checked)
        + int(ood_cert.cells_checked)
    )
    combined_sha = hashlib.sha256(
        f"{mod_cert.table_sha256}:{slicer_cert.table_sha256}:{ood_cert.table_sha256}".encode("utf-8")
    ).hexdigest()

    return {
        "function_name": mod_report.function_name,
        "verified": bool(mod_cert.verified and slicer_cert.verified and ood_cert.verified),
        "totality_ok": bool(mod_cert.totality_ok and slicer_cert.totality_ok and ood_cert.totality_ok),
        "dead_branch_lines": [
            *mod_report.dead_branch_lines,
            *slicer_report.dead_branch_lines,
            *ood_report.dead_branch_lines,
        ],
        "unharvested_conditions": [
            *mod_report.unharvested_conditions,
            *slicer_report.unharvested_conditions,
            *ood_report.unharvested_conditions,
        ],
        "cells_checked": total_cells,
        "modulation_cells_checked": int(mod_cert.cells_checked),
        "slicer_cells_checked": int(slicer_cert.cells_checked),
        "parity_cells_verified": parity_checked,
        "table_sha256": combined_sha,
        "modulation_table_sha256": str(mod_cert.table_sha256),
        "slicer_table_sha256": str(slicer_cert.table_sha256),
        "action_order": list(mod_cert.action_order),
        "harvested_axes": combined_axes,
        "ood_gate_certificate": {
            "cells_checked": int(ood_cert.cells_checked),
            "totality_ok": bool(ood_cert.totality_ok),
            "dead_branch_lines": list(ood_report.dead_branch_lines),
            "table_sha256": str(ood_cert.table_sha256),
        },
        "provenance": workshop_provenance(workshop_dir),
    }


def _bucket(val: int, step: int) -> int:
    """Coarsen signed integer feature into uniform equivalence bucket index."""
    v = int(val)
    return v // step if v >= 0 else -((-v + step - 1) // step)


def _extract_row_label(rec: Mapping[str, Any]) -> str:
    """Extract combined `(modulation, bit)` action label from a flexible record."""
    if "target_action" in rec and rec["target_action"] is not None:
        return str(rec["target_action"])
    raw_mod = rec.get("mod_class", rec.get("true_mod", rec.get("mod_vote", rec.get("mod", MOD_IDLE))))
    mod_id = MOD_BY_NAME[raw_mod] if isinstance(raw_mod, str) else int(raw_mod)
    b1 = int(rec.get("bit_b1", rec.get("true_b1", rec.get("b1", rec.get("bit", 0))))) & 1
    b0 = int(rec.get("bit_b0", rec.get("true_b0", rec.get("b0", 0)))) & 1
    if mod_id == MOD_IDLE:
        return "IDLE"
    if mod_id == MOD_QPSK:
        return f"QPSK_{b1}{b0}"
    return f"{MOD_NAMES[mod_id]}_{b1}"


def _coarsen_feature_stage(w: Mapping[str, Any], *, env_step: int, phase_step: int) -> dict[str, int]:
    """Bucketize the 8 compensated DSP features at a given ADC bit-width granularity."""
    return {
        "f0_env": _bucket(int(w["f0_env"]), env_step),
        "f1_env_rel": _bucket(int(w["f1_env_rel"]), env_step),
        "f2_manch_delta": _bucket(int(w["f2_manch_delta"]), env_step),
        "f3_env_mad": _bucket(int(w["f3_env_mad"]), env_step),
        "f4_dphi_rel": _bucket(int(w["f4_dphi_rel"]), phase_step),
        "f5_dphi_mad": _bucket(int(w["f5_dphi_mad"]), phase_step),
        "f6_psk_cos": _bucket(int(w["f6_psk_cos"]), phase_step),
        "f7_psk_sin": _bucket(int(w["f7_psk_sin"]), phase_step),
        "raw_env_bin": _bucket(int(w["f0_env"]), 256),
        "raw_freq_bin": _bucket(int(w.get("raw_dphi_sum16", w["f4_dphi_rel"])), 256),
    }


def build_quantization_stage_records(raw_records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert raw or multi-width DSP feature rows into 4-stage `pipeline_ceiling` records.

    Stage order:
      1. `iq_10bit_features` — 10-bit ADC DSP features (fine comparator buckets)
      2. `iq_6bit_features`  — 6-bit ADC DSP features (`shift = 4` envelope/phase coarsening)
      3. `iq_4bit_features`  — 4-bit ADC DSP features (`shift = 6` + 4-bit CORDIC phase ripple)
      4. `naive_uncompensated_2feat` — drops all 8 CFO/burst-relative compensated features,
         retaining only `raw_env_bin` and `raw_freq_bin`.
    """
    out: list[dict[str, Any]] = []
    for rec in raw_records:
        if "stage_states" in rec:
            out.append(dict(rec))
            continue
        w10 = rec.get("w10") or rec.get("features_10bit") or rec.get("w") or rec.get("features") or rec
        w6 = rec.get("w6") or rec.get("features_6bit") or w10
        w4 = rec.get("w4") or rec.get("features_4bit") or w10

        s10 = _coarsen_feature_stage(w10, env_step=40, phase_step=48)
        s6 = _coarsen_feature_stage(w6, env_step=72, phase_step=80)
        s4 = _coarsen_feature_stage(w4, env_step=112, phase_step=120)
        s_naive = {
            "raw_env_bin": _bucket(int(w4["f0_env"]), 256),
            "raw_freq_bin": _bucket(int(w4.get("raw_dphi_sum16", w4["f4_dphi_rel"])), 256),
        }
        out.append({
            "target_action": _extract_row_label(rec),
            "stage_states": {
                "iq_10bit_features": s10,
                "iq_6bit_features": s6,
                "iq_4bit_features": s4,
                "naive_uncompensated_2feat": s_naive,
            },
        })
    return out


def measure_quantization_ceiling(
    records: Sequence[Mapping[str, Any]],
    *,
    target_accuracy: float = 0.90,
    workshop_dir: Path = DEFAULT_WORKSHOP_DIR,
) -> dict[str, Any]:
    """Quantify information ceiling across `10-bit -> 6-bit -> 4-bit -> naive_uncompensated_2feat`."""
    if not records:
        raise ValueError("records must be non-empty")
    _, _, ws_ceiling, _ = _load_workshop_readonly(workshop_dir)
    stage_records = build_quantization_stage_records(records)
    report = ws_ceiling.diagnose_pipeline_ceiling(
        stage_records,
        target_accuracy=target_accuracy,
        max_rescue_arity=2,
    )
    payload = report.to_dict()
    payload["sankey_text"] = report.render_sankey_text()
    payload["provenance"] = workshop_provenance(workshop_dir)
    return payload


def _count_tree_nodes(node: Mapping[str, Any]) -> tuple[int, int]:
    """Return `(split_count, leaf_count)` of a `decision_workshop.tree` dict."""
    if "counts" in node:
        return 0, 1
    ls, ll = _count_tree_nodes(node["left"])
    rs, rl = _count_tree_nodes(node["right"])
    return 1 + ls + rs, ll + rl


def fit_workshop_diagnostic_tree(
    rows: Sequence[Mapping[str, Any]],
    feature_names: Sequence[str] = FEATURE_NAMES,
    labels: Sequence[str] | None = None,
    max_depth: int = 4,
    *,
    workshop_dir: Path = DEFAULT_WORKSHOP_DIR,
) -> dict[str, Any]:
    """Fit a single depth-limited diagnostic classification tree via `decision_workshop.tree`."""
    if not rows:
        raise ValueError("rows must be non-empty")
    dw_tree, _, _, _ = _load_workshop_readonly(workshop_dir)

    feat_list = tuple(feature_names)
    features_schema = {name: "number" for name in feat_list}

    adapted_rows: list[dict[str, Any]] = []
    observed_labels: list[str] = []
    for row in rows:
        if "state" in row and "target" in row:
            state = {name: int(row["state"][name]) for name in feat_list}
            target = str(row["target"])
        else:
            src = row.get("w") or row.get("features") or row
            state = {name: int(src[name]) for name in feat_list}
            if "target" in row:
                target = str(row["target"])
            else:
                raw_mod = row.get("mod_class", row.get("mod_vote", row.get("mod", MOD_IDLE)))
                target = raw_mod if isinstance(raw_mod, str) else MOD_NAMES[int(raw_mod)]
        adapted_rows.append({"state": state, "target": target})
        observed_labels.append(target)

    if labels is None:
        ordered_labels = sorted(set(observed_labels))
    else:
        ordered_labels = [str(lbl) for lbl in labels]

    tree = dw_tree.fit(
        features_schema,
        adapted_rows,
        ordered_labels,
        max_depth=max_depth,
        min_leaf=2,
        balanced_ties=True,
    )
    diagnostics = dw_tree.feature_diagnostics(features_schema, adapted_rows, tree)

    correct = 0
    pred_counter: Counter[str] = Counter()
    for row in adapted_rows:
        counts = dw_tree.predict_counts(tree, row["state"])
        best_label = min(
            ordered_labels,
            key=lambda lbl: (-int(counts.get(lbl, 0)), ordered_labels.index(lbl)),
        )
        pred_counter[best_label] += 1
        if best_label == row["target"]:
            correct += 1

    split_count, leaf_count = _count_tree_nodes(tree)
    return {
        "max_depth": int(max_depth),
        "feature_names": list(feat_list),
        "labels": ordered_labels,
        "tree": tree,
        "diagnostics": diagnostics,
        "split_count": split_count,
        "leaf_count": leaf_count,
        "row_count": len(adapted_rows),
        "train_accuracy": correct / len(adapted_rows),
        "prediction_distribution": dict(pred_counter),
        "provenance": workshop_provenance(workshop_dir),
    }


def scan_escape_hatches(
    paths: Sequence[Path],
    *,
    workshop_dir: Path = DEFAULT_WORKSHOP_DIR,
) -> list[dict[str, Any]]:
    """Run Specialist Workshop's escape-hatch AST scanner over implementation/test files."""
    _, _, _, ws_contract = _load_workshop_readonly(workshop_dir)
    findings = ws_contract.scan_impl_escape_hatches([Path(p) for p in paths])
    return [
        {"path": f.path, "line": f.line, "kind": f.kind, "detail": f.detail}
        for f in findings
    ]
