"""Pure-Python K=6 LUT-LogicNet Pulse-AI Trainer & SystemVerilog Compiler (ir/train_ir_ai.py).

Trains a 16-sensor (`cmp_mask [15:0]`), 10-hidden-LUT6, 7-output-LUT6 Boolean LogicNet
exclusively on `split == "train"` rows from `build_ir_training_dataset()`, and compiles
it into `rtl_m3/ir_logicnet_core.sv` (`module ir_decision_core` + arithmetic-free
`module ir_logicnet_lut_fabric` with 0 `+`/`-`/`*` operators, 0 DSP multipliers, and
0 `SB_CARRY` / `CARRY4` cells inside the LUT fabric).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .dsp_ir_ref import IR_FEATURE_NAMES, IrDecision, simulate_ir_stream, wrap_signed
from .protocols import (
    IR_PROTO_NEC,
    IR_PROTO_NONE,
    IR_PROTO_RAW_CLONE,
    IR_PROTO_RC5,
    IR_PROTO_SAMSUNG32,
    IR_PROTO_SONY_SIRC12,
    build_ir_training_dataset,
)

IR_LOGICNET_SCHEMA = "silicon-lab-m3/ir-lut-logicnet-v1"
FANIN_K = 6
NUM_SENSORS = 16
NUM_HIDDEN = 10

IR_PORT_DECLARATION_LINES: tuple[str, ...] = (
    "module ir_decision_core (",
    "  input  wire signed [13:0] f0_mark,",
    "  input  wire signed [13:0] f1_space,",
    "  input  wire signed [13:0] f2_pair_sum,",
    "  input  wire signed [13:0] f3_mark_minus_space,",
    "  input  wire signed [13:0] f4_leader_mark,",
    "  input  wire signed [13:0] f5_leader_space,",
    "  input  wire signed [13:0] f6_norm_pd_margin,",
    "  input  wire signed [13:0] f7_norm_pw_margin,",
    "  input  wire        [2:0]  locked_proto,",
    "  input  wire               is_first_pair,",
    "  output wire        [2:0]  proto_vote,",
    "  output wire               bit_vote,",
    "  output wire               space_2t_vote,",
    "  output wire               is_leader_vote,",
    "  output wire               ood_vote,",
    "  output wire        [15:0] cmp_mask",
    ");",
)


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _sv_s14(val: int) -> str:
    v = max(-8191, min(8191, int(val)))
    return f"-14'sd{-v}" if v < 0 else f"14'sd{v}"


def _model_digest(model_dict: Mapping[str, Any]) -> str:
    blob = json.dumps(model_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _build_candidate_thresholds(
    xs: Sequence[Sequence[int]],
    *,
    max_per_feature: int = 36,
) -> list[list[int]]:
    """Build quantile + consecutive-value midpoint candidate thresholds for each of the 8 features."""
    n_feat = len(IR_FEATURE_NAMES)
    pools: list[list[int]] = []
    for f_idx in range(n_feat):
        uniq = sorted({int(x[f_idx]) for x in xs})
        if not uniq:
            pools.append([0])
            continue
        if len(uniq) == 1:
            pools.append([uniq[0]])
            continue
        mids = sorted({(uniq[i] + uniq[i + 1]) // 2 for i in range(len(uniq) - 1)})
        if len(mids) <= max_per_feature:
            cand = list(mids)
        else:
            step = (len(mids) - 1) / float(max_per_feature - 1)
            cand = sorted({mids[int(round(k * step))] for k in range(max_per_feature)})
        if 0 not in cand and uniq[0] <= 0 <= uniq[-1]:
            cand.append(0)
            cand.sort()
        pools.append(cand)
    return pools


def _binary_mi(
    bits: Sequence[int],
    targets: Sequence[int],
    active_indices: Sequence[int],
) -> float:
    """Compute mutual information `I(bit; target)` on `active_indices`."""
    if not active_indices:
        return 0.0
    c00 = c01 = c10 = c11 = 0.0
    for i in active_indices:
        b = bits[i]
        y = targets[i]
        if b == 0:
            if y == 0:
                c00 += 1.0
            else:
                c01 += 1.0
        else:
            if y == 0:
                c10 += 1.0
            else:
                c11 += 1.0
    tot = c00 + c01 + c10 + c11
    if tot <= 1e-12:
        return 0.0
    r0 = c00 + c01
    r1 = c10 + c11
    k0 = c00 + c10
    k1 = c01 + c11
    if r0 <= 1e-12 or r1 <= 1e-12 or k0 <= 1e-12 or k1 <= 1e-12:
        return 0.0
    mi = 0.0
    for cell, row_s, col_s in (
        (c00, r0, k0),
        (c01, r0, k1),
        (c10, r1, k0),
        (c11, r1, k1),
    ):
        if cell > 1e-12:
            mi += (cell / tot) * math.log((cell * tot) / (row_s * col_s))
    return max(0.0, mi)


def _conditional_multiclass_gain(
    cand_bits: Sequence[int],
    part_ids: Sequence[int],
    num_parts: int,
    labels: Sequence[int],
    num_classes: int,
) -> float:
    """Compute conditional Shannon entropy drop `H(Y | P) - H(Y | P, cand_bit)`."""
    n = len(cand_bits)
    left_counts = [0.0] * (num_parts * num_classes)
    right_counts = [0.0] * (num_parts * num_classes)
    left_tot = [0.0] * num_parts
    right_tot = [0.0] * num_parts

    for i in range(n):
        p = part_ids[i]
        y = labels[i]
        slot = p * num_classes + y
        if cand_bits[i]:
            left_counts[slot] += 1.0
            left_tot[p] += 1.0
        else:
            right_counts[slot] += 1.0
            right_tot[p] += 1.0

    total_w = 0.0
    h_before = 0.0
    h_after = 0.0
    for p in range(num_parts):
        lt = left_tot[p]
        rt = right_tot[p]
        pt = lt + rt
        if pt <= 1e-12:
            continue
        total_w += pt
        base = p * num_classes
        for c in range(num_classes):
            pc = left_counts[base + c] + right_counts[base + c]
            if pc > 1e-12:
                h_before -= pc * math.log(pc / pt)
            if lt > 1e-12:
                lc = left_counts[base + c]
                if lc > 1e-12:
                    h_after -= lc * math.log(lc / lt)
            if rt > 1e-12:
                rc = right_counts[base + c]
                if rc > 1e-12:
                    h_after -= rc * math.log(rc / rt)

    if total_w <= 1e-12:
        return 0.0
    return max(0.0, (h_before - h_after) / total_w)


def _select_fanin_k(
    pool_cols: Sequence[Sequence[int]],
    targets: Sequence[int],
    active_indices: Sequence[int],
    *,
    k: int = FANIN_K,
    mandatory_indices: Sequence[int] = (),
    allowed_indices: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Greedily pick `K = 6` binary wires maximizing multi-wire conditional MI with target."""
    m_total = len(pool_cols)
    allowed_set = set(allowed_indices) if allowed_indices is not None else set(range(m_total))
    chosen: list[int] = []
    for idx in mandatory_indices:
        if 0 <= idx < m_total and idx not in chosen and len(chosen) < k:
            chosen.append(idx)

    sub_y = [targets[i] for i in active_indices]
    sub_n = len(active_indices)
    if sub_n == 0:
        for idx in range(m_total):
            if idx in allowed_set and idx not in chosen and len(chosen) < k:
                chosen.append(idx)
        for idx in range(m_total):
            if idx not in chosen and len(chosen) < k:
                chosen.append(idx)
        return tuple(chosen)

    part_ids = [0] * sub_n
    for idx in chosen:
        col = pool_cols[idx]
        for pos, row_i in enumerate(active_indices):
            part_ids[pos] = (part_ids[pos] << 1) | (col[row_i] & 1)

    for pass_pool in (allowed_set, set(range(m_total))):
        while len(chosen) < min(k, m_total):
            num_parts = 1 << len(chosen)
            best_gain = -1.0
            best_idx = -1
            for cand_idx in range(m_total):
                if cand_idx in chosen or cand_idx not in pass_pool:
                    continue
                col = pool_cols[cand_idx]
                sub_col = [col[row_i] for row_i in active_indices]
                gain = _conditional_multiclass_gain(sub_col, part_ids, num_parts, sub_y, 2)
                if gain > best_gain:
                    best_gain = gain
                    best_idx = cand_idx
            if best_idx < 0:
                break
            chosen.append(best_idx)
            col = pool_cols[best_idx]
            for pos, row_i in enumerate(active_indices):
                part_ids[pos] = (part_ids[pos] << 1) | (col[row_i] & 1)

    return tuple(chosen)


def _fit_lut6_binary_neuron(
    fanin_cols: Sequence[Sequence[int]],
    targets: Sequence[int],
    active_indices: Sequence[int],
    *,
    prior_strength: float = 2.0,
    l2_reg: float = 0.20,
) -> tuple[int, list[int], int, list[int]]:
    """Fit quantized `K = 6` linear prior + empirical Bayes minterm refinement -> uint64 LUT."""
    k = len(fanin_cols)
    if k != FANIN_K:
        raise ValueError(f"Expected K={FANIN_K} fan-in columns, got {k}")

    n_total = len(fanin_cols[0])
    addrs_all = [0] * n_total
    for bit_pos in range(k):
        col = fanin_cols[bit_pos]
        shift = 1 << bit_pos
        for i in range(n_total):
            if col[i]:
                addrs_all[i] |= shift

    pos_cnt = [0.0] * 64
    neg_cnt = [0.0] * 64
    for i in active_indices:
        a = addrs_all[i]
        if targets[i] == 1:
            pos_cnt[a] += 1.0
        else:
            neg_cnt[a] += 1.0

    tot_pos = sum(pos_cnt)
    tot_neg = sum(neg_cnt)
    pos_scale = min(5.0, max(0.25, tot_neg / max(1.0, tot_pos))) if tot_pos > 0 else 1.0
    bal_pos = [p * pos_scale for p in pos_cnt]

    wf = [0.0] * k
    bf = 0.0
    lr = 0.50
    total_mass = max(1.0, sum(bal_pos) + tot_neg)
    for _ in range(40):
        gw = [0.0] * k
        gb = 0.0
        for addr in range(64):
            np_a = bal_pos[addr]
            nn_a = neg_cnt[addr]
            nm = np_a + nn_a
            if nm <= 1e-12:
                continue
            z = bf
            for m in range(k):
                if (addr >> m) & 1:
                    z += wf[m]
            p = _sigmoid(z)
            err = (np_a - nm * p) / total_mass
            gb += err
            for m in range(k):
                if (addr >> m) & 1:
                    gw[m] += err
        bf += lr * gb
        for m in range(k):
            wf[m] += lr * (gw[m] - (l2_reg / total_mass) * wf[m])

    q_scale = 16.0
    q_weights = [max(-63, min(63, int(round(q_scale * w_val)))) for w_val in wf]
    q_bias = max(-63, min(63, int(round(q_scale * bf))))

    mask_u64 = 0
    for addr in range(64):
        lin_q = q_bias
        for m in range(k):
            if (addr >> m) & 1:
                lin_q += q_weights[m]
        prior_p = _sigmoid(lin_q / q_scale)
        post_pos = bal_pos[addr] + prior_strength * prior_p
        post_neg = neg_cnt[addr] + prior_strength * (1.0 - prior_p)
        if post_pos > post_neg or (abs(post_pos - post_neg) <= 1e-12 and lin_q > 0):
            mask_u64 |= 1 << addr

    out_col = [(mask_u64 >> addrs_all[i]) & 1 for i in range(n_total)]
    return mask_u64, q_weights, q_bias, out_col


def _augment_train_corrupted_data_marks(train_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Synthesize deterministic corrupted data-mark negatives strictly from `train` rows."""
    augmented = [dict(r) for r in train_rows]
    std_data = [
        r for r in train_rows
        if int(r["is_first_pair"]) == 0
        and int(r["true_proto"]) in (IR_PROTO_NEC, IR_PROTO_SAMSUNG32, IR_PROTO_SONY_SIRC12, IR_PROTO_RC5)
    ]
    step = max(1, len(std_data) // 160)
    for idx in range(0, len(std_data), step):
        base = std_data[idx]
        f_orig = dict(base["features"])
        # 1) Runt optical dropout data mark (<= 10 ticks, huge negative f7)
        f_runt = dict(f_orig)
        f_runt["f0_mark"] = 7
        f_runt["f2_pair_sum"] = 7 + int(f_orig["f1_space"])
        f_runt["f3_mark_minus_space"] = 7 - int(f_orig["f1_space"])
        f_runt["f7_norm_pw_margin"] = -96
        augmented.append({
            **base,
            "is_demod_pair": 0,
            "true_ood": 1,
            "features": f_runt,
        })
        # 2) Stuck-carrier wide anomalous data mark (huge positive f7)
        f_wide = dict(f_orig)
        f_wide["f0_mark"] = 240
        f_wide["f2_pair_sum"] = 240 + int(f_orig["f1_space"])
        f_wide["f3_mark_minus_space"] = 240 - int(f_orig["f1_space"])
        f_wide["f7_norm_pw_margin"] = 128
        augmented.append({
            **base,
            "is_demod_pair": 0,
            "true_ood": 1,
            "features": f_wide,
        })
    return augmented


def fit_ir_logicnet(
    train_rows: Sequence[Mapping[str, Any]],
    *,
    max_thresholds_per_feature: int = 40,
) -> dict[str, Any]:
    """Train a 16-sensor, 10-hidden-LUT6, 7-output-LUT6 Boolean LogicNet for 38 kHz IR."""
    if not train_rows:
        raise ValueError("train_rows must be non-empty")
    if any(str(r.get("split", "train")) != "train" for r in train_rows):
        raise ValueError("fit_ir_logicnet must ONLY be called on split == 'train' records")

    rows = _augment_train_corrupted_data_marks(train_rows)
    n = len(rows)
    xs = [tuple(wrap_signed(int(r["features"][fn]), 14) for fn in IR_FEATURE_NAMES) for r in rows]
    protos = [int(r["true_proto"]) for r in rows]
    bits = [int(r["true_bit"]) & 1 for r in rows]
    sp2ts = [int(r["true_space_2t"]) & 1 for r in rows]
    oods = [int(r["true_ood"]) & 1 for r in rows]
    firsts = [int(r["is_first_pair"]) & 1 for r in rows]
    demods = [int(r["is_demod_pair"]) & 1 for r in rows]
    lasts = [int(r.get("is_last_pair", 0)) & 1 for r in rows]

    pools = _build_candidate_thresholds(xs, max_per_feature=max_thresholds_per_feature)
    cands: list[tuple[int, int, list[int]]] = []
    for f_idx, f_pool in enumerate(pools):
        for thresh in f_pool:
            col = [1 if x[f_idx] <= thresh else 0 for x in xs]
            cands.append((f_idx, int(thresh), col))

    if len(cands) < NUM_SENSORS:
        raise ValueError(f"Need at least {NUM_SENSORS} candidate thresholds, got {len(cands)}")

    # Indices for protocol leader classification (pair_idx == 0) & per-protocol bit slicing
    first_idx = [i for i in range(n) if firsts[i] == 1]
    pd_demod_idx = [
        i for i in range(n)
        if demods[i] == 1 and oods[i] == 0 and protos[i] in (IR_PROTO_NEC, IR_PROTO_SAMSUNG32)
    ]
    pw_demod_idx = [
        i for i in range(n)
        if demods[i] == 1 and oods[i] == 0 and protos[i] in (IR_PROTO_SONY_SIRC12, IR_PROTO_RC5)
    ]
    rc5_sp_idx = [
        i for i in range(n)
        if demods[i] == 1 and oods[i] == 0 and protos[i] == IR_PROTO_RC5 and lasts[i] == 0
    ]
    std_data_idx = [
        i for i in range(n)
        if firsts[i] == 0 and protos[i] in (IR_PROTO_NEC, IR_PROTO_SAMSUNG32, IR_PROTO_SONY_SIRC12, IR_PROTO_RC5)
    ]

    # Pairwise boundary subsets on first_idx so every adjacent leader-sum boundary is discovered
    none_vs_rc5 = [i for i in first_idx if protos[i] in (IR_PROTO_NONE, IR_PROTO_RC5)]
    rc5_vs_sirc = [i for i in first_idx if protos[i] in (IR_PROTO_RC5, IR_PROTO_SONY_SIRC12)]
    sirc_vs_midraw = [
        i for i in first_idx
        if protos[i] == IR_PROTO_SONY_SIRC12 or (protos[i] == IR_PROTO_RAW_CLONE and xs[i][2] < 450)
    ]
    midraw_vs_sam = [
        i for i in first_idx
        if protos[i] == IR_PROTO_SAMSUNG32 or (protos[i] == IR_PROTO_RAW_CLONE and xs[i][2] < 450)
    ]
    sam_vs_nec = [i for i in first_idx if protos[i] in (IR_PROTO_SAMSUNG32, IR_PROTO_NEC)]
    nec_vs_hiraw = [
        i for i in first_idx
        if protos[i] == IR_PROTO_NEC or (protos[i] == IR_PROTO_RAW_CLONE and xs[i][2] > 900)
    ]
    sym_vs_asym = [
        i for i in first_idx
        if protos[i] in (IR_PROTO_RC5, IR_PROTO_SAMSUNG32, IR_PROTO_SONY_SIRC12, IR_PROTO_NEC)
    ]

    is_not_none = [1 if protos[i] != IR_PROTO_NONE else 0 for i in range(n)]
    is_rc5 = [1 if protos[i] == IR_PROTO_RC5 else 0 for i in range(n)]
    is_sirc = [1 if protos[i] == IR_PROTO_SONY_SIRC12 else 0 for i in range(n)]
    is_sam = [1 if protos[i] == IR_PROTO_SAMSUNG32 else 0 for i in range(n)]
    is_nec = [1 if protos[i] == IR_PROTO_NEC else 0 for i in range(n)]
    is_asym = [1 if protos[i] in (IR_PROTO_SONY_SIRC12, IR_PROTO_NEC) else 0 for i in range(n)]
    data_neg_ood = [i for i in std_data_idx if xs[i][7] <= 20]
    data_pos_ood = [i for i in std_data_idx if xs[i][7] >= -20]
    data_runt_ood = [i for i in std_data_idx if xs[i][0] <= 130]

    # Step 1: Task-aware MI sensor seeding with maximum-margin median-midpoint tie-breaking
    task_subsets: list[tuple[Sequence[int], Sequence[int], tuple[int, ...] | None]] = [
        (pd_demod_idx, bits, (6,)),          # f6_norm_pd_margin <= ~0 (NEC/SAM bit + RC5 space_2t)
        (pw_demod_idx, bits, (7,)),          # f7_norm_pw_margin <= ~0 (SIRC bit + RC5 mark_2t)
        (rc5_sp_idx, sp2ts, (6,)),           # secondary f6 check if distinct
        (none_vs_rc5, is_not_none, (2,)),    # f2_pair_sum: NONE vs RC5
        (rc5_vs_sirc, is_rc5, (2,)),         # f2_pair_sum: RC5 vs SIRC12
        (sirc_vs_midraw, is_sirc, (2,)),     # f2_pair_sum: SIRC12 vs mid-header RAW_CLONE
        (midraw_vs_sam, is_sam, (2,)),       # f2_pair_sum: mid-header RAW_CLONE vs SAMSUNG32
        (sam_vs_nec, is_sam, (2,)),          # f2_pair_sum: SAMSUNG32 vs NEC
        (nec_vs_hiraw, is_nec, (2,)),        # f2_pair_sum: NEC vs high-header RAW_CLONE
        (sym_vs_asym, is_asym, (3,)),        # f3_mark_minus_space: symmetric vs asymmetric leader
        (sam_vs_nec, is_nec, (3,)),          # f3_mark_minus_space: SAMSUNG32 (~0) vs NEC (~+281)
        (data_neg_ood, oods, (7,)),          # f7_norm_pw_margin lower OOD guard
        (data_pos_ood, oods, (7,)),          # f7_norm_pw_margin upper OOD guard
        (data_runt_ood, oods, (0,)),         # f0_mark runt OOD guard
    ]

    selected_cand_ids: list[int] = []
    for sub_idx, target_vec, allowed_feats in task_subsets:
        if not sub_idx or len(selected_cand_ids) >= NUM_SENSORS:
            continue
        scored: list[tuple[float, int]] = []
        best_mi = -1.0
        for cid, (f_idx, _, col) in enumerate(cands):
            if cid in selected_cand_ids:
                continue
            if allowed_feats is not None and f_idx not in allowed_feats:
                continue
            mi = _binary_mi(col, target_vec, sub_idx)
            scored.append((mi, cid))
            if mi > best_mi:
                best_mi = mi
        if best_mi <= 1e-5:
            continue
        near_top = [cid for mi, cid in scored if mi >= 0.88 * best_mi]
        best_cid = near_top[0]
        if len(near_top) > 1:
            best_dist = float("inf")
            for cid in near_top:
                f_idx, thresh, _ = cands[cid]
                pos_vals = sorted(xs[i][f_idx] for i in sub_idx if target_vec[i] == 1)
                neg_vals = sorted(xs[i][f_idx] for i in sub_idx if target_vec[i] == 0)
                if pos_vals and neg_vals:
                    mid = 0.5 * (pos_vals[len(pos_vals) // 2] + neg_vals[len(neg_vals) // 2])
                    dist = abs(thresh - mid)
                else:
                    dist = abs(thresh)
                if dist < best_dist:
                    best_dist = dist
                    best_cid = cid
        selected_cand_ids.append(best_cid)

    # Step 2: Fill remaining sensor slots up to 16 via greedy conditional Shannon entropy gain
    action_map: dict[tuple[int, int, int, int], int] = {}
    combined_labels: list[int] = []
    for i in range(n):
        key = (protos[i] if firsts[i] else 0, bits[i], sp2ts[i], oods[i])
        if key not in action_map:
            action_map[key] = len(action_map)
        combined_labels.append(action_map[key])
    num_combined = len(action_map)

    part_ids = [0] * n
    for cid in selected_cand_ids:
        col = cands[cid][2]
        next_map: dict[tuple[int, int], int] = {}
        for i in range(n):
            k2 = (part_ids[i], col[i])
            pid = next_map.get(k2)
            if pid is None:
                pid = len(next_map)
                next_map[k2] = pid
            part_ids[i] = pid

    while len(selected_cand_ids) < NUM_SENSORS:
        num_parts = max(part_ids) + 1
        best_cid = -1
        best_gain = -1.0
        for cid, (_, _, col) in enumerate(cands):
            if cid in selected_cand_ids:
                continue
            gain = _conditional_multiclass_gain(col, part_ids, num_parts, combined_labels, num_combined)
            if gain > best_gain:
                best_gain = gain
                best_cid = cid
        if best_cid < 0:
            break
        selected_cand_ids.append(best_cid)
        col = cands[best_cid][2]
        next_map = {}
        for i in range(n):
            k2 = (part_ids[i], col[i])
            pid = next_map.get(k2)
            if pid is None:
                pid = len(next_map)
                next_map[k2] = pid
            part_ids[i] = pid

    # Sort sensors canonically by (feature_idx, threshold)
    selected_cand_ids.sort(key=lambda cid: (cands[cid][0], cands[cid][1]))
    sensors: list[dict[str, Any]] = []
    sensor_cols: list[list[int]] = []
    for s_id, cid in enumerate(selected_cand_ids):
        f_idx, thresh, col = cands[cid]
        sensors.append({
            "sensor_id": s_id,
            "feature_idx": f_idx,
            "feature": IR_FEATURE_NAMES[f_idx],
            "threshold": int(thresh),
        })
        sensor_cols.append(col)

    # Step 3: Train Hidden LUT Layer (`N_hid = 10` neurons, each `K = 6` from `s[0..15]`)
    leader_sids = [s["sensor_id"] for s in sensors if s["feature_idx"] in (0, 1, 2, 3, 4, 5)]
    if len(leader_sids) < FANIN_K:
        leader_sids = list(range(NUM_SENSORS))
    pd_sids = [s["sensor_id"] for s in sensors if s["feature_idx"] in (6, 2, 1)]
    if len(pd_sids) < FANIN_K:
        pd_sids = list(range(NUM_SENSORS))
    pw_sids = [s["sensor_id"] for s in sensors if s["feature_idx"] in (7, 0, 2)]
    if len(pw_sids) < FANIN_K:
        pw_sids = list(range(NUM_SENSORS))

    is_long_ldr = [1 if protos[i] in (IR_PROTO_NEC, IR_PROTO_SAMSUNG32) else 0 for i in range(n)]
    is_std_ldr = [
        1 if protos[i] in (IR_PROTO_NEC, IR_PROTO_SAMSUNG32, IR_PROTO_SONY_SIRC12, IR_PROTO_RC5) else 0
        for i in range(n)
    ]
    all_idx = list(range(n))

    hidden_specs: tuple[tuple[str, Sequence[int], Sequence[int], Sequence[int] | None], ...] = (
        ("h0_active_pulse", is_not_none, first_idx or all_idx, leader_sids),
        ("h1_long_leader", is_long_ldr, first_idx or all_idx, leader_sids),
        ("h2_nec_leader", is_nec, first_idx or all_idx, leader_sids),
        ("h3_sam_leader", is_sam, first_idx or all_idx, leader_sids),
        ("h4_sirc_leader", is_sirc, first_idx or all_idx, leader_sids),
        ("h5_std_vs_raw", is_std_ldr, first_idx or all_idx, leader_sids),
        ("h6_bit_pd", bits, pd_demod_idx or all_idx, pd_sids),
        ("h7_bit_pw", bits, pw_demod_idx or all_idx, pw_sids),
        ("h8_space_2t", sp2ts, rc5_sp_idx or pd_demod_idx or all_idx, pd_sids),
        ("h9_data_ood", oods, std_data_idx or all_idx, None),
    )

    hidden_neurons: list[dict[str, Any]] = []
    hidden_cols: list[list[int]] = []
    for h_idx, (h_name, t_vec, act_idx, allow_sids) in enumerate(hidden_specs):
        fanin = _select_fanin_k(
            sensor_cols,
            t_vec,
            act_idx,
            k=FANIN_K,
            allowed_indices=allow_sids,
        )
        f_cols = [sensor_cols[idx] for idx in fanin]
        mask_u64, q_w, q_b, out_col = _fit_lut6_binary_neuron(
            f_cols, t_vec, act_idx, prior_strength=2.0
        )
        hidden_neurons.append({
            "neuron_id": h_idx,
            "name": h_name,
            "fanin": [f"s{idx}" for idx in fanin],
            "fanin_sensor_ids": list(fanin),
            "quantized_weights": q_w,
            "quantized_bias": q_b,
            "lut_hex": f"0x{mask_u64:016X}",
            "ones": [m for m in range(64) if (mask_u64 >> m) & 1],
        })
        hidden_cols.append(out_col)

    wire_names = [f"s{i}" for i in range(NUM_SENSORS)] + [f"h{j}" for j in range(NUM_HIDDEN)]
    wire_cols = sensor_cols + hidden_cols
    output_neurons: list[dict[str, Any]] = []

    # Step 4A: Combined 6-class Protocol Output Arbiter (`proto_vote[2..0]` sharing `(h0..h5)`)
    proto_fanin_ids = tuple(NUM_SENSORS + c for c in range(6))  # h0..h5
    proto_addrs = [0] * n
    for c in range(6):
        h_col = hidden_cols[c]
        bit_m = 1 << c
        for i in range(n):
            if h_col[i]:
                proto_addrs[i] |= bit_m

    proto_totals = [0.0] * 6
    for i in first_idx:
        proto_totals[protos[i]] += 1.0
    pos_classes = [t for t in proto_totals if t > 0]
    avg_tot = (sum(pos_classes) / len(pos_classes)) if pos_classes else 1.0
    proto_bal = [
        min(4.0, max(0.5, avg_tot / max(1.0, proto_totals[c]))) if proto_totals[c] > 0 else 1.0
        for c in range(6)
    ]

    minterm_counts = [[0.0] * 6 for _ in range(64)]
    for i in first_idx:
        yp = protos[i]
        minterm_counts[proto_addrs[i]][yp] += proto_bal[yp]

    mask_p2 = 0
    mask_p1 = 0
    mask_p0 = 0
    for addr in range(64):
        b_act = (addr >> 0) & 1
        b_long = (addr >> 1) & 1
        b_nec = (addr >> 2) & 1
        b_sam = (addr >> 3) & 1
        b_sirc = (addr >> 4) & 1
        b_std = (addr >> 5) & 1

        if not b_act:
            prior_p = IR_PROTO_NONE
        elif not b_std:
            prior_p = IR_PROTO_RAW_CLONE
        elif b_long:
            if b_nec and not b_sam:
                prior_p = IR_PROTO_NEC
            elif b_sam and not b_nec:
                prior_p = IR_PROTO_SAMSUNG32
            else:
                prior_p = IR_PROTO_NEC if b_nec else IR_PROTO_RAW_CLONE
        else:
            prior_p = IR_PROTO_SONY_SIRC12 if b_sirc else IR_PROTO_RC5

        best_c = prior_p
        best_s = -1.0
        for c in range(6):
            prior_bonus = 1.5 if c == prior_p else 0.0
            sc = minterm_counts[addr][c] + prior_bonus
            if sc > best_s:
                best_s = sc
                best_c = c
        if (best_c >> 2) & 1:
            mask_p2 |= 1 << addr
        if (best_c >> 1) & 1:
            mask_p1 |= 1 << addr
        if best_c & 1:
            mask_p0 |= 1 << addr

    for out_slot, (out_name, mask_val) in enumerate((
        ("proto_vote_2", mask_p2),
        ("proto_vote_1", mask_p1),
        ("proto_vote_0", mask_p0),
    )):
        output_neurons.append({
            "neuron_id": NUM_HIDDEN + out_slot,
            "output_slot": out_slot,
            "name": out_name,
            "fanin": [wire_names[idx] for idx in proto_fanin_ids],
            "fanin_wire_ids": list(proto_fanin_ids),
            "lut_hex": f"0x{mask_val:016X}",
            "ones": [m for m in range(64) if (mask_val >> m) & 1],
        })

    # Step 4B: Bit Slicer & Data-OOD Output LUTs (each `K = 6`)
    slicer_specs: tuple[tuple[str, Sequence[int], Sequence[int], tuple[int, ...]], ...] = (
        ("bit_pd", bits, pd_demod_idx or all_idx, (NUM_SENSORS + 6,)),
        ("bit_pw", bits, pw_demod_idx or all_idx, (NUM_SENSORS + 7,)),
        ("space_2t", sp2ts, rc5_sp_idx or pd_demod_idx or all_idx, (NUM_SENSORS + 8,)),
        ("ood_data", oods, std_data_idx or all_idx, (NUM_SENSORS + 9,)),
    )
    for rel_idx, (out_name, t_vec, act_idx, mandatory) in enumerate(slicer_specs):
        out_slot = 3 + rel_idx
        fanin = _select_fanin_k(
            wire_cols,
            t_vec,
            act_idx,
            k=FANIN_K,
            mandatory_indices=mandatory,
        )
        f_cols = [wire_cols[idx] for idx in fanin]
        mask_u64, q_w, q_b, _ = _fit_lut6_binary_neuron(
            f_cols, t_vec, act_idx, prior_strength=1.75
        )
        output_neurons.append({
            "neuron_id": NUM_HIDDEN + out_slot,
            "output_slot": out_slot,
            "name": out_name,
            "fanin": [wire_names[idx] for idx in fanin],
            "fanin_wire_ids": list(fanin),
            "quantized_weights": q_w,
            "quantized_bias": q_b,
            "lut_hex": f"0x{mask_u64:016X}",
            "ones": [m for m in range(64) if (mask_u64 >> m) & 1],
        })

    return {
        "schema": IR_LOGICNET_SCHEMA,
        "feature_names": list(IR_FEATURE_NAMES),
        "fanin_k": FANIN_K,
        "num_sensors": NUM_SENSORS,
        "num_hidden": NUM_HIDDEN,
        "num_outputs": len(output_neurons),
        "sensors": sensors,
        "hidden_neurons": hidden_neurons,
        "output_neurons": output_neurons,
    }


def _mask_from_neuron(neuron: Mapping[str, Any], *, flip_minterm: int | None = None) -> int:
    mask = int(str(neuron["lut_hex"]), 16) & ((1 << 64) - 1)
    if flip_minterm is not None:
        if not (0 <= flip_minterm < 64):
            raise ValueError(f"minterm_idx must be in 0..63, got {flip_minterm}")
        mask ^= 1 << flip_minterm
    return mask


def evaluate_ir_logicnet_python(
    model_dict: Mapping[str, Any],
    w: Mapping[str, int],
    locked_proto: int = IR_PROTO_NONE,
    is_first_pair: int = 1,
    *,
    mutate: tuple[Any, ...] | None = None,
) -> IrDecision:
    """Bit-exact Boolean LUT evaluation matching `emit_ir_logicnet_sv`."""
    feats = {name: wrap_signed(int(w[name]), 14) for name in IR_FEATURE_NAMES}
    lproto = int(locked_proto) & 0x7
    first = int(is_first_pair) & 1

    mut_cmp_sid: int | None = None
    mut_neuron_id: int | None = None
    mut_minterm: int | None = None
    if mutate is not None:
        if mutate[0] == "ir_cmp_lt" and len(mutate) == 2:
            mut_cmp_sid = int(mutate[1])
        elif mutate[0] == "ir_lut_flip" and len(mutate) == 3:
            mut_neuron_id = int(mutate[1])
            mut_minterm = int(mutate[2])
        else:
            raise ValueError(f"Unsupported IR LogicNet mutant: {mutate!r}")

    sensors = model_dict["sensors"]
    s_bits: list[int] = []
    cmp_mask = 0
    for s_idx, sp in enumerate(sensors):
        f_val = feats[sp["feature"]]
        thr = int(sp["threshold"])
        if mut_cmp_sid == s_idx:
            bit = int(f_val < thr)
        else:
            bit = int(f_val <= thr)
        s_bits.append(bit)
        if s_idx < 16 and bit:
            cmp_mask |= 1 << s_idx

    h_bits: list[int] = []
    for hid in model_dict["hidden_neurons"]:
        nid = int(hid["neuron_id"])
        fanin_ids = [int(x) for x in hid["fanin_sensor_ids"]]
        addr = 0
        for p, sid in enumerate(fanin_ids):
            if s_bits[sid]:
                addr |= 1 << p
        flip = mut_minterm if mut_neuron_id == nid else None
        mask = _mask_from_neuron(hid, flip_minterm=flip)
        h_bits.append((mask >> addr) & 1)

    wire_map: dict[str, int] = {f"s{i}": s_bits[i] for i in range(len(s_bits))}
    for j, hb in enumerate(h_bits):
        wire_map[f"h{j}"] = hb

    out_bits: dict[str, int] = {}
    for out_n in model_dict["output_neurons"]:
        nid = int(out_n["neuron_id"])
        addr = 0
        for p, wname in enumerate(out_n["fanin"]):
            if wire_map[str(wname)]:
                addr |= 1 << p
        flip = mut_minterm if mut_neuron_id == nid else None
        mask = _mask_from_neuron(out_n, flip_minterm=flip)
        out_bits[str(out_n["name"])] = (mask >> addr) & 1

    proto_vote = (
        (out_bits["proto_vote_2"] << 2)
        | (out_bits["proto_vote_1"] << 1)
        | out_bits["proto_vote_0"]
    )
    is_leader_vote = int(
        proto_vote in (IR_PROTO_NEC, IR_PROTO_SAMSUNG32, IR_PROTO_SONY_SIRC12, IR_PROTO_RC5)
    )
    active_proto = lproto if lproto != IR_PROTO_NONE else proto_vote

    if active_proto in (IR_PROTO_NEC, IR_PROTO_SAMSUNG32):
        bit_vote = out_bits["bit_pd"]
    elif active_proto in (IR_PROTO_SONY_SIRC12, IR_PROTO_RC5):
        bit_vote = out_bits["bit_pw"]
    else:
        bit_vote = 0

    space_2t_vote = out_bits["space_2t"] if active_proto == IR_PROTO_RC5 else 0
    ood_vote = int(proto_vote == IR_PROTO_RAW_CLONE) if first else out_bits["ood_data"]

    return IrDecision(
        proto_vote=proto_vote,
        bit_vote=bit_vote,
        space_2t_vote=space_2t_vote,
        is_leader_vote=is_leader_vote,
        ood_vote=ood_vote,
        cmp_mask=cmp_mask,
    )


def _emit_lut6_case_block(
    lines: list[str],
    wire_name: str,
    addr_expr: str,
    mask_u64: int,
    comment: str,
) -> None:
    """Emit an arithmetic-free 6-input truth table (`case` over `6'd0..6'd63`)."""
    ones = [m for m in range(64) if (mask_u64 >> m) & 1]
    lines.append(f"  // {comment} | lut_hex=64'h{mask_u64:016X} ({len(ones)}/64 ones)")
    lines.append(f"  wire [5:0] {wire_name}_addr = {addr_expr};")
    lines.append(f"  reg {wire_name};")
    lines.append("  always_comb begin")
    if not ones:
        lines.append(f"    {wire_name} = 1'b0;")
    elif len(ones) == 64:
        lines.append(f"    {wire_name} = 1'b1;")
    else:
        lines.append(f"    case ({wire_name}_addr)")
        for m in ones:
            lines.append(f"      6'd{m}: {wire_name} = 1'b1;")
        lines.append(f"      default: {wire_name} = 1'b0;")
        lines.append("    endcase")
    lines.append("  end")


def emit_ir_logicnet_sv(
    model_dict: Mapping[str, Any],
    *,
    mutate: tuple[Any, ...] | None = None,
) -> str:
    """Compile a `K = 6` IR LUT-LogicNet `model_dict` into pure Boolean SystemVerilog."""
    sensors = list(model_dict["sensors"])
    hidden = list(model_dict["hidden_neurons"])
    outputs = list(model_dict["output_neurons"])
    total_neurons = len(hidden) + len(outputs)

    mut_cmp_sid: int | None = None
    mut_neuron_id: int | None = None
    mut_minterm: int | None = None
    if mutate is not None:
        if mutate[0] == "ir_cmp_lt" and len(mutate) == 2:
            mut_cmp_sid = int(mutate[1])
            if not (0 <= mut_cmp_sid < len(sensors)):
                raise ValueError(f"ir_cmp_lt sensor_idx {mut_cmp_sid} out of range 0..{len(sensors) - 1}")
        elif mutate[0] == "ir_lut_flip" and len(mutate) == 3:
            mut_neuron_id = int(mutate[1])
            mut_minterm = int(mutate[2])
            if not (0 <= mut_neuron_id < total_neurons):
                raise ValueError(
                    f"ir_lut_flip neuron_idx {mut_neuron_id} out of range 0..{total_neurons - 1}"
                )
            if not (0 <= mut_minterm < 64):
                raise ValueError(f"ir_lut_flip minterm_idx {mut_minterm} out of range 0..63")
        else:
            raise ValueError(f"Unsupported IR LogicNet mutant: {mutate!r}")

    lines: list[str] = [
        "`timescale 1ns/1ps",
        "// ir_logicnet_core.sv — Compiled K=6 LUT-LogicNet 38 kHz Pulse-AI Core (0 adders, 0 multipliers)",
        f"// model_sha256: {_model_digest(model_dict)}",
        f"// sensors={len(sensors)}, hidden_luts={len(hidden)}, output_luts={len(outputs)}",
    ]
    if mutate is not None:
        lines.append(f"// PLANTED_MUTANT: {mutate!r} (verification control)")
    lines.append("")

    # Submodule `ir_logicnet_lut_fabric`: 100% pure Boolean truth tables (0 +, -, * operators,
    # 0 SB_CARRY on iCE40, 0 CARRY4 on Artix-7).
    lines.extend([
        "module ir_logicnet_lut_fabric (",
        "  input  wire [15:0] s,",
        "  input  wire [2:0]  locked_proto,",
        "  input  wire        is_first_pair,",
        "  output wire [2:0]  proto_vote,",
        "  output wire        bit_vote,",
        "  output wire        space_2t_vote,",
        "  output wire        is_leader_vote,",
        "  output wire        ood_vote",
        ");",
    ])
    for s_idx in range(16):
        lines.append(f"  wire s{s_idx} = s[{s_idx}];")
    lines.append("")

    lines.append("  // Hidden K=6 Truth-Table LUT Layer")
    for hid in hidden:
        nid = int(hid["neuron_id"])
        fanin_ids = [int(x) for x in hid["fanin_sensor_ids"]]
        concat_terms = ", ".join(f"s{fanin_ids[p]}" for p in range(5, -1, -1))
        flip = mut_minterm if mut_neuron_id == nid else None
        mask = _mask_from_neuron(hid, flip_minterm=flip)
        _emit_lut6_case_block(
            lines,
            f"h{nid}",
            f"{{{concat_terms}}}",
            mask,
            f"hidden neuron {nid} ({hid['name']}) fanin={hid['fanin']}",
        )
    lines.append("")

    lines.append("  // Output K=6 Truth-Table LUT Layer")
    for out_n in outputs:
        nid = int(out_n["neuron_id"])
        out_name = str(out_n["name"])
        fanin_wires = [str(w) for w in out_n["fanin"]]
        concat_terms = ", ".join(fanin_wires[p] for p in range(5, -1, -1))
        flip = mut_minterm if mut_neuron_id == nid else None
        mask = _mask_from_neuron(out_n, flip_minterm=flip)
        _emit_lut6_case_block(
            lines,
            f"lut_{out_name}",
            f"{{{concat_terms}}}",
            mask,
            f"output neuron {nid} ({out_name}) fanin={fanin_wires}",
        )
    lines.append("")

    lines.extend([
        "  assign proto_vote = {lut_proto_vote_2, lut_proto_vote_1, lut_proto_vote_0};",
        "  assign is_leader_vote = (proto_vote == 3'd1) | (proto_vote == 3'd2) |",
        "                          (proto_vote == 3'd3) | (proto_vote == 3'd4);",
        "  wire [2:0] active_proto = (locked_proto != 3'd0) ? locked_proto : proto_vote;",
        "  assign bit_vote = ((active_proto == 3'd1) | (active_proto == 3'd2)) ? lut_bit_pd :",
        "                    ((active_proto == 3'd3) | (active_proto == 3'd4)) ? lut_bit_pw : 1'b0;",
        "  assign space_2t_vote = (active_proto == 3'd4) ? lut_space_2t : 1'b0;",
        "  assign ood_vote = is_first_pair ? (proto_vote == 3'd5) : lut_ood_data;",
        "endmodule",
        "",
    ])

    lines.extend(IR_PORT_DECLARATION_LINES)
    lines.append("")
    used_feats = {str(sp["feature"]) for sp in sensors}
    unused_feats = [fn for fn in IR_FEATURE_NAMES if fn not in used_feats]
    if unused_feats:
        lines.append(f"  wire unused_feats_ok = &{{1'b0, {', '.join(unused_feats)}}};")
        lines.append("")

    lines.append("  // --- 16-Sensor Binary Threshold Comparator Layer ---")
    for sp in sensors:
        sid = int(sp["sensor_id"])
        feat = str(sp["feature"])
        thr = int(sp["threshold"])
        op = "<" if mut_cmp_sid == sid else "<="
        lines.append(f"  // s{sid}: {feat} {op} {thr}")
        lines.append(f"  wire s{sid} = ({feat} {op} {_sv_s14(thr)});")

    if unused_feats:
        # Keep lint happy with zero functional effect (`s0 | (unused_feats_ok & 1'b0) == s0`)
        lines.append("  wire s0_clean = s0 | (unused_feats_ok & 1'b0);")
        sensor_terms = [f"s{i}" if i != 0 else "s0_clean" for i in range(15, -1, -1)]
    else:
        sensor_terms = [f"s{i}" for i in range(15, -1, -1)]

    lines.extend([
        f"  assign cmp_mask = {{{', '.join(sensor_terms)}}};",
        "",
        "  ir_logicnet_lut_fabric u_ir_lut_fabric (",
        "    .s              (cmp_mask),",
        "    .locked_proto   (locked_proto),",
        "    .is_first_pair  (is_first_pair),",
        "    .proto_vote     (proto_vote),",
        "    .bit_vote       (bit_vote),",
        "    .space_2t_vote  (space_2t_vote),",
        "    .is_leader_vote (is_leader_vote),",
        "    .ood_vote       (ood_vote)",
        "  );",
        "endmodule",
        "",
    ])
    return "\n".join(lines)


def evaluate_ir_episode_recovery(
    episodes: Sequence[Mapping[str, Any]],
    core_fn: Any,
) -> dict[str, Any]:
    """Evaluate exact end-to-end `(proto, addr, cmd, button_id)` burst frame recovery."""
    std_eps = [ep for ep in episodes if not ep["is_ood_episode"]]
    ood_eps = [ep for ep in episodes if ep["is_ood_episode"]]

    total_std = len(std_eps)
    recovered_std = 0
    harsh_total = 0
    harsh_recovered = 0
    by_remote: dict[str, dict[str, int]] = {}

    for ep in std_eps:
        trace = simulate_ir_stream(ep["ir_rx_n"], core_fn=core_fn, only_events=True)
        valid_rows = [r for r in trace if r["frame_valid"] == 1]
        ok = (
            len(valid_rows) == 1
            and valid_rows[0]["rx_proto"] == int(ep["proto"])
            and valid_rows[0]["rx_addr"] == int(ep["addr"])
            and valid_rows[0]["rx_cmd"] == int(ep["cmd"])
            and valid_rows[0]["rx_button"] == int(ep["button_id"])
            and valid_rows[0]["integrity_ok"] == 1
        )
        if ok:
            recovered_std += 1
        if ep["harsh_stress"]:
            harsh_total += 1
            if ok:
                harsh_recovered += 1
        rname = str(ep["remote_name"])
        slot = by_remote.setdefault(rname, {"total": 0, "recovered": 0})
        slot["total"] += 1
        if ok:
            slot["recovered"] += 1

    ood_rejected = 0
    for ep in ood_eps:
        trace = simulate_ir_stream(ep["ir_rx_n"], core_fn=core_fn, only_events=True)
        valid_rows = [r for r in trace if r["frame_valid"] == 1]
        if len(valid_rows) == 0:
            ood_rejected += 1

    return {
        "standard_episodes": total_std,
        "recovered_episodes": recovered_std,
        "overall_recovery_rate": (recovered_std / float(total_std)) if total_std else 0.0,
        "harsh_episodes": harsh_total,
        "harsh_recovered": harsh_recovered,
        "harsh_recovery_rate": (harsh_recovered / float(harsh_total)) if harsh_total else 0.0,
        "ood_episodes": len(ood_eps),
        "ood_false_accepts": len(ood_eps) - ood_rejected,
        "ood_rejection_rate": (ood_rejected / float(len(ood_eps))) if ood_eps else 1.0,
        "by_remote": by_remote,
    }


def train_and_compile_ir_logicnet(
    out_sv_path: str | Path | None = None,
    out_json_path: str | Path | None = None,
    *,
    dataset: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build leak-free IR dataset, train `K=6` LUT-LogicNet on `train`, and emit SystemVerilog."""
    ds = dict(dataset) if dataset is not None else build_ir_training_dataset()
    train_rows = [r for r in ds["pair_rows"] if r["split"] == "train"]
    model = fit_ir_logicnet(train_rows)
    sv_text = emit_ir_logicnet_sv(model)

    if out_sv_path is not None:
        sv_p = Path(out_sv_path)
        sv_p.parent.mkdir(parents=True, exist_ok=True)
        sv_p.write_text(sv_text, encoding="utf-8")

    if out_json_path is not None:
        js_p = Path(out_json_path)
        js_p.parent.mkdir(parents=True, exist_ok=True)
        js_p.write_text(json.dumps(model, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "model": model,
        "sv_source": sv_text,
        "dataset": ds,
    }
