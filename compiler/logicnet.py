"""Pure-Python LUT-LogicNet (`K <= 6` Sparse Fan-In Direct Truth-Table Compiler).

Architecture inspired by FPGA LogicNets:
  1. Sensor Layer (`16` learned binary threshold comparators `s[0..15]`):
     `s_i = (feat_i <= thresh_i)` selected via task-aware mutual information and
     greedy conditional Shannon entropy maximization across `f0_env..f7_psk_sin`
     (exposed directly on `cmp_mask [15:0]`).
  2. Hidden LUT Layer (`N_hid = 12` sparse neurons, each with fan-in `K = 6` from `s[0..15]`):
     Fits L2-regularized logistic regression -> quantized integer weights & bias
     (`sum w_m * a_m + b > 0`) as a smooth prior, refines populated minterms via
     regularized empirical Bayes coordinate updates, and compiles each hidden neuron
     exhaustively into a 64-bit truth table (`uint64` mask over `addr[5:0] in 0..63`).
  3. Output LUT Layer (`10` `K = 6` 64-bit truth-table LUTs + `active_mod` Boolean mux):
     - `mod_vote[2..0]` share `K = 6` fan-in `(h0..h5)` and decode a single valid
       winning class `0..5` per minterm (guaranteeing `mod_vote` never emits `6` or `7`).
     - Per-modulation bit LUTs (`b_pwm`, `b_manch`, `b_fsk`, `b_bpsk`, `b_qpsk1`, `b_qpsk0`)
       and `ood_vote` each take `K = 6` inputs from `{h0..h11, s0..s15}`.
     - Zero arithmetic adders (`0` `+` operators, `0` carry cells inside the LUT fabric).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from sdr.dsp_ref import CoreDecision, FEATURE_NAMES, wrap_signed
from sdr.protocol import (
    MOD_BPSK,
    MOD_FSK2,
    MOD_IDLE,
    MOD_OOK_MANCH,
    MOD_OOK_PWM,
    MOD_QPSK,
)

from .gbdt import _build_candidate_thresholds, _sigmoid, normalize_training_row

LOGICNET_SCHEMA = "silicon-lab-m2/lut-logicnet-v1"
FANIN_K = 6
NUM_SENSORS = 16
NUM_HIDDEN = 12

HIDDEN_SPECS: tuple[tuple[str, str], ...] = (
    ("h0_active_carrier", "hier_active"),
    ("h1_const_vs_ook", "hier_const_env"),
    ("h2_manch_vs_pwm", "hier_manch"),
    ("h3_fsk_vs_psk", "hier_fsk"),
    ("h4_qpsk_vs_bpsk", "hier_qpsk"),
    ("h5_bpsk_refine", "hier_bpsk"),
    ("h6_bit_ook_pwm", "bit_pwm"),
    ("h7_bit_ook_manch", "bit_manch"),
    ("h8_bit_fsk2", "bit_fsk"),
    ("h9_bit_psk_cos", "bit_cos"),
    ("h10_bit_qpsk_sin", "bit_sin"),
    ("h11_ood_jammer", "ood"),
)

OUTPUT_NAMES: tuple[str, ...] = (
    "mod_vote_2",
    "mod_vote_1",
    "mod_vote_0",
    "bit_ook_pwm",
    "bit_ook_manch",
    "bit_fsk2",
    "bit_bpsk",
    "bit_qpsk_b1",
    "bit_qpsk_b0",
    "ood_vote",
)


def _binary_mi(
    bits: Sequence[int],
    targets: Sequence[int],
    weights: Sequence[float],
    active_indices: Sequence[int],
) -> float:
    """Compute weighted mutual information I(bit; target) on `active_indices`."""
    if not active_indices:
        return 0.0
    # 2x2 contingency table: c00, c01, c10, c11
    c00 = c01 = c10 = c11 = 0.0
    for i in active_indices:
        w = weights[i]
        b = bits[i]
        y = targets[i]
        if b == 0:
            if y == 0:
                c00 += w
            else:
                c01 += w
        else:
            if y == 0:
                c10 += w
            else:
                c11 += w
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
    weights: Sequence[float],
) -> float:
    """Compute conditional Shannon entropy drop H(Y | P) - H(Y | P, cand_bit)."""
    n = len(cand_bits)
    left_counts = [0.0] * (num_parts * num_classes)
    right_counts = [0.0] * (num_parts * num_classes)
    left_tot = [0.0] * num_parts
    right_tot = [0.0] * num_parts

    for i in range(n):
        p = part_ids[i]
        y = labels[i]
        w = weights[i]
        slot = p * num_classes + y
        if cand_bits[i]:
            left_counts[slot] += w
            left_tot[p] += w
        else:
            right_counts[slot] += w
            right_tot[p] += w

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
    weights: Sequence[float],
    active_indices: Sequence[int],
    *,
    k: int = FANIN_K,
    mandatory_indices: Sequence[int] = (),
    allowed_indices: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Greedily pick `K` binary wires maximizing combined conditional MI with binary target."""
    m_total = len(pool_cols)
    allowed_set = set(allowed_indices) if allowed_indices is not None else set(range(m_total))
    chosen: list[int] = []
    for idx in mandatory_indices:
        if 0 <= idx < m_total and idx not in chosen and len(chosen) < k:
            chosen.append(idx)

    sub_y = [targets[i] for i in active_indices]
    sub_w = [weights[i] for i in active_indices]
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
                gain = _conditional_multiclass_gain(
                    sub_col, part_ids, num_parts, sub_y, 2, sub_w
                )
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
    weights: Sequence[float],
    active_indices: Sequence[int],
    *,
    prior_strength: float = 2.5,
    l2_reg: float = 0.25,
) -> tuple[int, list[int], int, list[int]]:
    """Train quantized `K=6` linear neuron + empirical Bayes minterm refinement -> uint64 LUT.

    Returns `(mask_u64, quantized_weights, quantized_bias, active_sample_outputs)`.
    """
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

    # Collapse active dataset into 64 sufficient-statistic minterm counts!
    pos_cnt = [0.0] * 64
    neg_cnt = [0.0] * 64
    for i in active_indices:
        a = addrs_all[i]
        w = weights[i]
        if targets[i] == 1:
            pos_cnt[a] += w
        else:
            neg_cnt[a] += w

    tot_pos = sum(pos_cnt)
    tot_neg = sum(neg_cnt)
    pos_scale = min(5.0, max(0.25, tot_neg / max(1.0, tot_pos))) if tot_pos > 0 else 1.0
    bal_pos = [p * pos_scale for p in pos_cnt]

    # Fit L2-regularized logistic regression over the 64 minterms in <0.2 ms
    wf = [0.0] * k
    bf = 0.0
    lr = 0.45
    total_mass = max(1.0, sum(bal_pos) + tot_neg)
    for _ in range(36):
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

    # Quantize neuron weights & bias to signed 7-bit integers (scale = 16)
    q_scale = 16.0
    q_weights = [max(-63, min(63, int(round(q_scale * w_val)))) for w_val in wf]
    q_bias = max(-63, min(63, int(round(q_scale * bf))))

    # Exhaustively compile all 64 minterms into a 64-bit truth table (`uint64` mask)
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


def fit_logicnet(
    rows: Sequence[Mapping[str, Any]],
    *,
    max_thresholds_per_feature: int = 24,
) -> dict[str, Any]:
    """Fit a 16-sensor, 12-hidden-LUT6, 10-output-LUT6 Boolean LogicNet."""
    if not rows:
        raise ValueError("rows must be non-empty")

    norm = [normalize_training_row(r) for r in rows]
    n = len(norm)
    xs = [r["x"] for r in norm]
    mods = [r["mod"] for r in norm]
    b1s = [r["b1"] for r in norm]
    b0s = [r["b0"] for r in norm]
    oods = [r["ood"] for r in norm]
    weights = [r["weight"] for r in norm]
    pre_flags = [r["is_preamble"] for r in norm]
    has_stage_flags = any(p is not None for p in pre_flags)
    mod_row_ok = [
        (not has_stage_flags) or (pre_flags[i] == 1) or (mods[i] == MOD_IDLE) or (oods[i] == 1)
        for i in range(n)
    ]
    demod_row_ok = [
        (not has_stage_flags) or (pre_flags[i] == 0)
        for i in range(n)
    ]

    pools = _build_candidate_thresholds(xs, max_per_feature=max_thresholds_per_feature)
    cands: list[tuple[int, int, list[int]]] = []
    for f_idx, f_pool in enumerate(pools):
        for thresh in f_pool:
            bits = [1 if x[f_idx] <= thresh else 0 for x in xs]
            cands.append((f_idx, int(thresh), bits))

    if len(cands) < NUM_SENSORS:
        raise ValueError(f"Need at least {NUM_SENSORS} candidate thresholds, got {len(cands)}")

    # Build combined 13-outcome class ID for conditional entropy sensor selection
    action_map: dict[tuple[int, int, int], int] = {}
    joint_labels: list[int] = []
    for i in range(n):
        key = (mods[i], b1s[i], b0s[i] if mods[i] == MOD_QPSK else 0)
        if key not in action_map:
            action_map[key] = len(action_map)
        joint_labels.append(action_map[key])
    num_joint_classes = len(action_map)

    all_idx = list(range(n))
    in_domain_by_mod = {
        m: [i for i in range(n) if mods[i] == m and oods[i] == 0 and demod_row_ok[i]]
        for m in range(6)
    }
    mod_in_domain_by_mod = {
        m: [i for i in range(n) if mods[i] == m and oods[i] == 0 and mod_row_ok[i]]
        for m in range(6)
    }
    psk_indices = in_domain_by_mod[MOD_BPSK] + in_domain_by_mod[MOD_QPSK]
    mod_psk_indices = mod_in_domain_by_mod[MOD_BPSK] + mod_in_domain_by_mod[MOD_QPSK]
    cos_targets = [0] * n
    for i in in_domain_by_mod[MOD_BPSK]:
        cos_targets[i] = b1s[i]
    for i in in_domain_by_mod[MOD_QPSK]:
        cos_targets[i] = b0s[i]

    # Step 1: Seed essential task-separating sensors via task-specific mutual information
    # with maximum-margin class-centroid tie-breaking so clean bimodal tasks pick 0-centered
    # Bayes midpoints instead of leftmost boundary thresholds.
    selected_cand_ids: list[int] = []

    is_idle = [1 if mods[i] == MOD_IDLE else 0 for i in range(n)]
    is_ook = [1 if mods[i] in (MOD_OOK_PWM, MOD_OOK_MANCH) else 0 for i in range(n)]
    is_fsk = [1 if mods[i] == MOD_FSK2 else 0 for i in range(n)]
    is_qpsk = [1 if mods[i] == MOD_QPSK else 0 for i in range(n)]
    is_manch = [1 if mods[i] == MOD_OOK_MANCH else 0 for i in range(n)]

    non_idle_in_dom = [i for i in range(n) if oods[i] == 0 and mods[i] != MOD_IDLE and mod_row_ok[i]]
    const_env_in_dom = (
        mod_in_domain_by_mod[MOD_FSK2] + mod_in_domain_by_mod[MOD_BPSK] + mod_in_domain_by_mod[MOD_QPSK]
    )
    psk_pos_sin = [i for i in mod_psk_indices if xs[i][7] >= -8]
    psk_neg_sin = [i for i in mod_psk_indices if xs[i][7] <= 8]
    ook_in_dom = mod_in_domain_by_mod[MOD_OOK_PWM] + mod_in_domain_by_mod[MOD_OOK_MANCH]
    ook_pos_f2 = [i for i in ook_in_dom if xs[i][2] >= 0]
    ook_neg_f2 = [i for i in ook_in_dom if xs[i][2] <= 200]
    ook_pos_f1 = [i for i in ook_in_dom if xs[i][1] >= -12]
    ook_neg_f1 = [i for i in ook_in_dom if xs[i][1] <= 12]

    # `(subset, target_vec, allowed_feature_indices_or_None)`
    task_subsets: list[tuple[Sequence[int], Sequence[int], tuple[int, ...] | None]] = [
        (in_domain_by_mod[MOD_OOK_PWM], b1s, (1,)),
        (in_domain_by_mod[MOD_OOK_MANCH], b1s, (2,)),
        (in_domain_by_mod[MOD_FSK2], b1s, (4,)),
        (psk_indices, cos_targets, (6,)),
        (in_domain_by_mod[MOD_QPSK], b1s, (7,)),
        (all_idx, oods, (5,)),
        ([i for i in range(n) if oods[i] == 0 and mod_row_ok[i]], is_idle, (0,)),
        (non_idle_in_dom, is_ook, (3, 2)),
        (const_env_in_dom, is_fsk, (5,)),
        (psk_pos_sin, is_qpsk, (7,)),
        (psk_neg_sin, is_qpsk, (7,)),
        (mod_psk_indices, is_qpsk, (5,)),
        (ook_pos_f2, is_manch, (2,)),
        (ook_neg_f2, is_manch, (2,)),
        (ook_pos_f1, is_manch, (1,)),
        (ook_neg_f1, is_manch, (1,)),
    ]
    for sub_idx, target_vec, allowed_feats in task_subsets:
        if not sub_idx or len(selected_cand_ids) >= NUM_SENSORS:
            continue
        scored_cands: list[tuple[float, int]] = []
        best_mi = -1.0
        for cid, (f_idx, _, col) in enumerate(cands):
            if cid in selected_cand_ids:
                continue
            if allowed_feats is not None and f_idx not in allowed_feats:
                continue
            mi = _binary_mi(col, target_vec, weights, sub_idx)
            scored_cands.append((mi, cid))
            if mi > best_mi:
                best_mi = mi
        if best_mi <= 1e-6:
            continue
        # Among high-MI splits (>= 88% of peak MI), prefer the threshold closest to
        # the robust midpoint between positive and negative class medians.
        near_top = [cid for mi, cid in scored_cands if mi >= 0.88 * best_mi]
        best_cid = near_top[0]
        if len(near_top) > 1:
            best_margin_dist = float("inf")
            for cid in near_top:
                f_idx, thresh, _ = cands[cid]
                pos_vals = sorted(xs[i][f_idx] for i in sub_idx if target_vec[i] == 1)
                neg_vals = sorted(xs[i][f_idx] for i in sub_idx if target_vec[i] == 0)
                if pos_vals and neg_vals:
                    med_pos = pos_vals[len(pos_vals) // 2]
                    med_neg = neg_vals[len(neg_vals) // 2]
                    mid = 0.5 * (med_pos + med_neg)
                    dist = abs(thresh - mid)
                else:
                    dist = abs(thresh)
                if dist < best_margin_dist:
                    best_margin_dist = dist
                    best_cid = cid
        selected_cand_ids.append(best_cid)

    # Step 2: Fill remaining sensor slots up to 16 by greedy conditional entropy reduction
    # Use capped hash-bucketed partition IDs (<= 512 buckets) so all 16 steps stay exact & fast
    part_map: dict[int, int] = {0: 0}
    part_ids = [0] * n
    for cid in selected_cand_ids:
        col = cands[cid][2]
        next_map: dict[tuple[int, int], int] = {}
        for i in range(n):
            key2 = (part_ids[i], col[i])
            pid = next_map.get(key2)
            if pid is None:
                pid = len(next_map)
                next_map[key2] = pid
            part_ids[i] = pid

    while len(selected_cand_ids) < NUM_SENSORS:
        num_parts = max(part_ids) + 1
        best_cid = -1
        best_gain = -1.0
        for cid, (_, _, col) in enumerate(cands):
            if cid in selected_cand_ids:
                continue
            gain = _conditional_multiclass_gain(
                col, part_ids, num_parts, joint_labels, num_joint_classes, weights
            )
            # Small bonus for OOD conditional separation
            ood_gain = _conditional_multiclass_gain(
                col, part_ids, num_parts, oods, 2, weights
            )
            score = gain + 0.35 * ood_gain
            if score > best_gain:
                best_gain = score
                best_cid = cid
        if best_cid < 0:
            break
        selected_cand_ids.append(best_cid)
        col = cands[best_cid][2]
        next_map = {}
        for i in range(n):
            key2 = (part_ids[i], col[i])
            pid = next_map.get(key2)
            if pid is None:
                pid = len(next_map)
                next_map[key2] = pid
            part_ids[i] = pid

    # Sort sensors canonically by (feature_idx, threshold) for clean RTL readability
    selected_cand_ids.sort(key=lambda cid: (cands[cid][0], cands[cid][1]))
    sensors: list[dict[str, Any]] = []
    sensor_cols: list[list[int]] = []
    for s_id, cid in enumerate(selected_cand_ids):
        f_idx, thresh, col = cands[cid]
        sensors.append({
            "sensor_id": s_id,
            "feature_idx": f_idx,
            "feature": FEATURE_NAMES[f_idx],
            "threshold": int(thresh),
        })
        sensor_cols.append(col)

    # Step 3: Train Hidden LUT Layer (`N_hid = 12` neurons, each `K = 6` from `s[0..15]`)
    hidden_neurons: list[dict[str, Any]] = []
    hidden_cols: list[list[int]] = []

    non_env0_sensor_ids = [s["sensor_id"] for s in sensors if s["feature_idx"] != 0]

    for h_idx, (h_name, task_kind) in enumerate(HIDDEN_SPECS):
        allowed_sids: Sequence[int] | None = None
        if task_kind == "hier_active":
            t_vec = [1 if mods[i] != MOD_IDLE else 0 for i in range(n)]
            act_idx = [i for i in range(n) if oods[i] == 0 and mod_row_ok[i]] or all_idx
        elif task_kind == "hier_const_env":
            t_vec = [1 if mods[i] in (MOD_FSK2, MOD_BPSK, MOD_QPSK) else 0 for i in range(n)]
            act_idx = non_idle_in_dom or all_idx
            allowed_sids = non_env0_sensor_ids
        elif task_kind == "hier_manch":
            t_vec = [1 if mods[i] == MOD_OOK_MANCH else 0 for i in range(n)]
            act_idx = ook_in_dom or all_idx
            # Pedestal-invariant OOK-MANCH vs OOK-PWM: use relative f1_env_rel & f2_manch_delta (never raw f0_env!)
            manch_sids = [s["sensor_id"] for s in sensors if s["feature_idx"] in (1, 2, 3)]
            allowed_sids = manch_sids if len(manch_sids) >= FANIN_K else non_env0_sensor_ids
        elif task_kind == "hier_fsk":
            t_vec = [1 if mods[i] == MOD_FSK2 else 0 for i in range(n)]
            act_idx = const_env_in_dom or all_idx
            allowed_sids = non_env0_sensor_ids
        elif task_kind == "hier_qpsk":
            t_vec = [1 if mods[i] == MOD_QPSK else 0 for i in range(n)]
            act_idx = mod_psk_indices or all_idx
            allowed_sids = non_env0_sensor_ids
        elif task_kind == "hier_bpsk":
            t_vec = [1 if mods[i] == MOD_BPSK else 0 for i in range(n)]
            act_idx = const_env_in_dom or all_idx
            allowed_sids = non_env0_sensor_ids
        elif task_kind == "bit_pwm":
            t_vec = b1s
            act_idx = in_domain_by_mod[MOD_OOK_PWM] or all_idx
            allowed_sids = non_env0_sensor_ids
        elif task_kind == "bit_manch":
            t_vec = b1s
            act_idx = in_domain_by_mod[MOD_OOK_MANCH] or all_idx
            allowed_sids = non_env0_sensor_ids
        elif task_kind == "bit_fsk":
            t_vec = b1s
            act_idx = in_domain_by_mod[MOD_FSK2] or all_idx
            allowed_sids = non_env0_sensor_ids
        elif task_kind == "bit_cos":
            t_vec = cos_targets
            act_idx = psk_indices or all_idx
            allowed_sids = non_env0_sensor_ids
        elif task_kind == "bit_sin":
            t_vec = b1s
            act_idx = in_domain_by_mod[MOD_QPSK] or all_idx
            allowed_sids = non_env0_sensor_ids
        elif task_kind == "ood":
            t_vec = oods
            act_idx = all_idx
        else:
            raise ValueError(f"Unknown hidden task {task_kind}")

        fanin = _select_fanin_k(
            sensor_cols, t_vec, weights, act_idx, k=FANIN_K, allowed_indices=allowed_sids
        )
        f_cols = [sensor_cols[idx] for idx in fanin]
        mask_u64, q_w, q_b, out_col = _fit_lut6_binary_neuron(
            f_cols, t_vec, weights, act_idx, prior_strength=2.5
        )
        hidden_neurons.append({
            "neuron_id": h_idx,
            "name": h_name,
            "fanin_kind": "sensor",
            "fanin": [f"s{idx}" for idx in fanin],
            "fanin_sensor_ids": list(fanin),
            "quantized_weights": q_w,
            "quantized_bias": q_b,
            "lut_hex": f"0x{mask_u64:016X}",
            "ones": [m for m in range(64) if (mask_u64 >> m) & 1],
        })
        hidden_cols.append(out_col)

    # Combined wire pool for Output LUT Layer: s0..s15 (0..15) + h0..h11 (16..27)
    wire_names = [f"s{i}" for i in range(NUM_SENSORS)] + [f"h{j}" for j in range(NUM_HIDDEN)]
    wire_cols = sensor_cols + hidden_cols

    output_neurons: list[dict[str, Any]] = []

    # Step 4A: Shared 6-class Modulation Output Arbiter (`mod_vote[2..0]` sharing `(h0..h5)`)
    mod_fanin_pool_ids = tuple(NUM_SENSORS + c for c in range(6))  # h0..h5
    mod_addrs = [0] * n
    for c in range(6):
        h_col = hidden_cols[c]
        bit_m = 1 << c
        for i in range(n):
            if h_col[i]:
                mod_addrs[i] |= bit_m

    mod_totals = [0.0] * 6
    for i in range(n):
        if oods[i] == 0 and mod_row_ok[i]:
            mod_totals[mods[i]] += weights[i]
    avg_mod_tot = sum(t for t in mod_totals if t > 0) / max(1, sum(1 for t in mod_totals if t > 0))
    mod_bal = [
        min(3.5, max(0.5, avg_mod_tot / max(1.0, mod_totals[c]))) if mod_totals[c] > 0 else 1.0
        for c in range(6)
    ]

    minterm_mod_counts = [[0.0] * 6 for _ in range(64)]
    for i in range(n):
        if not mod_row_ok[i]:
            continue
        if oods[i] == 1 and mods[i] == MOD_IDLE:
            continue
        ym = mods[i]
        minterm_mod_counts[mod_addrs[i]][ym] += weights[i] * mod_bal[ym]

    mask_mod2 = 0
    mask_mod1 = 0
    mask_mod0 = 0
    for addr in range(64):
        b_active = (addr >> 0) & 1
        b_const = (addr >> 1) & 1
        b_manch = (addr >> 2) & 1
        b_fsk = (addr >> 3) & 1
        b_qpsk = (addr >> 4) & 1
        b_bpsk = (addr >> 5) & 1
        # Hierarchical tree prior over (h0..h5) for unseen minterms
        if not b_active:
            prior_mod = MOD_IDLE
        elif not b_const:
            prior_mod = MOD_OOK_MANCH if b_manch else MOD_OOK_PWM
        elif b_fsk:
            prior_mod = MOD_FSK2
        elif b_qpsk and not b_bpsk:
            prior_mod = MOD_QPSK
        elif b_bpsk and not b_qpsk:
            prior_mod = MOD_BPSK
        else:
            prior_mod = MOD_QPSK if b_qpsk else MOD_BPSK

        best_c = prior_mod
        best_s = -1.0
        for c in range(6):
            prior = 2.0 if c == prior_mod else 0.0
            sc = minterm_mod_counts[addr][c] + prior
            if sc > best_s:
                best_s = sc
                best_c = c
        if (best_c >> 2) & 1:
            mask_mod2 |= 1 << addr
        if (best_c >> 1) & 1:
            mask_mod1 |= 1 << addr
        if best_c & 1:
            mask_mod0 |= 1 << addr

    for out_offset, (out_name, mask_val) in enumerate((
        ("mod_vote_2", mask_mod2),
        ("mod_vote_1", mask_mod1),
        ("mod_vote_0", mask_mod0),
    )):
        output_neurons.append({
            "neuron_id": NUM_HIDDEN + out_offset,
            "output_slot": out_offset,
            "name": out_name,
            "fanin": [wire_names[idx] for idx in mod_fanin_pool_ids],
            "fanin_wire_ids": list(mod_fanin_pool_ids),
            "lut_hex": f"0x{mask_val:016X}",
            "ones": [m for m in range(64) if (mask_val >> m) & 1],
        })

    # Step 4B: Per-Modulation Demodulator Output LUTs + OOD Output LUT (each `K = 6`)
    demod_And_ood_specs: tuple[tuple[str, Sequence[int], Sequence[int], tuple[int, ...]], ...] = (
        ("bit_ook_pwm", b1s, in_domain_by_mod[MOD_OOK_PWM] or all_idx, (NUM_SENSORS + 6, NUM_SENSORS + 1)),
        ("bit_ook_manch", b1s, in_domain_by_mod[MOD_OOK_MANCH] or all_idx, (NUM_SENSORS + 7, NUM_SENSORS + 2)),
        ("bit_fsk2", b1s, in_domain_by_mod[MOD_FSK2] or all_idx, (NUM_SENSORS + 8, NUM_SENSORS + 3)),
        ("bit_bpsk", b1s, in_domain_by_mod[MOD_BPSK] or psk_indices or all_idx, (NUM_SENSORS + 9, NUM_SENSORS + 4)),
        ("bit_qpsk_b1", b1s, in_domain_by_mod[MOD_QPSK] or all_idx, (NUM_SENSORS + 10, NUM_SENSORS + 5)),
        ("bit_qpsk_b0", b0s, in_domain_by_mod[MOD_QPSK] or psk_indices or all_idx, (NUM_SENSORS + 9, NUM_SENSORS + 5)),
        ("ood_vote", oods, all_idx, (NUM_SENSORS + 11,)),
    )

    non_env0_wire_ids = [
        *[s["sensor_id"] for s in sensors if s["feature_idx"] != 0],
        *range(NUM_SENSORS, NUM_SENSORS + NUM_HIDDEN),
    ]
    for rel_idx, (out_name, t_vec, act_idx, mandatory) in enumerate(demod_And_ood_specs):
        out_slot = 3 + rel_idx
        allow_wires = None if out_name == "ood_vote" else non_env0_wire_ids
        fanin = _select_fanin_k(
            wire_cols,
            t_vec,
            weights,
            act_idx,
            k=FANIN_K,
            mandatory_indices=mandatory,
            allowed_indices=allow_wires,
        )
        f_cols = [wire_cols[idx] for idx in fanin]
        mask_u64, q_w, q_b, _ = _fit_lut6_binary_neuron(
            f_cols, t_vec, weights, act_idx, prior_strength=2.0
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
        "schema": LOGICNET_SCHEMA,
        "feature_names": list(FEATURE_NAMES),
        "fanin_k": FANIN_K,
        "num_sensors": NUM_SENSORS,
        "num_hidden": NUM_HIDDEN,
        "num_outputs": len(output_neurons),
        "sensors": sensors,
        "hidden_neurons": hidden_neurons,
        "output_neurons": output_neurons,
    }


def _mask_from_neuron(
    neuron: Mapping[str, Any],
    *,
    flip_minterm: int | None = None,
) -> int:
    """Decode lossless 64-bit truth-table integer mask from `lut_hex`."""
    mask = int(str(neuron["lut_hex"]), 16) & ((1 << 64) - 1)
    if flip_minterm is not None:
        if not (0 <= flip_minterm < 64):
            raise ValueError(f"minterm_idx must be in 0..63, got {flip_minterm}")
        mask ^= 1 << flip_minterm
    return mask


def evaluate_logicnet_python(
    model_dict: Mapping[str, Any],
    w: Mapping[str, int],
    locked_mod: int = MOD_IDLE,
    *,
    mutate: tuple[Any, ...] | None = None,
) -> CoreDecision:
    """Bit-exact Boolean LUT evaluation matching `emit_logicnet_sv`."""
    feats = {name: wrap_signed(int(w[name]), 14) for name in FEATURE_NAMES}
    lmod = int(locked_mod) & 0x7

    mut_neuron_id: int | None = None
    mut_minterm: int | None = None
    if mutate is not None:
        if mutate[0] != "lut_flip" or len(mutate) != 3:
            raise ValueError(f"Unsupported LogicNet mutant: {mutate!r}")
        mut_neuron_id = int(mutate[1])
        mut_minterm = int(mutate[2])

    sensors = model_dict["sensors"]
    s_bits: list[int] = []
    cmp_mask = 0
    for s_idx, sp in enumerate(sensors):
        bit = int(feats[sp["feature"]] <= int(sp["threshold"]))
        s_bits.append(bit)
        if s_idx < 16 and bit:
            cmp_mask |= 1 << s_idx

    h_bits: list[int] = []
    for hid in model_dict["hidden_neurons"]:
        nid = int(hid["neuron_id"])
        addr = 0
        for pos, s_id in enumerate(hid["fanin_sensor_ids"]):
            if s_bits[int(s_id)]:
                addr |= 1 << pos
        flip = mut_minterm if mut_neuron_id == nid else None
        mask = _mask_from_neuron(hid, flip_minterm=flip)
        h_bits.append((mask >> addr) & 1)

    wire_bits = s_bits + h_bits
    out_by_name: dict[str, int] = {}
    for out_n in model_dict["output_neurons"]:
        nid = int(out_n["neuron_id"])
        addr = 0
        for pos, w_id in enumerate(out_n["fanin_wire_ids"]):
            if wire_bits[int(w_id)]:
                addr |= 1 << pos
        flip = mut_minterm if mut_neuron_id == nid else None
        mask = _mask_from_neuron(out_n, flip_minterm=flip)
        out_by_name[str(out_n["name"])] = (mask >> addr) & 1

    mod_vote = (
        (out_by_name["mod_vote_2"] << 2)
        | (out_by_name["mod_vote_1"] << 1)
        | out_by_name["mod_vote_0"]
    )
    active_mod = lmod if lmod != MOD_IDLE else mod_vote

    if active_mod == MOD_OOK_PWM:
        b1, b0 = out_by_name["bit_ook_pwm"], 0
    elif active_mod == MOD_OOK_MANCH:
        b1, b0 = out_by_name["bit_ook_manch"], 0
    elif active_mod == MOD_FSK2:
        b1, b0 = out_by_name["bit_fsk2"], 0
    elif active_mod == MOD_BPSK:
        b1, b0 = out_by_name["bit_bpsk"], 0
    elif active_mod == MOD_QPSK:
        b1 = out_by_name["bit_qpsk_b1"]
        b0 = out_by_name["bit_qpsk_b0"]
    else:
        b1, b0 = 0, 0

    return CoreDecision(
        mod_vote=mod_vote,
        bit_b1=b1,
        bit_b0=b0,
        ood_vote=out_by_name["ood_vote"],
        cmp_mask=cmp_mask,
    )
