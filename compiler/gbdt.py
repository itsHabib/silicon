"""Pure-Python Deterministic Oblivious GBDT Ensemble Trainer & Integer Quantizer.

Trains a multi-output Oblivious Decision Tree Ensemble (symmetric depth `D = 4`)
using quantization-aware second-order gradient boosting (softmax cross-entropy for
6-class modulation classification + binary logistic loss for per-modulation bit
demodulators and OOD jammer detection) over the 8 CFO-compensated & burst-relative
DSP streaming features `f0_env .. f7_psk_sin`.

Hardware mapping:
  - Shared Threshold Comparator Bank (`<= 16..20` deduplicated `signed [13:0]` `<=`
    comparators; top 16 active comparators exposed directly on `cmp_mask [15:0]`).
  - Depth-4 symmetric oblivious trees: 4 comparator bits `{c3, c2, c1, c0}` form a
    4-bit address `idx in 0..15` into 16 `signed [7:0]` leaf weights (`1 SB_LUT4`
    per non-constant bit on iCE40).
  - Balanced `signed [10:0]` integer adder trees with mathematically guaranteed
    zero overflow, strict `>` tournament `argmax` for `mod_vote [2:0]`, and
    `locked_mod` / `mod_vote` multiplexer for `bit_b1`, `bit_b0`, plus `ood_vote`.
"""

from __future__ import annotations

from bisect import bisect_left
import math
from typing import Any, Mapping, Sequence

from sdr.dsp_ref import CoreDecision, FEATURE_NAMES, clamp_signed, wrap_signed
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

GBDT_SCHEMA = "silicon-lab-m2/oblivious-gbdt-v1"

# 13 scalar scoring heads in fixed order:
#   0..5 : modulation logits (MOD_IDLE .. MOD_QPSK)
#   6    : OOK_PWM bit_b1 log-odds
#   7    : OOK_MANCH bit_b1 log-odds
#   8    : FSK2 bit_b1 log-odds
#   9    : BPSK bit_b1 log-odds
#   10   : QPSK bit_b1 (MSB) log-odds
#   11   : QPSK bit_b0 (LSB) log-odds
#   12   : OOD jammer anomaly log-odds
HEAD_NAMES: tuple[str, ...] = (
    "mod_0_idle",
    "mod_1_ook_pwm",
    "mod_2_ook_manch",
    "mod_3_fsk2",
    "mod_4_bpsk",
    "mod_5_qpsk",
    "bit_ook_pwm",
    "bit_ook_manch",
    "bit_fsk2",
    "bit_bpsk",
    "bit_qpsk_b1",
    "bit_qpsk_b0",
    "ood_vote",
)

MOD_HEAD_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
BIT_HEAD_BY_MOD: dict[int, tuple[int, ...]] = {
    MOD_OOK_PWM: (6,),
    MOD_OOK_MANCH: (7,),
    MOD_FSK2: (8,),
    MOD_BPSK: (9,),
    MOD_QPSK: (10, 11),
}
OOD_HEAD_INDEX = 12

QUANT_SCALE = 28.0  # Fixed-point integer units per unit log-odds
LEAF_INT_MAX = 96   # Strictly inside signed [7:0] [-127..127]; 9 * 96 = 864 < 1023 (0 overflow)


def normalize_training_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a flexible symbol record into 8 signed-14b features + labels."""
    src = row.get("w") or row.get("features") or row.get("state") or row
    feats = tuple(wrap_signed(int(src[name]), 14) for name in FEATURE_NAMES)

    raw_mod = row.get("mod_class", row.get("true_mod", row.get("mod_vote", row.get("mod", MOD_IDLE))))
    mod_id = MOD_BY_NAME[raw_mod] if isinstance(raw_mod, str) else int(raw_mod)
    if not (0 <= mod_id <= 5):
        raise ValueError(f"mod_class must be in 0..5, got {mod_id}")

    b1 = int(row.get("bit_b1", row.get("true_b1", row.get("b1", row.get("bit", 0))))) & 1
    b0 = int(row.get("bit_b0", row.get("true_b0", row.get("b0", 0)))) & 1
    if mod_id != MOD_QPSK:
        b0 = 0
    if mod_id == MOD_IDLE:
        b1, b0 = 0, 0
    ood = int(bool(row.get("ood_vote", row.get("true_ood", row.get("ood", row.get("is_ood", 0))))))
    weight = float(row.get("sample_weight", 1.0))
    raw_pre = row.get("is_preamble", None)
    return {
        "x": feats,
        "mod": mod_id,
        "b1": b1,
        "b0": b0,
        "ood": ood,
        "weight": weight,
        "is_preamble": None if raw_pre is None else int(bool(raw_pre)),
    }


def _build_candidate_thresholds(
    xs: Sequence[tuple[int, ...]],
    max_per_feature: int = 24,
) -> list[tuple[int, ...]]:
    """Build deterministic integer threshold grids across `f0_env..f7_psk_sin`."""
    n = len(xs)
    pools: list[tuple[int, ...]] = []
    anchor_hints: dict[int, tuple[int, ...]] = {
        0: (64, 70, 120, 150, 185, 250, 340),
        1: (-60, -24, -8, 0, 8, 24, 60),
        2: (-220, -110, -40, 0, 40, 110, 220),
        3: (32, 64, 78, 96, 115, 140),
        4: (-200, -90, -25, 0, 25, 90, 200),
        5: (28, 42, 56, 75, 115, 145, 260, 390, 415),
        6: (-168, -40, 0, 40, 168),
        7: (-168, -92, 0, 92, 168),
    }
    for f_idx in range(len(FEATURE_NAMES)):
        col = sorted(row[f_idx] for row in xs)
        lo_v, hi_v = col[0], col[-1]
        cands: set[int] = set()
        if lo_v < hi_v:
            steps = max(8, max_per_feature - len(anchor_hints.get(f_idx, ())))
            for q in range(1, steps + 1):
                pos = min(n - 1, max(0, int(round(q * (n - 1) / (steps + 1)))))
                v = col[pos]
                # Use midpoint to next distinct value if available
                nxt_pos = pos + 1
                while nxt_pos < n and col[nxt_pos] == v:
                    nxt_pos += 1
                if nxt_pos < n:
                    mid = (v + col[nxt_pos]) // 2
                else:
                    mid = v
                if lo_v <= mid < hi_v:
                    cands.add(max(-8191, min(8191, int(mid))))
        for h_val in anchor_hints.get(f_idx, ()):
            if lo_v <= h_val < hi_v:
                cands.add(max(-8191, min(8191, int(h_val))))
        if not cands:
            cands.add(max(-8191, min(8191, int(lo_v))))
        ordered = sorted(cands)
        if len(ordered) > max_per_feature:
            # Deterministic uniform subsample preserving endpoints & zero-nearest
            keep: set[int] = {ordered[0], ordered[-1]}
            zero_near = min(ordered, key=lambda v: abs(v))
            keep.add(zero_near)
            rem = max_per_feature - len(keep)
            for k in range(rem):
                idx = int(round((k + 0.5) * (len(ordered) - 1) / max(1, rem)))
                keep.add(ordered[idx])
            ordered = sorted(keep)
        pools.append(tuple(ordered))
    return pools


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 35.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -35.0))
    return ez / (1.0 + ez)


def fit_gbdt(
    rows: Sequence[Mapping[str, Any]],
    *,
    n_mod_trees: int = 8,
    n_demod_trees: int = 4,
    depth: int = 4,
    learning_rate: float = 0.35,
    l2_reg: float = 2.0,
    reuse_bonus: float = 0.08,
    max_unique_comparators: int = 20,
    max_thresholds_per_feature: int = 24,
) -> dict[str, Any]:
    """Fit a deterministic multi-output Oblivious GBDT ensemble and quantize to integer RTL."""
    if not rows:
        raise ValueError("rows must be non-empty")
    if depth != 4:
        raise ValueError(f"Hardware LUT4 leaf contract requires depth=4, got {depth}")
    if max(n_mod_trees, n_demod_trees) > 9 or (n_mod_trees + n_demod_trees) < 1:
        raise ValueError("Per-head tree count must be in 1..9 for signed [10:0] safety")
    total_trees = n_mod_trees + n_demod_trees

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
    n_feats = len(FEATURE_NAMES)
    # Pre-bin every sample for O(N) exact histogram split evaluation:
    # bin_f == k  iff  t_{k-1} < x_f <= t_k, so (x_f <= t_k) <=> (bin_f <= k).
    sample_bins: list[tuple[int, ...]] = [
        tuple(bisect_left(pools[f], x[f]) for f in range(n_feats))
        for x in xs
    ]

    # Compute class balancing weights so rare classes (e.g. IDLE / OOD) aren't drowned
    mod_counts = [0.0] * 6
    for i in range(n):
        mod_counts[mods[i]] += weights[i]
    mean_mod_count = sum(c for c in mod_counts if c > 0) / max(1, sum(1 for c in mod_counts if c > 0))
    mod_class_w = [
        min(3.5, max(0.5, mean_mod_count / max(1.0, mod_counts[c]))) if mod_counts[c] > 0 else 1.0
        for c in range(6)
    ]

    ood_pos = sum(weights[i] for i in range(n) if oods[i] == 1)
    ood_neg = sum(weights[i] for i in range(n) if oods[i] == 0)
    ood_pos_w = 1.25 if ood_pos > 0 else 1.0

    # Initialize quantized signed [7:0] head biases
    n_heads = len(HEAD_NAMES)
    biases = [0] * n_heads
    if ood_pos > 0 and ood_neg > 0:
        p0 = max(0.02, min(0.98, (ood_pos * ood_pos_w) / (ood_pos * ood_pos_w + ood_neg)))
        biases[OOD_HEAD_INDEX] = max(-64, min(64, int(round(QUANT_SCALE * math.log(p0 / (1.0 - p0))))))
    else:
        biases[OOD_HEAD_INDEX] = -48

    # Running integer accumulator acc[h][i] matching hardware signed [10:0]
    acc: list[list[int]] = [[biases[h]] * n for h in range(n_heads)]

    # Schedule focused depth-4 oblivious trees across each RF sub-problem + global refinement
    schedule: list[str] = []
    if n_mod_trees >= 4 and n_demod_trees >= 2:
        schedule.extend([
            "mod_ood",
            "demod_ook_fsk",
            "demod_psk",
            "mod_bpsk_qpsk",
            "mod_ook_pair",
            "mod_const_vs_ook",
        ])
        m_rem = n_mod_trees - 4
        d_rem = n_demod_trees - 2
        d_idx = 0
        while m_rem > 0 or d_rem > 0:
            if m_rem > 0:
                schedule.append("mod_bpsk_qpsk" if (m_rem == 2) else "mod_ood")
                m_rem -= 1
            if d_rem > 0:
                schedule.append("demod_psk" if (d_idx % 2 == 1) else "demod_ook_fsk")
                d_rem -= 1
                d_idx += 1
    else:
        m_rem, d_rem, d_idx = n_mod_trees, n_demod_trees, 0
        while m_rem > 0 or d_rem > 0:
            if m_rem > 0:
                schedule.append("mod_ood")
                m_rem -= 1
            if d_rem > 0:
                schedule.append("demod_psk" if (d_idx % 2 == 1) else "demod_ook_fsk")
                d_rem -= 1
                d_idx += 1

    # Balance demodulator head weights inversely to per-modulation active row mass
    demod_mod_mass: dict[int, float] = {m: 0.0 for m in (1, 2, 3, 4, 5)}
    for i in range(n):
        if oods[i] == 0 and 1 <= mods[i] <= 5:
            demod_mod_mass[mods[i]] += weights[i]
    mean_demod_mass = sum(v for v in demod_mod_mass.values() if v > 0) / max(
        1, sum(1 for v in demod_mod_mass.values() if v > 0)
    )
    demod_mod_scale = {
        m: (min(4.0, max(0.4, mean_demod_mass / max(1.0, demod_mod_mass[m]))) if demod_mod_mass[m] > 0 else 1.0)
        for m in (1, 2, 3, 4, 5)
    }

    used_comparators: dict[tuple[int, int], int] = {}  # (feat_idx, thresh) -> usage_count
    trees: list[dict[str, Any]] = []
    inv_scale = 1.0 / QUANT_SCALE

    for tree_idx, role in enumerate(schedule):
        is_mod_role = role in ("mod_ood", "mod_bpsk_qpsk", "mod_ook_pair", "mod_const_vs_ook")
        allowed_mods: set[int] | None = None
        if role == "mod_ood":
            active_heads = (*MOD_HEAD_INDICES, OOD_HEAD_INDEX)
            head_gain_weights = {
                0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0,
                OOD_HEAD_INDEX: 0.85,
            }
        elif role == "mod_bpsk_qpsk":
            # Focus split selection on constant-envelope subset so FSK2 + 2-sided f7_psk_sin band co-occur
            active_heads = (*MOD_HEAD_INDICES, OOD_HEAD_INDEX)
            allowed_mods = {MOD_FSK2, MOD_BPSK, MOD_QPSK}
            head_gain_weights = {
                0: 0.0, 1: 0.0, 2: 0.0, 3: 1.4, 4: 1.6, 5: 1.6,
                OOD_HEAD_INDEX: 0.0,
            }
        elif role == "mod_ook_pair":
            active_heads = (*MOD_HEAD_INDICES, OOD_HEAD_INDEX)
            allowed_mods = {MOD_IDLE, MOD_OOK_PWM, MOD_OOK_MANCH}
            head_gain_weights = {
                0: 0.5, 1: 1.5, 2: 1.5, 3: 0.0, 4: 0.0, 5: 0.0,
                OOD_HEAD_INDEX: 0.0,
            }
        elif role == "mod_const_vs_ook":
            active_heads = (*MOD_HEAD_INDICES, OOD_HEAD_INDEX)
            head_gain_weights = {
                0: 0.4, 1: 1.2, 2: 1.2, 3: 1.3, 4: 1.2, 5: 1.2,
                OOD_HEAD_INDEX: 0.3,
            }
        elif role == "demod_ook_fsk":
            active_heads = (6, 7, 8, 9, 10, 11)
            head_gain_weights = {6: 1.0, 7: 1.0, 8: 1.0, 9: 0.0, 10: 0.0, 11: 0.0}
        else:
            active_heads = (6, 7, 8, 9, 10, 11)
            head_gain_weights = {6: 0.0, 7: 0.0, 8: 0.0, 9: 0.75, 10: 1.5, 11: 0.75}

        # Compute exact negative gradients g[h][i] and Newton Hessians hh[h][i]
        grads: dict[int, list[float]] = {h: [0.0] * n for h in active_heads}
        hess: dict[int, list[float]] = {h: [0.0] * n for h in active_heads}
        split_mask = [
            ((mod_row_ok[i] if is_mod_role else demod_row_ok[i]))
            and ((allowed_mods is None) or (mods[i] in allowed_mods and oods[i] == 0))
            for i in range(n)
        ]

        if is_mod_role:
            acc0, acc1, acc2, acc3, acc4, acc5 = acc[0], acc[1], acc[2], acc[3], acc[4], acc[5]
            acc_ood = acc[OOD_HEAD_INDEX]
            g_ood = grads[OOD_HEAD_INDEX]
            h_ood = hess[OOD_HEAD_INDEX]
            for i in range(n):
                wi = weights[i]
                yi_ood = oods[i]
                w_ood = wi * (ood_pos_w if yi_ood == 1 else 1.0)
                p_ood = _sigmoid(acc_ood[i] * inv_scale)
                g_ood[i] = w_ood * (yi_ood - p_ood)
                h_ood[i] = w_ood * max(0.02, p_ood * (1.0 - p_ood))

                if not mod_row_ok[i]:
                    continue
                ym = mods[i]
                w_mod = wi * mod_class_w[ym] * (0.25 if yi_ood == 1 else 1.0)
                s0 = acc0[i] * inv_scale
                s1 = acc1[i] * inv_scale
                s2 = acc2[i] * inv_scale
                s3 = acc3[i] * inv_scale
                s4 = acc4[i] * inv_scale
                s5 = acc5[i] * inv_scale
                m_max = max(s0, s1, s2, s3, s4, s5)
                e0 = math.exp(s0 - m_max)
                e1 = math.exp(s1 - m_max)
                e2 = math.exp(s2 - m_max)
                e3 = math.exp(s3 - m_max)
                e4 = math.exp(s4 - m_max)
                e5 = math.exp(s5 - m_max)
                inv_z = 1.0 / (e0 + e1 + e2 + e3 + e4 + e5)
                probs = (e0 * inv_z, e1 * inv_z, e2 * inv_z, e3 * inv_z, e4 * inv_z, e5 * inv_z)
                for c in range(6):
                    pc = probs[c]
                    target_c = 1.0 if ym == c else 0.0
                    grads[c][i] = w_mod * (target_c - pc)
                    hess[c][i] = w_mod * max(0.02, pc * (1.0 - pc))
        else:
            for i in range(n):
                if oods[i] == 1 or not demod_row_ok[i]:
                    continue
                ym = mods[i]
                if ym == MOD_IDLE:
                    continue
                wi = weights[i] * demod_mod_scale[ym]
                if ym == MOD_QPSK:
                    for h_id, target_bit in ((10, b1s[i]), (11, b0s[i])):
                        p = _sigmoid(acc[h_id][i] * inv_scale)
                        grads[h_id][i] = wi * (target_bit - p)
                        hess[h_id][i] = wi * max(0.02, p * (1.0 - p))
                else:
                    h_id = BIT_HEAD_BY_MOD[ym][0]
                    target_bit = b1s[i]
                    p = _sigmoid(acc[h_id][i] * inv_scale)
                    grads[h_id][i] = wi * (target_bit - p)
                    hess[h_id][i] = wi * max(0.02, p * (1.0 - p))

        # Grow symmetric oblivious tree of depth 4:
        # prefix_idx[i] holds {c_{d-1}..c_0} after d splits; at depth d we place bit d (`<< d`).
        prefix_idx = [0] * n
        chosen_splits: list[tuple[int, int]] = []
        tree_used_splits: set[tuple[int, int]] = set()

        for d in range(depth):
            num_buckets = 1 << d
            split_heads = [h for h in active_heads if head_gain_weights[h] > 0.0]
            # Parent totals per (head, bucket) on split-active rows
            parent_g: dict[int, list[float]] = {h: [0.0] * num_buckets for h in split_heads}
            parent_h: dict[int, list[float]] = {h: [0.0] * num_buckets for h in split_heads}
            for h in split_heads:
                gh = grads[h]
                hh = hess[h]
                pg = parent_g[h]
                ph = parent_h[h]
                for i in range(n):
                    if not split_mask[i]:
                        continue
                    b = prefix_idx[i]
                    pg[b] += gh[i]
                    ph[b] += hh[i]

            parent_score: dict[int, list[float]] = {
                h: [
                    (parent_g[h][b] * parent_g[h][b]) / (parent_h[h][b] + l2_reg)
                    for b in range(num_buckets)
                ]
                for h in split_heads
            }

            bank_full = len(used_comparators) >= max_unique_comparators
            best_gain = -1.0
            best_split: tuple[int, int] | None = None

            if role == "demod_psk":
                role_feats: tuple[int, ...] = (6, 7)
            elif role == "demod_ook_fsk":
                role_feats = (0, 1, 2, 4)
            else:
                role_feats = tuple(range(n_feats))

            for f_idx in role_feats:
                f_pool = pools[f_idx]
                m_bins = len(f_pool) + 1
                hist_g: dict[int, list[float]] = {
                    h: [0.0] * (num_buckets * m_bins) for h in split_heads
                }
                hist_h: dict[int, list[float]] = {
                    h: [0.0] * (num_buckets * m_bins) for h in split_heads
                }
                for i in range(n):
                    if not split_mask[i]:
                        continue
                    slot = prefix_idx[i] * m_bins + sample_bins[i][f_idx]
                    for h in split_heads:
                        hist_g[h][slot] += grads[h][i]
                        hist_h[h][slot] += hess[h][i]

                run_g: dict[int, list[float]] = {h: [0.0] * num_buckets for h in split_heads}
                run_h: dict[int, list[float]] = {h: [0.0] * num_buckets for h in split_heads}

                for k, thresh in enumerate(f_pool):
                    cand = (f_idx, thresh)
                    for h in split_heads:
                        rg = run_g[h]
                        rh = run_h[h]
                        hg = hist_g[h]
                        hh_f = hist_h[h]
                        for b in range(num_buckets):
                            slot = b * m_bins + k
                            rg[b] += hg[slot]
                            rh[b] += hh_f[slot]

                    if cand in tree_used_splits:
                        continue
                    if bank_full and cand not in used_comparators:
                        continue

                    raw_gain = 0.0
                    for h in split_heads:
                        wh = head_gain_weights[h]
                        rg = run_g[h]
                        rh = run_h[h]
                        pg = parent_g[h]
                        ph = parent_h[h]
                        ps = parent_score[h]
                        h_gain = 0.0
                        for b in range(num_buckets):
                            gl = rg[b]
                            hl = rh[b]
                            gr = pg[b] - gl
                            hr = ph[b] - hl
                            h_gain += (
                                (gl * gl) / (hl + l2_reg)
                                + (gr * gr) / (hr + l2_reg)
                                - ps[b]
                            )
                        raw_gain += wh * h_gain

                    eff_gain = raw_gain * (1.0 + reuse_bonus if cand in used_comparators else 1.0)
                    if eff_gain > best_gain:
                        best_gain = eff_gain
                        best_split = cand

            if best_split is None:
                # Fallback to first unused comparator in bank or pool
                for cand in sorted(used_comparators.keys()):
                    if cand not in tree_used_splits:
                        best_split = cand
                        break
                if best_split is None:
                    best_split = (d % n_feats, pools[d % n_feats][0])

            chosen_splits.append(best_split)
            tree_used_splits.add(best_split)
            used_comparators[best_split] = used_comparators.get(best_split, 0) + 1

            sf, st = best_split
            bit_val = 1 << d
            for i in range(n):
                if xs[i][sf] <= st:
                    prefix_idx[i] |= bit_val

        # Compute quantized `signed [7:0]` vector leaves across all 16 minterms `0..15`
        num_leaves = 1 << depth  # 16
        leaf_tables: dict[str, list[int]] = {}
        for h in active_heads:
            sum_g = [0.0] * num_leaves
            sum_h = [0.0] * num_leaves
            gh = grads[h]
            hh = hess[h]
            for i in range(n):
                lf = prefix_idx[i]
                sum_g[lf] += gh[i]
                sum_h[lf] += hh[i]
            q_leaves = [0] * num_leaves
            # Friedman K-class LogitBoost Newton step multiplier (K / (K - 1) = 1.2 for 6-class softmax)
            step_mult = 1.25 if (is_mod_role and h in MOD_HEAD_INDICES) else 1.15
            for lf in range(num_leaves):
                if sum_h[lf] > 1e-9:
                    step_f = learning_rate * step_mult * (sum_g[lf] / (sum_h[lf] + l2_reg))
                    q_val = int(round(QUANT_SCALE * step_f))
                    q_leaves[lf] = max(-LEAF_INT_MAX, min(LEAF_INT_MAX, q_val))
            leaf_tables[HEAD_NAMES[h]] = q_leaves
            # Quantization-aware accumulator update: exact integer feedback!
            acc_h = acc[h]
            for i in range(n):
                acc_h[i] += q_leaves[prefix_idx[i]]

        trees.append({
            "tree_id": tree_idx,
            "role": role,
            "splits": [
                {
                    "level": d,
                    "feature_idx": sf,
                    "feature": FEATURE_NAMES[sf],
                    "threshold": int(st),
                }
                for d, (sf, st) in enumerate(chosen_splits)
            ],
            "leaves": leaf_tables,
        })

    # Build canonical Shared Threshold Comparator Bank ordered by usage desc, then (feature_idx, threshold)
    sorted_shared = sorted(
        used_comparators.items(),
        key=lambda kv: (-kv[1], kv[0][0], kv[0][1]),
    )
    shared_bank: list[dict[str, Any]] = []
    comp_id_map: dict[tuple[int, int], int] = {}
    for cid, ((sf, st), cnt) in enumerate(sorted_shared):
        comp_id_map[(sf, st)] = cid
        shared_bank.append({
            "comp_id": cid,
            "feature_idx": sf,
            "feature": FEATURE_NAMES[sf],
            "threshold": int(st),
            "usage_count": cnt,
        })

    for tree in trees:
        for sp in tree["splits"]:
            sp["shared_comp_id"] = comp_id_map[(sp["feature_idx"], sp["threshold"])]

    raw_comparator_slots = total_trees * depth
    unique_comparator_count = len(shared_bank)

    model_dict: dict[str, Any] = {
        "schema": GBDT_SCHEMA,
        "feature_names": list(FEATURE_NAMES),
        "head_names": list(HEAD_NAMES),
        "depth": depth,
        "total_trees": total_trees,
        "n_mod_trees": n_mod_trees,
        "n_demod_trees": n_demod_trees,
        "quant_scale": QUANT_SCALE,
        "head_biases": {HEAD_NAMES[h]: int(biases[h]) for h in range(n_heads)},
        "shared_comparators": shared_bank,
        "raw_comparator_count": raw_comparator_slots,
        "unique_comparator_count": unique_comparator_count,
        "deduplicated_comparators_saved": raw_comparator_slots - unique_comparator_count,
        "trees": trees,
    }
    return model_dict


def evaluate_gbdt_python(
    model_dict: Mapping[str, Any],
    w: Mapping[str, int],
    locked_mod: int = MOD_IDLE,
    *,
    mutate: tuple[Any, ...] | None = None,
) -> CoreDecision:
    """Bit-exact integer hardware evaluation matching `emit_gbdt_sv`."""
    feats = {name: wrap_signed(int(w[name]), 14) for name in FEATURE_NAMES}
    lmod = int(locked_mod) & 0x7

    mut_kind = mutate[0] if mutate else None
    mut_arg = mutate[1] if mutate and len(mutate) > 1 else None

    shared = model_dict["shared_comparators"]
    comp_bits: dict[int, int] = {}
    for comp in shared:
        cid = int(comp["comp_id"])
        val = feats[comp["feature"]]
        thr = int(comp["threshold"])
        if mut_kind == "cmp_lt" and cid == int(mut_arg):
            comp_bits[cid] = int(val < thr)
        else:
            comp_bits[cid] = int(val <= thr)

    cmp_mask = 0
    for bit_pos in range(min(16, len(shared))):
        if comp_bits[bit_pos]:
            cmp_mask |= 1 << bit_pos

    biases = model_dict["head_biases"]
    scores: dict[str, int] = {
        h_name: wrap_signed(int(biases[h_name]), 11)
        for h_name in HEAD_NAMES
    }

    for tree in model_dict["trees"]:
        tid = int(tree["tree_id"])
        idx = 0
        for sp in tree["splits"]:
            lvl = int(sp["level"])
            c_bit = comp_bits[int(sp["shared_comp_id"])]
            idx |= (c_bit & 1) << lvl

        drop_sign_here = (mut_kind == "drop_sign" and tid == int(mut_arg))
        for h_name, table in tree["leaves"].items():
            raw_leaf = clamp_signed(int(table[idx]), 8)
            if drop_sign_here:
                leaf_ext = raw_leaf & 0xFF  # unsigned zero-extension {3'b000, leaf[7:0]}
            else:
                leaf_ext = raw_leaf
            scores[h_name] = wrap_signed(scores[h_name] + leaf_ext, 11)

    mod_scores = [scores[HEAD_NAMES[c]] for c in range(6)]
    best_mod = 0
    best_score = mod_scores[0]
    for c in range(1, 6):
        if mod_scores[c] > best_score:
            best_score = mod_scores[c]
            best_mod = c

    active_mod = lmod if lmod != MOD_IDLE else best_mod
    if active_mod == MOD_OOK_PWM:
        b1, b0 = int(scores["bit_ook_pwm"] > 0), 0
    elif active_mod == MOD_OOK_MANCH:
        b1, b0 = int(scores["bit_ook_manch"] > 0), 0
    elif active_mod == MOD_FSK2:
        b1, b0 = int(scores["bit_fsk2"] > 0), 0
    elif active_mod == MOD_BPSK:
        b1, b0 = int(scores["bit_bpsk"] > 0), 0
    elif active_mod == MOD_QPSK:
        b1 = int(scores["bit_qpsk_b1"] > 0)
        b0 = int(scores["bit_qpsk_b0"] > 0)
    else:
        b1, b0 = 0, 0

    ood_vote = int(scores["ood_vote"] > 0)
    return CoreDecision(
        mod_vote=best_mod,
        bit_b1=b1,
        bit_b0=b0,
        ood_vote=ood_vote,
        cmp_mask=cmp_mask,
    )
