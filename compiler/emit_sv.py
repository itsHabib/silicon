"""Synthesizable SystemVerilog Compiler, LUT-Sharing Analyzer & Parity/Mutant Verifier.

Emits `module decision_core (...)` matching the frozen M2 Decision Core port contract
with zero DSP multipliers (`0` `*` operators / `0` multiplier cells):
  - `emit_gbdt_sv`: Oblivious depth-4 GBDT compiler with toggleable Shared Threshold
    Comparator Bank (`share_comparators=True` vs `False`), 4-input LUT leaf ROMs,
    explicit balanced `signed [10:0]` adder trees, tournament `argmax`, and planted
    compiler mutants `("cmp_lt", comp_idx)` and `("drop_sign", tree_idx)`.
  - `emit_logicnet_sv`: Direct `K = 6` truth-table LUT-LogicNet compiler with 16
    threshold comparators (`cmp_mask [15:0]`) feeding an arithmetic-free LUT fabric
    (`0` `+`/`-`/`*` operators and `0` `CARRY4`/`SB_CARRY` cells inside the LUT
    layers), plus planted mutant `("lut_flip", neuron_idx, minterm_idx)`.
  - Verification drivers using `/opt/homebrew/bin/iverilog -g2012`,
    `/opt/homebrew/bin/vvp`, and `/opt/homebrew/bin/yosys` (`synth_ice40` &
    `synth_xilinx -family xc7`) with `TMPDIR=/tmp`.
"""

from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Mapping, Sequence

from sdr.dsp_ref import CoreDecision, FEATURE_NAMES, clamp_signed, wrap_signed
from sdr.protocol import MOD_IDLE

from .gbdt import HEAD_NAMES, evaluate_gbdt_python
from .logicnet import _mask_from_neuron, evaluate_logicnet_python

PORT_DECLARATION_LINES: tuple[str, ...] = (
    "module decision_core (",
    "  input  wire signed [13:0] f0_env,",
    "  input  wire signed [13:0] f1_env_rel,",
    "  input  wire signed [13:0] f2_manch_delta,",
    "  input  wire signed [13:0] f3_env_mad,",
    "  input  wire signed [13:0] f4_dphi_rel,",
    "  input  wire signed [13:0] f5_dphi_mad,",
    "  input  wire signed [13:0] f6_psk_cos,",
    "  input  wire signed [13:0] f7_psk_sin,",
    "  input  wire signed [13:0] raw_dphi_sum16,",
    "  input  wire signed [13:0] raw_psk_cos,",
    "  input  wire signed [13:0] raw_psk_sin,",
    "  input  wire        [2:0]  locked_mod,",
    "  output wire        [2:0]  mod_vote,",
    "  output wire               bit_b1,",
    "  output wire               bit_b0,",
    "  output wire               ood_vote,",
    "  output wire        [15:0] cmp_mask",
    ");",
)


def _tool_path(binary: str) -> str:
    preferred = Path("/opt/homebrew/bin") / binary
    if preferred.is_file() and os.access(preferred, os.X_OK):
        return str(preferred)
    found = shutil.which(binary)
    if found:
        return found
    raise FileNotFoundError(f"Required EDA tool {binary!r} not found at {preferred} or on PATH")


def _sv_s14(val: int) -> str:
    v = max(-8191, min(8191, int(val)))
    return f"-14'sd{-v}" if v < 0 else f"14'sd{v}"


def _sv_s8(val: int) -> str:
    v = max(-127, min(127, clamp_signed(int(val), 8)))
    return f"-8'sd{-v}" if v < 0 else f"8'sd{v}"


def _sv_s11(val: int) -> str:
    v = max(-1023, min(1023, clamp_signed(int(val), 11)))
    return f"-11'sd{-v}" if v < 0 else f"11'sd{v}"


def _model_digest(model_dict: Mapping[str, Any]) -> str:
    blob = json.dumps(model_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _emit_balanced_adder_tree(
    lines: list[str],
    prefix: str,
    terms: Sequence[str],
    final_wire: str,
) -> None:
    """Emit a balanced binary signed [10:0] adder tree with named stage wires."""
    if not terms:
        lines.append(f"  wire signed [10:0] {final_wire} = 11'sd0;")
        return
    if len(terms) == 1:
        lines.append(f"  wire signed [10:0] {final_wire} = {terms[0]};")
        return

    current = list(terms)
    stage = 1
    while len(current) > 2:
        nxt: list[str] = []
        pair_idx = 0
        i = 0
        while i + 1 < len(current):
            w_name = f"{prefix}_add_s{stage}_{pair_idx}"
            lines.append(f"  wire signed [10:0] {w_name} = {current[i]} + {current[i + 1]};")
            nxt.append(w_name)
            pair_idx += 1
            i += 2
        if i < len(current):
            nxt.append(current[i])
        current = nxt
        stage += 1

    lines.append(f"  wire signed [10:0] {final_wire} = {current[0]} + {current[1]};")


def emit_gbdt_sv(
    model_dict: Mapping[str, Any],
    *,
    share_comparators: bool = True,
    isolate_comparators: bool = False,
    mutate: tuple[Any, ...] | None = None,
) -> str:
    """Compile a quantized Oblivious GBDT `model_dict` into synthesizable SystemVerilog."""
    shared = list(model_dict["shared_comparators"])
    trees = list(model_dict["trees"])
    biases = model_dict["head_biases"]

    mut_kind: str | None = None
    mut_idx: int | None = None
    if mutate is not None:
        if len(mutate) != 2 or mutate[0] not in ("cmp_lt", "drop_sign"):
            raise ValueError(f"Unsupported GBDT mutant specification: {mutate!r}")
        mut_kind = str(mutate[0])
        mut_idx = int(mutate[1])
        if mut_kind == "cmp_lt" and not (0 <= mut_idx < len(shared)):
            raise ValueError(f"cmp_lt comp_idx {mut_idx} out of range 0..{len(shared) - 1}")
        if mut_kind == "drop_sign" and not (0 <= mut_idx < len(trees)):
            raise ValueError(f"drop_sign tree_idx {mut_idx} out of range 0..{len(trees) - 1}")

    lines: list[str] = [
        "// gbdt_core.sv — Compiled Oblivious GBDT Silicon Decision Core (0 DSP multipliers)",
        f"// model_sha256: {_model_digest(model_dict)}",
        f"// share_comparators: {share_comparators} "
        f"(unique={len(shared)}, raw_slots={len(trees) * 4})",
    ]
    if mutate is not None:
        lines.append(f"// PLANTED_MUTANT: {mutate!r} (verification control)")
    lines.append("")

    if not share_comparators:
        # Isolate ONLY the 48 individual 14-bit threshold comparators with keep_hierarchy
        # while keeping all leaf ROMs and adder trees identical inside decision_core
        # (and wiring cmp_mask directly from existing comparator instances with 0 duplicates).
        for tree in trees:
            tid = int(tree["tree_id"])
            for sp in tree["splits"]:
                lvl = int(sp["level"])
                cid = int(sp["shared_comp_id"])
                thr = int(sp["threshold"])
                op = "<" if (mut_kind == "cmp_lt" and cid == mut_idx) else "<="
                lines.append("(* keep_hierarchy = \"yes\" *)")
                lines.append(f"module gbdt_cmp_t{tid}_l{lvl} (")
                lines.append("  input  wire signed [13:0] x,")
                lines.append("  output wire               y")
                lines.append(");")
                lines.append(f"  assign y = (x {op} {_sv_s14(thr)});")
                lines.append("endmodule")
                lines.append("")
    elif isolate_comparators:
        # Symmetric keep_hierarchy comparator modules for exact apples-to-apples comparator-bank Yosys ablation
        for comp in shared:
            cid = int(comp["comp_id"])
            thr = int(comp["threshold"])
            op = "<" if (mut_kind == "cmp_lt" and cid == mut_idx) else "<="
            lines.append("(* keep_hierarchy = \"yes\" *)")
            lines.append(f"module gbdt_cmp_s{cid} (")
            lines.append("  input  wire signed [13:0] x,")
            lines.append("  output wire               y")
            lines.append(");")
            lines.append(f"  assign y = (x {op} {_sv_s14(thr)});")
            lines.append("endmodule")
            lines.append("")

    lines.extend(PORT_DECLARATION_LINES)
    lines.append("")

    first_unshared_wire_by_cid: dict[int, str] = {}
    if share_comparators and not isolate_comparators:
        lines.append("  // --- Shared Threshold Comparator Bank (deduplicated across all trees) ---")
        for comp in shared:
            cid = int(comp["comp_id"])
            feat = str(comp["feature"])
            thr = int(comp["threshold"])
            uses = int(comp["usage_count"])
            op = "<" if (mut_kind == "cmp_lt" and cid == mut_idx) else "<="
            lines.append(f"  // cmp_{cid}: {feat} {op} {thr} (reused across {uses} tree splits)")
            lines.append(f"  wire cmp_{cid} = ({feat} {op} {_sv_s14(thr)});")
        mask_terms = [
            f"cmp_{bit_pos}" if bit_pos < len(shared) else "1'b0"
            for bit_pos in range(15, -1, -1)
        ]
    elif share_comparators and isolate_comparators:
        lines.append("  // --- Shared Threshold Comparator Bank (isolated keep_hierarchy ablation) ---")
        for comp in shared:
            cid = int(comp["comp_id"])
            feat = str(comp["feature"])
            lines.append(f"  wire cmp_{cid};")
            lines.append(f"  gbdt_cmp_s{cid} u_cmp_s{cid} (.x({feat}), .y(cmp_{cid}));")
        mask_terms = [
            f"cmp_{bit_pos}" if bit_pos < len(shared) else "1'b0"
            for bit_pos in range(15, -1, -1)
        ]
    else:
        lines.append("  // --- Unshared Per-Tree-Level 14-Bit Threshold Comparators (48 raw instances) ---")
        for tree in trees:
            tid = int(tree["tree_id"])
            for sp in tree["splits"]:
                lvl = int(sp["level"])
                cid = int(sp["shared_comp_id"])
                feat = str(sp["feature"])
                w_name = f"c_t{tid}_l{lvl}"
                lines.append(f"  wire {w_name};")
                lines.append(f"  gbdt_cmp_t{tid}_l{lvl} u_cmp_t{tid}_l{lvl} (.x({feat}), .y({w_name}));")
                if cid not in first_unshared_wire_by_cid:
                    first_unshared_wire_by_cid[cid] = w_name
        mask_terms = [
            first_unshared_wire_by_cid.get(bit_pos, "1'b0")
            for bit_pos in range(15, -1, -1)
        ]

    lines.append(f"  assign cmp_mask = {{{', '.join(mask_terms)}}};")
    lines.append("")

    head_terms: dict[str, list[str]] = {}
    lines.append("  // --- Head Prior Biases (signed [10:0]) ---")
    for h_name in HEAD_NAMES:
        b_val = int(biases[h_name])
        b_wire = f"bias_{h_name}"
        lines.append(f"  wire signed [10:0] {b_wire} = {_sv_s11(b_val)};")
        head_terms[h_name] = [b_wire]
    lines.append("")

    lines.append("  // --- Oblivious Depth-4 LUT4 Leaf ROMs ---")
    for tree in trees:
        tid = int(tree["tree_id"])
        if share_comparators:
            c_wires = [f"cmp_{int(sp['shared_comp_id'])}" for sp in tree["splits"]]
        else:
            c_wires = [f"c_t{tid}_l{int(sp['level'])}" for sp in tree["splits"]]
        lines.append(
            f"  // tree {tid} ({tree['role']}): idx_t{tid} = {{{c_wires[3]}, {c_wires[2]}, {c_wires[1]}, {c_wires[0]}}}"
        )
        lines.append(
            f"  wire [3:0] idx_t{tid} = {{{c_wires[3]}, {c_wires[2]}, {c_wires[1]}, {c_wires[0]}}};"
        )
        for h_name, table in tree["leaves"].items():
            leaf_reg = f"t{tid}_{h_name}"
            lines.append(f"  reg signed [7:0] {leaf_reg};")
            lines.append("  always_comb begin")
            lines.append(f"    case (idx_t{tid})")
            for m_idx in range(16):
                lines.append(f"      4'd{m_idx}: {leaf_reg} = {_sv_s8(table[m_idx])};")
            lines.append(f"      default: {leaf_reg} = 8'sd0;")
            lines.append("    endcase")
            lines.append("  end")
            ext_wire = f"{leaf_reg}_ext"
            if mut_kind == "drop_sign" and tid == mut_idx:
                lines.append(
                    f"  wire signed [10:0] {ext_wire} = {{3'b000, {leaf_reg}[7:0]}}; // MUTANT drop_sign"
                )
            else:
                lines.append(
                    f"  wire signed [10:0] {ext_wire} = {{{{3{{{leaf_reg}[7]}}}}, {leaf_reg}}};"
                )
            head_terms[h_name].append(ext_wire)
        lines.append("")

    lines.append("  // --- Balanced Signed [10:0] Adder Trees ---")
    for h_name in HEAD_NAMES:
        _emit_balanced_adder_tree(lines, f"sum_{h_name}", head_terms[h_name], f"score_{h_name}")
    lines.append("")

    lines.extend([
        "  // --- Balanced 3-Stage Strict '>' Tournament Argmax for mod_vote [2:0] ---",
        "  wire signed [10:0] best_s01 = (score_mod_1_ook_pwm > score_mod_0_idle) ? score_mod_1_ook_pwm : score_mod_0_idle;",
        "  wire        [2:0]  best_m01 = (score_mod_1_ook_pwm > score_mod_0_idle) ? 3'd1 : 3'd0;",
        "  wire signed [10:0] best_s23 = (score_mod_3_fsk2 > score_mod_2_ook_manch) ? score_mod_3_fsk2 : score_mod_2_ook_manch;",
        "  wire        [2:0]  best_m23 = (score_mod_3_fsk2 > score_mod_2_ook_manch) ? 3'd3 : 3'd2;",
        "  wire signed [10:0] best_s45 = (score_mod_5_qpsk > score_mod_4_bpsk) ? score_mod_5_qpsk : score_mod_4_bpsk;",
        "  wire        [2:0]  best_m45 = (score_mod_5_qpsk > score_mod_4_bpsk) ? 3'd5 : 3'd4;",
        "  wire signed [10:0] best_s03 = (best_s23 > best_s01) ? best_s23 : best_s01;",
        "  wire        [2:0]  best_m03 = (best_s23 > best_s01) ? best_m23 : best_m01;",
        "  assign mod_vote = (best_s45 > best_s03) ? best_m45 : best_m03;",
        "",
        "  // --- Active Modulation Demodulator Head Multiplexer & OOD Gate ---",
        "  wire [2:0] active_mod = (locked_mod != 3'd0) ? locked_mod : mod_vote;",
        "  wire dec_pwm    = (score_bit_ook_pwm > 11'sd0);",
        "  wire dec_manch  = (score_bit_ook_manch > 11'sd0);",
        "  wire dec_fsk    = (score_bit_fsk2 > 11'sd0);",
        "  wire dec_bpsk   = (score_bit_bpsk > 11'sd0);",
        "  wire dec_qpsk_1 = (score_bit_qpsk_b1 > 11'sd0);",
        "  wire dec_qpsk_0 = (score_bit_qpsk_b0 > 11'sd0);",
        "  assign bit_b1 = (active_mod == 3'd1) ? dec_pwm :",
        "                  (active_mod == 3'd2) ? dec_manch :",
        "                  (active_mod == 3'd3) ? dec_fsk :",
        "                  (active_mod == 3'd4) ? dec_bpsk :",
        "                  (active_mod == 3'd5) ? dec_qpsk_1 : 1'b0;",
        "  assign bit_b0 = (active_mod == 3'd5) ? dec_qpsk_0 : 1'b0;",
        "  assign ood_vote = (score_ood_vote > 11'sd0);",
        "endmodule",
        "",
    ])
    return "\n".join(lines)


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


def emit_logicnet_sv(
    model_dict: Mapping[str, Any],
    *,
    mutate: tuple[Any, ...] | None = None,
) -> str:
    """Compile a `K <= 6` LUT-LogicNet `model_dict` into pure Boolean SystemVerilog."""
    sensors = list(model_dict["sensors"])
    hidden = list(model_dict["hidden_neurons"])
    outputs = list(model_dict["output_neurons"])
    total_neurons = len(hidden) + len(outputs)

    mut_neuron_id: int | None = None
    mut_minterm: int | None = None
    if mutate is not None:
        if len(mutate) != 3 or mutate[0] != "lut_flip":
            raise ValueError(f"Unsupported LogicNet mutant specification: {mutate!r}")
        mut_neuron_id = int(mutate[1])
        mut_minterm = int(mutate[2])
        if not (0 <= mut_neuron_id < total_neurons):
            raise ValueError(
                f"lut_flip neuron_idx {mut_neuron_id} out of range 0..{total_neurons - 1}"
            )
        if not (0 <= mut_minterm < 64):
            raise ValueError(f"lut_flip minterm_idx {mut_minterm} out of range 0..63")

    lines: list[str] = [
        "// logicnet_core.sv — Compiled K=6 LUT-LogicNet Silicon Decision Core (0 adders, 0 multipliers)",
        f"// model_sha256: {_model_digest(model_dict)}",
        f"// sensors={len(sensors)}, hidden_luts={len(hidden)}, output_luts={len(outputs)}",
    ]
    if mutate is not None:
        lines.append(f"// PLANTED_MUTANT: {mutate!r} (verification control)")
    lines.append("")

    # Submodule `logicnet_lut_fabric`: 100% pure Boolean truth tables (zero +, -, * operators;
    # synthesizes to 0 CARRY4 on Artix-7 and 0 SB_CARRY on iCE40).
    lines.extend([
        "module logicnet_lut_fabric (",
        "  input  wire [15:0] s,",
        "  input  wire [2:0]  locked_mod,",
        "  output wire [2:0]  mod_vote,",
        "  output wire        bit_b1,",
        "  output wire        bit_b0,",
        "  output wire        ood_vote",
        ");",
        "  // Unpack 16 sensor comparator bits",
    ])
    for s_idx in range(16):
        lines.append(f"  wire s{s_idx} = s[{s_idx}];")
    lines.append("")

    lines.append("  // Hidden K=6 Truth-Table LUT Layer")
    for hid in hidden:
        nid = int(hid["neuron_id"])
        fanin_ids = [int(x) for x in hid["fanin_sensor_ids"]]
        # MSB..LSB order {in5, in4, in3, in2, in1, in0} so bit p corresponds to fanin[p]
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
        "  assign mod_vote = {lut_mod_vote_2, lut_mod_vote_1, lut_mod_vote_0};",
        "  wire [2:0] active_mod = (locked_mod != 3'd0) ? locked_mod : mod_vote;",
        "  assign bit_b1 = (active_mod == 3'd1) ? lut_bit_ook_pwm :",
        "                  (active_mod == 3'd2) ? lut_bit_ook_manch :",
        "                  (active_mod == 3'd3) ? lut_bit_fsk2 :",
        "                  (active_mod == 3'd4) ? lut_bit_bpsk :",
        "                  (active_mod == 3'd5) ? lut_bit_qpsk_b1 : 1'b0;",
        "  assign bit_b0 = (active_mod == 3'd5) ? lut_bit_qpsk_b0 : 1'b0;",
        "  assign ood_vote = lut_ood_vote;",
        "endmodule",
        "",
    ])

    lines.extend(PORT_DECLARATION_LINES)
    lines.append("")
    lines.append("  // --- 16-Sensor Binary Threshold Comparator Layer ---")
    for sp in sensors:
        sid = int(sp["sensor_id"])
        feat = str(sp["feature"])
        thr = int(sp["threshold"])
        lines.append(f"  // s{sid}: {feat} <= {thr}")
        lines.append(f"  wire s{sid} = ({feat} <= {_sv_s14(thr)});")

    sensor_concat = ", ".join(f"s{i}" for i in range(15, -1, -1))
    lines.extend([
        f"  assign cmp_mask = {{{sensor_concat}}};",
        "",
        "  logicnet_lut_fabric u_lut_fabric (",
        "    .s(cmp_mask),",
        "    .locked_mod(locked_mod),",
        "    .mod_vote(mod_vote),",
        "    .bit_b1(bit_b1),",
        "    .bit_b0(bit_b0),",
        "    .ood_vote(ood_vote)",
        "  );",
        "endmodule",
        "",
    ])
    return "\n".join(lines)


_TB_DECISION_CORE_SV = """`timescale 1ns/1ps
module tb_decision_core;
  reg signed [13:0] f0_env;
  reg signed [13:0] f1_env_rel;
  reg signed [13:0] f2_manch_delta;
  reg signed [13:0] f3_env_mad;
  reg signed [13:0] f4_dphi_rel;
  reg signed [13:0] f5_dphi_mad;
  reg signed [13:0] f6_psk_cos;
  reg signed [13:0] f7_psk_sin;
  reg signed [13:0] raw_dphi_sum16;
  reg signed [13:0] raw_psk_cos;
  reg signed [13:0] raw_psk_sin;
  reg        [2:0]  locked_mod;

  wire       [2:0]  mod_vote;
  wire              bit_b1;
  wire              bit_b0;
  wire              ood_vote;
  wire       [15:0] cmp_mask;

  decision_core dut (
    .f0_env(f0_env),
    .f1_env_rel(f1_env_rel),
    .f2_manch_delta(f2_manch_delta),
    .f3_env_mad(f3_env_mad),
    .f4_dphi_rel(f4_dphi_rel),
    .f5_dphi_mad(f5_dphi_mad),
    .f6_psk_cos(f6_psk_cos),
    .f7_psk_sin(f7_psk_sin),
    .raw_dphi_sum16(raw_dphi_sum16),
    .raw_psk_cos(raw_psk_cos),
    .raw_psk_sin(raw_psk_sin),
    .locked_mod(locked_mod),
    .mod_vote(mod_vote),
    .bit_b1(bit_b1),
    .bit_b0(bit_b0),
    .ood_vote(ood_vote),
    .cmp_mask(cmp_mask)
  );

  integer fd_in, fd_out, status, row_idx;
  integer v0, v1, v2, v3, v4, v5, v6, v7, vr0, vr1, vr2, vlock;
  reg [1023:0] vec_path;
  reg [1023:0] out_path;

  initial begin
    if (!$value$plusargs("vec=%s", vec_path)) begin
      $display("FATAL: missing +vec");
      $finish(1);
    end
    if (!$value$plusargs("out=%s", out_path)) begin
      $display("FATAL: missing +out");
      $finish(1);
    end
    fd_in = $fopen(vec_path, "r");
    if (fd_in == 0) begin
      $display("FATAL: could not open vec file");
      $finish(1);
    end
    fd_out = $fopen(out_path, "w");
    if (fd_out == 0) begin
      $display("FATAL: could not open out file");
      $finish(1);
    end

    row_idx = 0;
    while (!$feof(fd_in)) begin
      status = $fscanf(
        fd_in,
        "%d %d %d %d %d %d %d %d %d %d %d %d\\n",
        v0, v1, v2, v3, v4, v5, v6, v7, vr0, vr1, vr2, vlock
      );
      if (status == 12) begin
        f0_env = v0;
        f1_env_rel = v1;
        f2_manch_delta = v2;
        f3_env_mad = v3;
        f4_dphi_rel = v4;
        f5_dphi_mad = v5;
        f6_psk_cos = v6;
        f7_psk_sin = v7;
        raw_dphi_sum16 = vr0;
        raw_psk_cos = vr1;
        raw_psk_sin = vr2;
        locked_mod = vlock[2:0];
        #1;
        if ((^mod_vote === 1'bx) || (bit_b1 === 1'bx) || (bit_b0 === 1'bx) ||
            (ood_vote === 1'bx) || (^cmp_mask === 1'bx)) begin
          $display("FATAL: X/Z output at row %0d", row_idx);
          $finish(1);
        end
        $fwrite(fd_out, "%b %b %b %b %b\\n", mod_vote, bit_b1, bit_b0, ood_vote, cmp_mask);
        row_idx = row_idx + 1;
      end
    end
    $fclose(fd_in);
    $fclose(fd_out);
    $finish(0);
  end
endmodule
"""


def _parse_bits_strict(token: str, width: int, row_idx: int) -> int:
    if len(token) != width or any(ch not in ("0", "1") for ch in token):
        raise RuntimeError(f"Invalid {width}-bit binary output {token!r} at row {row_idx}")
    return int(token, 2)


def verify_sv_parity_vvp(
    sv_source: str,
    vectors: Sequence[Mapping[str, Any]],
    ref_fn: Callable[[Mapping[str, int], int], CoreDecision],
    *,
    workdir: Path | None = None,
) -> dict[str, Any]:
    """Compile `sv_source` with `iverilog -g2012`, run `vvp`, and compare with `ref_fn`."""
    if not vectors:
        raise ValueError("vectors must be non-empty")

    iverilog_bin = _tool_path("iverilog")
    vvp_bin = _tool_path("vvp")
    env = {**os.environ, "TMPDIR": "/tmp"}

    with ExitStack() as stack:
        if workdir is None:
            td = Path(stack.enter_context(tempfile.TemporaryDirectory(dir="/tmp")))
        else:
            td = Path(workdir)
            td.mkdir(parents=True, exist_ok=True)

        dut_path = td / "decision_core.sv"
        tb_path = td / "tb_decision_core.sv"
        vvp_out_bin = td / "sim.vvp"
        vec_path = td / "vectors.txt"
        out_path = td / "outputs.txt"

        dut_path.write_text(sv_source, encoding="utf-8")
        tb_path.write_text(_TB_DECISION_CORE_SV, encoding="utf-8")

        vec_lines: list[str] = []
        norm_inputs: list[tuple[dict[str, int], int]] = []
        for row in vectors:
            src = row.get("w") or row.get("features") or row
            w_clean = {
                name: wrap_signed(int(src[name]), 14)
                for name in FEATURE_NAMES
            }
            w_clean["raw_dphi_sum16"] = wrap_signed(int(src.get("raw_dphi_sum16", w_clean["f4_dphi_rel"])), 14)
            w_clean["raw_psk_cos"] = wrap_signed(int(src.get("raw_psk_cos", w_clean["f6_psk_cos"])), 14)
            w_clean["raw_psk_sin"] = wrap_signed(int(src.get("raw_psk_sin", w_clean["f7_psk_sin"])), 14)
            lmod = int(row.get("locked_mod", MOD_IDLE)) & 0x7
            norm_inputs.append((w_clean, lmod))
            vec_lines.append(
                f"{w_clean['f0_env']} {w_clean['f1_env_rel']} {w_clean['f2_manch_delta']} "
                f"{w_clean['f3_env_mad']} {w_clean['f4_dphi_rel']} {w_clean['f5_dphi_mad']} "
                f"{w_clean['f6_psk_cos']} {w_clean['f7_psk_sin']} {w_clean['raw_dphi_sum16']} "
                f"{w_clean['raw_psk_cos']} {w_clean['raw_psk_sin']} {lmod}\n"
            )
        vec_path.write_text("".join(vec_lines), encoding="utf-8")

        comp = subprocess.run(
            [iverilog_bin, "-g2012", "-s", "tb_decision_core", "-o", str(vvp_out_bin), str(dut_path), str(tb_path)],
            capture_output=True,
            text=True,
            env=env,
        )
        if comp.returncode != 0:
            raise RuntimeError(f"iverilog failed:\n{comp.stderr.strip()}")

        sim = subprocess.run(
            [vvp_bin, str(vvp_out_bin), f"+vec={vec_path}", f"+out={out_path}"],
            capture_output=True,
            text=True,
            env=env,
        )
        if sim.returncode != 0 or "FATAL" in sim.stdout or not out_path.is_file():
            raise RuntimeError(f"vvp failed (exit {sim.returncode}):\n{(sim.stdout + sim.stderr).strip()}")

        out_lines = out_path.read_text(encoding="utf-8").splitlines()
        if len(out_lines) != len(norm_inputs):
            raise RuntimeError(
                f"vvp output count mismatch: got {len(out_lines)} rows for {len(norm_inputs)} vectors"
            )

        mismatches: list[dict[str, Any]] = []
        for idx, ((w_clean, lmod), line) in enumerate(zip(norm_inputs, out_lines)):
            parts = line.split()
            if len(parts) != 5:
                raise RuntimeError(f"Malformed simulator row {idx}: {line!r}")
            got = CoreDecision(
                mod_vote=_parse_bits_strict(parts[0], 3, idx),
                bit_b1=_parse_bits_strict(parts[1], 1, idx),
                bit_b0=_parse_bits_strict(parts[2], 1, idx),
                ood_vote=_parse_bits_strict(parts[3], 1, idx),
                cmp_mask=_parse_bits_strict(parts[4], 16, idx),
            )
            exp = ref_fn(w_clean, lmod)
            if got != exp:
                mismatches.append({
                    "vector_idx": idx,
                    "locked_mod": lmod,
                    "features": {k: w_clean[k] for k in FEATURE_NAMES},
                    "expected": {
                        "mod_vote": exp.mod_vote,
                        "bit_b1": exp.bit_b1,
                        "bit_b0": exp.bit_b0,
                        "ood_vote": exp.ood_vote,
                        "cmp_mask": exp.cmp_mask,
                    },
                    "got": {
                        "mod_vote": got.mod_vote,
                        "bit_b1": got.bit_b1,
                        "bit_b0": got.bit_b0,
                        "ood_vote": got.ood_vote,
                        "cmp_mask": got.cmp_mask,
                    },
                })

    return {
        "vector_count": len(norm_inputs),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:10],
    }


def _aggregate_yosys_stat(stat_json: Mapping[str, Any]) -> dict[str, Any]:
    """Aggregate primitive cells across modules without double-counting submodule instances."""
    modules_raw = stat_json.get("modules", {})
    mod_names = {m.lstrip("\\") for m in modules_raw.keys()}

    per_module: dict[str, dict[str, int]] = {}
    totals: dict[str, int] = {}
    for raw_name, mod_data in modules_raw.items():
        clean_name = raw_name.lstrip("\\")
        cells = mod_data.get("num_cells_by_type", {})
        prim_cells: dict[str, int] = {}
        for c_type, cnt in cells.items():
            clean_type = c_type.lstrip("\\")
            if clean_type in mod_names:
                continue  # submodule instance reference, counted via its own module entry
            prim_cells[clean_type] = int(cnt)
            totals[clean_type] = totals.get(clean_type, 0) + int(cnt)
        per_module[clean_name] = prim_cells

    dsp_types = ("SB_MAC16", "DSP48E1", "DSP48A1", "DSP48", "MULT18X18", "MULT18X18SIO", "$mul")
    dsp_count = sum(
        cnt for c_type, cnt in totals.items()
        if any(tok in c_type for tok in dsp_types)
    )
    lut_count = sum(
        cnt for c_type, cnt in totals.items()
        if c_type == "SB_LUT4" or c_type.startswith("LUT")
    )
    carry_count = sum(
        cnt for c_type, cnt in totals.items()
        if "CARRY" in c_type
    )
    dff_count = sum(
        cnt for c_type, cnt in totals.items()
        if "DFF" in c_type or c_type.startswith("FD")
    )

    return {
        "cells_by_type": totals,
        "per_module_cells": per_module,
        "lut_cells": lut_count,
        "carry_cells": carry_count,
        "dff_cells": dff_count,
        "dsp_multiplier_cells": dsp_count,
    }


def synthesize_sv_yosys(
    sv_source: str,
    *,
    top: str = "decision_core",
    workdir: Path | None = None,
) -> dict[str, Any]:
    """Synthesize `sv_source` for both Lattice iCE40 and Xilinx Artix-7 (`xc7`) via Yosys."""
    yosys_bin = _tool_path("yosys")
    env = {**os.environ, "TMPDIR": "/tmp"}
    has_lut_fabric = "module logicnet_lut_fabric" in sv_source

    with ExitStack() as stack:
        if workdir is None:
            td = Path(stack.enter_context(tempfile.TemporaryDirectory(dir="/tmp")))
        else:
            td = Path(workdir)
            td.mkdir(parents=True, exist_ok=True)

        dut_path = td / "decision_core.sv"
        ice_json = td / "stat_ice40.json"
        xc7_json = td / "stat_xc7.json"
        fab_ice_json = td / "stat_fabric_ice40.json"
        dut_path.write_text(sv_source, encoding="utf-8")

        cmds = [
            f"read_verilog -sv {dut_path}",
            f"hierarchy -check -top {top}",
            "design -save pre",
            f"synth_ice40 -top {top}",
            "check -assert",
            f"tee -o {ice_json} stat -json",
            "design -load pre",
            f"synth_xilinx -family xc7 -top {top}",
            "check -assert",
            f"tee -o {xc7_json} stat -json",
        ]
        if has_lut_fabric:
            cmds.extend([
                "design -load pre",
                "synth_ice40 -top logicnet_lut_fabric",
                "check -assert",
                f"tee -o {fab_ice_json} stat -json",
            ])

        proc = subprocess.run(
            [yosys_bin, "-Q", "-T", "-p", "; ".join(cmds)],
            capture_output=True,
            text=True,
            env=env,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"yosys synthesis failed:\n{(proc.stdout + proc.stderr).strip()}")

        ice_summary = _aggregate_yosys_stat(json.loads(ice_json.read_text(encoding="utf-8")))
        xc7_summary = _aggregate_yosys_stat(json.loads(xc7_json.read_text(encoding="utf-8")))

        result: dict[str, Any] = {
            "ice40": ice_summary,
            "xc7": xc7_summary,
            "zero_dsp_multipliers": (
                ice_summary["dsp_multiplier_cells"] == 0
                and xc7_summary["dsp_multiplier_cells"] == 0
            ),
        }
        if has_lut_fabric:
            fab_ice = _aggregate_yosys_stat(json.loads(fab_ice_json.read_text(encoding="utf-8")))
            fab_xc7_cells = xc7_summary["per_module_cells"].get("logicnet_lut_fabric", {})
            fab_xc7_carry = sum(cnt for ct, cnt in fab_xc7_cells.items() if "CARRY" in ct)
            result["logicnet_lut_fabric"] = {
                "ice40_lut4": fab_ice["lut_cells"],
                "ice40_carry": fab_ice["carry_cells"],
                "xc7_cells": fab_xc7_cells,
                "xc7_carry": fab_xc7_carry,
            }
        return result


def build_boundary_probe_vectors(
    gbdt_model: Mapping[str, Any],
    logicnet_model: Mapping[str, Any],
    base_vectors: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Augment evaluation vectors with exact split-threshold and LUT-minterm boundary probes."""
    augmented: list[dict[str, Any]] = [dict(v) for v in base_vectors]
    sample_base = base_vectors[0].get("w") or base_vectors[0].get("features") or base_vectors[0]

    # Exact threshold equality probes for GBDT shared comparators (kills <= -> <)
    for comp in gbdt_model["shared_comparators"]:
        feat = str(comp["feature"])
        thr = int(comp["threshold"])
        for base in base_vectors[:24]:
            b_src = base.get("w") or base.get("features") or base
            probe = {k: int(b_src[k]) for k in FEATURE_NAMES}
            probe[feat] = thr
            augmented.append({**probe, "locked_mod": MOD_IDLE})

    # Exact sensor threshold probes for LogicNet sensors
    for sp in logicnet_model["sensors"]:
        feat = str(sp["feature"])
        thr = int(sp["threshold"])
        probe = {k: int(sample_base[k]) for k in FEATURE_NAMES}
        probe[feat] = thr
        augmented.append({**probe, "locked_mod": MOD_IDLE})

    return augmented


def verify_compiler_mutants(
    gbdt_model: Mapping[str, Any],
    logicnet_model: Mapping[str, Any],
    vectors: Sequence[Mapping[str, Any]],
    *,
    workdir: Path | None = None,
) -> dict[str, Any]:
    """Compile and run all 3 required compiler mutants in `iverilog`/`vvp` and assert 100% kill."""
    probes = build_boundary_probe_vectors(gbdt_model, logicnet_model, vectors)
    gbdt_ref = lambda w, lm: evaluate_gbdt_python(gbdt_model, w, lm)
    ln_ref = lambda w, lm: evaluate_logicnet_python(logicnet_model, w, lm)

    # 1. GBDT `("cmp_lt", comp_idx)`: comparator 0 changes `<=` to `<`
    sv_mut_cmp = emit_gbdt_sv(gbdt_model, share_comparators=True, mutate=("cmp_lt", 0))
    res_cmp = verify_sv_parity_vvp(
        sv_mut_cmp, probes, gbdt_ref,
        workdir=(Path(workdir) / "mut_cmp_lt" if workdir else None),
    )

    # 2. GBDT `("drop_sign", tree_idx)`: find first tree with a negative active leaf
    drop_tree_id = 0
    for tree in gbdt_model["trees"]:
        if any(v < 0 for tbl in tree["leaves"].values() for v in tbl):
            drop_tree_id = int(tree["tree_id"])
            break
    sv_mut_sign = emit_gbdt_sv(
        gbdt_model, share_comparators=True, mutate=("drop_sign", drop_tree_id)
    )
    res_sign = verify_sv_parity_vvp(
        sv_mut_sign, probes, gbdt_ref,
        workdir=(Path(workdir) / "mut_drop_sign" if workdir else None),
    )

    # 3. LogicNet `("lut_flip", neuron_idx, minterm_idx)`: find an exercised output LUT minterm
    # Pick mod_vote_0 (neuron_id = 14) and find the first minterm exercised by `probes`
    sensors = logicnet_model["sensors"]
    hidden = logicnet_model["hidden_neurons"]
    out_mod0 = next(o for o in logicnet_model["output_neurons"] if o["name"] == "mod_vote_0")
    target_nid = int(out_mod0["neuron_id"])
    exercised_minterm = 0
    for row in probes:
        src = row.get("w") or row.get("features") or row
        s_bits = [int(wrap_signed(int(src[sp["feature"]]), 14) <= int(sp["threshold"])) for sp in sensors]
        h_bits = []
        for hid in hidden:
            addr_h = sum((1 << p) for p, sid in enumerate(hid["fanin_sensor_ids"]) if s_bits[int(sid)])
            h_bits.append((_mask_from_neuron(hid) >> addr_h) & 1)
        wire_bits = s_bits + h_bits
        addr_o = sum((1 << p) for p, wid in enumerate(out_mod0["fanin_wire_ids"]) if wire_bits[int(wid)])
        exercised_minterm = addr_o
        break

    sv_mut_lut = emit_logicnet_sv(
        logicnet_model, mutate=("lut_flip", target_nid, exercised_minterm)
    )
    res_lut = verify_sv_parity_vvp(
        sv_mut_lut, probes, ln_ref,
        workdir=(Path(workdir) / "mut_lut_flip" if workdir else None),
    )

    mutants = [
        {
            "name": "gbdt_cmp_lt",
            "spec": ("cmp_lt", 0),
            "killed": res_cmp["mismatch_count"] > 0,
            "counterexample_count": res_cmp["mismatch_count"],
            "first_counterexample": res_cmp["mismatches"][0] if res_cmp["mismatches"] else None,
        },
        {
            "name": "gbdt_drop_sign",
            "spec": ("drop_sign", drop_tree_id),
            "killed": res_sign["mismatch_count"] > 0,
            "counterexample_count": res_sign["mismatch_count"],
            "first_counterexample": res_sign["mismatches"][0] if res_sign["mismatches"] else None,
        },
        {
            "name": "logicnet_lut_flip",
            "spec": ("lut_flip", target_nid, exercised_minterm),
            "killed": res_lut["mismatch_count"] > 0,
            "counterexample_count": res_lut["mismatch_count"],
            "first_counterexample": res_lut["mismatches"][0] if res_lut["mismatches"] else None,
        },
    ]
    killed_count = sum(1 for m in mutants if m["killed"])
    return {
        "total_mutants": len(mutants),
        "killed_mutants": killed_count,
        "kill_rate": killed_count / len(mutants),
        "all_killed": killed_count == len(mutants),
        "mutants": mutants,
    }
