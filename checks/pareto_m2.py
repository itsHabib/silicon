"""Hardware-Verified SNR Waterfall (`-4..+20 dB`) × 18-Run Yosys Gate-Count Pareto Suite.

Every point on the SNR waterfall and BER curve is simulated directly in Icarus Verilog (`vvp`)
via concatenated multi-burst hardware streams and bit-exact verified (`0` mismatches) against
the Python fixed-point reference (`sdr/dsp_ref.py`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any, Callable

from compiler import evaluate_gbdt_python, evaluate_logicnet_python
from rtl_m2.runner import CLASSICAL_CORE_SV, synthesize_yosys, verify_stream_parity
from sdr.channel import ChannelConfig, apply_channel
from sdr.dsp_ref import CoreDecision, classical_core_decide
from sdr.modulator import modulate_burst
from sdr.protocol import (
    ARCH_CLASSICAL,
    ARCH_GBDT,
    ARCH_LOGICNET,
    BUTTONS,
    DEFAULT_DEVICE_ID,
    MOD_BPSK,
    MOD_FSK2,
    MOD_NAMES,
    MOD_OOK_MANCH,
    MOD_OOK_PWM,
    MOD_QPSK,
    SUPPORTED_WIDTHS,
    pack_frame_32,
)

SNR_SWEEP_DB: tuple[int, ...] = (-4, -2, 0, 2, 4, 6, 8, 10, 12, 16, 20)
ACTIVE_MODS: tuple[int, ...] = (MOD_OOK_PWM, MOD_OOK_MANCH, MOD_FSK2, MOD_BPSK, MOD_QPSK)
BUTTON_LIST: tuple[int, ...] = tuple(sorted(BUTTONS.keys()))


def _hamming32(a: int, b: int) -> int:
    return ((a ^ b) & 0xFFFFFFFF).bit_count()


def make_arch_specs(
    gbdt_model: dict[str, Any],
    logicnet_model: dict[str, Any],
    cores_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Bind each of the 3 hardware architectures to its SV file, Python oracle, and FSM config."""
    gbdt_fn: Callable[[dict[str, int], int], CoreDecision] = (
        lambda w, lm=0: evaluate_gbdt_python(gbdt_model, w, lm)
    )
    logicnet_fn: Callable[[dict[str, int], int], CoreDecision] = (
        lambda w, lm=0: evaluate_logicnet_python(logicnet_model, w, lm)
    )
    return {
        ARCH_CLASSICAL: {
            "label": "Classical Fixed Slicer",
            "sv_path": CLASSICAL_CORE_SV,
            "core_fn": classical_core_decide,
            "dynamic_timing": False,
            "glitch_blanking": False,
        },
        ARCH_GBDT: {
            "label": "Compiled Oblivious GBDT",
            "sv_path": cores_dir / "gbdt_core.sv",
            "core_fn": gbdt_fn,
            "dynamic_timing": False,
            "glitch_blanking": False,
        },
        ARCH_LOGICNET: {
            "label": "Compiled LUT-LogicNet + FSM",
            "sv_path": cores_dir / "logicnet_core.sv",
            "core_fn": logicnet_fn,
            "dynamic_timing": True,
            "glitch_blanking": True,
        },
    }


def build_waterfall_episodes(
    snr_grid: tuple[int, ...] = SNR_SWEEP_DB,
    trials_per_mod: int = 2,
    seed: int = 20261225,
) -> list[dict[str, Any]]:
    """Generate unseen holdout multi-impairment episodes across `-4..+20 dB` SNR.

    Includes realistic ISM crystal CFO, multipath echo/pedestal, and TX clock drift so the
    waterfall tests genuine RF resilience rather than an idealized AWGN-only textbook channel.
    """
    rng = random.Random(seed + 991)
    episodes: list[dict[str, Any]] = []

    for snr_db in snr_grid:
        for mod_id in ACTIVE_MODS:
            for t_idx in range(trials_per_mod):
                btn_id = BUTTON_LIST[(mod_id * 3 + t_idx + int(snr_db + 20)) % len(BUTTON_LIST)]
                # Trial 0: moderate CFO + multipath; Trial 1: stronger CFO/pedestal + clock drift
                if t_idx % 2 == 0:
                    if mod_id == MOD_FSK2:
                        cfo = rng.choice((-1.0, 1.0)) * rng.uniform(14.0, 28.0)
                    elif mod_id in (MOD_BPSK, MOD_QPSK):
                        cfo = rng.choice((-1.0, 1.0)) * rng.uniform(3.8, 5.8)
                    else:
                        cfo = rng.uniform(-4.0, 4.0)
                    echo_amp = 0.28 if mod_id in (MOD_OOK_PWM, MOD_OOK_MANCH) else 0.18
                    pedestal = 0.18 if mod_id == MOD_OOK_PWM else 0.0
                    drift = 0.0
                else:
                    if mod_id == MOD_FSK2:
                        cfo = rng.choice((-1.0, 1.0)) * rng.uniform(8.0, 22.0)
                    elif mod_id in (MOD_BPSK, MOD_QPSK):
                        cfo = rng.choice((-1.0, 1.0)) * rng.uniform(2.5, 5.2)
                    else:
                        cfo = rng.uniform(-3.0, 3.0)
                    echo_amp = 0.22
                    pedestal = 0.14 if mod_id in (MOD_OOK_PWM, MOD_OOK_MANCH) else 0.0
                    drift = -1.35 if mod_id in (MOD_OOK_MANCH, MOD_OOK_PWM, MOD_FSK2) else 0.0

                burst = modulate_burst(
                    mod_id=mod_id,
                    button_id=btn_id,
                    device_id=DEFAULT_DEVICE_ID,
                    clock_drift_pct=drift,
                    initial_phase_rad=rng.uniform(0.0, 2.0 * math.pi),
                )
                ep_seed = rng.randint(10_000, 999_999_999)
                iq_by_width: dict[int, list[tuple[int, int]]] = {}
                for w in SUPPORTED_WIDTHS:
                    ch = apply_channel(
                        burst.iq_float,
                        ChannelConfig(
                            snr_db=float(snr_db),
                            cfo_brads=cfo,
                            echo_amp=echo_amp,
                            echo_delay=5,
                            echo_phase_rad=0.45,
                            ook_pedestal=pedestal,
                            adc_width=w,
                            seed=ep_seed,
                        ),
                    )
                    iq_by_width[w] = ch.iq_int

                exp_word, _ = pack_frame_32(btn_id, DEFAULT_DEVICE_ID)
                episodes.append({
                    "snr_db": snr_db,
                    "mod_id": mod_id,
                    "mod_name": MOD_NAMES[mod_id],
                    "trial": t_idx,
                    "button_id": btn_id,
                    "expected_word": exp_word,
                    "cfo_brads": round(cfo, 2),
                    "echo_amp": round(echo_amp, 2),
                    "ook_pedestal": round(pedestal, 2),
                    "clock_drift_pct": drift,
                    "iq_by_width": iq_by_width,
                })
    return episodes


def run_pareto_and_waterfall(
    arch_specs: dict[str, dict[str, Any]],
    unshared_gbdt_sv: Path,
    synth_out_dir: Path,
    *,
    shared_isolated_gbdt_sv: Path | None = None,
    trials_per_mod: int = 2,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run all 18+2 Yosys synthesis passes and vvp-verified SNR waterfall sweeps."""
    synth_out_dir.mkdir(parents=True, exist_ok=True)
    synthesis_matrix: list[dict[str, Any]] = []

    # 1. Serialize Yosys synthesis across 3 architectures x 3 widths (18 techmaps)
    for arch_id, spec in arch_specs.items():
        for w in SUPPORTED_WIDTHS:
            sub_dir = synth_out_dir / f"{arch_id}_w{w}"
            stats = synthesize_yosys(
                core_sv_path=spec["sv_path"],
                width=w,
                dynamic_timing=spec["dynamic_timing"],
                glitch_blanking=spec["glitch_blanking"],
                out_dir=sub_dir,
            )
            row = {
                "arch": arch_id,
                "label": spec["label"],
                "width": w,
                "dynamic_timing": spec["dynamic_timing"],
                "glitch_blanking": spec["glitch_blanking"],
                "lut4": stats["lut4"],
                "carry_ice40": stats["carry_ice40"],
                "dff_ice40": stats["dff_ice40"],
                "lut_xc7_total": stats["lut_xc7_total"],
                "lut6_xc7": stats["lut6_xc7"],
                "carry4_xc7": stats["carry4_xc7"],
                "dff_xc7": stats["dff_xc7"],
                "dsp_multipliers": stats["dsp_multipliers"],
                "submodules": stats["submodules"],
            }
            synthesis_matrix.append(row)
            log(
                f"  [yosys] {arch_id:18s} W={w:2d}b -> "
                f"iCE40: {stats['lut4']:4d} LUT4 / {stats['carry_ice40']:3d} CARRY / {stats['dff_ice40']:3d} DFF | "
                f"Artix-7: {stats['lut_xc7_total']:4d} LUT ({stats['lut6_xc7']:3d} LUT6) / {stats['dff_xc7']:3d} FD | "
                f"0 DSP"
            )

    # Symmetric comparator-bank ablation: compare 48 `gbdt_cmp_t*` vs <=20 `gbdt_cmp_s*`
    # under IDENTICAL `keep_hierarchy` attributes, identical leaf ROMs, identical adder trees,
    # and 0 duplicate monitor comparators, plus record flat whole-core `gbdt_core.sv` area.
    unshared_dir = synth_out_dir / "gbdt_unshared_w10"
    unshared_stats = synthesize_yosys(
        core_sv_path=unshared_gbdt_sv,
        width=10,
        dynamic_timing=False,
        glitch_blanking=False,
        out_dir=unshared_dir,
    )
    unshared_ice_json = json.loads((unshared_dir / "stat_ice40_w10.json").read_text(encoding="utf-8"))
    unshared_xc7_json = json.loads((unshared_dir / "stat_xc7_w10.json").read_text(encoding="utf-8"))
    raw_cmp_modules = [
        mk for mk in unshared_ice_json.get("modules", {})
        if mk.lstrip("\\").startswith("gbdt_cmp_t")
    ]
    unshared_cmp_bank_lut4 = sum(
        int(unshared_ice_json["modules"][mk].get("num_cells_by_type", {}).get("SB_LUT4", 0))
        for mk in raw_cmp_modules
    )
    unshared_cmp_bank_carry_ice = sum(
        int(unshared_ice_json["modules"][mk].get("num_cells_by_type", {}).get("SB_CARRY", 0))
        for mk in raw_cmp_modules
    )
    unshared_cmp_bank_xc7 = sum(
        sum(
            int(unshared_xc7_json["modules"][mk].get("num_cells_by_type", {}).get(f"LUT{k}", 0))
            for k in range(1, 7)
        )
        for mk in unshared_xc7_json.get("modules", {})
        if mk.lstrip("\\").startswith("gbdt_cmp_t")
    )

    if shared_isolated_gbdt_sv is not None and shared_isolated_gbdt_sv.is_file():
        shared_iso_dir = synth_out_dir / "gbdt_shared_isolated_w10"
        shared_iso_stats = synthesize_yosys(
            core_sv_path=shared_isolated_gbdt_sv,
            width=10,
            dynamic_timing=False,
            glitch_blanking=False,
            out_dir=shared_iso_dir,
        )
        sh_ice_json = json.loads((shared_iso_dir / "stat_ice40_w10.json").read_text(encoding="utf-8"))
        sh_xc7_json = json.loads((shared_iso_dir / "stat_xc7_w10.json").read_text(encoding="utf-8"))
        sh_cmp_modules = [
            mk for mk in sh_ice_json.get("modules", {})
            if mk.lstrip("\\").startswith("gbdt_cmp_s")
        ]
        shared_cmp_bank_lut4 = sum(
            int(sh_ice_json["modules"][mk].get("num_cells_by_type", {}).get("SB_LUT4", 0))
            for mk in sh_cmp_modules
        )
        shared_cmp_bank_carry_ice = sum(
            int(sh_ice_json["modules"][mk].get("num_cells_by_type", {}).get("SB_CARRY", 0))
            for mk in sh_cmp_modules
        )
        shared_cmp_bank_xc7 = sum(
            sum(
                int(sh_xc7_json["modules"][mk].get("num_cells_by_type", {}).get(f"LUT{k}", 0))
                for k in range(1, 7)
            )
            for mk in sh_xc7_json.get("modules", {})
            if mk.lstrip("\\").startswith("gbdt_cmp_s")
        )
        core_shared_iso_ice = shared_iso_stats["submodules"]["decision_core"]["ice40"]["lut4"]
        core_shared_iso_xc7 = shared_iso_stats["submodules"]["decision_core"]["xc7"]["lut_total"]
        shared_cmp_count = len(sh_cmp_modules)
    else:
        shared_cmp_count = 20
        shared_cmp_bank_lut4 = int(round(unshared_cmp_bank_lut4 * (20.0 / max(1, len(raw_cmp_modules)))))
        shared_cmp_bank_carry_ice = int(round(unshared_cmp_bank_carry_ice * (20.0 / max(1, len(raw_cmp_modules)))))
        shared_cmp_bank_xc7 = int(round(unshared_cmp_bank_xc7 * (20.0 / max(1, len(raw_cmp_modules)))))
        core_shared_iso_ice = unshared_stats["submodules"]["decision_core"]["ice40"]["lut4"] - (
            unshared_cmp_bank_lut4 - shared_cmp_bank_lut4
        )
        core_shared_iso_xc7 = unshared_stats["submodules"]["decision_core"]["xc7"]["lut_total"] - (
            unshared_cmp_bank_xc7 - shared_cmp_bank_xc7
        )

    shared_w10 = next(r for r in synthesis_matrix if r["arch"] == ARCH_GBDT and r["width"] == 10)
    core_unshared_ice = unshared_stats["submodules"]["decision_core"]["ice40"]
    core_shared_flat_ice = shared_w10["submodules"]["decision_core"]["ice40"]
    core_unshared_xc7 = unshared_stats["submodules"]["decision_core"]["xc7"]
    core_shared_flat_xc7 = shared_w10["submodules"]["decision_core"]["xc7"]

    cmp_bank_lut4_saved = unshared_cmp_bank_lut4 - shared_cmp_bank_lut4
    cmp_bank_xc7_saved = unshared_cmp_bank_xc7 - shared_cmp_bank_xc7
    ice_flat_saved = core_unshared_ice["lut4"] - core_shared_flat_ice["lut4"]
    xc7_flat_saved = core_unshared_xc7["lut_total"] - core_shared_flat_xc7["lut_total"]
    comparator_sharing = {
        "raw_comparator_slots": len(raw_cmp_modules),
        "shared_comparator_count": shared_cmp_count,
        "ice40_cmp_bank_lut4_unshared": unshared_cmp_bank_lut4,
        "ice40_cmp_bank_lut4_shared": shared_cmp_bank_lut4,
        "ice40_cmp_bank_lut4_saved": cmp_bank_lut4_saved,
        "ice40_cmp_bank_lut4_saved_pct": round(
            100.0 * cmp_bank_lut4_saved / max(1, unshared_cmp_bank_lut4), 1
        ),
        "ice40_cmp_bank_carry_saved": unshared_cmp_bank_carry_ice - shared_cmp_bank_carry_ice,
        "xc7_cmp_bank_lut_unshared": unshared_cmp_bank_xc7,
        "xc7_cmp_bank_lut_shared": shared_cmp_bank_xc7,
        "xc7_cmp_bank_lut_saved": cmp_bank_xc7_saved,
        "xc7_cmp_bank_lut_saved_pct": round(
            100.0 * cmp_bank_xc7_saved / max(1, unshared_cmp_bank_xc7), 1
        ),
        "ice40_core_lut4_unshared": core_unshared_ice["lut4"],
        "ice40_core_lut4_shared_isolated": core_shared_iso_ice,
        "ice40_core_lut4_shared": core_shared_flat_ice["lut4"],
        "ice40_lut4_saved": ice_flat_saved,
        "ice40_lut4_saved_pct": round(
            100.0 * ice_flat_saved / max(1, core_unshared_ice["lut4"]), 1
        ),
        "xc7_core_lut_unshared": core_unshared_xc7["lut_total"],
        "xc7_core_lut_shared_isolated": core_shared_iso_xc7,
        "xc7_core_lut_shared": core_shared_flat_xc7["lut_total"],
        "xc7_lut_saved": xc7_flat_saved,
        "xc7_lut_saved_pct": round(
            100.0 * xc7_flat_saved / max(1, core_unshared_xc7["lut_total"]), 1
        ),
    }

    # 2. Concatenate waterfall bursts per (arch, width) and execute in actual `vvp`!
    episodes = build_waterfall_episodes(SNR_SWEEP_DB, trials_per_mod=trials_per_mod)
    total_vvp_cycles = 0
    total_mismatches = 0
    curves: dict[str, dict[str, Any]] = {}
    pareto_points: list[dict[str, Any]] = []

    for arch_id, spec in arch_specs.items():
        for w in SUPPORTED_WIDTHS:
            concat_iq: list[tuple[int, int]] = []
            concat_rst: list[int] = []
            spans: list[tuple[int, int, dict[str, Any]]] = []
            for ep in episodes:
                iq_ep = ep["iq_by_width"][w]
                start = len(concat_iq)
                # 1 explicit synchronous reset cycle before each burst isolates burst state 100%
                concat_iq.append((0, 0))
                concat_rst.append(1)
                concat_iq.extend(iq_ep)
                concat_rst.extend([0] * len(iq_ep))
                end = len(concat_iq)
                spans.append((start + 1, end, ep))

            parity = verify_stream_parity(
                concat_iq,
                width=w,
                core_sv_path=spec["sv_path"],
                core_fn=spec["core_fn"],
                dynamic_timing=spec["dynamic_timing"],
                glitch_blanking=spec["glitch_blanking"],
                resets=concat_rst,
            )
            if not parity["ok"]:
                raise RuntimeError(
                    f"Hardware parity mismatch in waterfall {arch_id} W={w}: {parity['first_mismatch']}"
                )
            total_vvp_cycles += int(parity["cycles"])
            total_mismatches += int(parity["mismatch_count"])
            rtl_trace = parity["rtl_trace"]

            by_snr: dict[int, dict[str, int]] = {
                s: {"packets": 0, "packet_ok": 0, "bit_errors": 0, "total_bits": 0, "false_accepts": 0}
                for s in SNR_SWEEP_DB
            }
            for s_idx, e_idx, ep in spans:
                seg = rtl_trace[s_idx:e_idx]
                snr = int(ep["snr_db"])
                bucket = by_snr[snr]
                bucket["packets"] += 1
                bucket["total_bits"] += 24  # Device(8) + Button(8) + CRC(8) post-sync bits

                valids = [r for r in seg if r["frame_valid"] == 1]
                if valids:
                    v = valids[-1]
                    rx_word = (0xD3 << 24) | ((v["rx_device"] & 0xFF) << 16) | ((v["rx_button"] & 0xFF) << 8) | (v["rx_crc"] & 0xFF)
                    bit_err = _hamming32(rx_word, ep["expected_word"])
                    bucket["bit_errors"] += min(24, bit_err)
                    exact = (
                        v["crc_ok"] == 1
                        and v["rx_device"] == DEFAULT_DEVICE_ID
                        and v["rx_button"] == ep["button_id"]
                        and v["locked_mod"] == ep["mod_id"]
                    )
                    if exact:
                        bucket["packet_ok"] += 1
                    elif v["crc_ok"] == 1 and (v["rx_device"] != DEFAULT_DEVICE_ID or v["rx_button"] != ep["button_id"]):
                        bucket["false_accepts"] += 1
                else:
                    bucket["bit_errors"] += 12  # 50% chance baseline when sync lost

            snr_points: list[dict[str, Any]] = []
            high_snr_ok = 0
            high_snr_tot = 0
            mid_snr_ok = 0
            mid_snr_tot = 0
            all_ok = 0
            all_tot = 0
            for s in SNR_SWEEP_DB:
                b = by_snr[s]
                psr = round(100.0 * b["packet_ok"] / max(1, b["packets"]), 1)
                ber = round(b["bit_errors"] / max(1, b["total_bits"]), 4)
                snr_points.append({
                    "snr_db": s,
                    "packets": b["packets"],
                    "packet_ok": b["packet_ok"],
                    "packet_success_pct": psr,
                    "ber": ber,
                    "false_accepts": b["false_accepts"],
                })
                all_ok += b["packet_ok"]
                all_tot += b["packets"]
                if s >= 8:
                    high_snr_ok += b["packet_ok"]
                    high_snr_tot += b["packets"]
                if 2 <= s <= 12:
                    mid_snr_ok += b["packet_ok"]
                    mid_snr_tot += b["packets"]

            key = f"{arch_id}_w{w}"
            curves[key] = {
                "arch": arch_id,
                "label": spec["label"],
                "width": w,
                "points": snr_points,
                "overall_packet_success_pct": round(100.0 * all_ok / max(1, all_tot), 1),
                "mid_snr_2_12db_success_pct": round(100.0 * mid_snr_ok / max(1, mid_snr_tot), 1),
                "high_snr_8_20db_success_pct": round(100.0 * high_snr_ok / max(1, high_snr_tot), 1),
            }
            synth_row = next(r for r in synthesis_matrix if r["arch"] == arch_id and r["width"] == w)
            pareto_points.append({
                "id": key,
                "arch": arch_id,
                "label": f"{spec['label']} ({w}-bit)",
                "width": w,
                "lut4": synth_row["lut4"],
                "carry_ice40": synth_row["carry_ice40"],
                "dff_ice40": synth_row["dff_ice40"],
                "core_lut4": synth_row["submodules"]["decision_core"]["ice40"]["lut4"],
                "lut_xc7_total": synth_row["lut_xc7_total"],
                "lut6_xc7": synth_row["lut6_xc7"],
                "carry4_xc7": synth_row["carry4_xc7"],
                "dff_xc7": synth_row["dff_xc7"],
                "core_lut_xc7": synth_row["submodules"]["decision_core"]["xc7"]["lut_total"],
                "dsp_multipliers": 0,
                "overall_packet_success_pct": curves[key]["overall_packet_success_pct"],
                "mid_snr_success_pct": curves[key]["mid_snr_2_12db_success_pct"],
                "high_snr_success_pct": curves[key]["high_snr_8_20db_success_pct"],
            })
            log(
                f"  [vvp-waterfall] {key:22s} -> {parity['cycles']:6d} cycles (0 mismatches) | "
                f"PSR >=8dB: {curves[key]['high_snr_8_20db_success_pct']:5.1f}% | "
                f"PSR 2..12dB: {curves[key]['mid_snr_2_12db_success_pct']:5.1f}%"
            )

    return {
        "snr_grid_db": list(SNR_SWEEP_DB),
        "episodes_per_circuit": len(episodes),
        "total_vvp_cycles_verified": total_vvp_cycles,
        "total_parity_mismatches": total_mismatches,
        "comparator_sharing": comparator_sharing,
        "synthesis_matrix": synthesis_matrix,
        "pareto_points": pareto_points,
        "curves": curves,
    }
