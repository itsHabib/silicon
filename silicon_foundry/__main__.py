"""Unified CLI entrypoint for Silicon Foundry (`python3 -m silicon_foundry`)."""

from __future__ import annotations

import argparse
import binascii
from collections.abc import Mapping
import json
import math
from pathlib import Path
import struct
from typing import Any, NoReturn
import zlib

from .foundry import (
    ALL_SILICON_REGIMES,
    REGIME_BIT_EXACT_PARITY_DRIFT,
    REGIME_CARRY_CHAIN_BLOAT,
    REGIME_DSP_MULTIPLIER_TRAP,
    REGIME_PHYSICAL_DRC_LVS_VIOLATION,
    REGIME_TAPEOUT_READY,
    _check_json_nesting_depth,
    _fast_sv_has_multiplier,
    _is_strict_int,
    _load_records_input,
    _loads_strict_json,
    _salvage_raw_json_dsp_trap,
    compile_dataset_to_logicnet_sv,
    diagnose_silicon_bottleneck,
    evaluate_silicon_gate,
    merge_silicon_diagnoses,
    parse_sv_module_ports,
    run_demo_foundry,
    salvage_valid_sub_diagnoses,
    scan_sv_source,
    tapeout_sv_to_cmos130,
)


def _write_optional_json(out_arg: str | None, payload: Any) -> None:
    if out_arg is None:
        return
    if not str(out_arg).strip():
        raise ValueError("--out file path must not be empty or whitespace")
    dest = Path(out_arg).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _emit_cli_error(code: str, detail: str, regime: str = REGIME_BIT_EXACT_PARITY_DRIFT) -> int:
    err_payload = {
        "passed": False,
        "regime": regime,
        "violations": [{"code": code, "regime": regime, "detail": detail}],
    }
    print(json.dumps(err_payload, indent=2, sort_keys=True, allow_nan=False))
    return 2


def _cmd_diagnose(args: argparse.Namespace) -> int:
    sv_paths: list[str] = []
    metric_paths: list[str] = []
    empty_flag_err: str | None = None
    if args.input is not None:
        pos_str = str(args.input).strip()
        if not pos_str:
            empty_flag_err = "Positional <input> path must not be empty or whitespace"
        elif Path(pos_str).suffix.lower() in (".sv", ".v", ".svh", ".vh"):
            sv_paths.append(pos_str)
        else:
            metric_paths.append(pos_str)
    if args.sv is not None:
        for raw_sv_arg in args.sv:
            sv_s = str(raw_sv_arg).strip()
            if not sv_s:
                empty_flag_err = "--sv file path must not be empty or whitespace"
            else:
                sv_paths.append(sv_s)
    if args.metrics is not None:
        for raw_m_arg in args.metrics:
            m_s = str(raw_m_arg).strip()
            if not m_s:
                empty_flag_err = "--metrics file path must not be empty or whitespace"
            else:
                metric_paths.append(m_s)

    raw_metrics_cache: dict[str, str] = {}

    def _read_raw_metrics_once(mpath_str: str) -> str:
        if mpath_str in raw_metrics_cache:
            return raw_metrics_cache[mpath_str]
        p_m = Path(mpath_str)
        if not p_m.exists() or p_m.is_dir():
            raise FileNotFoundError(f"Metrics file not found: {p_m.resolve()}")
        txt_m = p_m.read_text(encoding="utf-8")
        raw_metrics_cache[mpath_str] = txt_m
        return txt_m

    def _load_metrics_dict(mpath_str: str) -> dict[str, Any]:
        raw_m_txt = _read_raw_metrics_once(mpath_str)
        m_raw = _loads_strict_json(raw_m_txt)
        if not isinstance(m_raw, dict):
            raise ValueError("--metrics root must be a JSON object")
        return dict(m_raw)

    def _has_p1_dsp_in_metrics(m_d: Mapping[str, Any]) -> bool:
        return any(
            d.get("regime") == REGIME_DSP_MULTIPLIER_TRAP
            for d in salvage_valid_sub_diagnoses(m_d)
        )

    err_regime = REGIME_BIT_EXACT_PARITY_DRIFT
    probe_errs = 0
    for sv_cand in sv_paths:
        p_c = Path(sv_cand).resolve()
        if p_c.is_file():
            try:
                raw_sv_c = p_c.read_text(encoding="utf-8")
                if _fast_sv_has_multiplier(raw_sv_c):
                    err_regime = REGIME_DSP_MULTIPLIER_TRAP
                elif diagnose_silicon_bottleneck({"sv_source": raw_sv_c}).regime == REGIME_DSP_MULTIPLIER_TRAP:
                    err_regime = REGIME_DSP_MULTIPLIER_TRAP
            except (ValueError, TypeError, KeyError, RecursionError, OSError, UnicodeDecodeError):
                probe_errs += 1
    for mp_cand in metric_paths:
        p_mc = Path(mp_cand)
        if p_mc.exists() and not p_mc.is_dir():
            try:
                if _has_p1_dsp_in_metrics(_load_metrics_dict(mp_cand)):
                    err_regime = REGIME_DSP_MULTIPLIER_TRAP
            except (
                ValueError,
                TypeError,
                KeyError,
                OverflowError,
                RecursionError,
                OSError,
                UnicodeDecodeError,
                json.JSONDecodeError,
            ):
                probe_errs += 1
                raw_cached = raw_metrics_cache.get(mp_cand)
                if raw_cached is not None and _salvage_raw_json_dsp_trap(raw_cached):
                    err_regime = REGIME_DSP_MULTIPLIER_TRAP
    if probe_errs < 0:
        return 2

    try:
        if empty_flag_err is not None:
            raise ValueError(empty_flag_err)
        if not sv_paths and not metric_paths:
            raise ValueError("diagnose requires <input.json_or_sv>, --sv <path.sv>, or --metrics <path.json>")

        sub_diags: list[dict[str, Any]] = []
        for sv_p_str in sv_paths:
            p_sv = Path(sv_p_str).resolve()
            if not p_sv.is_file():
                raise FileNotFoundError(f"SystemVerilog file not found: {p_sv}")
            diagnostic = diagnose_silicon_bottleneck({"sv_path": str(p_sv)}).to_dict()
            if diagnostic.get("sv_scan", {}).get("invalid_module_structure"):
                raise ValueError(f"SystemVerilog file has no complete module or unpaired module declarations: {p_sv.name}")
            sub_diags.append(diagnostic)

        for mp_str in metric_paths:
            m_obj = _load_metrics_dict(mp_str)
            sub_diags.append(diagnose_silicon_bottleneck(m_obj).to_dict())

        payload = merge_silicon_diagnoses(sub_diags)
        _write_optional_json(args.out, payload)
        out_str = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    except (
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        OverflowError,
        RecursionError,
        FileNotFoundError,
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as exc:
        return _emit_cli_error("DIAGNOSE_FAILED", str(exc), regime=err_regime)

    print(out_str)
    return 0


def _cmd_compile_lut(args: argparse.Namespace) -> int:
    try:
        if not str(args.dataset).strip() or not str(args.out_sv).strip():
            raise ValueError("dataset and --out-sv paths must not be empty or whitespace")
        if args.out_model is not None and not str(args.out_model).strip():
            raise ValueError("--out-model path must not be empty or whitespace")
        res = compile_dataset_to_logicnet_sv(
            args.dataset,
            out_sv=args.out_sv,
            module_name=args.module_name,
            feature_bits=args.feature_bits,
            num_comparators=args.num_comparators,
            k=args.k,
            group_key=args.group_key,
            verify_vvp=not args.no_verify_vvp,
        )
        if args.out_model is not None:
            _write_optional_json(args.out_model, res["model"])
    except (
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        OverflowError,
        RecursionError,
        FileNotFoundError,
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as exc:
        return _emit_cli_error("COMPILE_LUT_FAILED", str(exc))

    summary = {
        "passed": True,
        "module_name": res["module_name"],
        "out_sv": res["out_sv"],
        "num_comparators": res["model"]["num_comparators"],
        "k": res["model"]["k"],
        "num_classes": res["model"]["num_classes"],
        "split_audit": res["split_audit"],
        "accuracy": res["accuracy"],
        "vvp": res["vvp"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return 0


def _cmd_tapeout(args: argparse.Namespace) -> int:
    if not str(args.sv_path).strip():
        if args.vectors is not None and not str(args.vectors).strip():
            return _emit_cli_error(
                "TAPEOUT_FAILED",
                "--vectors path must not be empty or whitespace",
                regime=REGIME_BIT_EXACT_PARITY_DRIFT,
            )
        return _emit_cli_error(
            "TAPEOUT_FAILED",
            "sv_path and --out-dir must not be empty or whitespace",
            regime=REGIME_PHYSICAL_DRC_LVS_VIOLATION,
        )
    sv_file = Path(args.sv_path).resolve()
    top_mod = args.top

    has_fast_mul = False
    pre_scan: dict[str, Any] | None = None
    if sv_file.is_file():
        try:
            has_fast_mul = _fast_sv_has_multiplier(sv_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            has_fast_mul = False
        try:
            pre_scan = scan_sv_source(sv_file)
        except (ValueError, TypeError, KeyError, RecursionError, OSError, UnicodeDecodeError):
            pre_scan = None

    try:
        if has_fast_mul:
            raise ValueError(
                f"[{REGIME_DSP_MULTIPLIER_TRAP}] Cannot tape out SystemVerilog containing multiplier/divider operator(s)."
            )
        if pre_scan is not None and pre_scan["multiplier_ops"] > 0:
            raise ValueError(
                f"[{REGIME_DSP_MULTIPLIER_TRAP}] Cannot tape out SystemVerilog containing "
                f"{pre_scan['multiplier_ops']} multiplier/divider operator(s)."
            )
        if pre_scan is not None and pre_scan["unsigned_signed_cmp_traps"] > 0:
            raise ValueError(
                f"[{REGIME_BIT_EXACT_PARITY_DRIFT}] Cannot tape out SystemVerilog containing "
                f"{pre_scan['unsigned_signed_cmp_traps']} unsigned-comparator-on-signed-wire trap(s)."
            )
        if args.vectors is not None:
            if not str(args.vectors).strip():
                return _emit_cli_error(
                    "TAPEOUT_FAILED",
                    "--vectors path must not be empty or whitespace",
                    regime=REGIME_BIT_EXACT_PARITY_DRIFT,
                )
            vec_candidate = Path(args.vectors).resolve()
            if not vec_candidate.is_file():
                return _emit_cli_error(
                    "TAPEOUT_FAILED",
                    f"Stimulus vectors file not found: {vec_candidate}",
                    regime=REGIME_BIT_EXACT_PARITY_DRIFT,
                )
            try:
                loaded_cli_vecs = _load_records_input(vec_candidate)
                if len(loaded_cli_vecs) == 0:
                    raise ValueError("Stimulus vectors file must contain at least 1 test vector row")
                cli_in_ports: set[str] | None = None
                if sv_file.is_file() and not (pre_scan is not None and pre_scan["invalid_module_structure"]):
                    try:
                        cli_port_spec = parse_sv_module_ports(sv_file, top_module=top_mod or None)
                        cli_in_ports = {str(p["name"]) for p in cli_port_spec["inputs"]}
                    except (ValueError, TypeError, KeyError, OSError, UnicodeDecodeError):
                        cli_in_ports = None
                meta_cli_keys = {"split", "group_id", "group_key", "label", "target", "y", "class_id", "episode_id", "cohort"}
                for idx_cv, r_cv in enumerate(loaded_cli_vecs):
                    has_fm = "features" in r_cv and isinstance(r_cv["features"], Mapping)
                    src_cv = r_cv["features"] if has_fm else r_cv
                    matched_cli_ports: set[str] = set()
                    for kc_v, vc_v in src_cv.items():
                        ks_v = str(kc_v)
                        if not has_fm and ks_v in meta_cli_keys and ks_v not in (cli_in_ports or set()):
                            continue
                        if cli_in_ports is None or ks_v in cli_in_ports or has_fm:
                            if not _is_strict_int(vc_v):
                                raise ValueError(
                                    f"Stimulus JSONL row {idx_cv} port {ks_v!r} must be a strict integer, got {vc_v!r}"
                                )
                            matched_cli_ports.add(ks_v)
                    if cli_in_ports and not (matched_cli_ports & cli_in_ports):
                        raise ValueError(
                            f"Stimulus JSONL row {idx_cv} defines none of module input ports {sorted(cli_in_ports)}"
                        )
            except (
                ValueError,
                TypeError,
                KeyError,
                OverflowError,
                RecursionError,
                OSError,
                UnicodeDecodeError,
                json.JSONDecodeError,
            ) as vec_exc:
                return _emit_cli_error(
                    "TAPEOUT_FAILED",
                    f"Invalid stimulus vectors: {vec_exc}",
                    regime=REGIME_BIT_EXACT_PARITY_DRIFT,
                )
        if not str(args.out_dir).strip():
            return _emit_cli_error(
                "TAPEOUT_FAILED",
                "sv_path and --out-dir must not be empty or whitespace",
                regime=REGIME_PHYSICAL_DRC_LVS_VIOLATION,
            )
        if not top_mod:
            top_mod = str(parse_sv_module_ports(sv_file)["top_module"])
        res = tapeout_sv_to_cmos130(
            sv_path=sv_file,
            top_module=top_mod,
            out_dir=args.out_dir,
            die_id=args.die_id or None,
            title=args.title or None,
            vectors_jsonl=args.vectors or None,
            clock_port=args.clock_port or None,
            reset_port=args.reset_port or None,
            reset_active_low=True if args.reset_active_low else None,
        )
        report_path = Path(args.out_dir).resolve() / "tapeout_report.json"
        report_path.write_text(json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    except (
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        OverflowError,
        RecursionError,
        FileNotFoundError,
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as exc:
        msg = str(exc)
        if f"[{REGIME_DSP_MULTIPLIER_TRAP}]" in msg:
            regime = REGIME_DSP_MULTIPLIER_TRAP
        elif f"[{REGIME_BIT_EXACT_PARITY_DRIFT}]" in msg:
            regime = REGIME_BIT_EXACT_PARITY_DRIFT
        elif f"[{REGIME_PHYSICAL_DRC_LVS_VIOLATION}]" in msg:
            regime = REGIME_PHYSICAL_DRC_LVS_VIOLATION
        elif f"[{REGIME_CARRY_CHAIN_BLOAT}]" in msg:
            regime = REGIME_CARRY_CHAIN_BLOAT
        elif REGIME_DSP_MULTIPLIER_TRAP in msg:
            regime = REGIME_DSP_MULTIPLIER_TRAP
        elif REGIME_BIT_EXACT_PARITY_DRIFT in msg:
            regime = REGIME_BIT_EXACT_PARITY_DRIFT
        elif REGIME_CARRY_CHAIN_BLOAT in msg:
            regime = REGIME_CARRY_CHAIN_BLOAT
        else:
            regime = REGIME_PHYSICAL_DRC_LVS_VIOLATION
        return _emit_cli_error("TAPEOUT_FAILED", msg, regime=regime)

    diag_ok = bool(res["diagnosis"]["passed"])
    summary = {
        "passed": diag_ok,
        "die_id": res["die_id"],
        "top_module": res["top_module"],
        "paths": res["paths"],
        "transistor_count": res["stats"]["transistor_count"],
        "active_cell_count": res["stats"]["active_cell_count"],
        "logic_depth": int(res.get("sta", {}).get("logic_depth", res["diagnosis"]["metrics"].get("logic_depth", 0))),
        "critical_path_ps": res["stats"]["critical_path_ps"],
        "fmax_mhz": res["stats"]["fmax_mhz"],
        "gate_vvp_mismatches": res["parity"]["mismatches"],
        "gate_mutant_killed": res["parity"]["gate_mutant_killed"],
        "drc_passed": res["drc"]["passed"],
        "regime": res["diagnosis"]["regime"],
        "violations": res["diagnosis"]["violations"],
        "diagnosis": res["diagnosis"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return 0 if diag_ok else 2


def _cmd_gate(args: argparse.Namespace) -> int:
    gate_err_regime = REGIME_BIT_EXACT_PARITY_DRIFT
    empty_gate_violations: list[dict[str, Any]] = []
    sv_list = list(args.sv) if args.sv is not None else []
    mt_list = list(args.metrics) if args.metrics is not None else []
    for raw_sv_item in sv_list:
        if not str(raw_sv_item).strip():
            empty_gate_violations.append(
                {
                    "code": "EMPTY_CLI_FILE_PATH",
                    "regime": REGIME_BIT_EXACT_PARITY_DRIFT,
                    "detail": "Explicitly provided --sv flag must not be empty or whitespace.",
                }
            )
    for raw_mt_item in mt_list:
        if not str(raw_mt_item).strip():
            empty_gate_violations.append(
                {
                    "code": "EMPTY_CLI_FILE_PATH",
                    "regime": REGIME_BIT_EXACT_PARITY_DRIFT,
                    "detail": "Explicitly provided --metrics flag must not be empty or whitespace.",
                }
            )
    for fl_name, fl_val, fl_reg in (
        ("--dataset", args.dataset, REGIME_BIT_EXACT_PARITY_DRIFT),
        ("--gds", args.gds, REGIME_PHYSICAL_DRC_LVS_VIOLATION),
        ("--die-json", args.die_json, REGIME_PHYSICAL_DRC_LVS_VIOLATION),
        ("--out", args.out, REGIME_BIT_EXACT_PARITY_DRIFT),
    ):
        if fl_val is not None and not str(fl_val).strip():
            empty_gate_violations.append(
                {
                    "code": "EMPTY_CLI_FILE_PATH",
                    "regime": fl_reg,
                    "detail": f"Explicitly provided {fl_name} flag must not be empty or whitespace.",
                }
            )
    valid_svs = [str(x).strip() for x in sv_list if str(x).strip()]
    valid_mts = [str(x).strip() for x in mt_list if str(x).strip()]
    eff_sv = valid_svs[0] if valid_svs else None
    eff_ds = args.dataset if (args.dataset is not None and str(args.dataset).strip()) else None
    eff_gds = args.gds if (args.gds is not None and str(args.gds).strip()) else None
    eff_dj = args.die_json if (args.die_json is not None and str(args.die_json).strip()) else None
    eff_mt = valid_mts[0] if valid_mts else None
    try:
        if (
            empty_gate_violations
            and eff_sv is None
            and eff_ds is None
            and eff_gds is None
            and eff_dj is None
            and eff_mt is None
            and not args.demo
        ):
            emp_regs = {
                str(v.get("regime"))
                for v in empty_gate_violations
                if isinstance(v, Mapping) and v.get("regime")
            }
            top_emp_regime = empty_gate_violations[0]["regime"]
            for r_ord_e in (
                REGIME_DSP_MULTIPLIER_TRAP,
                REGIME_BIT_EXACT_PARITY_DRIFT,
                REGIME_PHYSICAL_DRC_LVS_VIOLATION,
                REGIME_CARRY_CHAIN_BLOAT,
            ):
                if r_ord_e in emp_regs:
                    top_emp_regime = r_ord_e
                    break
            verdict = {
                "passed": False,
                "regime": top_emp_regime,
                "violations": empty_gate_violations,
            }
        else:
            verdict = evaluate_silicon_gate(
                sv_path=eff_sv,
                dataset=eff_ds,
                group_key=args.group_key,
                gds_path=eff_gds,
                die_json_path=eff_dj,
                metrics=eff_mt,
                demo=bool(args.demo),
            )
            extra_gate_verdicts: list[dict[str, Any]] = []
            for extra_sv in valid_svs[1:]:
                extra_gate_verdicts.append(
                    evaluate_silicon_gate(
                        sv_path=extra_sv,
                        gds_path=eff_gds,
                        die_json_path=eff_dj,
                    )
                )
            for extra_mt in valid_mts[1:]:
                extra_gate_verdicts.append(evaluate_silicon_gate(metrics=extra_mt))
            if extra_gate_verdicts:
                merged_extra = merge_silicon_diagnoses([verdict, *extra_gate_verdicts])
                verdict = {
                    **verdict,
                    "passed": bool(merged_extra["passed"]) and bool(verdict["passed"]) and all(
                        bool(ev_g["passed"]) for ev_g in extra_gate_verdicts
                    ),
                    "regime": merged_extra["regime"],
                    "violations": merged_extra["violations"],
                    "metrics": merged_extra["metrics"],
                    "prescribed_action": merged_extra["prescribed_action"],
                    "hard_blocked_actions": merged_extra["hard_blocked_actions"],
                    "next_cli_commands": merged_extra["next_cli_commands"],
                }
            if empty_gate_violations:
                verdict = dict(verdict)
                verdict["passed"] = False
                verdict["violations"] = [*verdict.get("violations", ()), *empty_gate_violations]
                regs_g = {
                    str(v.get("regime"))
                    for v in verdict["violations"]
                    if isinstance(v, Mapping) and v.get("regime")
                }
                if verdict.get("regime") and verdict.get("regime") != REGIME_TAPEOUT_READY:
                    regs_g.add(str(verdict["regime"]))
                for r_ord in (
                    REGIME_DSP_MULTIPLIER_TRAP,
                    REGIME_BIT_EXACT_PARITY_DRIFT,
                    REGIME_PHYSICAL_DRC_LVS_VIOLATION,
                    REGIME_CARRY_CHAIN_BLOAT,
                ):
                    if r_ord in regs_g:
                        verdict["regime"] = r_ord
                        break
        v_reg = verdict.get("regime")
        if v_reg == REGIME_DSP_MULTIPLIER_TRAP:
            gate_err_regime = REGIME_DSP_MULTIPLIER_TRAP
        if args.out is not None and str(args.out).strip():
            _write_optional_json(args.out, verdict)
        out_str = json.dumps(verdict, indent=2, sort_keys=True, allow_nan=False)
    except (ValueError, TypeError, KeyError, RuntimeError, OverflowError, RecursionError, OSError) as exc:
        return _emit_cli_error("GATE_FAILED", str(exc), regime=gate_err_regime)
    print(out_str)
    return 0 if verdict["passed"] else 2


def _cmd_demo(args: argparse.Namespace) -> int:
    if not str(args.out_dir).strip():
        return _emit_cli_error("DEMO_FAILED", "--out-dir must not be empty or whitespace")
    try:
        report = run_demo_foundry(args.out_dir, seed=args.seed)
    except (ValueError, TypeError, KeyError, RuntimeError, OverflowError, RecursionError, OSError) as exc:
        return _emit_cli_error("DEMO_FAILED", str(exc))
    st = report["cmos130_tapeout"]["stats"]
    acc = report["lut_compiler"]["accuracy"]
    summary = {
        "passed": True,
        "regime": report["gate"]["regime"],
        "die_id": report["die_id"],
        "dataset_rows": report["dataset"]["rows"],
        "dataset_groups": report["dataset"]["groups"],
        "accuracy": acc,
        "rtl_vvp_mismatches": report["lut_compiler"]["vvp"]["mismatches"],
        "rtl_mutant_killed": report["lut_compiler"]["vvp"]["mutant_killed"],
        "gate_vvp_mismatches": report["cmos130_tapeout"]["parity"]["mismatches"],
        "gate_mutant_killed": report["cmos130_tapeout"]["parity"]["gate_mutant_killed"],
        "transistor_count": st["transistor_count"],
        "critical_path_ps": st["critical_path_ps"],
        "fmax_mhz": st["fmax_mhz"],
        "drc_passed": report["cmos130_tapeout"]["drc_passed"],
        "paths": {
            "report_json": report["report_path"],
            "sv": report["lut_compiler"]["sv_path"],
            "gds": report["cmos130_tapeout"]["paths"]["die_gds"],
            "wafer_3d_html": report["cmos130_tapeout"]["paths"]["wafer_3d_html"],
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return 0


def _cmd_studio(args: argparse.Namespace) -> int:
    try:
        import export_studio

        if args.out is not None and not str(args.out).strip():
            raise ValueError("--out path must not be empty or whitespace")
        target_path = Path(args.out).resolve() if args.out is not None else export_studio.DEFAULT_OUT_PATH.resolve()
        if args.verify:
            if not target_path.is_file():
                raise FileNotFoundError(f"Cannot --verify missing HTML file: {target_path}")
            verdict = export_studio.verify_silicon_studio_html(target_path)
            if not verdict.get("passed"):
                raise ValueError(
                    f"Verification failed for {target_path}: " + "; ".join(str(e) for e in verdict.get("errors", ()))
                )
            payload: dict[str, Any] = {
                "mode": "verify",
                "out_path": str(target_path),
                **verdict,
            }
        else:
            res = export_studio.export_silicon_studio(
                target_path,
                include_all_scenarios=bool(args.include_all_scenarios),
            )
            payload = {
                "mode": "export",
                **res,
            }
        out_str = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        RuntimeError,
        RecursionError,
        FileNotFoundError,
        OSError,
        UnicodeDecodeError,
        zlib.error,
        binascii.Error,
        struct.error,
    ) as exc:
        return _emit_cli_error("STUDIO_FAILED", str(exc))
    print(out_str)
    return 0


class _JsonArgumentParser(argparse.ArgumentParser):
    """Fail-closed ArgumentParser emitting structured exit-2 JSON on stdout for CLI errors."""

    def error(self, message: str) -> NoReturn:
        _emit_cli_error("CLI_USAGE_ERROR", message)
        self.exit(status=2)


def build_parser() -> argparse.ArgumentParser:
    parser = _JsonArgumentParser(
        prog="python3 -m silicon_foundry",
        description=(
            "Silicon Foundry CLI: 5-Regime Silicon Bottleneck X-Ray, K<=6 LUT-LogicNet Compiler, "
            "130 nm Open-CMOS GDSII Tapeout, Fail-Closed Pre-Tapeout Gate & Offline 3D Wafer Studio."
        ),
    )
    sub = parser.add_subparsers(dest="subcmd", required=True, parser_class=_JsonArgumentParser)

    p_diag = sub.add_parser("diagnose", help="Classify a hardware-AI spec or SystemVerilog module into 5 regimes")
    p_diag.add_argument("input", nargs="?", default=None, help="Path to metrics .json or SystemVerilog .sv")
    p_diag.add_argument("--sv", action="append", default=None, help="SystemVerilog source file to scan for multipliers/latches/signedness")
    p_diag.add_argument("--metrics", action="append", default=None, help="Metrics JSON file to diagnose")
    p_diag.add_argument("--out", default=None, help="Optional output diagnosis JSON path")
    p_diag.set_defaults(func=_cmd_diagnose)

    p_lut = sub.add_parser("compile-lut", help="Compile a leak-free integer dataset into K<=6 LUT-LogicNet SystemVerilog")
    p_lut.add_argument("dataset", help="Path to .jsonl dataset with group_id, split, features, label")
    p_lut.add_argument("--out-sv", required=True, help="Output synthesizable SystemVerilog path")
    p_lut.add_argument("--out-model", default=None, help="Optional output compiled LUT model JSON path")
    p_lut.add_argument("--module-name", default="custom_lut_core", help="Emitted SystemVerilog module name")
    p_lut.add_argument("--feature-bits", type=int, default=14, help="Signed two's-complement feature bit-width")
    p_lut.add_argument("--num-comparators", type=int, default=12, help="Shared threshold comparators (1..24)")
    p_lut.add_argument("--k", type=int, default=6, help="Maximum LUT fan-in K (2..6)")
    p_lut.add_argument("--group-key", default="group_id", help="Leak-free episode cohort key")
    p_lut.add_argument("--verify-vvp", action="store_true", default=True, help="Run iverilog/vvp equivalence + mutant kill")
    p_lut.add_argument("--no-verify-vvp", action="store_true", help="Skip iverilog/vvp verification")
    p_lut.set_defaults(func=_cmd_compile_lut)

    p_tape = sub.add_parser("tapeout", help="Synthesize zero-multiplier .sv to 130 nm CMOS .gds + standalone wafer_3d.html")
    p_tape.add_argument("sv_path", help="Path to SystemVerilog module")
    p_tape.add_argument("--top", default="", help="Top module name (auto-detected if omitted)")
    p_tape.add_argument("--out-dir", required=True, help="Output directory for .gds, layout JSON, and wafer_3d.html")
    p_tape.add_argument("--die-id", default="", help="Optional die identifier")
    p_tape.add_argument("--title", default="", help="Optional human-readable die title")
    p_tape.add_argument("--vectors", default=None, help="Optional JSONL stimulus vector file")
    p_tape.add_argument("--clock-port", default="", help="Optional clock port name override")
    p_tape.add_argument("--reset-port", default="", help="Optional reset port name override")
    p_tape.add_argument("--reset-active-low", action="store_true", help="Treat reset port as active-low")
    p_tape.set_defaults(func=_cmd_tapeout)

    p_gate = sub.add_parser("gate", help="Fail-closed pre-tapeout audit (exit 0 on pass, exit 2 on any silicon trap)")
    p_gate.add_argument("--sv", action="append", default=None, help="SystemVerilog module path to audit")
    p_gate.add_argument("--dataset", default=None, help="Dataset .jsonl path to audit for group leakage")
    p_gate.add_argument("--group-key", default="group_id", help="Group split cohort key")
    p_gate.add_argument("--gds", default=None, help="Binary .gds wafer path for raw-polygon 3D LVS audit")
    p_gate.add_argument("--die-json", default=None, help="Placed-and-routed die layout .json path")
    p_gate.add_argument("--metrics", action="append", default=None, help="Metrics .json path")
    p_gate.add_argument("--demo", action="store_true", help="Run end-to-end self-test gate audit")
    p_gate.add_argument("--out", default=None, help="Optional output gate JSON path")
    p_gate.set_defaults(func=_cmd_gate)

    p_demo = sub.add_parser("demo", help="Run 180-row RF burst dataset -> K=6 LUT .sv -> 130 nm .gds + wafer_3d.html")
    p_demo.add_argument("--out-dir", default="build/foundry-demo", help="Output directory for demo artifacts")
    p_demo.add_argument("--seed", type=int, default=20261226, help="Deterministic dataset seed")
    p_demo.set_defaults(func=_cmd_demo)

    p_stud = sub.add_parser("studio", help="Compile or verify the flagship offline 3D Silicon & Wave Studio HTML")
    p_stud.add_argument("--out", default=None, help="Output HTML path (defaults to build/silicon-studio.html)")
    p_stud.add_argument("--verify", action="store_true", help="Verify an existing studio HTML file")
    p_stud.add_argument("--include-all-scenarios", action="store_true", help="Include optional synthesis JSON stats")
    p_stud.set_defaults(func=_cmd_studio)

    return parser


def main(
    argv: list[str] | None = None,
    *,
    parser: argparse.ArgumentParser | None = None,
) -> int:
    active_parser = parser if parser is not None else build_parser()
    args = active_parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    _cli_parser = build_parser()
    _rc = main(parser=_cli_parser)
    if _rc != 0:
        _cli_parser.exit(status=_rc)
