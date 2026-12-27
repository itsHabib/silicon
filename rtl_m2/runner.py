"""Icarus Verilog (`iverilog`/`vvp`) and Yosys synthesis runner for Silicon Lab M2 (`rtl_m2/runner.py`).

Always passes `TMPDIR=/tmp` to EDA subprocesses and provides content-addressed `.vvp` binary
caching so multi-burst hardware verification runs in `< 30 ms` per burst.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence

from sdr.dsp_ref import (
    CoreDecision,
    classical_core_decide,
    cordic_vectoring,
    quantize_iq_sample,
    simulate_receiver_stream,
    wrap_signed,
)
from sdr.protocol import (
    DEFAULT_DEVICE_ID,
    GUARD_LEAD_SAMPLES,
    GUARD_TAIL_SAMPLES,
    MOD_BPSK,
    MOD_FSK2,
    MOD_OOK_MANCH,
    MOD_OOK_PWM,
    MOD_QPSK,
    PREAMBLE_BITS_1B,
    PREAMBLE_DIBITS_2B,
    QPSK_DIBIT_TO_BRADS,
    SPS,
    SUPPORTED_WIDTHS,
    frame_to_dibits,
    pack_frame_32,
)

RTL_M2_DIR = Path(__file__).resolve().parent
CORDIC_SV = RTL_M2_DIR / "cordic_vec.sv"
DSP_FRONTEND_SV = RTL_M2_DIR / "dsp_frontend.sv"
CLASSICAL_CORE_SV = RTL_M2_DIR / "classical_core.sv"
PACKET_FSM_SV = RTL_M2_DIR / "packet_fsm.sv"
RECEIVER_TOP_SV = RTL_M2_DIR / "receiver_top.sv"
TB_CORDIC_SV = RTL_M2_DIR / "tb_cordic.sv"
TB_RECEIVER_SV = RTL_M2_DIR / "tb_receiver.sv"

CACHE_DIR = Path("/tmp/silicon_lab_rtl_m2_cache")

TRACE_FIELDS: tuple[str, ...] = (
    "cycle",
    "rst",
    "valid",
    "i_in",
    "q_in",
    "env10",
    "phi8",
    "dphi1",
    "cfo_q4",
    "f0_env",
    "f1_env_rel",
    "f2_manch_delta",
    "f3_env_mad",
    "f4_dphi_rel",
    "f5_dphi_mad",
    "f6_psk_cos",
    "f7_psk_sin",
    "raw_dphi_sum16",
    "raw_psk_cos",
    "raw_psk_sin",
    "mod_vote",
    "bit_b1",
    "bit_b0",
    "cmp_mask",
    "sym_strobe",
    "fsm_state",
    "locked_mod",
    "rx_device",
    "rx_button",
    "rx_crc",
    "crc_reg",
    "crc_ok",
    "frame_valid",
    "ood_alert",
)

FORBIDDEN_MUL_TOKENS: tuple[str, ...] = (
    "$mul",
    "$__mul",
    "$__soft_mul",
    "SB_MAC16",
    "DSP48",
    "MULT18",
)


def _eda_env() -> dict[str, str]:
    return {**os.environ, "TMPDIR": "/tmp"}


def _resolve_tool(name: str) -> str:
    hb = Path("/opt/homebrew/bin") / name
    if hb.is_file() and os.access(hb, os.X_OK):
        return str(hb)
    found = shutil.which(name)
    if found:
        return found
    raise RuntimeError(f"Required EDA tool {name!r} not found at /opt/homebrew/bin/{name} or on PATH")


def _check_width(width: int) -> int:
    w = int(width)
    if w not in SUPPORTED_WIDTHS:
        raise ValueError(f"Unsupported ADC width {width}; expected one of {SUPPORTED_WIDTHS}")
    return w


def compile_receiver(
    width: int = 10,
    core_sv_path: str | Path | None = None,
    dynamic_timing: bool = False,
    glitch_blanking: bool = False,
    *,
    defines: Sequence[str] | None = None,
    out_vvp: str | Path | None = None,
    use_cache: bool = True,
) -> Path:
    """Compile `receiver_top` + pluggable `decision_core` + `tb_receiver` to a `.vvp` binary."""
    w = _check_width(width)
    core_path = Path(core_sv_path).resolve() if core_sv_path is not None else CLASSICAL_CORE_SV
    if not core_path.is_file():
        raise FileNotFoundError(f"Decision core SystemVerilog file not found: {core_path}")

    sources = (CORDIC_SV, DSP_FRONTEND_SV, core_path, PACKET_FSM_SV, RECEIVER_TOP_SV, TB_RECEIVER_SV)
    extra_defs = tuple(sorted(str(d) for d in (defines or ())))
    dt_flag = 1 if dynamic_timing else 0
    gb_flag = 1 if glitch_blanking else 0

    h = hashlib.sha256()
    h.update(f"W={w};DT={dt_flag};GB={gb_flag};DEFS={','.join(extra_defs)}\n".encode("utf-8"))
    for src in sources:
        h.update(src.name.encode("utf-8") + b"\0")
        h.update(src.read_bytes() + b"\0")
    digest = h.hexdigest()[:20]

    if out_vvp is not None:
        target = Path(out_vvp).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
    else:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        target = CACHE_DIR / f"rx_w{w}_dt{dt_flag}_gb{gb_flag}_{digest}.vvp"
        if use_cache and target.is_file():
            return target

    iverilog = _resolve_tool("iverilog")
    tmp_out = target.parent / f".tmp_{os.getpid()}_{target.name}"
    cmd = [
        iverilog,
        "-g2012",
        "-Wall",
        f"-DWIDTH={w}",
        f"-DDYNAMIC_TIMING={dt_flag}",
        f"-DGLITCH_BLANKING={gb_flag}",
        *(f"-D{d}" for d in extra_defs),
        "-s",
        "tb_receiver",
        "-o",
        str(tmp_out),
        *(str(s) for s in sources),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, env=_eda_env())
    if res.returncode != 0:
        tmp_out.unlink(missing_ok=True)
        raise RuntimeError(
            f"iverilog failed (exit {res.returncode}) compiling receiver with {core_path.name}:\n"
            f"{(res.stdout + res.stderr).strip()}"
        )
    os.replace(tmp_out, target)
    return target


def run_vvp_stream(
    iq_samples: Sequence[tuple[int, int]],
    width: int = 10,
    core_sv_path: str | Path | None = None,
    dynamic_timing: bool = False,
    glitch_blanking: bool = False,
    resets: Sequence[int] | None = None,
    valids: Sequence[int] | None = None,
    vcd_path: str | Path | None = None,
    *,
    vvp_path: str | Path | None = None,
    defines: Sequence[str] | None = None,
) -> list[dict[str, int]]:
    """Simulate `iq_samples` through `receiver_top.sv` in `vvp` and return parsed cycle dicts."""
    w = _check_width(width)
    n_samples = len(iq_samples)
    if resets is not None and len(resets) != n_samples:
        raise ValueError(f"resets length ({len(resets)}) must match iq_samples length ({n_samples})")
    if valids is not None and len(valids) != n_samples:
        raise ValueError(f"valids length ({len(valids)}) must match iq_samples length ({n_samples})")
    if n_samples == 0:
        return []

    compiled_vvp = (
        Path(vvp_path).resolve()
        if vvp_path is not None
        else compile_receiver(
            width=w,
            core_sv_path=core_sv_path,
            dynamic_timing=dynamic_timing,
            glitch_blanking=glitch_blanking,
            defines=defines,
        )
    )
    vvp_bin = _resolve_tool("vvp")

    with tempfile.TemporaryDirectory(prefix="rtl_m2_stream_", dir="/tmp") as tmpdir:
        tmp = Path(tmpdir)
        vec_file = tmp / "input.vec"
        out_file = tmp / "output.out"

        vec_lines = []
        for idx, (i_val, q_val) in enumerate(iq_samples):
            r = 0 if resets is None else (1 if int(resets[idx]) else 0)
            v = 1 if valids is None else (1 if int(valids[idx]) else 0)
            ii = wrap_signed(int(i_val), w)
            qq = wrap_signed(int(q_val), w)
            vec_lines.append(f"{r} {v} {ii} {qq}\n")
        vec_file.write_text("".join(vec_lines), encoding="utf-8")

        cmd = [vvp_bin, str(compiled_vvp), f"+vec={vec_file}", f"+out={out_file}"]
        vcd_target: Path | None = None
        if vcd_path is not None:
            vcd_target = Path(vcd_path).resolve()
            vcd_target.parent.mkdir(parents=True, exist_ok=True)
            cmd.append(f"+vcd={vcd_target}")

        res = subprocess.run(cmd, capture_output=True, text=True, env=_eda_env())
        combined_out = (res.stdout + res.stderr).strip()
        if res.returncode != 0 or "FATAL" in combined_out or not out_file.is_file():
            raise RuntimeError(f"vvp simulation failed (exit {res.returncode}):\n{combined_out}")

        if vcd_target is not None and vcd_target.is_file():
            vcd_txt = vcd_target.read_text(encoding="utf-8")
            vcd_txt = re.sub(r"\$date\n.*?\$end", "$date\n\tnormalized\n$end", vcd_txt, count=1, flags=re.S)
            vcd_target.write_text(vcd_txt, encoding="utf-8")

        raw_lines = out_file.read_text(encoding="utf-8").splitlines()

    if len(raw_lines) != n_samples:
        raise RuntimeError(f"vvp produced {len(raw_lines)} rows for {n_samples} input samples")

    n_fields = len(TRACE_FIELDS)
    trace: list[dict[str, int]] = []
    for idx, line in enumerate(raw_lines):
        parts = line.split()
        if len(parts) != n_fields:
            raise RuntimeError(f"Malformed vvp row {idx}: expected {n_fields} fields, got {len(parts)} ({line!r})")
        row = {key: int(val) for key, val in zip(TRACE_FIELDS, parts)}
        if row["cycle"] != idx:
            raise RuntimeError(f"Cycle index mismatch at row {idx}: got cycle={row['cycle']}")
        trace.append(row)
    return trace


def verify_stream_parity(
    iq_samples: Sequence[tuple[int, int]],
    width: int = 10,
    core_sv_path: str | Path | None = None,
    core_fn: Callable[[dict[str, int], int], CoreDecision] = classical_core_decide,
    dynamic_timing: bool = False,
    glitch_blanking: bool = False,
    resets: Sequence[int] | None = None,
    valids: Sequence[int] | None = None,
    vcd_path: str | Path | None = None,
    *,
    vvp_path: str | Path | None = None,
    defines: Sequence[str] | None = None,
) -> dict[str, object]:
    """Compare `sdr.dsp_ref.simulate_receiver_stream` vs `run_vvp_stream` across all 31 trace fields."""
    samples_list = [(int(i), int(q)) for i, q in iq_samples]
    resets_list = None if resets is None else [int(r) for r in resets]
    valids_list = None if valids is None else [int(v) for v in valids]

    ref_trace = simulate_receiver_stream(
        samples_list,
        width=width,
        core_fn=core_fn,
        dynamic_timing=dynamic_timing,
        glitch_blanking=glitch_blanking,
        resets=resets_list,
        valids=valids_list,
    )
    rtl_trace = run_vvp_stream(
        samples_list,
        width=width,
        core_sv_path=core_sv_path,
        dynamic_timing=dynamic_timing,
        glitch_blanking=glitch_blanking,
        resets=resets_list,
        valids=valids_list,
        vcd_path=vcd_path,
        vvp_path=vvp_path,
        defines=defines,
    )

    mismatches: list[dict[str, object]] = []
    for idx, (ref_row, rtl_row) in enumerate(zip(ref_trace, rtl_trace)):
        for key in TRACE_FIELDS:
            if ref_row[key] != rtl_row[key]:
                mismatches.append(
                    {
                        "cycle": idx,
                        "field": key,
                        "expected": ref_row[key],
                        "got": rtl_row[key],
                    }
                )

    valid_frames = [
        {
            "cycle": r["cycle"],
            "locked_mod": r["locked_mod"],
            "rx_device": r["rx_device"],
            "rx_button": r["rx_button"],
            "rx_crc": r["rx_crc"],
            "crc_ok": r["crc_ok"],
        }
        for r in rtl_trace
        if r["frame_valid"] == 1
    ]

    return {
        "ok": len(mismatches) == 0,
        "cycles": len(samples_list),
        "width": int(width),
        "dynamic_timing": bool(dynamic_timing),
        "glitch_blanking": bool(glitch_blanking),
        "mismatch_count": len(mismatches),
        "first_mismatch": mismatches[0] if mismatches else None,
        "mismatches": mismatches[:20],
        "frames_decoded": valid_frames,
        "ref_trace": ref_trace,
        "rtl_trace": rtl_trace,
    }


def _default_cordic_10bit_pairs(min_pairs: int = 26_000, seed: int = 20261225) -> list[tuple[int, int]]:
    """Build deterministic 25,000+ boundary, axis, diagonal, grid, and random 10-bit I/Q pairs."""
    lo, hi = -512, 511
    seen: set[tuple[int, int]] = set()
    ordered: list[tuple[int, int]] = []

    def add(i_val: int, q_val: int) -> None:
        pt = (max(lo, min(hi, int(i_val))), max(lo, min(hi, int(q_val))))
        if pt not in seen:
            seen.add(pt)
            ordered.append(pt)

    # Origin + extreme saturation corners + near-axis sign boundaries
    key_vals = (-512, -511, -510, -384, -256, -128, -64, -32, -16, -8, -3, -2, -1, 0, 1, 2, 3, 8, 16, 32, 64, 128, 256, 384, 510, 511)
    for a in key_vals:
        for b in key_vals:
            add(a, b)

    # Full axes and main diagonals
    for v in range(lo, hi + 1):
        add(v, 0)
        add(0, v)
        add(v, -1)
        add(-1, v)
        add(v, 1)
        add(1, v)
        add(v, v)
        add(v, -v if v != lo else hi)

    # Dense 11-step lattice across [-512..511]^2 (~9,000 points)
    for i_val in range(lo, hi + 1, 11):
        for q_val in range(lo, hi + 1, 11):
            add(i_val, q_val)

    # Deterministic PRNG fill past min_pairs
    rng = random.Random(seed)
    while len(ordered) < min_pairs:
        add(rng.randint(lo, hi), rng.randint(lo, hi))
    return ordered


def run_cordic_exhaustive(
    width: int = 6,
    *,
    pairs: Sequence[tuple[int, int]] | None = None,
    min_10bit_pairs: int = 26_000,
    defines: Sequence[str] | None = None,
) -> dict[str, object]:
    """Verify `cordic_vec.sv` against `sdr.dsp_ref.cordic_vectoring` on exhaustive or dense vectors."""
    w = _check_width(width)
    lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
    if pairs is not None:
        test_pairs = [(wrap_signed(int(i), w), wrap_signed(int(q), w)) for i, q in pairs]
    elif w <= 6:
        test_pairs = [(i, q) for i in range(lo, hi + 1) for q in range(lo, hi + 1)]
    else:
        test_pairs = _default_cordic_10bit_pairs(min_pairs=max(25_000, int(min_10bit_pairs)))

    iverilog = _resolve_tool("iverilog")
    vvp_bin = _resolve_tool("vvp")
    extra_defs = tuple(sorted(str(d) for d in (defines or ())))

    with tempfile.TemporaryDirectory(prefix=f"rtl_m2_cordic_w{w}_", dir="/tmp") as tmpdir:
        tmp = Path(tmpdir)
        vvp_out = tmp / "tb_cordic.vvp"
        vec_file = tmp / "cordic.vec"
        out_file = tmp / "cordic.out"

        cmd_compile = [
            iverilog,
            "-g2012",
            "-Wall",
            f"-DWIDTH={w}",
            *(f"-D{d}" for d in extra_defs),
            "-s",
            "tb_cordic",
            "-o",
            str(vvp_out),
            str(CORDIC_SV),
            str(TB_CORDIC_SV),
        ]
        c_res = subprocess.run(cmd_compile, capture_output=True, text=True, env=_eda_env())
        if c_res.returncode != 0:
            raise RuntimeError(f"iverilog failed compiling tb_cordic:\n{(c_res.stdout + c_res.stderr).strip()}")

        vec_file.write_text("".join(f"{i} {q}\n" for i, q in test_pairs), encoding="utf-8")
        r_res = subprocess.run(
            [vvp_bin, str(vvp_out), f"+vec={vec_file}", f"+out={out_file}"],
            capture_output=True,
            text=True,
            env=_eda_env(),
        )
        combined = (r_res.stdout + r_res.stderr).strip()
        if r_res.returncode != 0 or "FATAL" in combined or not out_file.is_file():
            raise RuntimeError(f"vvp failed running tb_cordic:\n{combined}")

        lines = out_file.read_text(encoding="utf-8").splitlines()

    if len(lines) != len(test_pairs):
        raise RuntimeError(f"tb_cordic produced {len(lines)} rows for {len(test_pairs)} pairs")

    mismatches: list[dict[str, int]] = []
    for idx, ((i_in, q_in), line) in enumerate(zip(test_pairs, lines)):
        parts = line.split()
        if len(parts) != 4:
            raise RuntimeError(f"Malformed tb_cordic row {idx}: {line!r}")
        ri, rq, got_env, got_phi = (int(x) for x in parts)
        if (ri, rq) != (i_in, q_in):
            raise RuntimeError(f"Vector alignment error at row {idx}: expected {(i_in, q_in)}, got {(ri, rq)}")
        exp_env, exp_phi = cordic_vectoring(i_in, q_in, w)
        if got_env != exp_env or got_phi != exp_phi:
            mismatches.append(
                {
                    "index": idx,
                    "i_in": i_in,
                    "q_in": q_in,
                    "expected_env": exp_env,
                    "got_env": got_env,
                    "expected_phi": exp_phi,
                    "got_phi": got_phi,
                }
            )

    return {
        "ok": len(mismatches) == 0,
        "width": w,
        "tested_pairs": len(test_pairs),
        "exhaustive": w <= 6 and pairs is None,
        "mismatch_count": len(mismatches),
        "first_mismatch": mismatches[0] if mismatches else None,
        "mismatches": mismatches[:20],
    }


def _synthesize_clean_packet_iq(
    mod: int,
    button_id: int = 0x01,
    *,
    width: int = 10,
    amp: float = 0.72,
    cfo_brads_per_sample: float = 0.0,
    device_id: int = DEFAULT_DEVICE_ID,
) -> list[tuple[int, int]]:
    """Deterministic physical I/Q packet burst generator for self-contained RTL & mutant probes."""
    _, frame_bits = pack_frame_32(button_id=button_id, device_id=device_id)
    samples_f: list[tuple[float, float]] = [(0.0, 0.0)] * GUARD_LEAD_SAMPLES

    phase_brads = 0.0
    sample_idx = 0

    def append_polar(mag: float, ph_brads: float) -> None:
        nonlocal sample_idx
        total_brads = ph_brads + cfo_brads_per_sample * sample_idx
        rad = total_brads * (math.pi / 128.0)
        samples_f.append((mag * math.cos(rad), mag * math.sin(rad)))
        sample_idx += 1

    if mod == MOD_OOK_PWM:
        all_bits = list(PREAMBLE_BITS_1B) + frame_bits
        for b in all_bits:
            hi_n = 12 if b else 4
            for s in range(SPS):
                append_polar(amp if s < hi_n else 0.0, 0.0)
    elif mod == MOD_OOK_MANCH:
        all_bits = list(PREAMBLE_BITS_1B) + frame_bits
        for b in all_bits:
            for s in range(SPS):
                on = (s < 8) if b == 1 else (s >= 8)
                append_polar(amp if on else 0.0, 0.0)
    elif mod == MOD_FSK2:
        all_bits = list(PREAMBLE_BITS_1B) + frame_bits
        for b in all_bits:
            df = 32.0 if b == 1 else -32.0
            for _ in range(SPS):
                phase_brads += df
                append_polar(amp, phase_brads)
    elif mod == MOD_BPSK:
        all_bits = list(PREAMBLE_BITS_1B) + frame_bits
        for b in all_bits:
            if b == 1:
                phase_brads += 128.0
            for _ in range(SPS):
                append_polar(amp, phase_brads)
    elif mod == MOD_QPSK:
        all_dibits = list(PREAMBLE_DIBITS_2B) + frame_to_dibits(frame_bits)
        for dibit in all_dibits:
            dphi = float(QPSK_DIBIT_TO_BRADS[dibit])
            for s in range(SPS):
                # Smooth step at symbol start so phi_hist[0] - phi_hist[16] equals exact dphi at phase 15
                if s == 0:
                    phase_brads += dphi
                append_polar(amp, phase_brads)
    else:
        raise ValueError(f"Unsupported modulation id {mod}")

    for _ in range(GUARD_TAIL_SAMPLES):
        samples_f.append((0.0, 0.0))

    quantized: list[tuple[int, int]] = []
    for fi, fq in samples_f:
        qi, _ = quantize_iq_sample(fi, width)
        qq, _ = quantize_iq_sample(fq, width)
        quantized.append((qi, qq))
    return quantized


def run_rtl_mutants(width: int = 10) -> dict[str, object]:
    """Compile and run all 5 planted RTL mutants and verify 100% kill rate with localized counterexamples."""
    w = _check_width(width)

    # Probe stream covering FSK2 (phase wrap + CRC), OOK_PWM boundary, and mid-packet reset
    fsk_burst = _synthesize_clean_packet_iq(MOD_FSK2, button_id=0x03, width=w, amp=0.72)
    qpsk_burst = _synthesize_clean_packet_iq(MOD_QPSK, button_id=0x05, width=w, amp=0.72)
    ook_burst = _synthesize_clean_packet_iq(MOD_OOK_PWM, button_id=0x01, width=w, amp=0.72)
    combined_stream = fsk_burst + qpsk_burst + ook_burst

    # Mid-stream reset vector during active packet reception (kills MUTANT_RESET_LOSES)
    reset_stream = list(fsk_burst)
    resets_mid = [0] * len(reset_stream)
    resets_mid[GUARD_LEAD_SAMPLES + 60] = 1

    mutant_specs: tuple[tuple[str, str, list[tuple[int, int]], list[int] | None], ...] = (
        (
            "MUTANT_CORDIC_SIGN",
            "cordic_vec.sv: flips stage-0 rotation direction",
            combined_stream,
            None,
        ),
        (
            "MUTANT_PHASE_NOWRAP",
            "dsp_frontend.sv: drops 8-bit modular +/-pi phase wrap on dphi_1",
            combined_stream,
            None,
        ),
        (
            "MUTANT_CLASSICAL_LT",
            "classical_core.sv: strict < instead of <= on c5/c7 comparators",
            combined_stream,
            None,
        ),
        (
            "MUTANT_CRC_POLY",
            "packet_fsm.sv: corrupts CRC-8 polynomial 0x07 -> 0x05",
            combined_stream,
            None,
        ),
        (
            "MUTANT_RESET_LOSES",
            "packet_fsm.sv: checks valid before synchronous rst",
            reset_stream,
            resets_mid,
        ),
    )

    results: list[dict[str, object]] = []
    killed_count = 0

    for macro, description, stream, rst_vec in mutant_specs:
        parity = verify_stream_parity(
            stream,
            width=w,
            core_sv_path=CLASSICAL_CORE_SV,
            core_fn=classical_core_decide,
            resets=rst_vec,
            defines=(macro,),
        )
        killed = parity["mismatch_count"] > 0
        if killed:
            killed_count += 1
        entry: dict[str, object] = {
            "mutant": macro,
            "description": description,
            "killed": killed,
            "status": "killed" if killed else "survived",
            "mismatch_count": parity["mismatch_count"],
            "first_counterexample": parity["first_mismatch"],
        }
        if macro == "MUTANT_CORDIC_SIGN":
            cordic_mut = run_cordic_exhaustive(width=4, defines=(macro,))
            entry["cordic_4bit_mismatches"] = cordic_mut["mismatch_count"]
            entry["cordic_first_counterexample"] = cordic_mut["first_mismatch"]
        results.append(entry)

    total = len(mutant_specs)
    return {
        "total_mutants": total,
        "killed_mutants": killed_count,
        "kill_rate": killed_count / float(total),
        "all_killed": killed_count == total,
        "width": w,
        "mutants": results,
    }


def _canonical_submodule_name(raw_mod_key: str) -> str | None:
    clean = raw_mod_key.lstrip("\\")
    for target in ("cordic_vec", "dsp_frontend", "decision_core", "packet_fsm", "receiver_top"):
        if clean == target or f"\\{target}\\" in clean or clean.endswith(f"\\{target}"):
            return target
    return None


def _rollup_cells(mod_key: str, modules: dict[str, dict[str, Any]], memo: dict[str, dict[str, int]]) -> dict[str, int]:
    if mod_key in memo:
        return memo[mod_key]

    mod_entry = modules[mod_key]
    raw_cells: dict[str, int] = {str(k): int(v) for k, v in mod_entry.get("num_cells_by_type", {}).items()}

    # Map stripped module names back to their keys in `modules`
    key_lookup = {mk.lstrip("\\"): mk for mk in modules}

    acc: dict[str, int] = {}
    for cell_type, count in raw_cells.items():
        stripped = cell_type.lstrip("\\")
        if cell_type in modules:
            child_cells = _rollup_cells(cell_type, modules, memo)
            for ck, cv in child_cells.items():
                acc[ck] = acc.get(ck, 0) + count * cv
        elif stripped in key_lookup:
            child_cells = _rollup_cells(key_lookup[stripped], modules, memo)
            for ck, cv in child_cells.items():
                acc[ck] = acc.get(ck, 0) + count * cv
        else:
            acc[cell_type] = acc.get(cell_type, 0) + count

    memo[mod_key] = acc
    return acc


def _count_ice40(cells: dict[str, int]) -> dict[str, int]:
    lut4 = int(cells.get("SB_LUT4", 0))
    carry = int(cells.get("SB_CARRY", 0))
    dff = sum(int(n) for t, n in cells.items() if t.startswith("SB_DFF"))
    dsp = sum(int(n) for t, n in cells.items() if any(tok in t for tok in FORBIDDEN_MUL_TOKENS))
    return {
        "lut4": lut4,
        "carry": carry,
        "dff": dff,
        "dsp": dsp,
        "area_lut_plus_dff": lut4 + dff,
    }


def _count_xc7(cells: dict[str, int]) -> dict[str, int]:
    lut_total = sum(int(cells.get(f"LUT{k}", 0)) for k in range(1, 7))
    lut6 = int(cells.get("LUT6", 0))
    carry4 = int(cells.get("CARRY4", 0))
    dff = sum(int(n) for t, n in cells.items() if t.startswith("FD"))
    muxf7 = int(cells.get("MUXF7", 0))
    muxf8 = int(cells.get("MUXF8", 0))
    inv = int(cells.get("INV", 0))
    dsp = sum(int(n) for t, n in cells.items() if any(tok in t for tok in FORBIDDEN_MUL_TOKENS))
    return {
        "lut_total": lut_total,
        "lut6": lut6,
        "carry4": carry4,
        "dff": dff,
        "muxf7": muxf7,
        "muxf8": muxf8,
        "inv": inv,
        "dsp": dsp,
        "area_lut_plus_dff": lut_total + dff,
    }


def _verify_zero_multipliers_and_latches(stat_json: dict[str, Any], target_name: str) -> None:
    modules: dict[str, dict[str, Any]] = stat_json.get("modules", {})
    design: dict[str, Any] = stat_json.get("design", {})
    scopes: list[tuple[str, dict[str, int]]] = [
        ("design", {str(k): int(v) for k, v in design.get("num_cells_by_type", {}).items()})
    ]
    for mk, mv in modules.items():
        scopes.append((mk, {str(k): int(v) for k, v in mv.get("num_cells_by_type", {}).items()}))

    for scope_name, cells in scopes:
        for cell_type, cnt in cells.items():
            if cnt <= 0:
                continue
            if any(tok.lower() in cell_type.lower() for tok in FORBIDDEN_MUL_TOKENS):
                raise RuntimeError(
                    f"Forbidden multiplier/DSP cell {cell_type} (count={cnt}) synthesized in {target_name}:{scope_name}"
                )
            if "DLATCH" in cell_type or cell_type in ("LDCE", "LDPE", "LD"):
                raise RuntimeError(
                    f"Inferred latch cell {cell_type} (count={cnt}) synthesized in {target_name}:{scope_name}"
                )


def synthesize_yosys(
    core_sv_path: str | Path | None = None,
    width: int = 10,
    dynamic_timing: bool = False,
    glitch_blanking: bool = False,
    out_dir: str | Path | None = None,
) -> dict[str, object]:
    """Synthesize `receiver_top` in Yosys for both `iCE40` and `Artix-7 (xc7)` and verify 0 DSP blocks."""
    w = _check_width(width)
    core_path = Path(core_sv_path).resolve() if core_sv_path is not None else CLASSICAL_CORE_SV
    if not core_path.is_file():
        raise FileNotFoundError(f"Decision core SystemVerilog file not found: {core_path}")

    yosys = _resolve_tool("yosys")
    dt_lit = "1'b1" if dynamic_timing else "1'b0"
    gb_lit = "1'b1" if glitch_blanking else "1'b0"
    sv_files = (CORDIC_SV, DSP_FRONTEND_SV, core_path, PACKET_FSM_SV, RECEIVER_TOP_SV)
    read_cmd = "read_verilog -sv " + " ".join(f'"{p}"' for p in sv_files)

    with tempfile.TemporaryDirectory(prefix=f"rtl_m2_yosys_w{w}_", dir="/tmp") as tmpdir:
        work = Path(out_dir).resolve() if out_dir is not None else Path(tmpdir)
        work.mkdir(parents=True, exist_ok=True)
        ice40_json_path = work / f"stat_ice40_w{w}.json"
        xc7_json_path = work / f"stat_xc7_w{w}.json"
        log_path = work / f"yosys_w{w}.log"

        script = "; ".join(
            [
                read_cmd,
                f"chparam -set WIDTH {w} -set DYNAMIC_TIMING {dt_lit} -set GLITCH_BLANKING {gb_lit} receiver_top",
                "hierarchy -check -top receiver_top",
                "design -save pre_synth",
                "synth_ice40 -noflatten -dsp -top receiver_top",
                f'tee -o "{ice40_json_path}" stat -json',
                "design -load pre_synth",
                "synth_xilinx -family xc7 -top receiver_top",
                f'tee -o "{xc7_json_path}" stat -json',
            ]
        )

        res = subprocess.run([yosys, "-Q", "-T", "-p", script], capture_output=True, text=True, env=_eda_env())
        full_log = res.stdout + res.stderr
        log_path.write_text(full_log, encoding="utf-8")
        if res.returncode != 0 or not ice40_json_path.is_file() or not xc7_json_path.is_file():
            raise RuntimeError(f"Yosys synthesis failed (exit {res.returncode}) for WIDTH={w}:\n{full_log[-2000:]}")

        ice40_data = json.loads(ice40_json_path.read_text(encoding="utf-8"))
        xc7_data = json.loads(xc7_json_path.read_text(encoding="utf-8"))

    _verify_zero_multipliers_and_latches(ice40_data, f"ice40(w={w})")
    _verify_zero_multipliers_and_latches(xc7_data, f"xc7(w={w})")

    ice40_memo: dict[str, dict[str, int]] = {}
    xc7_memo: dict[str, dict[str, int]] = {}
    ice40_by_canon: dict[str, dict[str, int]] = {}
    xc7_by_canon: dict[str, dict[str, int]] = {}

    for mk in ice40_data["modules"]:
        canon = _canonical_submodule_name(mk)
        if canon:
            ice40_by_canon[canon] = _rollup_cells(mk, ice40_data["modules"], ice40_memo)

    for mk in xc7_data["modules"]:
        canon = _canonical_submodule_name(mk)
        if canon:
            xc7_by_canon[canon] = _rollup_cells(mk, xc7_data["modules"], xc7_memo)

    ice40_design_cells = {str(k): int(v) for k, v in ice40_data["design"]["num_cells_by_type"].items()}
    xc7_design_cells = {str(k): int(v) for k, v in xc7_data["design"]["num_cells_by_type"].items()}

    ice40_top = _count_ice40(ice40_design_cells)
    xc7_top = _count_xc7(xc7_design_cells)

    submodules: dict[str, dict[str, dict[str, int]]] = {}
    for sub in ("dsp_frontend", "cordic_vec", "decision_core", "packet_fsm"):
        submodules[sub] = {
            "ice40": _count_ice40(ice40_by_canon.get(sub, {})),
            "xc7": _count_xc7(xc7_by_canon.get(sub, {})),
        }

    return {
        "width": w,
        "core_sv_path": str(core_path),
        "dynamic_timing": bool(dynamic_timing),
        "glitch_blanking": bool(glitch_blanking),
        "zero_dsp_verified": True,
        "dsp_multipliers": 0,
        "lut4": ice40_top["lut4"],
        "carry_ice40": ice40_top["carry"],
        "dff_ice40": ice40_top["dff"],
        "lut_xc7_total": xc7_top["lut_total"],
        "lut6_xc7": xc7_top["lut6"],
        "carry4_xc7": xc7_top["carry4"],
        "dff_xc7": xc7_top["dff"],
        "ice40": {
            **ice40_top,
            "cells_by_type": {k: v for k, v in sorted(ice40_design_cells.items()) if not k.startswith("$paramod") and k != "decision_core"},
        },
        "xc7": {
            **xc7_top,
            "cells_by_type": {k: v for k, v in sorted(xc7_design_cells.items()) if not k.startswith("$paramod") and k != "decision_core"},
        },
        "submodules": submodules,
    }
