"""Immutable SHA-256 verified M2 bundle server and loopback `vvp` hardware transceiver (`serve.py`).

Serves:
  - `/` (`/index.html`, `/style.css`, `/app.js`) — `#FAF8F4` Benchtop Oscilloscope & Logic Analyzer
  - `/data_m2/*` — SHA-256 verified Milestone 2 artifacts from `build/latest_m2.txt` & `manifest.json`
  - `POST /api/m2/simulate` — Loopback-only RF modulator + channel + real `vvp` 3-core simulation
  - `POST /api/m2/decode-wav` — Loopback-only 9.6 kHz quadrature WAV downconverter + real `vvp` decode
  - `GET /api/m2/last_custom.wav` — Playable 48 kHz (`9.6 kHz` carrier) WAV from the latest simulation
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import stat
import struct
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlsplit
import wave

os.environ["TMPDIR"] = "/tmp"

from checks.faults_m2 import inject_impulse_burst, inject_seu_1cycle, inject_wideband_jammer
from rtl_m2.runner import compile_receiver, run_vvp_stream
from sdr.acoustic import (
    demodulate_wav_to_iq,
    modulate_iq_to_wav_samples,
    read_wav_pcm,
    simulate_room_acoustic_channel,
    write_wav_bytes,
)
from sdr.channel import ChannelConfig, apply_channel
from sdr.modulator import modulate_burst
from sdr.protocol import (
    ACOUSTIC_CARRIER_HZ,
    ACOUSTIC_DECIMATION,
    ACOUSTIC_SAMPLE_RATE,
    ARCH_CLASSICAL,
    ARCH_GBDT,
    ARCH_LOGICNET,
    ARCHITECTURES,
    BUTTON_BY_NAME,
    BUTTONS,
    DEFAULT_DEVICE_ID,
    MOD_BY_NAME,
    MOD_NAMES,
    SUPPORTED_WIDTHS,
    pack_frame_32,
)
from ir import (
    CARRIER_HZ_DEFAULT,
    IR_BUTTON_BY_NAME,
    IR_BUTTONS,
    IR_PROTO_NAMES,
    IR_PROTO_RAW_CLONE,
    REMOTE_PROFILES,
    apply_ir_channel,
    encode_remote_button_pulses_us,
    list_macos_usb_serial_ports,
    parse_user_pulses_us,
    pulses_us_to_pronto_hex,
    send_nano_json_command,
)
from rtl_m3.runner_ir import compile_ir_cloner, run_ir_vvp_stream

ROOT = Path(__file__).resolve().parent
MAX_POST_BYTES = 5_000_000
MAX_DECODE_IQ_SAMPLES = 5_400
DEFAULT_PORT = 4632

CSP_HEADER = (
    "default-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' data: blob:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "frame-ancestors 'none'"
)

EXPLICIT_MIME: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".wav": "audio/wav",
    ".sv": "text/plain; charset=utf-8",
    ".vcd": "text/plain; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".log": "text/plain; charset=utf-8",
    ".png": "image/png",
    ".woff2": "font/woff2",
    ".gds": "application/octet-stream",
    ".v": "text/plain; charset=utf-8",
    ".ino": "text/plain; charset=utf-8",
    ".yaml": "text/plain; charset=utf-8",
    ".lib": "text/plain; charset=utf-8",
}

REQUIRED_M3_ASSETS: tuple[str, ...] = (
    "/data_m3/summary_m3.json",
    "/data_m3/rtl_m3/ir_classical_core.sv",
    "/data_m3/rtl_m3/ir_logicnet_core.sv",
    "/data_m3/asic/dies/logicnet_core_view.json",
    "/data_m3/asic/dies/logicnet_core.gds",
)

IR_COMPACT_TRACE_KEYS: tuple[str, ...] = (
    "ir_rx_n",
    "maj_rx_n",
    "pair_strobe",
    "pair_idx",
    "mark_ticks",
    "space_ticks",
    "f2_pair_sum",
    "f6_norm_pd_margin",
    "f7_norm_pw_margin",
    "proto_vote",
    "bit_vote",
    "cmp_mask",
    "locked_proto",
    "rx_proto",
    "rx_addr",
    "rx_cmd",
    "rx_button",
    "rx_bit_count",
    "integrity_ok",
    "frame_valid",
    "ood_alert",
    "clone_len",
    "clone_ready",
    "clone_active",
    "clone_tx_env",
    "clone_tx_carrier",
    "clone_done",
)

MAX_IR_CUSTOM_PULSES = 136
MAX_IR_SIM_TICKS = 24_000
USB_PORT_RE = re.compile(r"^/dev/cu\.usb(?:serial|modem)[A-Za-z0-9._-]{1,48}$")

REQUIRED_M2_ASSETS: tuple[str, ...] = (
    "/data_m2/summary.json",
    "/data_m2/gbdt_model.json",
    "/data_m2/logicnet_model.json",
    "/data_m2/cores/classical_core.sv",
    "/data_m2/cores/gbdt_core.sv",
    "/data_m2/cores/logicnet_core.sv",
    "/data_m2/rtl_src/classical_core.sv",
    "/data_m2/rtl_src/cordic_vec.sv",
    "/data_m2/rtl_src/dsp_frontend.sv",
    "/data_m2/rtl_src/gbdt_core.sv",
    "/data_m2/rtl_src/logicnet_core.sv",
    "/data_m2/rtl_src/packet_fsm.sv",
    "/data_m2/rtl_src/receiver_top.sv",
    "/data_m2/scenarios/cfo_fsk_mute.json",
)

TRACE_COLUMN_KEYS: tuple[str, ...] = (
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

ARCH_RUNTIME_CONFIG: dict[str, dict[str, Any]] = {
    ARCH_CLASSICAL: {
        "core_rel": "cores/classical_core.sv",
        "dynamic_timing": False,
        "glitch_blanking": False,
    },
    ARCH_GBDT: {
        "core_rel": "cores/gbdt_core.sv",
        "dynamic_timing": False,
        "glitch_blanking": False,
    },
    ARCH_LOGICNET: {
        "core_rel": "cores/logicnet_core.sv",
        "dynamic_timing": True,
        "glitch_blanking": True,
    },
}

DEFAULT_SIM_LOCK = threading.Lock()


@dataclass(frozen=True)
class M3BundleContext:
    """Immutable reference to the SHA-256 verified M3 ASIC & IR Cloner bundle on disk."""

    run_id: str
    run_dir: Path
    ir_core_paths: dict[str, Path]
    ir_core_sha256: dict[str, str]

    def verified_ir_core_path(self, core_id: str) -> Path:
        path = self.ir_core_paths[core_id]
        expected = self.ir_core_sha256[core_id]
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Tampered M3 IR SystemVerilog {path.name}: expected {expected}, got {actual}")
        return path


@dataclass(frozen=True)
class BundleContext:
    """Immutable reference to the SHA-256 verified M2 (and optional M3) bundle on disk."""

    run_id: str
    run_dir: Path
    core_paths: dict[str, Path]
    core_sha256: dict[str, str]
    m3: M3BundleContext | None = None

    def verified_core_path(self, arch_id: str) -> Path:
        path = self.core_paths[arch_id]
        expected = self.core_sha256[arch_id]
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Tampered core SystemVerilog {path.name}: expected {expected}, got {actual}")
        return path


def _content_type(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext in EXPLICIT_MIME:
        return EXPLICIT_MIME[ext]
    guessed, _ = mimetypes.guess_type(path)
    return guessed or "application/octet-stream"


def load_verified_bundle(
    build_dir: Path | None = None,
    viewer_dir: Path | None = None,
) -> tuple[dict[str, bytes], BundleContext]:
    """Load and verify every file in `build/latest_m2.txt` against `manifest.json` SHA-256 digests."""
    b_dir = (ROOT / "build") if build_dir is None else Path(build_dir)
    v_dir = (ROOT / "viewer") if viewer_dir is None else Path(viewer_dir)

    latest_file = b_dir / "latest_m2.txt"
    if not latest_file.is_file():
        raise FileNotFoundError(f"Missing {latest_file}. Build Milestone 2 with python3 run_m2.py")

    name = latest_file.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"m2-[\w-]+", name):
        raise ValueError(f"Invalid build/latest_m2.txt run identifier: {name!r}")

    run_dir = (b_dir / name).resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Verified bundle directory not found: {run_dir}")

    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {run_dir}")

    manifest_bytes = manifest_path.read_bytes()
    manifest_map = json.loads(manifest_bytes.decode("utf-8"))
    if not isinstance(manifest_map, dict) or not manifest_map:
        raise ValueError("manifest.json must be a non-empty JSON object")

    files: dict[str, bytes] = {
        "/data_m2/manifest.json": manifest_bytes,
        "/data_m2/latest_m2.txt": (name + "\n").encode("utf-8"),
    }

    for rel_key, expected_hex in manifest_map.items():
        if not isinstance(rel_key, str) or not isinstance(expected_hex, str):
            raise ValueError("Invalid manifest entry types")
        if rel_key.startswith("/") or "\\" in rel_key or ".." in Path(rel_key).parts:
            raise ValueError(f"Unsafe manifest path {rel_key!r}")
        target = (run_dir / rel_key).resolve()
        if not target.is_relative_to(run_dir) or not target.is_file():
            raise ValueError(f"Missing or out-of-bundle manifest path {rel_key!r}")
        content = target.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest != expected_hex:
            raise ValueError(
                f"SHA-256 mismatch on {rel_key}: expected {expected_hex}, got {digest}. "
                "Rebuild with python3 run_m2.py"
            )
        files["/data_m2/" + rel_key] = content

    for req in REQUIRED_M2_ASSETS:
        if req not in files:
            raise ValueError(f"Incomplete M2 bundle: missing {req}")

    if not v_dir.is_dir():
        raise FileNotFoundError(f"Viewer directory not found: {v_dir}")
    allowed_viewer_exts = {".html", ".js", ".css", ".svg", ".woff2", ".png", ".mjs"}
    for path in sorted(v_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in allowed_viewer_exts:
            rel_posix = path.relative_to(v_dir).as_posix()
            files["/" + rel_posix] = path.read_bytes()

    if "/index.html" not in files:
        raise ValueError("Missing viewer/index.html")

    core_paths: dict[str, Path] = {}
    core_sha: dict[str, str] = {}
    for arch_id, cfg in ARCH_RUNTIME_CONFIG.items():
        rel = str(cfg["core_rel"])
        core_paths[arch_id] = (run_dir / rel).resolve()
        core_sha[arch_id] = str(manifest_map[rel])

    ctx_m3: M3BundleContext | None = None
    latest_m3_file = b_dir / "latest_m3.txt"
    if latest_m3_file.is_file():
        m3_name = latest_m3_file.read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"m3-[\w-]+", m3_name):
            raise ValueError(f"Invalid build/latest_m3.txt run identifier: {m3_name!r}")
        m3_dir = (b_dir / m3_name).resolve()
        if not m3_dir.is_dir():
            raise FileNotFoundError(f"Verified M3 bundle directory not found: {m3_dir}")
        m3_manifest_path = m3_dir / "manifest.json"
        if not m3_manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest.json in {m3_dir}")
        m3_manifest_bytes = m3_manifest_path.read_bytes()
        m3_manifest_map = json.loads(m3_manifest_bytes.decode("utf-8"))
        if not isinstance(m3_manifest_map, dict) or not m3_manifest_map:
            raise ValueError("M3 manifest.json must be a non-empty JSON object")

        files["/data_m3/manifest.json"] = m3_manifest_bytes
        files["/data_m3/latest_m3.txt"] = (m3_name + "\n").encode("utf-8")

        for rel_key, expected_hex in m3_manifest_map.items():
            if not isinstance(rel_key, str) or not isinstance(expected_hex, str):
                raise ValueError("Invalid M3 manifest entry types")
            if rel_key.startswith("/") or "\\" in rel_key or ".." in Path(rel_key).parts:
                raise ValueError(f"Unsafe M3 manifest path {rel_key!r}")
            target = (m3_dir / rel_key).resolve()
            if not target.is_relative_to(m3_dir) or not target.is_file():
                raise ValueError(f"Missing or out-of-bundle M3 manifest path {rel_key!r}")
            content = target.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if digest != expected_hex:
                raise ValueError(
                    f"SHA-256 mismatch on M3 {rel_key}: expected {expected_hex}, got {digest}. "
                    "Rebuild with python3 run_m3.py"
                )
            files["/data_m3/" + rel_key] = content

        for req_m3 in REQUIRED_M3_ASSETS:
            if req_m3 not in files:
                raise ValueError(f"Incomplete M3 bundle: missing {req_m3}")

        ctx_m3 = M3BundleContext(
            run_id=m3_name,
            run_dir=m3_dir,
            ir_core_paths={
                "ir_classical": (m3_dir / "rtl_m3/ir_classical_core.sv").resolve(),
                "ir_pulse_ai": (m3_dir / "rtl_m3/ir_logicnet_core.sv").resolve(),
            },
            ir_core_sha256={
                "ir_classical": str(m3_manifest_map["rtl_m3/ir_classical_core.sv"]),
                "ir_pulse_ai": str(m3_manifest_map["rtl_m3/ir_logicnet_core.sv"]),
            },
        )

    ctx = BundleContext(
        run_id=name,
        run_dir=run_dir,
        core_paths=core_paths,
        core_sha256=core_sha,
        m3=ctx_m3,
    )
    return files, ctx


def snapshot(build_dir: Path | None = None, viewer_dir: Path | None = None) -> dict[str, bytes]:
    """Return verified in-memory asset map for `Replay` HTTP serving."""
    files, _ = load_verified_bundle(build_dir=build_dir, viewer_dir=viewer_dir)
    return files


def _compact_trace_columns(trace: list[dict[str, int]]) -> dict[str, list[int]]:
    return {k: [int(row[k]) for row in trace] for k in TRACE_COLUMN_KEYS}


def _summarize_trace(
    trace: list[dict[str, int]],
    expected_button: int | None,
    expected_mod: int | None,
) -> dict[str, Any]:
    if not trace:
        return {
            "frame_valid": 0,
            "valid_cycle": -1,
            "crc_ok": 0,
            "exact_match": 0,
            "locked_mod": 0,
            "locked_mod_name": "IDLE",
            "rx_device": 0,
            "rx_device_hex": "0x00",
            "rx_button": 0,
            "rx_button_hex": "0x00",
            "rx_button_name": "NONE",
            "rx_crc_hex": "0x00",
            "calc_crc_hex": "0x00",
            "ood_alert": 0,
            "ood_first_cycle": -1,
        }
    valids = [r for r in trace if r["frame_valid"] == 1]
    last = valids[-1] if valids else trace[-1]
    crc_ok = int(bool(valids) and last["crc_ok"] == 1)
    dev_ok = int(last["rx_device"]) == DEFAULT_DEVICE_ID
    btn_val = int(last["rx_button"])
    mod_val = int(last["locked_mod"])

    if expected_button is not None and expected_button > 0 and expected_mod is not None and expected_mod > 0:
        exact = int(crc_ok == 1 and dev_ok and btn_val == expected_button and mod_val == expected_mod)
    else:
        exact = int(crc_ok == 1 and dev_ok and (btn_val in BUTTONS) and (mod_val in MOD_NAMES and mod_val != 0))

    ood_alert = max((r["ood_alert"] for r in trace), default=0)
    ood_first = next((r["cycle"] for r in trace if r["ood_alert"] == 1), -1)
    valid_cycle = valids[-1]["cycle"] if valids else -1
    return {
        "frame_valid": int(bool(valids)),
        "valid_cycle": valid_cycle,
        "crc_ok": crc_ok,
        "exact_match": exact,
        "locked_mod": mod_val,
        "locked_mod_name": MOD_NAMES.get(mod_val, "IDLE"),
        "rx_device": int(last["rx_device"]),
        "rx_device_hex": f"0x{int(last['rx_device']):02X}",
        "rx_button": btn_val,
        "rx_button_hex": f"0x{btn_val:02X}",
        "rx_button_name": BUTTONS.get(btn_val, "NONE"),
        "rx_crc_hex": f"0x{int(last['rx_crc']):02X}",
        "calc_crc_hex": f"0x{int(last['crc_reg']):02X}",
        "ood_alert": int(ood_alert),
        "ood_first_cycle": ood_first,
    }


def _find_first_divergence(
    arch_traces: dict[str, dict[str, list[int]]],
    n_cycles: int,
) -> tuple[int, str]:
    cl_tr = arch_traces[ARCH_CLASSICAL]
    ln_tr = arch_traces[ARCH_LOGICNET]
    for cyc in range(n_cycles):
        if cl_tr["ood_alert"][cyc] != ln_tr["ood_alert"][cyc]:
            return (
                cyc,
                f"OOD alert diverges at cycle {cyc}: "
                f"Classical={cl_tr['ood_alert'][cyc]} vs LogicNet={ln_tr['ood_alert'][cyc]}",
            )
        in_post_pre = (cl_tr["fsm_state"][cyc] >= 2) or (ln_tr["fsm_state"][cyc] >= 2)
        if in_post_pre and (cl_tr["sym_strobe"][cyc] or ln_tr["sym_strobe"][cyc]):
            if cl_tr["locked_mod"][cyc] != ln_tr["locked_mod"][cyc]:
                c_mod = MOD_NAMES.get(cl_tr["locked_mod"][cyc], "IDLE")
                l_mod = MOD_NAMES.get(ln_tr["locked_mod"][cyc], "IDLE")
                return (
                    cyc,
                    f"Modulation lock diverges at cycle {cyc}: Classical={c_mod} vs LogicNet={l_mod}",
                )
            if cl_tr["bit_b1"][cyc] != ln_tr["bit_b1"][cyc] or cl_tr["bit_b0"][cyc] != ln_tr["bit_b0"][cyc]:
                return (
                    cyc,
                    f"Symbol bit diverges at strobe cycle {cyc}: "
                    f"Classical=({cl_tr['bit_b1'][cyc]},{cl_tr['bit_b0'][cyc]}) vs "
                    f"LogicNet=({ln_tr['bit_b1'][cyc]},{ln_tr['bit_b0'][cyc]})",
                )
            if cl_tr["fsm_state"][cyc] != ln_tr["fsm_state"][cyc]:
                return (
                    cyc,
                    f"Packet FSM state diverges at cycle {cyc}: "
                    f"Classical={cl_tr['fsm_state'][cyc]} vs LogicNet={ln_tr['fsm_state'][cyc]}",
                )
    return (-1, "All architectures agree across burst")


def _run_three_arch_vvp(
    ctx: BundleContext,
    iq_int: list[tuple[int, int]],
    adc_width: int,
    expected_button: int | None,
    expected_mod: int | None,
) -> tuple[dict[str, Any], dict[str, dict[str, list[int]]], int, str, float]:
    t0 = time.monotonic()
    arch_outcomes: dict[str, Any] = {}
    arch_traces: dict[str, dict[str, list[int]]] = {}

    for arch_id in ARCHITECTURES:
        cfg = ARCH_RUNTIME_CONFIG[arch_id]
        core_sv = ctx.verified_core_path(arch_id)
        rtl_tr = run_vvp_stream(
            iq_int,
            width=adc_width,
            core_sv_path=core_sv,
            dynamic_timing=bool(cfg["dynamic_timing"]),
            glitch_blanking=bool(cfg["glitch_blanking"]),
        )
        arch_outcomes[arch_id] = _summarize_trace(rtl_tr, expected_button, expected_mod)
        arch_traces[arch_id] = _compact_trace_columns(rtl_tr)

    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
    first_diff_cycle, first_diff_reason = _find_first_divergence(arch_traces, len(iq_int))
    return arch_outcomes, arch_traces, first_diff_cycle, first_diff_reason, elapsed_ms


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON number {token!r} is not permitted")


def _coerce_exact_int(raw: Any, name: str) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"{name} must be an integer")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            raise ValueError(f"{name} must be a finite integer")
        return int(raw)
    if isinstance(raw, str):
        s = raw.strip()
        if re.fullmatch(r"[+-]?\d+", s):
            return int(s)
    raise ValueError(f"Invalid integer for {name}: {raw!r}")


def _coerce_mod_id(raw: Any) -> int:
    if isinstance(raw, str):
        key = raw.strip().upper()
        if key in MOD_BY_NAME:
            mod_id = MOD_BY_NAME[key]
        elif key.isdecimal():
            mod_id = int(key)
        else:
            raise ValueError(f"Unknown modulation {raw!r}")
    else:
        mod_id = _coerce_exact_int(raw, "mod_id")
    if mod_id not in MOD_NAMES or mod_id == 0:
        raise ValueError(f"mod_id must be in 1..5, got {mod_id}")
    return mod_id


def _coerce_button_id(raw: Any) -> int:
    if isinstance(raw, str):
        key = raw.strip().upper()
        if key in BUTTON_BY_NAME:
            return BUTTON_BY_NAME[key]
        if key.startswith("0X") and len(key) <= 6:
            btn = int(key, 16)
        elif key.isdecimal():
            btn = int(key)
        else:
            raise ValueError(f"Unknown button {raw!r}")
    else:
        btn = _coerce_exact_int(raw, "button_id")
    if btn not in BUTTONS:
        raise ValueError(f"button_id must be in 1..8, got {btn}")
    return btn


def _coerce_float(raw: Any, name: str, lo: float, hi: float, default: float) -> float:
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        raise ValueError(f"{name} must be numeric")
    val = float(raw)
    if not math.isfinite(val) or not (lo <= val <= hi):
        raise ValueError(f"{name}={val} out of range [{lo}, {hi}]")
    return val


def _coerce_width(raw: Any, default: int = 10) -> int:
    if raw is None:
        return default
    w = _coerce_exact_int(raw, "adc_width")
    if w not in SUPPORTED_WIDTHS:
        raise ValueError(f"adc_width={w} must be one of {SUPPORTED_WIDTHS}")
    return w


class Replay(BaseHTTPRequestHandler):
    """Static verified bundle & loopback `vvp` hardware simulation handler."""

    def log_message(self, fmt: str, *args: Any) -> None:
        if getattr(self.server, "quiet_logs", False):
            return
        super().log_message(fmt, *args)

    def _write_common_headers(self, content_type: str, content_length: int) -> None:
        self.send_header("Content-Length", str(content_length))
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", CSP_HEADER)
        self.send_header("X-Content-Type-Options", "nosniff")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self._write_common_headers("application/json; charset=utf-8", len(body))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _verify_loopback_post(self) -> tuple[bool, int]:
        client_ip = self.client_address[0] if self.client_address else ""
        if client_ip != "127.0.0.1":
            self._send_json(403, {"error": "Loopback 127.0.0.1 access only"})
            return False, 0

        bound_host, bound_port = self.server.server_address[:2]
        expected_host = f"{bound_host}:{bound_port}"
        expected_origin = f"http://{expected_host}"

        host_hdr = self.headers.get("Host", "")
        if host_hdr != expected_host:
            self._send_json(403, {"error": f"Rejected Host header (expected {expected_host})"})
            return False, 0

        origin_hdr = self.headers.get("Origin")
        if origin_hdr is not None and origin_hdr != expected_origin:
            self._send_json(403, {"error": f"Rejected Origin header (expected {expected_origin})"})
            return False, 0

        referer_hdr = self.headers.get("Referer")
        if referer_hdr is not None and referer_hdr != expected_origin and not referer_hdr.startswith(expected_origin + "/"):
            self._send_json(403, {"error": "Rejected cross-origin Referer header"})
            return False, 0

        sec_site = self.headers.get("Sec-Fetch-Site")
        if sec_site is not None and sec_site not in ("same-origin", "none"):
            self._send_json(403, {"error": "Cross-site request blocked"})
            return False, 0

        raw_len = self.headers.get("Content-Length", "")
        if not raw_len.isdecimal() or len(raw_len) > 9:
            self._send_json(400, {"error": "Missing or invalid Content-Length"})
            return False, 0
        size = int(raw_len)
        if size <= 0:
            self._send_json(400, {"error": "Empty request body"})
            return False, 0
        if size > MAX_POST_BYTES:
            self._send_json(413, {"error": f"Payload exceeds {MAX_POST_BYTES} bytes"})
            return False, 0

        return True, size

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/":
            path = "/index.html"

        if path == "/api/m3/usb-ports":
            client_ip = self.client_address[0] if self.client_address else ""
            bound_host, bound_port = self.server.server_address[:2]
            if client_ip != "127.0.0.1" or self.headers.get("Host", "") != f"{bound_host}:{bound_port}":
                self._send_json(403, {"error": "Loopback 127.0.0.1 access only"})
                return
            ports = list_macos_usb_serial_ports()
            self._send_json(200, {"ports": ports, "count": len(ports)})
            return

        data = self.server.assets.get(path)
        if data is None and path == "/api/m2/last_custom.wav":
            data = getattr(self.server, "last_custom_wav", None)
        if data is None:
            self.send_error(404)
            return

        size = len(data)
        range_hdr = self.headers.get("Range", "")
        span = re.fullmatch(r"bytes=(\d+)-(\d*)", range_hdr)
        if span:
            start = int(span[1])
            end = min(int(span[2] or (size - 1)), size - 1)
            if start > end or size == 0:
                self.send_error(416)
                return
            data = data[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)

        self.send_header("Accept-Ranges", "bytes")
        self._write_common_headers(_content_type(path), len(data))
        self.end_headers()
        if self.command == "GET":
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

    def do_POST(self) -> None:
        parsed = urlsplit(self.path)
        route = parsed.path
        if route not in ("/api/m2/simulate", "/api/m2/decode-wav", "/api/m3/ir-simulate", "/api/m3/usb-command"):
            self._send_json(404, {"error": f"Unknown endpoint {route}"})
            return

        ok, body_len = self._verify_loopback_post()
        if not ok:
            return

        ctx: BundleContext | None = getattr(self.server, "m2_context", None)
        if ctx is None:
            self._send_json(503, {"error": "M2 bundle context not initialized"})
            return

        raw_body = self.rfile.read(body_len)
        if len(raw_body) != body_len:
            self._send_json(400, {"error": "Truncated request body"})
            return

        lock: threading.Lock = getattr(self.server, "sim_lock", DEFAULT_SIM_LOCK)
        if not lock.acquire(timeout=30.0):
            self._send_json(429, {"error": "Hardware simulator busy; retry shortly"})
            return
        try:
            if route == "/api/m2/simulate":
                self._handle_simulate(ctx, raw_body)
            elif route == "/api/m2/decode-wav":
                self._handle_decode_wav(ctx, raw_body, parsed.query)
            elif route == "/api/m3/ir-simulate":
                self._handle_ir_simulate(ctx, raw_body)
            else:
                self._handle_usb_command(raw_body)
        finally:
            lock.release()

    def _handle_simulate(self, ctx: BundleContext, raw_body: bytes) -> None:
        ctype = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if ctype != "application/json":
            self._send_json(415, {"error": "Expected Content-Type: application/json"})
            return

        try:
            req = json.loads(raw_body.decode("utf-8"), parse_constant=_reject_json_constant)
            if not isinstance(req, dict):
                raise ValueError("JSON body must be an object")
            mod_id = _coerce_mod_id(req.get("mod_id", 3))
            button_id = _coerce_button_id(req.get("button_id", 2))
            snr_db = _coerce_float(req.get("snr_db"), "snr_db", -10.0, 40.0, 18.0)
            cfo_brads = _coerce_float(req.get("cfo_brads"), "cfo_brads", -48.0, 48.0, 0.0)
            echo_amp = _coerce_float(req.get("echo_amp"), "echo_amp", 0.0, 0.85, 0.0)
            ook_pedestal = _coerce_float(req.get("ook_pedestal"), "ook_pedestal", 0.0, 0.45, 0.0)
            clock_drift_pct = _coerce_float(req.get("clock_drift_pct"), "clock_drift_pct", -3.0, 3.0, 0.0)
            adc_width = _coerce_width(req.get("adc_width"), default=10)
            seed = _coerce_exact_int(req.get("seed", 1337), "seed") & 0x7FFFFFFF
            fault_mode = str(req.get("fault_mode", "none")).strip().lower()
            if fault_mode not in ("none", "seu_1cycle", "impulse_burst", "rpitx_jammer"):
                raise ValueError(f"Unsupported fault_mode {fault_mode!r}")
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError, OverflowError) as exc:
            self._send_json(400, {"error": str(exc)})
            return

        burst = modulate_burst(
            mod_id=mod_id,
            button_id=button_id,
            device_id=DEFAULT_DEVICE_ID,
            clock_drift_pct=clock_drift_pct,
        )
        ch_cfg = ChannelConfig(
            snr_db=snr_db,
            cfo_brads=cfo_brads,
            echo_amp=echo_amp,
            echo_delay=5,
            echo_phase_rad=0.6,
            ook_pedestal=ook_pedestal,
            impulse_prob=0.0,
            jammer_active=False,
            adc_width=adc_width,
            seed=seed,
        )
        ch_out = apply_channel(burst.iq_float, ch_cfg)
        iq_int = list(ch_out.iq_int)
        injected_cycles: list[int] = []
        expect_ood = False

        if fault_mode == "seu_1cycle":
            target_cyc = min(392, max(48, len(iq_int) // 2))
            iq_int, injected_cycles = inject_seu_1cycle(iq_int, width=adc_width, target_cycle=target_cyc)
        elif fault_mode == "impulse_burst":
            start_cyc = min(388, max(48, len(iq_int) // 2))
            iq_int, injected_cycles = inject_impulse_burst(
                iq_int, width=adc_width, start_cycle=start_cyc, duration=10
            )
        elif fault_mode == "rpitx_jammer":
            dur = min(360, max(64, len(iq_int) - 96))
            iq_int, injected_cycles = inject_wideband_jammer(
                iq_int, width=adc_width, start_cycle=72, duration=dur
            )
            expect_ood = True

        try:
            outcomes, traces, first_diff_cycle, first_diff_reason, vvp_ms = _run_three_arch_vvp(
                ctx=ctx,
                iq_int=iq_int,
                adc_width=adc_width,
                expected_button=button_id,
                expected_mod=mod_id,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            self._send_json(500, {"error": f"vvp hardware simulation failed: {exc}"})
            return

        # Synthesize playable 48 kHz (9.6 kHz carrier) quadrature WAV for the simulated burst
        # (using post-fault quantized I/Q whenever a hardware fault or jammer was injected).
        if fault_mode != "none":
            full_scale = float((1 << (adc_width - 1)) - 1)
            wav_iq_source = [(i / full_scale, q / full_scale) for i, q in iq_int]
        else:
            wav_iq_source = ch_out.iq_float
        pcm = modulate_iq_to_wav_samples(
            wav_iq_source,
            sample_rate=ACOUSTIC_SAMPLE_RATE,
            carrier_hz=ACOUSTIC_CARRIER_HZ,
            decimation=ACOUSTIC_DECIMATION,
        )
        self.server.last_custom_wav = write_wav_bytes(pcm, sample_rate=ACOUSTIC_SAMPLE_RATE)

        mod_name = MOD_NAMES[mod_id]
        btn_name = BUTTONS[button_id]
        fault_tag = "" if fault_mode == "none" else f" · fault={fault_mode}"
        payload = {
            "name": "live_custom_vvp",
            "title": (
                f"Live vvp · {mod_name} · {btn_name} "
                f"(SNR {snr_db:+.1f} dB, CFO {cfo_brads:+.1f} brads, {adc_width}b{fault_tag})"
            ),
            "description": (
                f"Live loopback Icarus Verilog (`vvp`) simulation across all 3 compiled receivers in {vvp_ms:.1f} ms. "
                f"Transmitted 0x{burst.frame_word:08X} ({mod_name}, {btn_name}, {adc_width}-bit ADC, "
                f"SNR={snr_db:.1f} dB, CFO={cfo_brads:+.1f} brads/sample, echo={echo_amp:.2f}, "
                f"pedestal={ook_pedestal:.2f}, drift={clock_drift_pct:+.2f}%, fault={fault_mode})."
            ),
            "mod_id": mod_id,
            "mod_name": mod_name,
            "button_id": button_id,
            "button_name": btn_name,
            "device_id": DEFAULT_DEVICE_ID,
            "expected_word_hex": f"0x{burst.frame_word:08X}",
            "adc_width": adc_width,
            "clock_drift_pct": clock_drift_pct,
            "sample_count": len(iq_int),
            "clip_count": ch_out.clip_count,
            "expect_ood_alert": expect_ood,
            "injected_cycles": injected_cycles,
            "fault_mode": fault_mode,
            "channel_config": {
                "snr_db": snr_db,
                "cfo_brads": cfo_brads,
                "echo_amp": echo_amp,
                "echo_delay": 5,
                "echo_phase_rad": 0.6,
                "ook_pedestal": ook_pedestal,
                "impulse_prob": 0.0,
                "jammer_active": False,
                "adc_width": adc_width,
                "seed": seed,
            },
            "first_diff_cycle": first_diff_cycle,
            "first_diff_reason": first_diff_reason,
            "outcomes": outcomes,
            "traces": traces,
            "vvp_elapsed_ms": vvp_ms,
            "wav_url": "/api/m2/last_custom.wav",
        }
        self._send_json(200, payload)

    def _handle_ir_simulate(self, ctx: BundleContext, raw_body: bytes) -> None:
        ctype = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if ctype != "application/json":
            self._send_json(415, {"error": "Expected Content-Type: application/json"})
            return
        if ctx.m3 is None:
            self._send_json(503, {"error": "M3 bundle not loaded; run python3 run_m3.py"})
            return

        try:
            req = json.loads(raw_body.decode("utf-8"), parse_constant=_reject_json_constant)
            if not isinstance(req, dict):
                raise ValueError("JSON body must be an object")

            drift = _coerce_float(req.get("clock_drift_pct"), "clock_drift_pct", -18.0, 18.0, 0.0)
            shrink = _coerce_float(req.get("mark_shrink_us"), "mark_shrink_us", -180.0, 120.0, 0.0)
            glitch = _coerce_exact_int(req.get("glitch_ticks", 0), "glitch_ticks")
            if glitch not in (0, 1):
                raise ValueError("glitch_ticks must be 0 or 1")
            corrupt_raw = req.get("corrupt_integrity", False)
            if not isinstance(corrupt_raw, bool):
                raise ValueError("corrupt_integrity must be a boolean")
            corrupt_integrity = bool(corrupt_raw)
            enable_replay_raw = req.get("enable_clone_replay", True)
            if not isinstance(enable_replay_raw, bool):
                raise ValueError("enable_clone_replay must be a boolean")
            enable_clone_replay = bool(enable_replay_raw)

            raw_text = str(req.get("raw_pulses_text", "") or "").strip()
            if raw_text:
                if len(raw_text) > 16_000:
                    raise ValueError("raw_pulses_text exceeds 16,000 characters")
                base_pulses = parse_user_pulses_us(raw_text)
                if not (2 <= len(base_pulses) <= MAX_IR_CUSTOM_PULSES):
                    raise ValueError(f"Custom pulse count must be in 2..{MAX_IR_CUSTOM_PULSES}")
                for pv in base_pulses:
                    if not math.isfinite(pv) or not (128.0 <= float(pv) <= 60_000.0):
                        raise ValueError(f"Pulse duration {pv} us out of range [128, 60000]")
                remote_name = "custom_raw"
                expected_proto = IR_PROTO_RAW_CLONE
                proto_name = "CUSTOM_INPUT"
                carrier_hz = CARRIER_HZ_DEFAULT
                expected_btn = 0
                btn_name = "CUSTOM"
                addr_val = 0
                cmd_val = 0
                title = f"Custom IR Pulse Capture ({len(base_pulses)} edges)"
            else:
                remote_name = str(req.get("remote_name", "samsung_tv")).strip()
                if remote_name not in REMOTE_PROFILES:
                    raise ValueError(f"Unknown remote_name {remote_name!r}")
                raw_btn = req.get("button_id", 2)
                if isinstance(raw_btn, str) and raw_btn.strip().upper() in IR_BUTTON_BY_NAME:
                    expected_btn = IR_BUTTON_BY_NAME[raw_btn.strip().upper()]
                else:
                    expected_btn = _coerce_exact_int(raw_btn, "button_id")
                if expected_btn not in IR_BUTTONS:
                    raise ValueError(f"IR button_id must be in 1..8, got {expected_btn}")
                enc = encode_remote_button_pulses_us(
                    remote_name,
                    expected_btn,
                    corrupt_integrity=corrupt_integrity,
                )
                base_pulses = list(enc["pulses_us"])
                expected_proto = int(enc["proto"])
                proto_name = str(enc["proto_name"])
                carrier_hz = int(enc["carrier_hz"])
                btn_name = str(enc["button_name"])
                addr_val = int(enc["addr"])
                cmd_val = int(enc["cmd"])
                if remote_name == "unknown_ac_raw":
                    expected_btn = 0
                title = f"{remote_name} · {btn_name} (drift {drift:+.1f}%, mark {shrink:+.0f} us)"

            chan = apply_ir_channel(
                base_pulses,
                clock_drift_pct=drift,
                mark_shrink_us=shrink,
                glitch_ticks=glitch,
                lead_idle_ticks=28,
                tail_idle_ticks=490,
            )
            ir_rx_n = list(chan["ir_rx_n"])
            if len(ir_rx_n) > MAX_IR_SIM_TICKS:
                raise ValueError(f"IR stream length ({len(ir_rx_n)} ticks) exceeds {MAX_IR_SIM_TICKS}")
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError, OverflowError) as exc:
            self._send_json(400, {"error": str(exc)})
            return

        t0 = time.monotonic()
        try:
            cls_sv = ctx.m3.verified_ir_core_path("ir_classical")
            ai_sv = ctx.m3.verified_ir_core_path("ir_pulse_ai")
            n_cap = len(ir_rx_n)
            if enable_clone_replay:
                replay_pad = min(MAX_IR_SIM_TICKS, max(120, n_cap + 60))
                full_rx = ir_rx_n + [1] * replay_pad
                arms = [1] * n_cap + [0] * replay_pad
                fires = [0] * n_cap + [1] + [0] * (replay_pad - 1)
            else:
                full_rx = ir_rx_n
                arms = [0] * n_cap
                fires = [0] * n_cap

            tr_cls = run_ir_vvp_stream(full_rx, core_sv_path=cls_sv, clone_arms=arms, clone_fires=fires)
            tr_ai = run_ir_vvp_stream(full_rx, core_sv_path=ai_sv, clone_arms=arms, clone_fires=fires)
        except (OSError, RuntimeError, ValueError) as exc:
            self._send_json(500, {"error": f"vvp IR simulation failed: {exc}"})
            return

        vvp_ms = round((time.monotonic() - t0) * 1000.0, 2)

        def _sum_ir(tr: list[dict[str, int]]) -> dict[str, Any]:
            valids = [r for r in tr if int(r["frame_valid"]) == 1]
            last = valids[-1] if valids else tr[-1]
            integ = int(bool(valids) and int(last["integrity_ok"]) == 1)
            rx_btn = int(last["rx_button"])
            rx_p = int(last["rx_proto"])
            if expected_btn > 0 and expected_proto != IR_PROTO_RAW_CLONE:
                exact = int(integ == 1 and rx_btn == expected_btn and rx_p == expected_proto)
            else:
                exact = int(integ == 1 and rx_btn in IR_BUTTONS and rx_p in (1, 2, 3, 4))
            return {
                "frame_valid": int(bool(valids)),
                "valid_cycle": int(valids[-1]["cycle"]) if valids else -1,
                "integrity_ok": integ,
                "exact_match": exact,
                "rx_proto": rx_p,
                "rx_proto_name": IR_PROTO_NAMES.get(rx_p, "NONE"),
                "rx_addr": int(last["rx_addr"]),
                "rx_addr_hex": f"0x{int(last['rx_addr']):02X}",
                "rx_cmd": int(last["rx_cmd"]),
                "rx_cmd_hex": f"0x{int(last['rx_cmd']):02X}",
                "rx_button": rx_btn,
                "rx_button_name": IR_BUTTONS.get(rx_btn, "NONE"),
                "rx_bit_count": int(last["rx_bit_count"]),
                "ood_alert": max((int(r["ood_alert"]) for r in tr), default=0),
                "clone_ready": int(tr[-1]["clone_ready"]) if tr else 0,
                "clone_len": int(tr[-1]["clone_len"]) if tr else 0,
                "clone_done": max((int(r["clone_done"]) for r in tr), default=0),
            }

        impaired_us = [round(float(x), 1) for x in chan["pulses_us"]]
        pronto_hex = pulses_us_to_pronto_hex(impaired_us, carrier_hz=float(carrier_hz))
        self._send_json(
            200,
            {
                "id": "live_ir_vvp",
                "title": title,
                "remote_name": remote_name,
                "proto": expected_proto,
                "proto_name": proto_name,
                "carrier_hz": carrier_hz,
                "addr_hex": f"0x{addr_val:02X}",
                "cmd_hex": f"0x{cmd_val:02X}",
                "button_id": expected_btn,
                "button_name": btn_name,
                "clock_drift_pct": drift,
                "mark_shrink_us": shrink,
                "glitch_ticks": glitch,
                "corrupt_integrity": corrupt_integrity,
                "capture_tick_count": len(ir_rx_n),
                "total_tick_count": len(full_rx),
                "impaired_pulses_us": impaired_us,
                "pronto_hex": pronto_hex,
                "vvp_elapsed_ms": vvp_ms,
                "outcomes": {
                    "ir_classical": _sum_ir(tr_cls),
                    "ir_pulse_ai": _sum_ir(tr_ai),
                },
                "traces": {
                    "ir_classical": {k: [int(r[k]) for r in tr_cls] for k in IR_COMPACT_TRACE_KEYS},
                    "ir_pulse_ai": {k: [int(r[k]) for r in tr_ai] for k in IR_COMPACT_TRACE_KEYS},
                },
            },
        )

    def _handle_usb_command(self, raw_body: bytes) -> None:
        ctype = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if ctype != "application/json":
            self._send_json(415, {"error": "Expected Content-Type: application/json"})
            return
        try:
            req = json.loads(raw_body.decode("utf-8"), parse_constant=_reject_json_constant)
            if not isinstance(req, dict):
                raise ValueError("JSON body must be an object")
            port = str(req.get("port", "")).strip()
            if not USB_PORT_RE.fullmatch(port):
                raise ValueError("Invalid macOS USB serial device path (expected /dev/cu.usbserial* or /dev/cu.usbmodem*)")
            try:
                st_mode = os.stat(port).st_mode
            except FileNotFoundError as exc:
                raise ValueError(f"USB serial port not connected: {port}") from exc
            if not stat.S_ISCHR(st_mode):
                raise ValueError(f"Rejected non-character device path: {port}")

            cmd = str(req.get("cmd", "ping")).strip().lower()
            if cmd not in ("ping", "blast"):
                raise ValueError("cmd must be 'ping' or 'blast'")

            if cmd == "ping":
                nano_cmd: dict[str, Any] = {"cmd": "ping"}
            else:
                khz = _coerce_exact_int(req.get("khz", 38), "khz")
                if not (30 <= khz <= 56):
                    raise ValueError("khz must be in 30..56")
                raw_pulses = req.get("pulses_us")
                if not isinstance(raw_pulses, list) or not (2 <= len(raw_pulses) <= MAX_IR_CUSTOM_PULSES):
                    raise ValueError(f"pulses_us must be a list of 2..{MAX_IR_CUSTOM_PULSES} integers")
                clean_pulses = []
                for idx, val in enumerate(raw_pulses):
                    iv = int(round(_coerce_float(val, f"pulses_us[{idx}]", 32.0, 60_000.0, 560.0)))
                    clean_pulses.append(iv)
                nano_cmd = {"cmd": "blast", "khz": khz, "pulses_us": clean_pulses}
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError, OverflowError, OSError) as exc:
            self._send_json(400, {"error": str(exc)})
            return

        try:
            reply = send_nano_json_command(port, nano_cmd, timeout_s=3.2, handshake=True)
        except (OSError, TimeoutError, ValueError, RuntimeError) as exc:
            self._send_json(502, {"error": f"Nano USB serial communication error: {exc}"})
            return
        self._send_json(200, {"ok": True, "port": port, "reply": reply})

    def _handle_decode_wav(self, ctx: BundleContext, wav_bytes: bytes, query_string: str) -> None:
        ctype = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if ctype not in ("audio/wav", "audio/x-wav", "audio/wave", "application/octet-stream"):
            self._send_json(415, {"error": f"Unsupported Content-Type {ctype!r} for WAV decode"})
            return
        if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
            self._send_json(415, {"error": "Invalid RIFF WAVE header"})
            return

        qs = parse_qs(query_string)
        try:
            carrier_hz = _coerce_float(
                qs.get("carrier_hz", [None])[0], "carrier_hz", 6000.0, 12000.0, float(ACOUSTIC_CARRIER_HZ)
            )
            adc_width = _coerce_width(qs.get("adc_width", [None])[0], default=10)
            room_echo = qs.get("room_echo", ["0"])[0] in ("1", "true", "yes")
            exp_btn_raw = qs.get("expected_button", [None])[0]
            exp_mod_raw = qs.get("expected_mod", [None])[0]
            exp_btn = _coerce_button_id(exp_btn_raw) if exp_btn_raw not in (None, "", "0") else None
            exp_mod = _coerce_mod_id(exp_mod_raw) if exp_mod_raw not in (None, "", "0") else None
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return

        try:
            max_upload_frames = int(MAX_DECODE_IQ_SAMPLES * (192_000.0 / 4000.0)) + 1024
            pcm_in, rate_in = read_wav_pcm(wav_bytes, max_frames=max_upload_frames)
            if not (8_000 <= int(rate_in) <= 192_000):
                raise ValueError(f"WAV sample_rate={rate_in} must be in [8000, 192000] Hz")
            if carrier_hz >= 0.49 * float(rate_in):
                raise ValueError(f"carrier_hz={carrier_hz} exceeds Nyquist for sample_rate={rate_in}")

            # Bound PCM length prior to 97-tap FIR convolution so multi-megabyte uploads never starve sim_lock
            max_pcm_samples = int(MAX_DECODE_IQ_SAMPLES * (float(rate_in) / 4000.0)) + 512
            bounded_pcm = pcm_in[:max_pcm_samples]
            if room_echo:
                bounded_pcm = simulate_room_acoustic_channel(
                    bounded_pcm,
                    reverb_alpha=0.16,
                    reverb_delay_ms=1.25,
                    mic_snr_db=24.0,
                    seed=7,
                    sample_rate=rate_in,
                )
            active_wav = write_wav_bytes(bounded_pcm, sample_rate=rate_in)

            dem = demodulate_wav_to_iq(
                bounded_pcm,
                carrier_hz=carrier_hz,
                decimation=ACOUSTIC_DECIMATION,
                adc_width=adc_width,
                sample_rate=rate_in,
            )
        except (EOFError, ValueError, OSError, wave.Error, struct.error, ArithmeticError) as exc:
            self._send_json(400, {"error": f"Unable to demodulate WAV audio: {exc}"})
            return

        if not dem.iq_int:
            self._send_json(400, {"error": "WAV contains zero decimated baseband samples"})
            return

        iq_int = dem.iq_int[:MAX_DECODE_IQ_SAMPLES]
        try:
            outcomes, traces, first_diff_cycle, first_diff_reason, vvp_ms = _run_three_arch_vvp(
                ctx=ctx,
                iq_int=iq_int,
                adc_width=adc_width,
                expected_button=exp_btn,
                expected_mod=exp_mod,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            self._send_json(500, {"error": f"vvp hardware decode failed: {exc}"})
            return

        self.server.last_custom_wav = active_wav

        # Infer display label from LogicNet/GBDT verified packet if caller decoded blind microphone audio
        ln_out = outcomes[ARCH_LOGICNET]
        gb_out = outcomes[ARCH_GBDT]
        best_out = ln_out if ln_out["crc_ok"] == 1 else (gb_out if gb_out["crc_ok"] == 1 else outcomes[ARCH_CLASSICAL])
        inferred_mod = exp_mod if exp_mod is not None else int(best_out["locked_mod"])
        inferred_btn = exp_btn if exp_btn is not None else int(best_out["rx_button"])
        mod_label = MOD_NAMES.get(inferred_mod, "IDLE")
        btn_label = BUTTONS.get(inferred_btn, "NONE")
        echo_tag = "Room-Echo (1.25 ms, α=0.16, 24 dB)" if room_echo else "Direct Acoustic OTA"

        if exp_btn is not None:
            exp_word, _ = pack_frame_32(button_id=exp_btn, device_id=DEFAULT_DEVICE_ID)
            expected_word_hex = f"0x{exp_word:08X}"
        elif best_out["crc_ok"] == 1 and inferred_btn in BUTTONS:
            exp_word, _ = pack_frame_32(button_id=inferred_btn, device_id=DEFAULT_DEVICE_ID)
            expected_word_hex = f"0x{exp_word:08X}"
        else:
            expected_word_hex = f"0xD3{DEFAULT_DEVICE_ID:02X}----"

        payload = {
            "name": "live_acoustic_wav",
            "title": f"Acoustic {carrier_hz / 1000.0:.1f} kHz WAV Decode · {echo_tag} ({adc_width}-bit)",
            "description": (
                f"Quadrature-downconverted {dem.input_sample_rate:,} Hz WAV audio "
                f"(carrier {carrier_hz:.0f} Hz, 97-tap Blackman FIR, peak AGC gain {dem.agc_gain:.2f}x) "
                f"into {len(iq_int)} complex baseband samples and simulated all 3 Verilog cores in vvp in {vvp_ms:.1f} ms."
            ),
            "mod_id": inferred_mod,
            "mod_name": mod_label,
            "button_id": inferred_btn,
            "button_name": btn_label,
            "device_id": DEFAULT_DEVICE_ID,
            "expected_word_hex": expected_word_hex,
            "adc_width": adc_width,
            "clock_drift_pct": 0.0,
            "sample_count": len(iq_int),
            "clip_count": dem.clip_count,
            "expect_ood_alert": False,
            "injected_cycles": [],
            "channel_config": None,
            "first_diff_cycle": first_diff_cycle,
            "first_diff_reason": first_diff_reason,
            "outcomes": outcomes,
            "traces": traces,
            "agc_gain": round(dem.agc_gain, 4),
            "input_sample_rate": dem.input_sample_rate,
            "decimation_offset": dem.decimation_offset,
            "carrier_hz": carrier_hz,
            "room_echo_applied": room_echo,
            "vvp_elapsed_ms": vvp_ms,
            "wav_url": "/api/m2/last_custom.wav",
        }
        self._send_json(200, payload)


def prewarm_vvp_cache(ctx: BundleContext, widths: tuple[int, ...] = (10,)) -> None:
    """Pre-compile verified receiver `.vvp` binaries into `/tmp` cache for `< 80 ms` interactive runs."""
    for w in widths:
        for arch_id in ARCHITECTURES:
            cfg = ARCH_RUNTIME_CONFIG[arch_id]
            compile_receiver(
                width=w,
                core_sv_path=ctx.verified_core_path(arch_id),
                dynamic_timing=bool(cfg["dynamic_timing"]),
                glitch_blanking=bool(cfg["glitch_blanking"]),
            )
    if ctx.m3 is not None:
        compile_ir_cloner(core_sv_path=ctx.m3.verified_ir_core_path("ir_classical"))
        compile_ir_cloner(core_sv_path=ctx.m3.verified_ir_core_path("ir_pulse_ai"))


class SiliconBenchServer(ThreadingHTTPServer):
    """Typed loopback HTTP server carrying immutable M2 bundle assets and `vvp` simulation lock."""

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        assets: dict[str, bytes],
        m2_context: BundleContext,
        quiet_logs: bool = False,
    ) -> None:
        super().__init__(server_address, handler_cls)
        self.assets = assets
        self.m2_context = m2_context
        self.sim_lock = threading.Lock()
        self.last_custom_wav: bytes | None = None
        self.quiet_logs = quiet_logs


def create_server(
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    *,
    build_dir: Path | None = None,
    viewer_dir: Path | None = None,
    prewarm: bool = True,
    quiet_logs: bool = False,
) -> SiliconBenchServer:
    """Instantiate a `SiliconBenchServer` bound to verified M2 bundle assets and loopback `vvp`."""
    assets, ctx = load_verified_bundle(build_dir=build_dir, viewer_dir=viewer_dir)
    if prewarm:
        prewarm_vvp_cache(ctx, widths=(10,))
    return SiliconBenchServer(
        (host, port),
        Replay,
        assets=assets,
        m2_context=ctx,
        quiet_logs=quiet_logs,
    )


if __name__ == "__main__":
    with create_server("127.0.0.1", DEFAULT_PORT) as httpd:
        bound_ip, bound_port = httpd.server_address[:2]
        print(f"Silicon Lab M2 SDR Bench at http://{bound_ip}:{bound_port}/", flush=True)
        httpd.serve_forever()
