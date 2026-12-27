"""End-to-end tests for `serve.py` and `viewer/*` (`tests/viewer/test_viewer_m2.py`).

Verifies:
  1. `serve.Replay` HTTP handler subclass compatibility (`from serve import Replay, ROOT`).
  2. Zero escape hatches (`compiler.scan_escape_hatches`) & strict off-domain hardware boundary
     & `#FAF8F4` light-theme offline invariants across `serve.py` and `viewer/*`.
  3. SHA-256 manifest verification and tamper / path-traversal rejection in `load_verified_bundle`.
  4. `GET` static & `/data_m2/*` serving, exact `Content-Security-Policy`, and HTTP 206 byte ranges.
  5. Strict loopback `Host` / `Origin` / `Sec-Fetch-Site` 403 rejection and 413 payload cap.
  6. `POST /api/m2/simulate` executing real `vvp` across all 3 compiled SystemVerilog receivers.
  7. `POST /api/m2/decode-wav` demodulating real `build/.../wav/fsk2_mute.wav` + room echo into `vvp`.
"""

from __future__ import annotations

import http.client
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import unittest

os.environ["TMPDIR"] = "/tmp"

from compiler import scan_escape_hatches
import serve
from serve import (
    CSP_HEADER,
    MAX_POST_BYTES,
    ROOT,
    Replay,
    TRACE_COLUMN_KEYS,
    create_server,
    load_verified_bundle,
    snapshot,
)


FORBIDDEN_DOMAIN_PATTERN = re.compile(
    r"\b("
    + "|".join(
        (
            "\x64uck",
            "micro\x64uck",
            "jo\x69nt",
            "jo\x69nts",
            "mo\x74or",
            "mo\x74ors",
            "\x73ervo",
            "\x73ervos",
            r"actu\x61t\w*",
            "kinem\x61tic",
            "kinem\x61tics",
            "\x72obot",
            "\x72obotics",
        )
    )
    + r")\b",
    re.IGNORECASE,
)


def _raw_http_over_socketpair(
    srv: ThreadingHTTPServer,
    method: str,
    path: str,
    body: bytes | None,
    headers: dict[str, str],
    client_ip: str = "127.0.0.1",
) -> tuple[int, dict[str, str], bytes]:
    """Drive full HTTP/1.1 parsing & response serialization over an AF_UNIX socketpair when TCP is sandboxed."""
    hdr_map = dict(headers)
    if "Host" not in hdr_map and "host" not in hdr_map:
        b_host, b_port = srv.server_address[:2]
        hdr_map["Host"] = f"{b_host}:{b_port}"
    if body is not None and "Content-Length" not in hdr_map and "content-length" not in hdr_map:
        hdr_map["Content-Length"] = str(len(body))
    hdr_map["Connection"] = "close"

    req_lines = [f"{method} {path} HTTP/1.1"]
    for k, v in hdr_map.items():
        req_lines.append(f"{k}: {v}")
    raw_head = ("\r\n".join(req_lines) + "\r\n\r\n").encode("iso-8859-1")
    payload = raw_head + (body or b"")

    c_sock, s_sock = socket.socketpair()
    try:
        t = threading.Thread(
            target=srv.process_request_thread,
            args=(s_sock, (client_ip, 54321)),
            daemon=True,
        )
        if len(payload) <= 4096:
            c_sock.sendall(payload)
            c_sock.shutdown(socket.SHUT_WR)
            t.start()
        else:
            t.start()
            c_sock.sendall(payload)
            c_sock.shutdown(socket.SHUT_WR)
        chunks: list[bytes] = []
        while True:
            chunk = c_sock.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
        t.join(timeout=20.0)
    finally:
        c_sock.close()

    raw_resp = b"".join(chunks)
    head_bytes, _, resp_body = raw_resp.partition(b"\r\n\r\n")
    head_lines = head_bytes.decode("iso-8859-1").split("\r\n")
    status_parts = head_lines[0].split(" ", 2)
    status_code = int(status_parts[1])
    resp_headers: dict[str, str] = {}
    for line in head_lines[1:]:
        if ":" in line:
            hk, hv = line.split(":", 1)
            resp_headers[hk.strip().lower()] = hv.strip()
    return status_code, resp_headers, resp_body


def _http_request(
    srv: ThreadingHTTPServer,
    port: int,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    hdrs = dict(headers or {})
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20.0)
    try:
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, raw
    except PermissionError:
        conn.close()
        return _raw_http_over_socketpair(srv, method, path, body, hdrs)
    finally:
        conn.close()


class ViewerM2Tests(unittest.TestCase):
    server: serve.SiliconBenchServer
    thread: threading.Thread
    port: int
    host_header: str
    origin_header: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = create_server("127.0.0.1", 0, prewarm=True, quiet_logs=True)
        cls.port = int(cls.server.server_address[1])
        cls.host_header = f"127.0.0.1:{cls.port}"
        cls.origin_header = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5.0)

    def _request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        return _http_request(self.server, self.port, method, path, body=body, headers=headers)

    def test_replay_handler_subclass_compatibility(self) -> None:
        class CustomReplayHandler(Replay):
            pass

        self.assertTrue(issubclass(CustomReplayHandler, Replay))

        with ThreadingHTTPServer(("127.0.0.1", 0), CustomReplayHandler) as custom_srv:
            custom_srv.assets = {"/index.html": b"<!doctype html><title>Bench</title>"}
            custom_srv.quiet_logs = True
            s_port = int(custom_srv.server_address[1])
            t = threading.Thread(target=custom_srv.serve_forever, daemon=True)
            t.start()
            try:
                status, _, data = _http_request(
                    custom_srv,
                    s_port,
                    "GET",
                    "/",
                    headers={"Host": f"127.0.0.1:{s_port}"},
                )
                self.assertEqual(status, 200)
                self.assertIn(b"Bench", data)
            finally:
                custom_srv.shutdown()
                t.join(timeout=3.0)

    def test_zero_escape_hatches_light_theme_and_domain_boundary(self) -> None:
        owned_code = [
            ROOT / "serve.py",
            ROOT / "viewer" / "app.js",
            ROOT / "tests" / "viewer" / "test_viewer_m2.py",
        ]
        hatches = scan_escape_hatches(owned_code)
        self.assertEqual(hatches, [], f"Unexpected escape hatches: {hatches}")

        required_viewer_and_server = [
            ROOT / "serve.py",
            ROOT / "viewer" / "index.html",
            ROOT / "viewer" / "style.css",
            ROOT / "viewer" / "app.js",
            ROOT / "MILESTONE-2-SDR.md",
        ]
        optional_milestone_docs = [
            ROOT / "README.md",
            ROOT / "MILESTONE-3-TONY-STARK.md",
            ROOT / "MILESTONE-4-3D-SILICON-THEATRE.md",
            ROOT / "MILESTONE-5-SILICON-FOUNDRY-ARSENAL.md",
        ]
        owned_viewer_and_server = [
            *required_viewer_and_server,
            *(p for p in optional_milestone_docs if p.is_file()),
        ]
        for path in owned_viewer_and_server:
            text = path.read_text(encoding="utf-8")
            match = FORBIDDEN_DOMAIN_PATTERN.search(text)
            found_tok = match.group(0) if match is not None else ""
            self.assertIsNone(match, f"Forbidden non-RF token {found_tok!r} found in {path.name}")

        css_text = (ROOT / "viewer" / "style.css").read_text(encoding="utf-8")
        html_text = (ROOT / "viewer" / "index.html").read_text(encoding="utf-8")
        js_text = (ROOT / "viewer" / "app.js").read_text(encoding="utf-8")

        self.assertIn("#FAF8F4", css_text.upper())
        self.assertIn("color-scheme: light", css_text)
        self.assertNotIn("color-scheme: dark", css_text)
        self.assertNotIn("#0e1116", css_text.lower())

        # Predict-First static DOM check: revealZone starts hidden and empty in index.html
        self.assertIn('id="revealZone" hidden', html_text)
        self.assertIn("DEFAULT_SCENARIO = 'cfo_fsk_mute'", js_text)

        # Verify 100% offline self-containment (zero external CDNs/fonts/scripts)
        for name, txt in (("index.html", html_text), ("style.css", css_text), ("app.js", js_text)):
            ext_urls = [
                u for u in re.findall(r"https?://[^\s\"')`]+", txt)
                if not u.startswith("http://www.w3.org/2000/svg") and not u.startswith("http://127.0.0.1")
            ]
            self.assertEqual(ext_urls, [], f"External URLs prohibited in {name}: {ext_urls}")

    def test_sha256_tamper_and_traversal_rejection(self) -> None:
        real_run_id = (ROOT / "build" / "latest_m2.txt").read_text(encoding="utf-8").strip()
        real_run_dir = (ROOT / "build" / real_run_id).resolve()

        with tempfile.TemporaryDirectory(prefix="m2_tamper_test_", dir="/tmp") as tmpdir:
            tmp_build = Path(tmpdir)
            (tmp_build / "latest_m2.txt").write_text(real_run_id + "\n", encoding="utf-8")
            run_copy = tmp_build / real_run_id
            shutil.copytree(real_run_dir, run_copy)

            # Baseline untouched copy passes verification
            files = snapshot(build_dir=tmp_build)
            self.assertIn("/data_m2/summary.json", files)

            # Flip a byte in summary.json -> must raise ValueError on SHA-256 mismatch
            summary_path = run_copy / "summary.json"
            orig_bytes = summary_path.read_bytes()
            summary_path.write_bytes(orig_bytes + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_verified_bundle(build_dir=tmp_build)
            summary_path.write_bytes(orig_bytes)

            # Inject path traversal key into manifest.json -> must raise ValueError
            manifest_path = run_copy / "manifest.json"
            manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest_obj["../latest_m2.txt"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest_obj), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsafe manifest path"):
                load_verified_bundle(build_dir=tmp_build)

    def test_get_routes_csp_headers_and_wav_byte_range(self) -> None:
        for route, expected_token in (
            ("/", b"Silicon Lab"),
            ("/style.css", b"#FAF8F4"),
            ("/app.js", b"cfo_fsk_mute"),
            ("/data_m2/manifest.json", b"summary.json"),
            ("/data_m2/latest_m2.txt", b"m2-"),
            ("/data_m2/summary.json", b"workshop_proofs"),
            ("/data_m2/scenarios/cfo_fsk_mute.json", b"cfo_fsk_mute"),
            ("/data_m2/rtl_src/logicnet_core.sv", b"logicnet_lut_fabric"),
        ):
            status, hdrs, body = self._request("GET", route, headers={"Host": self.host_header})
            self.assertEqual(status, 200, f"GET {route} failed with {status}")
            self.assertEqual(hdrs.get("content-security-policy"), CSP_HEADER)
            self.assertIn(expected_token, body)

        # Partial byte-range GET on WAV audio
        status, hdrs, wav_head = self._request(
            "GET",
            "/data_m2/wav/fsk2_mute.wav",
            headers={"Host": self.host_header, "Range": "bytes=0-43"},
        )
        self.assertEqual(status, 206)
        self.assertEqual(len(wav_head), 44)
        self.assertEqual(wav_head[:4], b"RIFF")
        self.assertEqual(wav_head[8:12], b"WAVE")
        self.assertIn("bytes 0-43/", hdrs.get("content-range", ""))

    def test_post_origin_host_and_size_guards(self) -> None:
        valid_body = json.dumps({"mod_id": 3, "button_id": 2}).encode("utf-8")

        # Bad Origin
        st_origin, _, _ = self._request(
            "POST",
            "/api/m2/simulate",
            body=valid_body,
            headers={
                "Host": self.host_header,
                "Origin": "http://evil.example",
                "Content-Type": "application/json",
                "Content-Length": str(len(valid_body)),
            },
        )
        self.assertEqual(st_origin, 403)

        # Wrong loopback port in Origin
        st_port, _, _ = self._request(
            "POST",
            "/api/m2/simulate",
            body=valid_body,
            headers={
                "Host": self.host_header,
                "Origin": "http://127.0.0.1:9",
                "Content-Type": "application/json",
                "Content-Length": str(len(valid_body)),
            },
        )
        self.assertEqual(st_port, 403)

        # Bad Host header
        st_host, _, _ = self._request(
            "POST",
            "/api/m2/simulate",
            body=valid_body,
            headers={
                "Host": "attacker.local",
                "Origin": self.origin_header,
                "Content-Type": "application/json",
                "Content-Length": str(len(valid_body)),
            },
        )
        self.assertEqual(st_host, 403)

        # Cross-site Sec-Fetch-Site
        st_sec, _, _ = self._request(
            "POST",
            "/api/m2/decode-wav",
            body=b"RIFF" + b"\x00" * 44,
            headers={
                "Host": self.host_header,
                "Origin": self.origin_header,
                "Sec-Fetch-Site": "cross-site",
                "Content-Type": "audio/wav",
            },
        )
        self.assertEqual(st_sec, 403)

        # Cross-origin Referer rejected with 403 even if Origin omitted
        st_ref, _, _ = self._request(
            "POST",
            "/api/m2/simulate",
            body=valid_body,
            headers={
                "Host": self.host_header,
                "Referer": "http://evil.example/page",
                "Content-Type": "application/json",
            },
        )
        self.assertEqual(st_ref, 403)

        # Adversarial JSON floats (1e400 / Infinity / NaN) and malformed WAV headers return 400 (never crash!)
        for bad_json in (
            b'{"seed": 1e400}',
            b'{"mod_id": 1e400}',
            b'{"button_id": 1e400}',
            b'{"adc_width": 1e400}',
            b'{"snr_db": Infinity}',
            b'{"cfo_brads": NaN}',
            b'{"mod_id": 2.5}',
        ):
            st_bad, _, _ = self._request(
                "POST",
                "/api/m2/simulate",
                body=bad_json,
                headers={
                    "Host": self.host_header,
                    "Origin": self.origin_header,
                    "Content-Type": "application/json",
                },
            )
            self.assertEqual(st_bad, 400, f"Expected 400 on {bad_json!r}")

        for bad_wav in (
            b"RIFF\x24\x00\x00\x00WAVEJUNK" + b"\x00" * 32,
            b"RIFF\x24\x08\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\xbb\x00\x00\x00\x77\x01\x00\x02\x00\x10\x00data\x00\x08\x00\x00",
            b"RIFF\x26\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x02\x00\x10\x00data\x02\x00\x00\x00\x00\x00",
            # Truncated 24-bit WAV cksize amplification (100,000 frames claimed in 50 bytes) & 1-byte mid-frame EOF
            b"RIFF\x2a\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\xbb\x00\x00\xc0\x32\x02\x00\x03\x00\x18\x00data\x60\x9f\x04\x00\x00\x00\x7f\x00\x00\x80",
            b"RIFF\x25\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\xbb\x00\x00\xc0\x32\x02\x00\x03\x00\x18\x00data\x03\x00\x00\x00\xff",
            b"RIFF\x27\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\xbb\x00\x00\xc0\x32\x02\x00\x03\x00\x18\x00data\xfc\xff\xff\xff\x00\x00\x00",
        ):
            st_wbad, _, _ = self._request(
                "POST",
                "/api/m2/decode-wav",
                body=bad_wav,
                headers={
                    "Host": self.host_header,
                    "Origin": self.origin_header,
                    "Content-Type": "audio/wav",
                },
            )
            self.assertEqual(st_wbad, 400)

        # Non-loopback client IP rejected with 403
        st_ip, _, _ = _raw_http_over_socketpair(
            self.server,
            "POST",
            "/api/m2/simulate",
            valid_body,
            {
                "Host": self.host_header,
                "Origin": self.origin_header,
                "Content-Type": "application/json",
            },
            client_ip="192.168.1.44",
        )
        self.assertEqual(st_ip, 403)

        # Oversized Content-Length (> 5,000,000) rejected with 413 before reading body
        st_big, _, _ = _raw_http_over_socketpair(
            self.server,
            "POST",
            "/api/m2/decode-wav",
            b"",
            {
                "Host": self.host_header,
                "Origin": self.origin_header,
                "Content-Type": "audio/wav",
                "Content-Length": str(MAX_POST_BYTES + 1),
            },
        )
        self.assertEqual(st_big, 413)

    def test_post_simulate_runs_real_vvp_across_three_architectures(self) -> None:
        payload = {
            "mod_id": 3,
            "button_id": 2,
            "snr_db": 18.0,
            "cfo_brads": -34.0,
            "echo_amp": 0.0,
            "ook_pedestal": 0.0,
            "clock_drift_pct": 0.0,
            "adc_width": 10,
            "fault_mode": "none",
            "seed": 5,
        }
        raw_req = json.dumps(payload).encode("utf-8")
        status, hdrs, raw_resp = self._request(
            "POST",
            "/api/m2/simulate",
            body=raw_req,
            headers={
                "Host": self.host_header,
                "Origin": self.origin_header,
                "Content-Type": "application/json",
            },
        )
        self.assertEqual(status, 200, raw_resp.decode("utf-8", errors="replace"))
        self.assertEqual(hdrs.get("content-security-policy"), CSP_HEADER)

        res = json.loads(raw_resp.decode("utf-8"))
        self.assertGreater(res["vvp_elapsed_ms"], 0.0)
        self.assertEqual(res["sample_count"], 696)
        self.assertEqual(res["first_diff_cycle"], 175)

        # Classical fails under -34 brads/sample CFO; GBDT & LogicNet recover MUTE (0x02) with CRC-8 OK
        self.assertEqual(res["outcomes"]["classical_slicer"]["exact_match"], 0)
        self.assertEqual(res["outcomes"]["gbdt_ensemble"]["exact_match"], 1)
        self.assertEqual(res["outcomes"]["gbdt_ensemble"]["rx_button_name"], "MUTE")
        self.assertEqual(res["outcomes"]["lut_logicnet_fsm"]["exact_match"], 1)
        self.assertEqual(res["outcomes"]["lut_logicnet_fsm"]["crc_ok"], 1)

        for arch in ("classical_slicer", "gbdt_ensemble", "lut_logicnet_fsm"):
            for col in TRACE_COLUMN_KEYS:
                self.assertEqual(len(res["traces"][arch][col]), 696)

        # Cached 9.6 kHz WAV from custom simulation is immediately playable/downloadable
        wav_status, _, wav_bytes = self._request("GET", "/api/m2/last_custom.wav", headers={"Host": self.host_header})
        self.assertEqual(wav_status, 200)
        self.assertEqual(wav_bytes[:4], b"RIFF")
        self.assertEqual(wav_bytes[8:12], b"WAVE")

        # Also verify jammer fault injection asserts ood_alert=1 with zero false CRC decode
        jam_req = json.dumps({**payload, "cfo_brads": 0.0, "fault_mode": "rpitx_jammer"}).encode("utf-8")
        j_status, _, j_raw = self._request(
            "POST",
            "/api/m2/simulate",
            body=jam_req,
            headers={
                "Host": self.host_header,
                "Origin": self.origin_header,
                "Content-Type": "application/json",
            },
        )
        self.assertEqual(j_status, 200)
        j_res = json.loads(j_raw.decode("utf-8"))
        for arch in ("classical_slicer", "gbdt_ensemble", "lut_logicnet_fsm"):
            self.assertEqual(j_res["outcomes"][arch]["ood_alert"], 1)
            self.assertEqual(j_res["outcomes"][arch]["crc_ok"], 0)
        # Verify downloaded custom WAV after jammer injection actually carries the post-fault jammer audio!
        j_wav_st, _, j_wav_bytes = self._request("GET", "/api/m2/last_custom.wav", headers={"Host": self.host_header})
        self.assertEqual(j_wav_st, 200)
        self.assertNotEqual(j_wav_bytes, wav_bytes)

    def test_post_decode_wav_with_real_bundle_fsk2_mute_wav(self) -> None:
        run_id = (ROOT / "build" / "latest_m2.txt").read_text(encoding="utf-8").strip()
        wav_path = ROOT / "build" / run_id / "wav" / "fsk2_mute.wav"
        wav_bytes = wav_path.read_bytes()

        # 1. Raw bundle fsk2_mute.wav bytes directly through quadrature demod + 3-core vvp
        st_raw, _, raw_direct = self._request(
            "POST",
            "/api/m2/decode-wav?adc_width=10",
            body=wav_bytes,
            headers={
                "Host": self.host_header,
                "Origin": self.origin_header,
                "Content-Type": "audio/wav",
            },
        )
        self.assertEqual(st_raw, 200, raw_direct.decode("utf-8", errors="replace"))
        res_direct = json.loads(raw_direct.decode("utf-8"))
        self.assertEqual(res_direct["input_sample_rate"], 48000)
        self.assertFalse(res_direct["room_echo_applied"])
        self.assertEqual(res_direct["outcomes"]["lut_logicnet_fsm"]["rx_button_name"], "MUTE")
        self.assertEqual(res_direct["outcomes"]["lut_logicnet_fsm"]["crc_ok"], 1)

        # 2. Room-echo simulated acoustic channel + 3-core vvp
        status, _, raw_resp = self._request(
            "POST",
            "/api/m2/decode-wav?adc_width=10&room_echo=1&expected_mod=3&expected_button=2",
            body=wav_bytes,
            headers={
                "Host": self.host_header,
                "Origin": self.origin_header,
                "Content-Type": "audio/wav",
            },
        )
        self.assertEqual(status, 200, raw_resp.decode("utf-8", errors="replace"))
        res = json.loads(raw_resp.decode("utf-8"))
        self.assertEqual(res["input_sample_rate"], 48000)
        self.assertGreater(res["agc_gain"], 0.0)
        self.assertGreater(res["vvp_elapsed_ms"], 0.0)
        self.assertTrue(res["room_echo_applied"])

        ln_out = res["outcomes"]["lut_logicnet_fsm"]
        self.assertEqual(ln_out["frame_valid"], 1)
        self.assertEqual(ln_out["crc_ok"], 1)
        self.assertEqual(ln_out["rx_button_name"], "MUTE")
        self.assertEqual(ln_out["locked_mod_name"], "FSK2")
        self.assertEqual(ln_out["exact_match"], 1)

    def test_app_js_predict_first_xray_and_wav_encoder_runtime(self) -> None:
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "Node.js binary required for viewer/app.js runtime verification")

        node_driver = r"""
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const { webcrypto } = require('crypto');

const root = process.argv[1];
const runId = fs.readFileSync(path.join(root, 'build', 'latest_m2.txt'), 'utf8').trim();
const runDir = path.join(root, 'build', runId);
const html = fs.readFileSync(path.join(root, 'viewer', 'index.html'), 'utf8');
const appJs = fs.readFileSync(path.join(root, 'viewer', 'app.js'), 'utf8');

// Minimal deterministic DOM & Canvas harness matching viewer/index.html IDs and data attributes
class Elem {
  constructor(tag, id = '') {
    this.tagName = tag.toUpperCase();
    this.id = id;
    this.className = '';
    this.hidden = false;
    this.disabled = false;
    this.checked = false;
    this.value = '';
    this.src = '';
    this.href = '';
    this.download = '';
    this.title = '';
    this.tabIndex = 0;
    this.style = {};
    this.dataset = {};
    this.attrs = {};
    this.children = [];
    this.listeners = {};
    this._text = '';
    this.width = 640;
    this.height = 300;
    this.clientHeight = 400;
    this.offsetTop = 120;
    this.scrollTop = 0;
    this.selectedIndex = 0;
    this.options = this.children;
    const self = this;
    this.classList = {
      add(c) { const s = new Set(self.className.split(/\s+/).filter(Boolean)); s.add(c); self.className = [...s].join(' '); },
      remove(c) { const s = new Set(self.className.split(/\s+/).filter(Boolean)); s.delete(c); self.className = [...s].join(' '); },
      toggle(c, force) {
        const has = self.className.split(/\s+/).includes(c);
        const want = force === undefined ? !has : Boolean(force);
        if (want) this.add(c); else this.remove(c);
      },
      contains(c) { return self.className.split(/\s+/).includes(c); },
    };
  }
  get textContent() {
    if (this.children.length === 0) return this._text;
    return this._text + this.children.map((c) => (typeof c === 'string' ? c : c.textContent)).join('');
  }
  set textContent(v) {
    this._text = String(v ?? '');
    this.children.length = 0;
  }
  appendChild(child) {
    this.children.push(child);
    return child;
  }
  append(...items) {
    items.forEach((it) => this.children.push(it));
  }
  setAttribute(k, v) {
    this.attrs[k] = String(v);
    if (k.startsWith('data-')) {
      const camel = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
      this.dataset[camel] = String(v);
    }
  }
  getAttribute(k) { return this.attrs[k] ?? null; }
  addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); }
  click() { (this.listeners.click || []).forEach((fn) => fn({ preventDefault() {}, target: this })); }
  getBoundingClientRect() { return { left: 0, top: 0, width: this.width, height: this.height }; }
  setPointerCapture() {}
  getContext() {
    return {
      setTransform() {}, fillRect() {}, strokeRect() {}, clearRect() {}, beginPath() {},
      moveTo() {}, lineTo() {}, stroke() {}, fill() {}, arc() {}, save() {}, restore() {},
      setLineDash() {}, fillText() {}, measureText(t) { return { width: String(t).length * 6.2 }; },
    };
  }
  querySelector(sel) {
    if (sel === 'tbody') {
      if (!this._tbody) { this._tbody = new Elem('tbody'); this.children.push(this._tbody); }
      return this._tbody;
    }
    return null;
  }
}

const byId = new Map();
const allButtons = [];
for (const m of html.matchAll(/<([a-z0-9]+)\b([^>]*)>/gi)) {
  const tag = m[1];
  const attrStr = m[2];
  const idMatch = attrStr.match(/\bid="([^"]+)"/);
  const el = new Elem(tag, idMatch ? idMatch[1] : '');
  if (/\bhidden\b/.test(attrStr)) el.hidden = true;
  if (/\bchecked\b/.test(attrStr)) el.checked = true;
  const clsM = attrStr.match(/\bclass="([^"]+)"/);
  if (clsM) el.className = clsM[1];
  const valM = attrStr.match(/\bvalue="([^"]+)"/);
  if (valM) el.value = valM[1];
  for (const dm of attrStr.matchAll(/\bdata-([a-z0-9-]+)="([^"]+)"/gi)) {
    el.setAttribute('data-' + dm[1], dm[2]);
  }
  if (el.id) byId.set(el.id, el);
  if (tag.toLowerCase() === 'button') allButtons.push(el);
}

const document = {
  getElementById(id) {
    if (!byId.has(id)) byId.set(id, new Elem('div', id));
    return byId.get(id);
  },
  createElement(tag) { return new Elem(tag); },
  createElementNS(_ns, tag) { return new Elem(tag); },
  createTextNode(txt) { return String(txt); },
  addEventListener() {},
  querySelectorAll(sel) {
    if (sel === '#predictChoices .choice-btn') return allButtons.filter((b) => b.dataset.choice);
    if (sel === '.zoom-group .seg-btn') return allButtons.filter((b) => b.dataset.zoom !== undefined);
    if (sel === '#logicArchTabs .seg-btn') return allButtons.filter((b) => b.dataset.arch);
    if (sel === '#svModuleTabs .seg-btn') return allButtons.filter((b) => b.dataset.sv);
    if (sel === '#waterfallWidthTabs .seg-btn') return allButtons.filter((b) => b.dataset.w);
    if (sel === '#paretoTargetTabs .seg-btn') return allButtons.filter((b) => b.dataset.target);
    if (sel === '.sc-pill') return (byId.get('scenarioGroups').children || []).flatMap((g) => (g.children[1] ? g.children[1].children : []));
    if (sel === '.arch-card') return byId.get('archScorecards').children || [];
    return [];
  },
};

async function localFetch(url) {
  const clean = String(url).split('?')[0];
  if (clean.startsWith('/data_m2/')) {
    const rel = clean.slice('/data_m2/'.length);
    const buf = fs.readFileSync(path.join(runDir, rel));
    const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
    return {
      ok: true,
      status: 200,
      arrayBuffer: async () => ab,
      text: async () => buf.toString('utf8'),
      json: async () => JSON.parse(buf.toString('utf8')),
    };
  }
  return { ok: false, status: 404, json: async () => ({ error: 'not found' }) };
}

const sandbox = {
  window: { crypto: webcrypto, devicePixelRatio: 2, addEventListener() {} },
  crypto: webcrypto,
  document,
  navigator: {},
  fetch: localFetch,
  TextDecoder,
  Uint8Array,
  Float32Array,
  ArrayBuffer,
  DataView,
  Blob,
  URLSearchParams,
  requestAnimationFrame: (fn) => fn(),
  cancelAnimationFrame() {},
  setTimeout,
  clearTimeout,
  setInterval: () => 1,
  clearInterval() {},
  console,
};
sandbox.window.window = sandbox.window;
vm.createContext(sandbox);
vm.runInContext(
  appJs + '\n;globalThis.__S = S; globalThis.__encodeWav = encodeMonoWav16; globalThis.__rawWires = computeClassicalRawWires; globalThis.__setArch = setActiveArch;',
  sandbox
);

(async () => {
  await new Promise((r) => setTimeout(r, 120));
  const S = sandbox.__S;

  // 1. Pre-reveal strict Predict-First audit (including strobe & arch tab lock)
  const pre = {
    scenarioId: S.scenarioId,
    revealed: S.revealed,
    verifiedCount: S.verifiedCount,
    revealHidden: document.getElementById('revealZone').hidden,
    verdictText: document.getElementById('verdictBanner').textContent,
    scorecardCount: document.getElementById('archScorecards').children.length,
    firstDiffDisabled: document.getElementById('btnFirstDiff').disabled,
    prevStrobeDisabled: document.getElementById('btnPrevStrobe').disabled,
    nextStrobeDisabled: document.getElementById('btnNextStrobe').disabled,
    archTabsDisabled: document.querySelectorAll('#logicArchTabs .seg-btn').every((b) => b.disabled),
    cmpMasked: document.getElementById('cmpBitGrid').children.every((b) => b.children[1].textContent === '·'),
  };

  // 2. Plausible wrong guess -> mismatch
  const wrongBtn = document.querySelectorAll('#predictChoices .choice-btn').find((b) => b.dataset.choice === 'all_three');
  wrongBtn.click();
  const afterWrong = {
    revealed: S.revealed,
    bannerCls: document.getElementById('verdictBanner').className,
    bannerTxt: document.getElementById('verdictBanner').textContent,
  };

  // 3. Reset prediction -> re-seals cleanly and clears otaStatus
  document.getElementById('otaStatus').textContent = 'Decoded spoiler';
  document.getElementById('btnResetPred').click();
  const afterReset = {
    revealed: S.revealed,
    revealHidden: document.getElementById('revealZone').hidden,
    verdictText: document.getElementById('verdictBanner').textContent,
    otaCleared: document.getElementById('otaStatus').textContent === '',
  };

  // 4. Correct guess -> match + jump to First Divergence (clk 175) + X-Ray SV highlight
  const rightBtn = document.querySelectorAll('#predictChoices .choice-btn').find((b) => b.dataset.choice === 'learned_both');
  rightBtn.click();
  document.getElementById('btnFirstDiff').click();
  await new Promise((r) => setTimeout(r, 50));
  const svLines = document.getElementById('svCodePre').children;
  const activeSv = svLines.find((l) => l.className.includes('active-line'));

  // Switch to Classical Slicer and verify c7 highlights <= (skipping MUTANT_CLASSICAL_LT <)
  sandbox.__setArch('classical_slicer');
  await new Promise((r) => setTimeout(r, 50));
  const clLines = document.getElementById('svCodePre').children;
  const activeCl = clLines.find((l) => l.className.includes('active-line'));

  // Verify 100% bit-exact parity of computeClassicalRawWires vs vvp cmp_mask across trunc4_bpsk_ok
  const trunc4 = JSON.parse(fs.readFileSync(path.join(runDir, 'scenarios', 'trunc4_bpsk_ok.json'), 'utf8'));
  const tr4 = trunc4.traces.classical_slicer;
  let cmpMismatches = 0;
  for (let cyc = 0; cyc < trunc4.sample_count; cyc++) {
    const rw = sandbox.__rawWires(tr4, cyc);
    const mask = tr4.cmp_mask[cyc];
    const expBits = [
      tr4.f0_env[cyc] <= 70 ? 1 : 0,
      tr4.f3_env_mad[cyc] <= 78 ? 1 : 0,
      rw.c2_lhs <= 80 ? 1 : 0,
      tr4.f5_dphi_mad[cyc] <= 145 ? 1 : 0,
      rw.abs_raw_psk_sin <= 56 ? 1 : 0,
      tr4.f0_env[cyc] <= 185 ? 1 : 0,
      tr4.f2_manch_delta[cyc] <= 0 ? 1 : 0,
      rw.raw_dphi_sum16 <= 0 ? 1 : 0,
      rw.raw_psk_cos <= 0 ? 1 : 0,
      rw.raw_psk_sin <= 0 ? 1 : 0,
    ];
    for (let b = 0; b < 10; b++) {
      if (((mask >> b) & 1) !== expBits[b]) cmpMismatches++;
    }
  }

  const afterRight = {
    cycle: S.cycle,
    bannerCls: document.getElementById('verdictBanner').className,
    scorecardCount: document.getElementById('archScorecards').children.length,
    activeSvLine: activeSv ? activeSv.textContent.trim() : '',
    activeClLine: activeCl ? activeCl.textContent.trim() : '',
    cmpMismatches,
    waterfallHasSvg: document.getElementById('svgWaterfallWrap').children.length === 1,
    paretoHasSvg: document.getElementById('svgParetoWrap').children.length === 1,
  };

  // 5. Test browser JS 16-bit PCM RIFF WAV encoder output
  const wavBlob = sandbox.__encodeWav(new Float32Array([0, 0.5, -0.5, 0.25]), 48000);
  const wavAb = await wavBlob.arrayBuffer();
  const wavB64 = Buffer.from(wavAb).toString('base64');

  process.stdout.write(JSON.stringify({ pre, afterWrong, afterReset, afterRight, wavB64 }));
})();
"""
        proc = subprocess.run(
            [node_bin, "-e", node_driver, str(ROOT)],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        out = json.loads(proc.stdout)

        # Verify strict Predict-First pre-reveal invariants
        self.assertEqual(out["pre"]["scenarioId"], "cfo_fsk_mute")
        self.assertFalse(out["pre"]["revealed"])
        self.assertGreaterEqual(out["pre"]["verifiedCount"], 4)
        self.assertTrue(out["pre"]["revealHidden"])
        self.assertEqual(out["pre"]["verdictText"], "")
        self.assertEqual(out["pre"]["scorecardCount"], 0)
        self.assertTrue(out["pre"]["firstDiffDisabled"])
        self.assertTrue(out["pre"]["prevStrobeDisabled"])
        self.assertTrue(out["pre"]["nextStrobeDisabled"])
        self.assertTrue(out["pre"]["archTabsDisabled"])
        self.assertTrue(out["pre"]["cmpMasked"])

        # Verify wrong prediction feedback & clean reset re-sealing
        self.assertTrue(out["afterWrong"]["revealed"])
        self.assertIn("mismatch", out["afterWrong"]["bannerCls"])
        self.assertFalse(out["afterReset"]["revealed"])
        self.assertTrue(out["afterReset"]["revealHidden"])
        self.assertEqual(out["afterReset"]["verdictText"], "")
        self.assertTrue(out["afterReset"]["otaCleared"])

        # Verify right prediction, First Divergence jump (clk 175), SV line highlight & 0 comparator mismatches
        self.assertEqual(out["afterRight"]["cycle"], 175)
        self.assertIn("match", out["afterRight"]["bannerCls"])
        self.assertEqual(out["afterRight"]["scorecardCount"], 3)
        self.assertRegex(out["afterRight"]["activeSvLine"], r"f4_dphi_rel <= -?14'sd\d+")
        self.assertIn("raw_dphi_sum16 <= 14'sd0", out["afterRight"]["activeClLine"])
        self.assertEqual(out["afterRight"]["cmpMismatches"], 0)
        self.assertTrue(out["afterRight"]["waterfallHasSvg"])
        self.assertTrue(out["afterRight"]["paretoHasSvg"])

        # Verify JS microphone RIFF WAV encoder produces valid 16-bit PCM WAV header
        import base64
        js_wav = base64.b64decode(out["wavB64"])
        self.assertEqual(js_wav[:4], b"RIFF")
        self.assertEqual(js_wav[8:12], b"WAVE")
        self.assertEqual(len(js_wav), 44 + 4 * 2)


if __name__ == "__main__":
    unittest.main()
