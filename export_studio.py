"""Standalone Zero-Server 3D Silicon & Wave Studio Compiler & Verifier (`export_studio.py`).

Compiles `viewer/` + SHA-256-verified Milestone 2 (`/data_m2/*`) and Milestone 3/4 (`/data_m3/*`)
hardware bundles into a single self-contained, CSP-locked (`connect-src 'none'`), warm light-theme
(`#FAF8F4`) offline HTML5 studio (`build/silicon-studio.html`) modeled on Specialist Workshop's
single-file tactile lab exports.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import html as html_mod
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import struct
from typing import Any, Mapping
import zlib

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT_PATH = ROOT / "build" / "silicon-studio.html"
MAX_STUDIO_HTML_BYTES = 6_500_000

STUDIO_CSP_CONTENT = (
    "default-src 'none'; "
    "script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; "
    "img-src data: blob:; "
    "media-src data: blob:; "
    "connect-src 'none'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "form-action 'none'"
)
STUDIO_CSP_META = f'<meta http-equiv="Content-Security-Policy" content="{STUDIO_CSP_CONTENT}">'

OFFLINE_VFS_SCHEMA = "silicon-lab-m4/offline-vfs-v1"
EXPECTED_GATE_DAG_SCHEMA = "silicon-lab-m4/cmos130-gate-dag-v1"

REQUIRED_DIES: tuple[str, ...] = (
    "logicnet_core",
    "ir_pulse_ai_core",
    "tt_um_silicon_ai",
    "gbdt_core",
)
REQUIRED_GDS_DIES: tuple[str, ...] = (
    "logicnet_core",
    "ir_pulse_ai_core",
    "tt_um_silicon_ai",
)
FORBIDDEN_WORDS: tuple[str, ...] = (
    "\x64uck",
    "micro\x64uck",
    "jo\x69nt",
    "mo\x74or",
    "\x73ervo",
    "actu\x61tor",
    "kinem\x61tics",
    "\x72obot",
)

OFFLINE_SERVER_ONLY_ERROR = (
    "Offline single-file studio mode: pre-verified vvp scenarios, 3D CMOS gate-DAG wafers & GDSII "
    "downloads run 100% in-browser. Run python3 serve.py locally for live custom vvp compilation "
    "& Mac USB Nano hardware blasting."
)

EXPLICIT_MIME: dict[str, str] = {
    ".json": "application/json; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".sv": "text/plain; charset=utf-8",
    ".v": "text/plain; charset=utf-8",
    ".ino": "text/plain; charset=utf-8",
    ".yaml": "text/plain; charset=utf-8",
    ".lib": "text/plain; charset=utf-8",
    ".wav": "audio/wav",
    ".gds": "application/octet-stream",
}

_FORBIDDEN_WORD_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in FORBIDDEN_WORDS) + r")s?\b",
    flags=re.IGNORECASE,
)
_JSON_STRING_COLLISION_RE = re.compile(
    r"NaN|Infinity|undefined|" + "|".join(re.escape(w) for w in FORBIDDEN_WORDS),
    flags=re.IGNORECASE,
)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is forbidden")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON object key {k!r} is forbidden")
        out[k] = v
    return out


def _mime_for(path: str) -> str:
    return EXPLICIT_MIME.get(Path(path).suffix.lower(), "application/octet-stream")


def _escape_collision_match(match: re.Match[str]) -> str:
    word = match.group(0)
    return word[0] + f"\\u{ord(word[1]):04x}" + word[2:]


def _safe_json(data: Any) -> str:
    """Serialize JSON safely for inline `<script type="application/json">` embedding."""
    raw = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    raw = raw.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    # Neutralize accidental base64 letter runs matching NaN/Infinity/undefined or forbidden words
    # using standard RFC 8259 \u00XX escapes inside JSON string literals.
    while _JSON_STRING_COLLISION_RE.search(raw):
        raw = _JSON_STRING_COLLISION_RE.sub(_escape_collision_match, raw)
    return raw


def _escape_inline_script(js_text: str) -> str:
    return re.sub(r"</(script)", r"<\/\1", js_text, flags=re.IGNORECASE)


def _escape_inline_style(css_text: str) -> str:
    return re.sub(r"</(style)", r"<\/\1", css_text, flags=re.IGNORECASE)


def _load_and_verify_bundle_dir(
    build_dir: Path,
    pointer_filename: str,
    run_id_regex: str,
) -> tuple[str, Path, dict[str, str], dict[str, bytes]]:
    """Fail-closed SHA-256 verification of an immutable M2 or M3 run directory."""
    pointer_path = build_dir / pointer_filename
    if not pointer_path.is_file():
        raise ValueError(f"Missing bundle pointer file: {pointer_path}")

    run_id = pointer_path.read_text(encoding="utf-8").strip()
    if not re.fullmatch(run_id_regex, run_id):
        raise ValueError(f"Invalid run identifier in {pointer_filename}: {run_id!r}")

    run_dir = (build_dir / run_id).resolve()
    if not run_dir.is_dir():
        raise ValueError(f"Bundle directory not found on disk: {run_dir}")

    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing manifest.json in {run_dir}")

    try:
        manifest_obj = json.loads(
            manifest_path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Corrupt manifest.json in {run_dir}: {exc}") from exc

    if not isinstance(manifest_obj, dict) or not manifest_obj:
        raise ValueError(f"Empty or non-object manifest.json in {run_dir}")

    verified_bytes: dict[str, bytes] = {}
    verified_shas: dict[str, str] = {}
    for rel_key, expected_sha in manifest_obj.items():
        if not isinstance(rel_key, str) or not isinstance(expected_sha, str):
            raise ValueError(f"Invalid manifest entry types in {run_id}/manifest.json")
        if not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
            raise ValueError(f"Invalid SHA-256 hex digest for {run_id}/{rel_key}: {expected_sha!r}")
        if rel_key.startswith("/") or "\\" in rel_key or ".." in Path(rel_key).parts:
            raise ValueError(f"Unsafe relative path in {run_id}/manifest.json: {rel_key!r}")

        target = (run_dir / rel_key).resolve()
        if not target.is_relative_to(run_dir) or not target.is_file():
            raise ValueError(f"Missing or out-of-bundle artifact {run_id}/{rel_key}")

        data = target.read_bytes()
        actual_sha = hashlib.sha256(data).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch on {run_id}/{rel_key}: expected {expected_sha}, got {actual_sha}"
            )
        verified_bytes[rel_key] = data
        verified_shas[rel_key] = expected_sha

    return run_id, run_dir, verified_shas, verified_bytes


def _encode_vfs_entry(raw: bytes, mime: str) -> dict[str, Any]:
    compressed = zlib.compress(raw, level=9)
    return {
        "mime": mime,
        "enc": "zlib+base64",
        "size": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "data": base64.b64encode(compressed).decode("ascii"),
    }


def _decode_vfs_entry(entry: Mapping[str, Any]) -> bytes:
    enc = entry.get("enc")
    raw_data = entry.get("data")
    if not isinstance(raw_data, str):
        raise ValueError("VFS entry 'data' must be a string")
    if enc == "zlib+base64":
        return zlib.decompress(base64.b64decode(raw_data.encode("ascii"), validate=True))
    if enc == "base64":
        return base64.b64decode(raw_data.encode("ascii"), validate=True)
    if enc == "utf8":
        return raw_data.encode("utf-8")
    raise ValueError(f"Unsupported VFS encoding {enc!r}")


def _build_offline_vfs(
    *,
    build_dir: Path,
    include_all_scenarios: bool,
) -> dict[str, Any]:
    """Verify M2 & M3 source bundles and assemble the compact SHA-256-exact offline VFS payload."""
    m2_id, _, m2_shas, m2_files = _load_and_verify_bundle_dir(
        build_dir, "latest_m2.txt", r"m2-[\w-]+"
    )
    m3_id, _, m3_shas, m3_files = _load_and_verify_bundle_dir(
        build_dir, "latest_m3.txt", r"m3-[\w-]+"
    )

    m2_selected: dict[str, bytes] = {}
    for rel, raw in sorted(m2_files.items()):
        if rel in ("summary.json", "gbdt_model.json", "logicnet_model.json"):
            m2_selected[rel] = raw
        elif rel.startswith(("cores/", "rtl_src/")) and rel.endswith(".sv"):
            m2_selected[rel] = raw
        elif rel.startswith("scenarios/") and rel.endswith(".json"):
            m2_selected[rel] = raw
        elif rel.startswith("wav/") and rel.endswith(".wav"):
            m2_selected[rel] = raw
        elif include_all_scenarios and rel.startswith("synth/") and rel.endswith(".json"):
            m2_selected[rel] = raw

    for req_m2 in (
        "summary.json",
        "gbdt_model.json",
        "logicnet_model.json",
        "cores/classical_core.sv",
        "cores/gbdt_core.sv",
        "cores/logicnet_core.sv",
        "rtl_src/classical_core.sv",
        "rtl_src/cordic_vec.sv",
        "rtl_src/dsp_frontend.sv",
        "rtl_src/gbdt_core.sv",
        "rtl_src/logicnet_core.sv",
        "rtl_src/packet_fsm.sv",
        "rtl_src/receiver_top.sv",
    ):
        if req_m2 not in m2_selected:
            raise ValueError(f"M2 bundle missing required studio artifact: {req_m2}")

    m2_scenarios = [k for k in m2_selected if k.startswith("scenarios/") and k.endswith(".json")]
    if len(m2_scenarios) < 10:
        raise ValueError(f"Expected at least 10 M2 RF scenarios, found {len(m2_scenarios)}")

    m3_selected: dict[str, bytes] = {}
    for rel, raw in sorted(m3_files.items()):
        if rel in (
            "summary_m3.json",
            "ir/ir_logicnet_model.json",
            "firmware/crunchlabs_ir_bench.ino",
            "asic/cmos130.lib",
            "asic/cmos130_cells.sv",
            "asic/tiny_tapeout/tt_um_silicon_ai.v",
            "asic/tiny_tapeout/info.yaml",
            "asic/tiny_tapeout/logicnet_core.sv",
        ):
            m3_selected[rel] = raw
        elif rel.startswith("rtl_m3/") and rel.endswith(".sv"):
            m3_selected[rel] = raw
        elif rel.startswith(("ir/scenarios/", "ir_scenarios/")) and rel.endswith(".json"):
            m3_selected[rel] = raw
        elif rel.startswith("asic/dies/") and (
            rel.endswith("_view.json") or rel.endswith(".cmos_gates.v") or rel.endswith(".gds")
        ):
            m3_selected[rel] = raw

    for req_m3 in (
        "summary_m3.json",
        "rtl_m3/ir_classical_core.sv",
        "rtl_m3/ir_logicnet_core.sv",
        "firmware/crunchlabs_ir_bench.ino",
        "asic/tiny_tapeout/tt_um_silicon_ai.v",
        "asic/tiny_tapeout/info.yaml",
    ):
        if req_m3 not in m3_selected:
            raise ValueError(f"M3 bundle missing required studio artifact: {req_m3}")

    for die_id in REQUIRED_DIES:
        view_rel = f"asic/dies/{die_id}_view.json"
        if view_rel not in m3_selected:
            raise ValueError(f"M3 bundle missing required 3D CMOS die view: {view_rel}")
    for die_id in REQUIRED_GDS_DIES:
        gds_rel = f"asic/dies/{die_id}.gds"
        if gds_rel not in m3_selected:
            raise ValueError(f"M3 bundle missing required binary GDSII wafer: {gds_rel}")

    m3_ir_scenarios = [
        k for k in m3_selected if k.startswith(("ir/scenarios/", "ir_scenarios/")) and k.endswith(".json")
    ]
    if len(m3_ir_scenarios) < 8:
        raise ValueError(f"Expected at least 8 M3 IR cloner scenarios, found {len(m3_ir_scenarios)}")

    vfs_files: dict[str, dict[str, Any]] = {}

    for rel, raw in sorted(m2_selected.items()):
        vfs_files["/data_m2/" + rel] = _encode_vfs_entry(raw, _mime_for(rel))
    m2_offline_manifest = {rel: m2_shas[rel] for rel in sorted(m2_selected)}
    m2_manifest_bytes = json.dumps(m2_offline_manifest, indent=2, sort_keys=True).encode("utf-8")
    vfs_files["/data_m2/manifest.json"] = _encode_vfs_entry(m2_manifest_bytes, _mime_for("manifest.json"))
    vfs_files["/data_m2/latest_m2.txt"] = _encode_vfs_entry((m2_id + "\n").encode("utf-8"), _mime_for("latest.txt"))

    for rel, raw in sorted(m3_selected.items()):
        vfs_files["/data_m3/" + rel] = _encode_vfs_entry(raw, _mime_for(rel))
    m3_offline_manifest = {rel: m3_shas[rel] for rel in sorted(m3_selected)}
    m3_manifest_bytes = json.dumps(m3_offline_manifest, indent=2, sort_keys=True).encode("utf-8")
    vfs_files["/data_m3/manifest.json"] = _encode_vfs_entry(m3_manifest_bytes, _mime_for("manifest.json"))
    vfs_files["/data_m3/latest_m3.txt"] = _encode_vfs_entry((m3_id + "\n").encode("utf-8"), _mime_for("latest.txt"))

    # If a future bundle ever pushed the encoded VFS over budget, drop optional gbdt_core.gds first.
    approx_b64_bytes = sum(len(v["data"]) for v in vfs_files.values())
    if approx_b64_bytes > (MAX_STUDIO_HTML_BYTES - 900_000) and "/data_m3/asic/dies/gbdt_core.gds" in vfs_files:
        del vfs_files["/data_m3/asic/dies/gbdt_core.gds"]
        del m3_offline_manifest["asic/dies/gbdt_core.gds"]
        m3_manifest_bytes = json.dumps(m3_offline_manifest, indent=2, sort_keys=True).encode("utf-8")
        vfs_files["/data_m3/manifest.json"] = _encode_vfs_entry(m3_manifest_bytes, _mime_for("manifest.json"))

    return {
        "schema": OFFLINE_VFS_SCHEMA,
        "m2_run_id": m2_id,
        "m3_run_id": m3_id,
        "offline_error": OFFLINE_SERVER_ONLY_ERROR,
        "files": vfs_files,
    }


_OFFLINE_SHIM_JS = r"""
(function() {
  'use strict';
  const vfsEl = document.getElementById('silicon-offline-vfs');
  if (!vfsEl) return;
  const VFS = JSON.parse(vfsEl.textContent);
  const FILES = VFS.files || {};
  const OFFLINE_MSG = VFS.offline_error || 'Offline single-file studio mode.';
  const decodedCache = new Map();
  const blobUrlCache = new Map();

  const B64_LUT = new Int16Array(128).fill(-1);
  const ALPHA = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  for (let i = 0; i < 64; i++) B64_LUT[ALPHA.charCodeAt(i)] = i;

  function b64ToBytes(b64) {
    let cleanLen = b64.length;
    while (cleanLen > 0 && b64.charCodeAt(cleanLen - 1) === 61) cleanLen--;
    const outLen = Math.floor((cleanLen * 3) / 4);
    const out = new Uint8Array(outLen);
    let p = 0;
    for (let i = 0; i < cleanLen; i += 4) {
      const a = B64_LUT[b64.charCodeAt(i)];
      const b = B64_LUT[b64.charCodeAt(i + 1)];
      const c = i + 2 < cleanLen ? B64_LUT[b64.charCodeAt(i + 2)] : 0;
      const d = i + 3 < cleanLen ? B64_LUT[b64.charCodeAt(i + 3)] : 0;
      const triple = (a << 18) | (b << 12) | (c << 6) | d;
      out[p++] = (triple >> 16) & 255;
      if (p < outLen) out[p++] = (triple >> 8) & 255;
      if (p < outLen) out[p++] = triple & 255;
    }
    return out;
  }

  const LEN_BASE = [3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258];
  const LEN_EXTRA = [0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0];
  const DIST_BASE = [1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577];
  const DIST_EXTRA = [0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13];
  const CL_ORDER = [16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15];

  function buildHuff(lengths) {
    let maxBits = 0;
    const blCount = new Int32Array(16);
    for (let i = 0; i < lengths.length; i++) {
      const l = lengths[i];
      if (l > 0) {
        blCount[l]++;
        if (l > maxBits) maxBits = l;
      }
    }
    if (maxBits === 0) return { table: new Int32Array(1), mask: 0, maxBits: 0 };
    const nextCode = new Int32Array(16);
    let code = 0;
    for (let b = 1; b <= 15; b++) {
      code = (code + blCount[b - 1]) << 1;
      nextCode[b] = code;
    }
    const size = 1 << maxBits;
    const table = new Int32Array(size);
    for (let sym = 0; sym < lengths.length; sym++) {
      const len = lengths[sym];
      if (!len) continue;
      let c = nextCode[len]++;
      let rev = 0;
      for (let k = 0; k < len; k++) {
        rev = (rev << 1) | (c & 1);
        c >>>= 1;
      }
      const packed = (sym << 4) | len;
      for (let fill = rev; fill < size; fill += (1 << len)) table[fill] = packed;
    }
    return { table, mask: size - 1, maxBits };
  }

  let FIXED_LIT = null;
  let FIXED_DIST = null;

  function inflateZlib(src, expectedLen) {
    if (src.length < 6) throw new Error('Truncated zlib buffer');
    const cmf = src[0];
    const flg = src[1];
    if ((cmf & 15) !== 8 || ((cmf << 8) + flg) % 31 !== 0) throw new Error('Invalid zlib header');
    let pos = (flg & 32) ? 6 : 2;
    let bitBuf = 0;
    let bitCnt = 0;
    const out = new Uint8Array(expectedLen);
    let outPos = 0;

    function bits(n) {
      if (n === 0) return 0;
      while (bitCnt < n) {
        if (pos >= src.length) throw new Error('Unexpected EOF in zlib stream');
        bitBuf |= src[pos++] << bitCnt;
        bitCnt += 8;
      }
      const v = bitBuf & ((1 << n) - 1);
      bitBuf >>>= n;
      bitCnt -= n;
      return v;
    }

    function sym(tree) {
      while (bitCnt < tree.maxBits && pos < src.length) {
        bitBuf |= src[pos++] << bitCnt;
        bitCnt += 8;
      }
      const entry = tree.table[bitBuf & tree.mask];
      const len = entry & 15;
      if (!len || len > bitCnt) throw new Error('Invalid Huffman code in zlib stream');
      bitBuf >>>= len;
      bitCnt -= len;
      return entry >> 4;
    }

    let bfinal = 0;
    while (!bfinal) {
      bfinal = bits(1);
      const btype = bits(2);
      if (btype === 0) {
        const drop = bitCnt & 7;
        bitBuf >>>= drop;
        bitCnt -= drop;
        pos -= (bitCnt >> 3);
        bitBuf = 0;
        bitCnt = 0;
        const len = src[pos] | (src[pos + 1] << 8);
        const nlen = src[pos + 2] | (src[pos + 3] << 8);
        pos += 4;
        if ((len ^ 65535) !== nlen) throw new Error('Corrupt stored block length');
        out.set(src.subarray(pos, pos + len), outPos);
        pos += len;
        outPos += len;
      } else if (btype === 1 || btype === 2) {
        let litTree, distTree;
        if (btype === 1) {
          if (!FIXED_LIT) {
            const ll = new Uint8Array(288);
            for (let i = 0; i <= 143; i++) ll[i] = 8;
            for (let i = 144; i <= 255; i++) ll[i] = 9;
            for (let i = 256; i <= 279; i++) ll[i] = 7;
            for (let i = 280; i <= 287; i++) ll[i] = 8;
            const dl = new Uint8Array(32).fill(5);
            FIXED_LIT = buildHuff(ll);
            FIXED_DIST = buildHuff(dl);
          }
          litTree = FIXED_LIT;
          distTree = FIXED_DIST;
        } else {
          const hlit = bits(5) + 257;
          const hdist = bits(5) + 1;
          const hclen = bits(4) + 4;
          const clLengths = new Uint8Array(19);
          for (let i = 0; i < hclen; i++) clLengths[CL_ORDER[i]] = bits(3);
          const clTree = buildHuff(clLengths);
          const allLengths = new Uint8Array(hlit + hdist);
          let idx = 0;
          while (idx < hlit + hdist) {
            const s = sym(clTree);
            if (s < 16) {
              allLengths[idx++] = s;
            } else if (s === 16) {
              const rep = 3 + bits(2);
              const prev = allLengths[idx - 1];
              for (let r = 0; r < rep; r++) allLengths[idx++] = prev;
            } else if (s === 17) {
              idx += 3 + bits(3);
            } else {
              idx += 11 + bits(7);
            }
          }
          litTree = buildHuff(allLengths.subarray(0, hlit));
          distTree = buildHuff(allLengths.subarray(hlit));
        }
        while (true) {
          const code = sym(litTree);
          if (code === 256) break;
          if (code < 256) {
            out[outPos++] = code;
          } else {
            const li = code - 257;
            const length = LEN_BASE[li] + bits(LEN_EXTRA[li]);
            const di = sym(distTree);
            const dist = DIST_BASE[di] + bits(DIST_EXTRA[di]);
            let copySrc = outPos - dist;
            for (let k = 0; k < length; k++) out[outPos++] = out[copySrc++];
          }
        }
      } else {
        throw new Error('Reserved deflate block type');
      }
    }
    if (outPos !== expectedLen) throw new Error('Zlib size mismatch: ' + outPos + ' vs ' + expectedLen);
    const tailDrop = bitCnt & 7;
    bitBuf >>>= tailDrop;
    bitCnt -= tailDrop;
    pos -= (bitCnt >> 3);
    if (pos + 4 <= src.length) {
      let s1 = 1, s2 = 0;
      for (let i = 0; i < expectedLen; ) {
        const end = Math.min(expectedLen, i + 5552);
        while (i < end) {
          s1 += out[i++];
          s2 += s1;
        }
        s1 %= 65521;
        s2 %= 65521;
      }
      const gotAdler = ((s2 << 16) | s1) >>> 0;
      const expAdler = (((src[pos] << 24) | (src[pos + 1] << 16) | (src[pos + 2] << 8) | src[pos + 3]) >>> 0);
      if (gotAdler !== expAdler) throw new Error('Zlib Adler-32 checksum mismatch');
    }
    return out;
  }

  function encodeUtf8(str) {
    if (typeof TextEncoder === 'function') return new TextEncoder().encode(str);
    const bin = unescape(encodeURIComponent(str));
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  function decodeUtf8(u8) {
    if (typeof TextDecoder === 'function') return new TextDecoder('utf-8').decode(u8);
    let lat = '';
    for (let i = 0; i < u8.length; i += 8192) {
      lat += String.fromCharCode.apply(null, u8.subarray(i, Math.min(u8.length, i + 8192)));
    }
    return decodeURIComponent(escape(lat));
  }

  function getVfsBytes(vfsPath) {
    if (decodedCache.has(vfsPath)) return decodedCache.get(vfsPath);
    const entry = FILES[vfsPath];
    if (!entry) return null;
    let bytes;
    if (entry.enc === 'zlib+base64') {
      bytes = inflateZlib(b64ToBytes(entry.data), entry.size);
    } else if (entry.enc === 'base64') {
      bytes = b64ToBytes(entry.data);
    } else {
      bytes = encodeUtf8(entry.data);
    }
    decodedCache.set(vfsPath, bytes);
    return bytes;
  }

  function normalizeVfsPath(rawInput) {
    const rawStr = (typeof rawInput === 'object' && rawInput !== null)
      ? String(rawInput.url || rawInput)
      : String(rawInput || '');
    const clean = rawStr.split('#')[0].split('?')[0];
    const m = clean.match(/(\/(?:data_m2|data_m3|api)\/.*)$/);
    if (m) return m[1];
    const mRel = clean.match(/^(?:\.\/)?((?:data_m2|data_m3|api)\/.*)$/);
    if (mRel) return '/' + mRel[1];
    return clean;
  }

  function makeResponse(bytes, status, mime, url) {
    const ab = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
    const ok = status >= 200 && status < 300;
    const hdrMime = mime || 'application/octet-stream';
    return {
      ok: ok,
      status: status,
      statusText: ok ? 'OK' : 'Offline Mode',
      url: url,
      headers: {
        get: function(name) {
          return String(name || '').toLowerCase() === 'content-type' ? hdrMime : null;
        }
      },
      arrayBuffer: function() { return Promise.resolve(ab.slice(0)); },
      text: function() { return Promise.resolve(decodeUtf8(new Uint8Array(ab))); },
      json: function() { return Promise.resolve(JSON.parse(decodeUtf8(new Uint8Array(ab)))); },
      blob: function() {
        if (typeof Blob === 'function') return Promise.resolve(new Blob([ab], { type: hdrMime }));
        return Promise.resolve(ab);
      }
    };
  }

  function makeJsonResponse(obj, status, url) {
    return makeResponse(encodeUtf8(JSON.stringify(obj)), status, 'application/json; charset=utf-8', url);
  }

  function offlineFetch(input, init) {
    const path = normalizeVfsPath(input);
    const method = String((init && init.method) || (input && input.method) || 'GET').toUpperCase();
    if (FILES[path]) {
      try {
        const bytes = getVfsBytes(path);
        return Promise.resolve(makeResponse(bytes, 200, FILES[path].mime, path));
      } catch (err) {
        return Promise.resolve(makeJsonResponse({ error: 'VFS decode error: ' + err.message }, 500, path));
      }
    }
    if (path === '/api/m3/usb-ports' && method === 'GET') {
      return Promise.resolve(makeJsonResponse({ ports: [], count: 0, offline: true }, 200, path));
    }
    if (path.indexOf('/api/') === 0) {
      return Promise.resolve(makeJsonResponse({ error: OFFLINE_MSG, offline: true }, 501, path));
    }
    return Promise.resolve(makeJsonResponse({ error: 'Offline VFS asset not found: ' + path }, 404, path));
  }

  window.fetch = offlineFetch;
  globalThis.fetch = offlineFetch;
  window.__SILICON_OFFLINE_STUDIO__ = { schema: VFS.schema, m2: VFS.m2_run_id, m3: VFS.m3_run_id };

  function getOrCreateBlobUrl(vfsPath) {
    if (blobUrlCache.has(vfsPath)) return blobUrlCache.get(vfsPath);
    if (typeof Blob !== 'function' || typeof URL === 'undefined' || typeof URL.createObjectURL !== 'function') {
      return null;
    }
    const entry = FILES[vfsPath];
    const bytes = getVfsBytes(vfsPath);
    if (!entry || !bytes) return null;
    const url = URL.createObjectURL(new Blob([bytes], { type: entry.mime || 'application/octet-stream' }));
    blobUrlCache.set(vfsPath, url);
    return url;
  }

  if (typeof HTMLMediaElement !== 'undefined' && HTMLMediaElement.prototype) {
    const srcDesc = Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype, 'src');
    if (srcDesc && typeof srcDesc.set === 'function') {
      Object.defineProperty(HTMLMediaElement.prototype, 'src', {
        configurable: true,
        enumerable: srcDesc.enumerable,
        get: srcDesc.get,
        set: function(val) {
          const raw = String(val || '');
          if (raw && raw.indexOf('blob:') !== 0 && raw.indexOf('data:') !== 0) {
            const p = normalizeVfsPath(raw);
            if (FILES[p]) {
              const bUrl = getOrCreateBlobUrl(p);
              if (bUrl) {
                this.dataset.vfsPath = p;
                return srcDesc.set.call(this, bUrl);
              }
            }
          }
          return srcDesc.set.call(this, val);
        }
      });
    }
  }

  function rewriteElementAttr(el, attr) {
    if (!el || typeof el.getAttribute !== 'function') return;
    const raw = el.getAttribute(attr);
    if (!raw || raw.indexOf('blob:') === 0 || raw.indexOf('data:') === 0) return;
    const path = normalizeVfsPath(raw);
    if (!FILES[path]) return;
    const blobUrl = getOrCreateBlobUrl(path);
    if (blobUrl) {
      el.dataset.vfsPath = path;
      el.setAttribute(attr, blobUrl);
    }
  }

  function bindOfflineDomDownloads() {
    if (typeof document === 'undefined' || !document.querySelectorAll) return;
    const scanAll = function() {
      document.querySelectorAll('a[href]').forEach(function(a) { rewriteElementAttr(a, 'href'); });
      document.querySelectorAll('audio[data-vfs-initial-src]').forEach(function(au) {
        const initPath = au.getAttribute('data-vfs-initial-src');
        au.removeAttribute('data-vfs-initial-src');
        if (initPath) au.src = initPath;
      });
      document.querySelectorAll('audio[src]').forEach(function(au) { rewriteElementAttr(au, 'src'); });
    };
    scanAll();
    if (typeof document.addEventListener === 'function') {
      document.addEventListener('click', function(ev) {
        const target = ev.target && typeof ev.target.closest === 'function' ? ev.target.closest('a[href]') : null;
        if (target) rewriteElementAttr(target, 'href');
      }, true);
    }
    if (typeof MutationObserver === 'function' && document.documentElement) {
      const obs = new MutationObserver(function(muts) {
        for (let i = 0; i < muts.length; i++) {
          const m = muts[i];
          if (m.type === 'attributes' && m.target) {
            rewriteElementAttr(m.target, m.attributeName);
          }
        }
      });
      obs.observe(document.documentElement, { subtree: true, attributes: true, attributeFilter: ['href', 'src'] });
    }
  }

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading' && typeof document.addEventListener === 'function') {
      document.addEventListener('DOMContentLoaded', bindOfflineDomDownloads);
    } else {
      bindOfflineDomDownloads();
    }
  }
})();
""".strip()


def _resolve_viewer_asset(viewer_dir: Path, raw_ref: str) -> Path:
    clean_ref = raw_ref.split("#", 1)[0].split("?", 1)[0].strip()
    if not clean_ref or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", clean_ref) or clean_ref.startswith("//"):
        raise ValueError(f"External viewer asset reference is forbidden in offline studio: {raw_ref!r}")
    rel_ref = clean_ref.lstrip("/")
    if "\\" in rel_ref or ".." in Path(rel_ref).parts:
        raise ValueError(f"Unsafe viewer asset path: {raw_ref!r}")
    resolved = (viewer_dir / rel_ref).resolve()
    if not resolved.is_relative_to(viewer_dir) or not resolved.is_file():
        raise ValueError(f"Missing viewer asset referenced by index.html: {raw_ref!r}")
    return resolved


def compile_silicon_studio_html(
    *,
    build_dir: Path | None = None,
    viewer_dir: Path | None = None,
    include_all_scenarios: bool = False,
) -> str:
    """Compile `viewer/index.html`, stylesheets, scripts, and verified M2/M3 VFS into a single HTML string."""
    b_dir = (ROOT / "build").resolve() if build_dir is None else Path(build_dir).resolve()
    v_dir = (ROOT / "viewer").resolve() if viewer_dir is None else Path(viewer_dir).resolve()

    index_path = v_dir / "index.html"
    if not index_path.is_file():
        raise ValueError(f"Missing viewer/index.html at {index_path}")

    vfs_payload = _build_offline_vfs(build_dir=b_dir, include_all_scenarios=include_all_scenarios)
    safe_vfs_json = _safe_json(vfs_payload)

    html = index_path.read_text(encoding="utf-8")
    # Strip template HTML comments so compiled studio HTML has zero HTML comments
    html = re.sub(r"<!--[\s\S]*?-->", "", html)

    # 1. Inject strict offline CSP meta tag right inside <head>
    csp_tag_re = re.compile(r'<meta\b[^>]*http-equiv\s*=\s*["\']Content-Security-Policy["\'][^>]*>', flags=re.I)
    if csp_tag_re.search(html):
        html = csp_tag_re.sub(lambda _m: STUDIO_CSP_META, html, count=1)
    elif re.search(r'<meta\b[^>]*charset\s*=\s*["\']?utf-8["\']?[^>]*>', html, flags=re.I):
        html = re.sub(
            r'(<meta\b[^>]*charset\s*=\s*["\']?utf-8["\']?[^>]*>)',
            lambda m: f"{m.group(1)}\n  {STUDIO_CSP_META}",
            html,
            count=1,
            flags=re.I,
        )
    elif re.search(r"<head\b[^>]*>", html, flags=re.I):
        html = re.sub(
            r"(<head\b[^>]*>)",
            lambda m: f"{m.group(1)}\n  {STUDIO_CSP_META}",
            html,
            count=1,
            flags=re.I,
        )
    else:
        raise ValueError("viewer/index.html is missing a <head> element")

    # 2. Replace <link rel="stylesheet" href="..."> tags with inline <style>...</style>
    link_tag_re = re.compile(r"<link\b[^>]*>", flags=re.I)

    def _replace_link_tag(match: re.Match[str]) -> str:
        tag = match.group(0)
        rel_m = re.search(r'\brel\s*=\s*(["\'])(.*?)\1', tag, flags=re.I)
        href_m = re.search(r'\bhref\s*=\s*(["\'])(.*?)\1', tag, flags=re.I)
        rel_tokens = rel_m.group(2).lower().split() if rel_m else []
        if "stylesheet" in rel_tokens:
            if not href_m:
                raise ValueError(f"Stylesheet <link> tag missing href: {tag}")
            css_path = _resolve_viewer_asset(v_dir, href_m.group(2))
            css_text = _escape_inline_style(css_path.read_text(encoding="utf-8"))
            return f"<style>\n{css_text}\n</style>"
        if href_m:
            raise ValueError(f"Unsupported external <link href=...> tag in offline studio: {tag}")
        return tag

    html = link_tag_re.sub(_replace_link_tag, html)

    # Defer static <audio src="/data_m2/..."> until offline VFS shim resolves it to a blob: URL
    html = re.sub(
        r'(<audio\b[^>]*?)\bsrc\s*=\s*(["\'])(/(?:data_m2|data_m3)/[^"\']+)\2',
        r'\1data-vfs-initial-src=\2\3\2',
        html,
        flags=re.I,
    )

    # 3. Inject #silicon-offline-vfs + Offline Virtual Bundle Shim BEFORE viewer scripts,
    #    and inline EVERY <script src="..."></script> in exact document order.
    script_src_re = re.compile(
        r'<script\b([^>]*?)\bsrc\s*=\s*(["\'])(.*?)\2([^>]*)>\s*</script>',
        flags=re.I | re.S,
    )
    matches = list(script_src_re.finditer(html))
    if not matches:
        raise ValueError("viewer/index.html contains zero <script src=...> tags to inline")

    shim_script = _escape_inline_script(_OFFLINE_SHIM_JS)
    injected_prefix = (
        f'<script id="silicon-offline-vfs" type="application/json">{safe_vfs_json}</script>\n'
        f'  <script id="silicon-offline-shim">\n{shim_script}\n  </script>\n  '
    )

    out_chunks: list[str] = []
    cursor = 0
    for idx, m in enumerate(matches):
        out_chunks.append(html[cursor : m.start()])
        if idx == 0:
            out_chunks.append(injected_prefix)
        src_ref = m.group(3)
        js_path = _resolve_viewer_asset(v_dir, src_ref)
        js_text = _escape_inline_script(js_path.read_text(encoding="utf-8"))
        mod_label = js_path.relative_to(v_dir).as_posix()
        out_chunks.append(f'<script data-module="{mod_label}">\n{js_text}\n  </script>')
        cursor = m.end()
    out_chunks.append(html[cursor:])
    return "".join(out_chunks)


def _read_html_input(html_text_or_path: str | Path) -> str:
    if isinstance(html_text_or_path, Path):
        return html_text_or_path.read_text(encoding="utf-8")
    if isinstance(html_text_or_path, str):
        if "<" not in html_text_or_path and "\n" not in html_text_or_path and len(html_text_or_path) <= 4096:
            return Path(html_text_or_path).read_text(encoding="utf-8")
        return html_text_or_path
    raise TypeError(f"Expected HTML text or Path, got {type(html_text_or_path).__name__}")


def _validate_gate_dag(die_id: str, gate_dag: Any, errors: list[str], die_obj: Mapping[str, Any] | None = None) -> None:
    from asic.gate_dag import _gate_dag_error

    error = _gate_dag_error(gate_dag, die_obj)
    if error:
        errors.append(f"die {die_id!r} {error}")
    if isinstance(gate_dag, Mapping) and "op_names" not in gate_dag:
        errors.append(f"die {die_id!r} gate_dag missing required key 'op_names'")


_STUDIO_HOST_PATH_RE = re.compile(
    r"(?:/(?:Users|home|Volumes)/[^\x00-\x1f/\"'<>\\]+|~/(?:dev|Users|home|Volumes|wrk|Desktop|Documents|Downloads|Library|\.claude|\.codex|\.gemini)\b)"
)
_STUDIO_TEXT_TILDE_PATH_RE = re.compile(r"~/[A-Za-z0-9_.][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_.-]+)*")
_STUDIO_BIN_TILDE_PATH_RE = re.compile(r"~/[A-Za-z0-9_.][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_.-]+)+")
_STUDIO_EXCLUDED_M1_DOC_RE = re.compile(
    r"\b(?:MILESTONE-1|PRODUCT-PLAN|AGENT-EXECUTION-PLAN|REMOTE|(?:[A-Z][A-Z0-9_]*-)?NEXT-DIRECTIVE)\.md\b",
    flags=re.I,
)


def _clean_studio_css(css_raw: str) -> str:
    no_c = re.sub(r"/\*[\s\S]*?\*/", "", css_raw)
    if "/*" in no_c:
        no_c = no_c[: no_c.index("/*")]
    no_lc = re.sub(r"\\(?:\r\n|[\n\r\f])", "", no_c)

    def _dec_hex(m_h: re.Match[str]) -> str:
        cp = int(m_h.group(1), 16)
        return chr(cp) if 0 < cp <= 0x10FFFF else ""

    no_h = re.sub(r"\\([0-9a-fA-F]{1,6})(?:\r\n|[ \t\r\n\f])?", _dec_hex, no_lc)
    return re.sub(r"\\([^\n\r\f])", r"\1", no_h)


def _is_dark_studio_color(val: str) -> bool:
    low = val.lower()
    dark_named = {
        "black",
        "midnightblue",
        "navy",
        "darkblue",
        "darkslategray",
        "darkslategrey",
        "darkgreen",
        "darkred",
        "maroon",
        "indigo",
        "dimgray",
        "dimgrey",
        "currentcolor",
        "canvastext",
        "canvas",
        "windowtext",
        "buttontext",
        "fieldtext",
        "marktext",
        "captiontext",
        "visitedtext",
        "linktext",
        "activetext",
    }
    if "var(--ink" in low or "calc(" in low:
        return True
    for dn in dark_named:
        if re.search(rf"\b{dn}\b", low):
            return True
    for m_hex in re.finditer(r"#([0-9a-f]{3,8})\b", low):
        hx = m_hex.group(1)
        if len(hx) in (3, 4):
            r_c, g_c, b_c = int(hx[0] * 2, 16), int(hx[1] * 2, 16), int(hx[2] * 2, 16)
        elif len(hx) in (6, 8):
            r_c, g_c, b_c = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
        else:
            continue
        if max(r_c, g_c, b_c) < 96 or (0.2126 * r_c + 0.7152 * g_c + 0.0722 * b_c) < 58.0:
            return True
    for m_rgb in re.finditer(r"\brgba?\s*\(([^)]+)\)", low):
        rgb_part = m_rgb.group(1).split("/", 1)[0]
        pcts = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*%", rgb_part)[:3]]
        if len(pcts) == 3 and (max(pcts) < 38.0 or (0.2126 * pcts[0] + 0.7152 * pcts[1] + 0.0722 * pcts[2]) < 22.7):
            return True
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", rgb_part)[:3]]
        if not pcts and len(nums) == 3 and (
            max(nums) < 96.0 or (0.2126 * nums[0] + 0.7152 * nums[1] + 0.0722 * nums[2]) < 58.0
        ):
            return True
        if pcts and len(pcts) != 3:
            return True
    for m_hsl in re.finditer(r"\bhsla?\s*\(([^)]+)\)", low):
        hsl_part = m_hsl.group(1).split("/", 1)[0]
        pcts_h = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*%", hsl_part)]
        if len(pcts_h) < 2 or pcts_h[1] < 25.0:
            return True
    if re.search(r"\b(?:oklab|oklch|lab|lch|hwb|color|color-mix|light-dark)\s*\(", low):
        return True
    return False


_ALLOWED_BOOT_HIDDEN_IDS: frozenset[str] = frozenset(
    {"errorBanner", "revealZone", "customWavLink", "secIrCloner", "secSilicon3D"}
)

_CANONICAL_STUDIO_ALL_IDS: tuple[str, ...] = (
    "activeScenarioBadge", "archScorecards", "asicVerifyBadge", "btnClonePastedIr", "btnCopyPronto",
    "btnDieIso", "btnDieRaceMode", "btnDieReset", "btnDieTop", "btnDieZoomIn", "btnDieZoomOut",
    "btnFirstDiff", "btnHelixReset", "btnHelixSpin", "btnMosfetReset", "btnNextCycle", "btnNextStrobe",
    "btnOtaLoopback", "btnOtaMic", "btnPlayPause", "btnPlayPsWave", "btnPrevCycle", "btnPrevStrobe",
    "btnResetPred", "btnRunSim", "btnScanUsb", "btnUsbBlast", "chipDieSummary", "chipDsp", "chipHelix3D",
    "chipIQ", "chipIrStats", "cmpBitGrid", "cmpDetailBox", "cmpStripHint", "cmpStripTitle",
    "constellationSub", "cursorReadout", "customWavLink", "cvBaseband", "cvConstellation", "cvHelix3D",
    "cvIrScope", "cvLogic", "cvMosfet3D", "cvSilicon3D", "cycleScrub", "dieCanvasTitle", "dieCellProbe",
    "dieComparisonCallout", "dieConeStrip", "dieDownloadLinks", "dieDrcBadge", "dieExplodeSlider",
    "dieLayerToggles", "dieMetricsBody", "dieMetricsTable", "diePsSlider", "dieSelectorTabs", "dlDieGateV",
    "dlDieGds", "dlTinyTapeoutV", "dlTinyTapeoutYaml", "errorBanner", "hChallenge", "hIrCloner", "hLive",
    "hPareto", "hScope", "hSilicon3D", "hXray", "irDriftSlider", "irGlitchMode", "irLiveStatus",
    "irProntoText", "irRemoteSelect", "irScenarioBar", "irScopeSub", "irScopeTitle", "irShrinkSlider",
    "irVerdictCards", "irVerifyBadge", "irVolumeDeck", "linkNanoFirmware", "logicArchTabs",
    "mosfetCardTitle", "mosfetChannelReadout", "mosfetPinButtons", "mosfetSyncBadge", "otaAdcWidth",
    "otaAudioPlayer", "otaChirpDuringMic", "otaDownloadLink", "otaPresetSelect", "otaStatus",
    "otaWavInput", "paretoTakeaway", "paretoTargetTabs", "paretoVerifyBadge", "predictBox",
    "predictChoices", "predictQuestion", "predictionClue", "provBadges", "provHashLine", "provenanceCard", "remoteFootnote",
    "remoteKeypad", "remoteKeypadCaption", "revealZone", "scenarioGroups", "secChallenge", "secIrCloner",
    "secLive", "secPareto", "secScope", "secSilicon3D", "secXray", "sharingCallout", "simButton", "simCfo",
    "simDrift", "simEcho", "simFault", "simForm", "simMod", "simPed", "simPredictMode", "simSnr",
    "simStatus", "simWidth", "stimulusStrip", "svCodePre", "svCodeScroll", "svFileTitle", "svModuleTabs",
    "svShaChip", "svgParetoWrap", "svgWaterfallWrap", "usbPortSelect", "valDieExplode", "valDiePs",
    "valIrDrift", "valIrShrink", "valSimCfo", "valSimDrift", "valSimEcho", "valSimPed", "valSimSnr",
    "verdictBanner", "waterfallSub", "waterfallWidthTabs", "wireProbeTable", "workshopProofBox",
    "xrayCycleNum", "xrayWidthLabel", "yosysCellTable",
)

_CANONICAL_STUDIO_VISIBLE_IDS: tuple[str, ...] = (
    "activeScenarioBadge", "btnFirstDiff", "btnHelixReset", "btnHelixSpin", "btnNextCycle",
    "btnNextStrobe", "btnOtaLoopback", "btnOtaMic", "btnPlayPause", "btnPrevCycle", "btnPrevStrobe",
    "btnResetPred", "btnRunSim", "chipDsp", "chipHelix3D", "chipIQ", "cmpBitGrid", "cmpDetailBox",
    "cmpStripHint", "cmpStripTitle", "constellationSub", "cursorReadout", "cvBaseband", "cvConstellation",
    "cvHelix3D", "cvLogic", "cycleScrub", "hChallenge", "hLive", "hPareto", "hScope", "hXray",
    "logicArchTabs", "otaAdcWidth", "otaAudioPlayer", "otaChirpDuringMic", "otaDownloadLink",
    "otaPresetSelect", "otaStatus", "otaWavInput", "paretoTakeaway", "paretoTargetTabs",
    "paretoVerifyBadge", "predictBox", "predictChoices", "predictQuestion", "predictionClue", "provBadges", "provHashLine",
    "provenanceCard", "scenarioGroups", "secChallenge", "secLive", "secPareto", "secScope", "secXray",
    "sharingCallout", "simButton", "simCfo", "simDrift", "simEcho", "simFault", "simForm", "simMod",
    "simPed", "simPredictMode", "simSnr", "simStatus", "simWidth", "stimulusStrip", "svCodePre",
    "svCodeScroll", "svFileTitle", "svModuleTabs", "svShaChip", "svgParetoWrap", "svgWaterfallWrap",
    "valSimCfo", "valSimDrift", "valSimEcho", "valSimPed", "valSimSnr", "waterfallSub",
    "waterfallWidthTabs", "wireProbeTable", "workshopProofBox", "xrayCycleNum", "xrayWidthLabel",
    "yosysCellTable",
)


class _StudioHtml5Auditor(HTMLParser):
    VOID_TAGS = frozenset(
        {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
    )
    RAW_TEXT_TAGS = frozenset({"script", "style", "title", "textarea"})
    INERT_TAGS = frozenset({"template", "noscript"})
    FORBIDDEN_TAGS = frozenset({"iframe", "frame", "frameset", "object", "embed", "applet", "base", "portal"})

    URL_ATTRS = frozenset(
        {
            "src",
            "href",
            "xlink:href",
            "srcset",
            "imagesrcset",
            "poster",
            "action",
            "formaction",
            "data",
            "ping",
            "manifest",
            "archive",
            "codebase",
            "cite",
            "longdesc",
            "usemap",
            "profile",
            "icon",
        }
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.errors: list[str] = []
        self.in_head = False
        self.head_closed = False
        self.inert_depth = 0
        self.saw_script = False
        self.active_head_csps: list[str] = []
        self.active_color_scheme_metas: list[str] = []
        self.style_bodies: list[str] = []
        self.inline_styles: list[tuple[str, str]] = []
        self.scripts: list[tuple[dict[str, str], str]] = []
        self.close_script_count = 0
        self.open_tag_stack: list[str] = []
        self.open_hidden_stack: list[bool] = []
        self.hidden_depth = 0
        self.saw_html_open = False
        self.saw_html_close = False
        self.saw_body_open = False
        self.saw_body_close = False
        self.seen_ids: set[str] = set()
        self.visible_ids: set[str] = set()
        self._cur_raw_tag: str | None = None
        self._cur_raw_attrs: dict[str, str] = {}
        self._cur_raw_buf: list[str] = []

    def _open_tag(self, tag: str, attrs: list[tuple[str, str | None]], self_closing: bool) -> None:
        t = tag.lower()
        if t == "html":
            self.saw_html_open = True
        elif t == "body":
            self.saw_body_open = True
        if not self_closing and t not in self.VOID_TAGS:
            self.open_tag_stack.append(t)
        if t == "head" and not self.head_closed:
            self.in_head = True
        elif self.in_head and t not in {"head", "meta", "title", "style", "link", "script", "noscript", "template"}:
            self.in_head = False
            self.head_closed = True
        elif t == "body":
            self.in_head = False
            self.head_closed = True

        if t in self.FORBIDDEN_TAGS or t == "template":
            self.errors.append(f"forbidden HTML element <{t}> detected")
        was_inert = self.inert_depth > 0
        if t in self.INERT_TAGS and not self_closing:
            self.inert_depth += 1

        attr_map: dict[str, str] = {}
        for k_raw, v_raw in attrs:
            kl = k_raw.lower()
            vv = html_mod.unescape(v_raw) if v_raw is not None else ""
            if kl not in attr_map:
                attr_map[kl] = vv
            if kl in {"bgcolor", "background"}:
                self.errors.append(f"forbidden legacy dark/background HTML attribute {kl!r} on <{t}>")
            if kl == "style":
                self.inline_styles.append((t, vv))
                if t in {"html", "body", "main"} and re.search(r"(?<![A-Za-z-])background(?:-(?:color|image))?\s*:", _clean_studio_css(vv), flags=re.I):
                    self.errors.append(f"disallowed inline background override on <{t}> in silicon-studio.html")

        inline_style_clean = _clean_studio_css(attr_map.get("style", "")).lower()
        tag_is_hidden = bool(
            "hidden" in attr_map
            or "inert" in attr_map
            or attr_map.get("aria-hidden", "").strip().lower() == "true"
            or re.search(
                r"(?:^|[;{])\s*(?:display\s*:\s*none|visibility\s*:\s*(?:hidden|collapse)|opacity\s*:\s*0(?:\.0+)?(?![.0-9])|content-visibility\s*:\s*hidden)\b",
                inline_style_clean,
            )
        )
        raw_id_attr = attr_map.get("id")
        if raw_id_attr is not None and (raw_id_attr == "" or re.search(r"\s", raw_id_attr)):
            self.errors.append(f"empty or whitespace-containing HTML id={raw_id_attr!r} on <{t}> is forbidden")
            elem_id = ""
        else:
            elem_id = raw_id_attr or ""
        if tag_is_hidden and elem_id not in _ALLOWED_BOOT_HIDDEN_IDS:
            self.errors.append(f"visibility-hiding attribute or inline style on <{t}> (id={elem_id!r}) is forbidden")
        if not self_closing and t not in self.VOID_TAGS:
            self.open_hidden_stack.append(tag_is_hidden)
            if tag_is_hidden:
                self.hidden_depth += 1
        if elem_id and not was_inert and self.inert_depth == 0:
            if elem_id in self.seen_ids:
                self.errors.append(f"duplicate DOM id {elem_id!r} in silicon-studio.html")
            self.seen_ids.add(elem_id)
            if not tag_is_hidden and self.hidden_depth == 0:
                self.visible_ids.add(elem_id)

        for k_raw, v_raw in attrs:
            kl = k_raw.lower()
            vv = html_mod.unescape(v_raw) if v_raw is not None else ""
            vv_norm = re.sub(r"[\x00-\x20]+", "", vv)
            if kl in self.URL_ATTRS:
                v_trim = vv.strip()
                is_allowed_local = bool(
                    re.fullmatch(r"#[A-Za-z0-9_.:-]*", v_trim)
                    or (re.fullmatch(r"/(?:data_m2|data_m3|api)/[A-Za-z0-9_./-]+", v_trim) and "//" not in v_trim)
                    or re.fullmatch(r"data:image/(?:png|jpeg|gif|webp);base64,[A-Za-z0-9+/=\s]+", v_trim, flags=re.I)
                )
                if not is_allowed_local or vv_norm.startswith("//"):
                    self.errors.append(f"external or disallowed URL attribute {kl}={v_trim!r} on <{t}>")
            elif vv_norm.startswith("//") or re.search(
                r"(?:^|[\s,\"'=(;:])//(?:\[[0-9a-fA-F:]+\]|localhost\b|\d{1,3}(?:\.\d{1,3}){3}\b|[A-Za-z0-9_-]+\.[A-Za-z0-9_.-]+)",
                vv,
                flags=re.I,
            ):
                self.errors.append(f"external protocol-relative URL in attribute {kl!r} on <{t}>")

        if t == "style":
            st_type = attr_map.get("type", "").strip().lower()
            st_media = attr_map.get("media", "").strip().lower()
            if "disabled" in attr_map or st_type not in {"", "text/css"} or st_media not in {"", "all", "screen"}:
                self.errors.append("disabled or non-active <style> tag is forbidden")

        if t == "link" and ("href" in attr_map or "rel" in attr_map):
            self.errors.append("external <link href=...> stylesheet/resource tag detected")

        if t == "meta":
            he = attr_map.get("http-equiv", "").strip().lower()
            if he == "content-security-policy":
                if self.inert_depth > 0 or not self.in_head or self.head_closed or self.saw_script:
                    self.errors.append("inactive or misplaced Content-Security-Policy <meta> tag")
                else:
                    self.active_head_csps.append(attr_map.get("content", ""))
            elif he:
                self.errors.append(f"disallowed <meta http-equiv={he!r}> tag")
            nm = attr_map.get("name", "").strip().lower()
            ct = attr_map.get("content", "").strip().lower()
            if nm == "color-scheme":
                if "dark" in ct or ct != "light":
                    self.errors.append("forbidden dark-theme color-scheme: dark detected")
                elif self.inert_depth == 0 and self.in_head and not self.head_closed and not self.saw_script:
                    self.active_color_scheme_metas.append(ct)
            elif nm == "theme-color" and _is_dark_studio_color(ct):
                self.errors.append("forbidden dark theme-color meta detected")

        if t == "script":
            self.saw_script = True
            if self.inert_depth > 0 or not self.saw_body_open or self.saw_body_close or self.open_tag_stack != ["html", "body", "script"]:
                self.errors.append("inert, foreign-namespace, or misplaced <script> outside direct <body> child is forbidden")
            if "src" in attr_map:
                self.errors.append("external <script src=...> tag detected")
            self._cur_raw_tag = "script"
            self._cur_raw_attrs = attr_map
            self._cur_raw_buf = []
        elif t in self.RAW_TEXT_TAGS:
            self._cur_raw_tag = t
            self._cur_raw_attrs = attr_map
            self._cur_raw_buf = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._open_tag(tag, attrs, self_closing=False)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t not in self.VOID_TAGS:
            self.errors.append(f"invalid self-closing non-void <{t}/> tag")
            self._open_tag(tag, attrs, self_closing=False)
        else:
            self._open_tag(tag, attrs, self_closing=True)

    def handle_data(self, data: str) -> None:
        if self._cur_raw_tag is not None:
            self._cur_raw_buf.append(data)
        elif self.in_head and not self.head_closed and self.inert_depth == 0 and data.strip():
            self.in_head = False
            self.head_closed = True
            self.errors.append("unexpected text inside <head> implicitly closes <head>")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "html":
            self.saw_html_close = True
        elif t == "body":
            self.saw_body_close = True
        elif t == "script":
            self.close_script_count += 1
        if t in self.open_tag_stack:
            while self.open_tag_stack:
                popped = self.open_tag_stack.pop()
                if self.open_hidden_stack:
                    if self.open_hidden_stack.pop():
                        self.hidden_depth = max(0, self.hidden_depth - 1)
                if popped == t:
                    break
        if t in self.INERT_TAGS:
            self.inert_depth = max(0, self.inert_depth - 1)
        if t == "head":
            self.in_head = False
            self.head_closed = True
        if self._cur_raw_tag == t:
            body = "".join(self._cur_raw_buf)
            if t == "script":
                self.scripts.append((self._cur_raw_attrs, body))
            elif t == "style":
                self.style_bodies.append(body)
            self._cur_raw_tag = None
            self._cur_raw_attrs = {}
            self._cur_raw_buf = []

    def handle_comment(self, data: str) -> None:
        self.errors.append(f"HTML comment is forbidden in compiled silicon-studio.html (len={len(data)})")

    def handle_pi(self, data: str) -> None:
        self.errors.append("HTML processing instruction is forbidden in compiled silicon-studio.html")

    def unknown_decl(self, data: str) -> None:
        self.errors.append("malformed HTML declaration/comment in compiled silicon-studio.html")


def verify_silicon_studio_html(html_text_or_path: str | Path) -> dict[str, Any]:
    """Programmatically audit an exported `silicon-studio.html` against offline, theme, VFS, and CMOS contracts."""
    html = _read_html_input(html_text_or_path)
    byte_size = len(html.encode("utf-8"))
    errors: list[str] = []

    if byte_size > MAX_STUDIO_HTML_BYTES:
        errors.append(f"HTML byte_size {byte_size:,} exceeds {MAX_STUDIO_HTML_BYTES:,}-byte standalone cap")

    auditor = _StudioHtml5Auditor()
    try:
        auditor.feed(html)
        auditor.close()
    except (ValueError, AssertionError) as exc:
        errors.append(f"malformed HTML5 document: {exc}")
    errors.extend(auditor.errors)
    if auditor._cur_raw_tag is not None:
        errors.append(f"unclosed <{auditor._cur_raw_tag}> tag in silicon-studio.html")
    if not (auditor.saw_html_open and auditor.saw_html_close and auditor.saw_body_open and auditor.saw_body_close):
        errors.append("truncated or incomplete HTML5 document (missing <html>..</html> or <body>..</body>)")
    if auditor.open_tag_stack:
        errors.append(f"unclosed HTML element(s) at EOF: {auditor.open_tag_stack[:6]}")
    if auditor.close_script_count != len(auditor.scripts):
        errors.append(
            f"mismatched <script> tags: {len(auditor.scripts)} opened vs {auditor.close_script_count} closed"
        )
    req_all_dom_ids: set[str] = set(_CANONICAL_STUDIO_ALL_IDS)
    req_vis_dom_ids: set[str] = set(_CANONICAL_STUDIO_VISIBLE_IDS)
    ref_index_html_p = ROOT / "viewer" / "index.html"
    if ref_index_html_p.is_file():
        ref_aud = _StudioHtml5Auditor()
        ref_aud.feed(re.sub(r"<!--[\s\S]*?-->", "", ref_index_html_p.read_text(encoding="utf-8")))
        ref_aud.close()
        req_all_dom_ids |= ref_aud.seen_ids
        req_vis_dom_ids |= ref_aud.visible_ids
    missing_dom_ids = sorted(req_all_dom_ids - auditor.seen_ids)
    if missing_dom_ids:
        errors.append(f"missing required studio DOM control/mount id(s): {', '.join(missing_dom_ids[:8])}")
    hidden_boot_dom_ids = sorted((req_vis_dom_ids & auditor.seen_ids) - auditor.visible_ids)
    if hidden_boot_dom_ids:
        errors.append(
            f"required boot-visible studio DOM id(s) hidden or inside [hidden]/inert ancestor: {', '.join(hidden_boot_dom_ids[:8])}"
        )
    shim_scripts = [body for attrs, body in auditor.scripts if attrs.get("id") == "silicon-offline-shim"]
    if len(shim_scripts) != 1:
        errors.append("missing <script id=\"silicon-offline-shim\"> offline fetch/audio runtime")
    elif shim_scripts[0].strip() != _escape_inline_script(_OFFLINE_SHIM_JS).strip():
        errors.append("tampered or truncated <script id=\"silicon-offline-shim\"> runtime payload")
    eng_scripts = [body for attrs, body in auditor.scripts if attrs.get("data-module") == "silicon3d_engine.js"]
    if len(eng_scripts) != 1 or "Silicon3DEngine" not in eng_scripts[0]:
        errors.append("missing or truncated <script data-module=\"silicon3d_engine.js\"> 3D engine")
    elif (ROOT / "viewer" / "silicon3d_engine.js").is_file() and eng_scripts[0].strip() != _escape_inline_script(
        (ROOT / "viewer" / "silicon3d_engine.js").read_text(encoding="utf-8")
    ).strip():
        errors.append("tampered inline silicon3d_engine.js script payload")
    app_scripts = [body for attrs, body in auditor.scripts if attrs.get("data-module") == "app.js"]
    if len(app_scripts) != 1 or "fetch(" not in app_scripts[0]:
        errors.append("missing or truncated <script data-module=\"app.js\"> studio viewer runtime")
    elif (ROOT / "viewer" / "app.js").is_file() and app_scripts[0].strip() != _escape_inline_script(
        (ROOT / "viewer" / "app.js").read_text(encoding="utf-8")
    ).strip():
        errors.append("tampered inline app.js script payload")
    if len(auditor.scripts) < 4:
        errors.append(f"expected at least 4 inline <script> tags in silicon-studio.html, found {len(auditor.scripts)}")
    allowed_js_script_types = {"", "text/javascript", "application/javascript"}
    script_role_order: list[str] = []
    for idx_sc, (sc_attrs, _) in enumerate(auditor.scripts):
        sc_id = sc_attrs.get("id", "")
        sc_mod = sc_attrs.get("data-module", "")
        sc_type = (sc_attrs.get("type") or "").strip().lower()
        attr_keys = set(sc_attrs.keys())
        if sc_id and sc_mod:
            errors.append(f"inline <script> at index {idx_sc} must not combine id={sc_id!r} and data-module={sc_mod!r}")
        if sc_id == "silicon-offline-vfs":
            if sc_type != "application/json":
                errors.append(f"#silicon-offline-vfs must have type='application/json', got {sc_type!r}")
            if not attr_keys.issubset({"id", "type"}):
                errors.append(f"#silicon-offline-vfs has disallowed attributes: {sorted(attr_keys - {'id', 'type'})}")
            script_role_order.append("vfs")
        elif sc_id == "silicon-offline-shim":
            if sc_type not in allowed_js_script_types:
                errors.append(f"#silicon-offline-shim has inert or disallowed type={sc_type!r}")
            if not attr_keys.issubset({"id", "type"}):
                errors.append(f"#silicon-offline-shim has disallowed attributes: {sorted(attr_keys - {'id', 'type'})}")
            script_role_order.append("id:silicon-offline-shim")
        elif sc_mod:
            if sc_type not in allowed_js_script_types:
                errors.append(f"inline executable <script data-module={sc_mod!r}> has inert or disallowed type={sc_type!r}")
            if not attr_keys.issubset({"data-module", "type"}):
                errors.append(
                    f"inline executable <script data-module={sc_mod!r}> has disallowed attributes: {sorted(attr_keys - {'data-module', 'type'})}"
                )
            script_role_order.append(f"mod:{sc_mod}")
        else:
            errors.append(f"unexpected unattributed inline <script> tag at index {idx_sc}")
    if len(set(script_role_order)) != len(script_role_order):
        errors.append(f"duplicate studio <script> roles detected: {script_role_order}")
    req_roles = ("vfs", "id:silicon-offline-shim", "mod:silicon3d_engine.js", "mod:app.js")
    for req_r in req_roles:
        if req_r not in script_role_order:
            errors.append(f"missing required studio boot script role {req_r}")
    if all(req_r in script_role_order for req_r in req_roles):
        role_indices = [script_role_order.index(req_r) for req_r in req_roles]
        if role_indices != sorted(role_indices) or script_role_order[-1] != "mod:app.js":
            errors.append(f"out-of-order studio boot scripts: {script_role_order}")
    if "<!--" in html:
        errors.append("raw HTML comment opener '<!--' is forbidden in compiled silicon-studio.html")

    for s_attrs, s_body in auditor.scripts:
        if "<!--" in s_body or "-->" in s_body or re.search(r"<\s*/?\s*script\b", s_body, flags=re.I):
            errors.append("unescaped HTML comment or <script> marker inside inline <script> body")
            break

    # 1. Strict active <head> Content-Security-Policy meta tag
    if len(auditor.active_head_csps) == 0:
        errors.append("missing active <head> Content-Security-Policy <meta> tag")
    elif len(auditor.active_head_csps) > 1:
        errors.append("duplicate Content-Security-Policy <meta> tags")
    else:
        csp_val = auditor.active_head_csps[0]
        csp_dirs: dict[str, list[str]] = {}
        for d_part in csp_val.split(";"):
            toks = d_part.strip().split()
            if toks:
                dk = toks[0].lower()
                if dk in csp_dirs:
                    errors.append(f"duplicate CSP directive {dk!r}")
                csp_dirs[dk] = toks[1:]
        if csp_dirs.get("default-src") != ["'none'"]:
            errors.append("CSP meta tag missing default-src 'none'")
        if csp_dirs.get("connect-src") != ["'none'"]:
            errors.append("CSP meta tag missing connect-src 'none'")
        for req_dir in ("object-src", "base-uri", "form-action"):
            if csp_dirs.get(req_dir) != ["'none'"]:
                errors.append(f"CSP meta tag missing {req_dir} 'none'")
        if csp_dirs.get("script-src") != ["'unsafe-inline'"]:
            errors.append("CSP meta tag must enable inline studio runtime via script-src 'unsafe-inline'")
        if csp_dirs.get("style-src") != ["'unsafe-inline'"]:
            errors.append("CSP meta tag must enable inline studio styles via style-src 'unsafe-inline'")
        allowed_studio_csp: dict[str, set[str]] = {
            "default-src": {"'none'"},
            "connect-src": {"'none'"},
            "object-src": {"'none'"},
            "base-uri": {"'none'"},
            "form-action": {"'none'"},
            "script-src": {"'unsafe-inline'"},
            "style-src": {"'unsafe-inline'"},
            "img-src": {"data:", "blob:"},
            "media-src": {"data:", "blob:"},
            "font-src": {"'none'", "data:"},
            "worker-src": {"'none'"},
            "child-src": {"'none'"},
            "frame-src": {"'none'"},
        }
        for d_nm_c, d_tks_c in csp_dirs.items():
            if d_nm_c not in allowed_studio_csp or not set(d_tks_c).issubset(allowed_studio_csp[d_nm_c]):
                errors.append(f"disallowed CSP directive or token on {d_nm_c!r}: {d_tks_c!r}")
        for media_dir in ("img-src", "media-src"):
            if "data:" not in csp_dirs.get(media_dir, []) or "blob:" not in csp_dirs.get(media_dir, []):
                errors.append(f"CSP meta tag {media_dir} must permit data: and blob: offline assets")
        if re.search(r"https?:|wss?:|\*", csp_val, flags=re.I):
            errors.append("CSP meta tag permits external http(s)/ws(s)/wildcard origins")

    # 2. Warm light theme (#FAF8F4 & color-scheme: light); zero dark CSS / inline style / JS overrides
    style_blocks = [_clean_studio_css(sb) for sb in auditor.style_bodies]
    inline_blocks = [_clean_studio_css(sv) for _, sv in auditor.inline_styles]
    active_css = "\n".join(style_blocks)
    all_css = "\n".join([*style_blocks, *inline_blocks])
    low_css = active_css.lower()
    low_all_css = all_css.lower()

    if len(auditor.style_bodies) != 1:
        errors.append(f"expected exactly 1 canonical inline <style> sheet, found {len(auditor.style_bodies)}")

    bg_vals = [m_b.group(1).strip().lower() for m_b in re.finditer(r"--bg\s*:\s*([^;{}]+)", low_all_css)]
    if not bg_vals or any(v != "#faf8f4" for v in bg_vals):
        errors.append("missing or overridden warm light-theme --bg: #FAF8F4 background token")

    if len(auditor.active_color_scheme_metas) != 1 or not re.search(r"color-scheme\s*:\s*light\b", low_css):
        errors.append("missing active <head> color-scheme: light declaration")

    if (
        re.search(r"color-scheme\s*:[^;{}]*\bdark\b", low_all_css)
        or re.search(r"prefers-color-scheme\s*:\s*dark\b", low_all_css)
        or re.search(r"(?<![A-Za-z-])(?:backdrop-)?filter\s*:[^;{}]*\b(?:invert|brightness)\s*\(", low_all_css)
        or re.search(r"mix-blend-mode\s*:\s*(?:difference|exclusion)\b", low_all_css)
        or "#0e1116" in html.lower()
    ):
        errors.append("forbidden dark-theme CSS declaration detected")

    # Reject any dark background/background-color rule on html/body/:root/*/page containers or inline styles
    canonical_css_vars = {
        "--bg": "#faf8f4",
        "--card": "#ffffff",
        "--well": "#f4f0e8",
        "--well-2": "#ece6d9",
        "--scope-bg": "#fdfcf9",
        "--scope-grid": "#eae3d2",
        "--scope-major": "#d5ccb8",
        "--ink": "#1a1917",
        "--ink-2": "#57534e",
        "--ink-3": "#6b655e",
        "--border": "#ddd6c7",
        "--border-strong": "#c8bfa8",
        "--amber": "#b45309",
        "--amber-soft": "#fef7ec",
        "--cobalt": "#1d4ed8",
        "--cobalt-soft": "#eff4ff",
        "--vermilion": "#c2410c",
        "--vermilion-soft": "#fff3ed",
        "--emerald": "#15803d",
        "--emerald-soft": "#ecfdf3",
        "--crimson": "#b91c1c",
        "--crimson-soft": "#fef2f2",
    }
    for surf_var, exp_surf in (
        ("--bg", "#faf8f4"),
        ("--card", "#ffffff"),
        ("--well", "#f4f0e8"),
        ("--well-2", "#ece6d9"),
        ("--scope-bg", "#fdfcf9"),
    ):
        sv_vals = [m_sv.group(1).strip().lower() for m_sv in re.finditer(rf"{re.escape(surf_var)}(?![A-Za-z0-9_-])\s*:\s*([^;{{}}]+)", low_all_css)]
        if any(v != exp_surf for v in sv_vals):
            errors.append(f"forbidden dark or overridden light-theme surface token {surf_var}")

    css_var_defs: dict[str, list[str]] = {}
    for css_src_v in (low_all_css, *(ib.lower() for ib in inline_blocks)):
        for m_cv in re.finditer(r"(--[a-z0-9_-]+)\s*:\s*([^;{}]+)", css_src_v):
            v_nm_c = m_cv.group(1).strip()
            v_vl_c = re.sub(r"\s*!important\s*$", "", m_cv.group(2).strip()).strip()
            css_var_defs.setdefault(v_nm_c, []).append(v_vl_c)
            if v_nm_c in canonical_css_vars and v_vl_c != canonical_css_vars[v_nm_c]:
                errors.append(f"overridden canonical light-theme CSS token {v_nm_c}")

    def _bg_val_is_dark_or_unknown_var(val_s: str, *, allow_ink_var: bool = False) -> bool:
        if _is_dark_studio_color(val_s) or "gradient(" in val_s:
            return not (allow_ink_var and val_s in ("var(--ink)", "#302e2a"))
        var_matches = list(re.finditer(r"var\(\s*(--[a-z0-9_-]+)\s*(?:,\s*([^)]+))?\)", val_s))
        if "var(" in val_s and len(var_matches) != val_s.count("var("):
            return True
        for m_vr in var_matches:
            vn = m_vr.group(1).strip()
            fb = (m_vr.group(2) or "").strip()
            if vn == "--ink" and allow_ink_var:
                continue
            if vn not in canonical_css_vars or vn in ("--ink", "--ink-2", "--ink-3"):
                return True
            for defined_v in css_var_defs.get(vn, (canonical_css_vars[vn],)):
                if _is_dark_studio_color(defined_v) or "gradient(" in defined_v:
                    return True
            if fb and (_is_dark_studio_color(fb) or "gradient(" in fb):
                return True
        return False

    allowed_page_bgs = {"var(--bg)", "#faf8f4"}
    allowed_ink_btn_sels = {
        ".btn-primary",
        ".btn-primary:hover:not(:disabled)",
        ".ota-btn-stack .btn-primary",
        ".seg-btn.on",
        ".seg-btn.on:hover:not(:disabled)",
        ".btn-primary-link",
        "#btndieracemode.on",
    }
    page_bg_seen: list[str] = []
    saw_dark_bg = False
    flat_css_for_rules = re.sub(r"@[^{;]+\{", " ", low_all_css)
    for m_rule in re.finditer(r"([^{}@}]+)\{([^{}]*)\}", flat_css_for_rules):
        sels = [re.sub(r"\s+", " ", s.strip()) for s in m_rule.group(1).split(",") if s.strip()]
        if not sels:
            continue
        hits_page = any(
            re.search(
                r"(?:^|[\s>+~,(])(?:html|body|:root|\*|:defined|:scope)(?=$|[\s>+~,).\[:#])|^(?::not\([^)]*\)|\[\s*[A-Za-z_-]+[^]]*\])+$",
                s,
            )
            for s in sels
        )
        hits_container = any(
            re.search(
                r"(?:^|[\s>+~,(]|main|div|section|header)\.(?:bench-shell|panel|inst-header|predict-box|reveal-zone)\b"
                r"|(?:^|[\s>+~,(])(?:main|header|section|div|article|nav|aside|footer)(?=$|[\s>+~,).\[:#])",
                s,
            )
            for s in sels
        )
        is_allowed_ink_btn = all(s in allowed_ink_btn_sels for s in sels)
        allowed_hide_sels = {
            "[hidden]",
            '.file-upload-btn input[type="file"]',
            ".file-upload-btn input[type='file']",
            ".file-upload-btn input[type=file]",
            ".live-status:empty",
        }
        has_disallowed_hide_sel = any(s not in allowed_hide_sels for s in sels)
        if has_disallowed_hide_sel and re.search(
            r"(?:^|[;{])\s*(?:display\s*:\s*none|visibility\s*:\s*(?:hidden|collapse)|opacity\s*:\s*0(?:\.0+)?(?![.0-9])|content-visibility\s*:\s*hidden)\b",
            m_rule.group(2),
        ):
            errors.append("CSS rule hides primary studio shell, panel, or required oscilloscope/challenge mount")
        for m_bi in re.finditer(r"(?<![A-Za-z-])background-image\s*:\s*([^;{}]+)", m_rule.group(2)):
            bi_clean = re.sub(r"\s*!important\s*$", "", m_bi.group(1).strip()).strip()
            if (hits_page or hits_container) and bi_clean != "none":
                saw_dark_bg = True
            elif _bg_val_is_dark_or_unknown_var(bi_clean):
                saw_dark_bg = True
        for m_bp in re.finditer(r"(?<![A-Za-z-])background(?:-color)?\s*:\s*([^;{}]+)", m_rule.group(2)):
            val_clean = re.sub(r"\s*!important\s*$", "", m_bp.group(1).strip()).strip()
            if _bg_val_is_dark_or_unknown_var(
                val_clean, allow_ink_var=(is_allowed_ink_btn and not hits_page and not hits_container)
            ):
                saw_dark_bg = True
            if hits_page:
                page_bg_seen.append(val_clean)
    for _, inl_css in zip(auditor.inline_styles, inline_blocks):
        low_inl = inl_css.lower()
        for m_ibp in re.finditer(r"(?<![A-Za-z-])background(?:-(?:color|image))?\s*:\s*([^;{}]+)", low_inl):
            ib_val = re.sub(r"\s*!important\s*$", "", m_ibp.group(1).strip()).strip()
            if _bg_val_is_dark_or_unknown_var(ib_val) or (
                "background-image" in m_ibp.group(0) and ib_val != "none"
            ):
                saw_dark_bg = True
    if saw_dark_bg or not page_bg_seen or any(v not in allowed_page_bgs for v in page_bg_seen):
        errors.append("forbidden dark or non-#FAF8F4 page background override detected")

    css_for_urls = re.sub(r"[\t\n\r]+", "", all_css)
    if re.search(
        r"@import\b|image-set\s*\(|url\(\s*[\"']?\s*(?!(?:data:|#))[^)\s\"']+",
        css_for_urls,
        flags=re.I,
    ):
        errors.append("external CSS @import or url(...) resource detected")

    # 3. Zero external URLs & zero local machine home/volume paths (including HTML entities & JS \uXXXX/\xXX escapes)
    def _decode_js_hex_escapes(src_txt: str) -> str:
        s1 = re.sub(
            r"\\u\{([0-9a-fA-F]{1,6})\}",
            lambda m_u: chr(int(m_u.group(1), 16)) if int(m_u.group(1), 16) <= 0x10FFFF else m_u.group(0),
            src_txt,
        )
        s2 = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m_u4: chr(int(m_u4.group(1), 16)), s1)
        return re.sub(r"\\x([0-9a-fA-F]{2})", lambda m_x2: chr(int(m_x2.group(1), 16)), s2)

    html_unescaped = html_mod.unescape(html)
    html_js_decoded = _decode_js_hex_escapes(html_unescaped)
    for url_hit in re.findall(r"(?:https?|wss?|file)://[^\s\"'<>)\]`]+", html + "\n" + html_js_decoded, flags=re.I):
        low = url_hit.lower()
        if low.startswith("http://www.w3.org/2000/svg") or low.startswith("http://127.0.0.1"):
            continue
        errors.append(f"external URL reference detected: {url_hit}")

    raw_host_hits = sorted(
        set(_STUDIO_HOST_PATH_RE.findall(html))
        | set(_STUDIO_HOST_PATH_RE.findall(html_unescaped))
        | set(_STUDIO_HOST_PATH_RE.findall(html_js_decoded))
        | set(_STUDIO_TEXT_TILDE_PATH_RE.findall(html))
        | set(_STUDIO_TEXT_TILDE_PATH_RE.findall(html_unescaped))
        | set(_STUDIO_TEXT_TILDE_PATH_RE.findall(html_js_decoded))
    )
    if raw_host_hits:
        errors.append(f"host filesystem path leaked in HTML: {', '.join(raw_host_hits[:4])}")

    excluded_doc_hits = sorted(
        set(_STUDIO_EXCLUDED_M1_DOC_RE.findall(html))
        | set(_STUDIO_EXCLUDED_M1_DOC_RE.findall(html_unescaped))
        | set(_STUDIO_EXCLUDED_M1_DOC_RE.findall(html_js_decoded))
    )
    if excluded_doc_hits:
        errors.append(f"excluded legacy M1 document link leaked in HTML: {', '.join(excluded_doc_hits[:4])}")

    # 4. Forbidden off-domain leakage check across raw, entity-unescaped & JS-decoded HTML
    bad_html_words = sorted(
        {m.group(0).lower() for m in _FORBIDDEN_WORD_RE.finditer(html)}
        | {m.group(0).lower() for m in _FORBIDDEN_WORD_RE.finditer(html_unescaped)}
        | {m.group(0).lower() for m in _FORBIDDEN_WORD_RE.finditer(html_js_decoded)}
    )
    if bad_html_words:
        errors.append(f"forbidden off-domain words in HTML: {', '.join(bad_html_words)}")

    # 5. #silicon-offline-vfs JSON payload, SHA-256 integrity, 4 CMOS dies + gate_dag, scenarios, binary GDSII
    embedded_asset_count = 0
    dies_embedded: list[str] = []

    vfs_scripts = [
        body
        for attrs, body in auditor.scripts
        if attrs.get("id") == "silicon-offline-vfs" and attrs.get("type", "").strip().lower() == "application/json"
    ]
    if len(vfs_scripts) != 1:
        errors.append("missing <script id=\"silicon-offline-vfs\" type=\"application/json\"> block")
        return {
            "passed": False,
            "errors": errors,
            "byte_size": byte_size,
            "embedded_asset_count": 0,
            "dies_embedded": [],
        }

    raw_vfs = vfs_scripts[0]
    for bad_token in ("NaN", "Infinity", "undefined"):
        if bad_token in raw_vfs:
            errors.append(f"non-finite token {bad_token!r} found in #silicon-offline-vfs payload")

    try:
        vfs_obj = json.loads(
            raw_vfs,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        errors.append(f"#silicon-offline-vfs JSON parse failure: {exc}")
        return {
            "passed": False,
            "errors": errors,
            "byte_size": byte_size,
            "embedded_asset_count": 0,
            "dies_embedded": [],
        }

    files_map = vfs_obj.get("files") if isinstance(vfs_obj, Mapping) else None
    if not isinstance(files_map, Mapping) or not files_map:
        errors.append("#silicon-offline-vfs missing non-empty 'files' map")
        return {
            "passed": False,
            "errors": errors,
            "byte_size": byte_size,
            "embedded_asset_count": 0,
            "dies_embedded": [],
        }

    # Audit decoded top-level #silicon-offline-vfs envelope metadata & VFS keys (catches JSON \u002f host-path escapes)
    vfs_envelope_meta = {
        "__top__": {k: v for k, v in vfs_obj.items() if k != "files"},
        "__paths__": [str(k) for k in files_map.keys()],
        "__entries__": [
            {ek: ev for ek, ev in ent.items() if ek != "data"}
            for ent in files_map.values()
            if isinstance(ent, Mapping)
        ],
    }
    vfs_env_txt = html_mod.unescape(json.dumps(vfs_envelope_meta, ensure_ascii=False, allow_nan=False))
    env_host_hits = sorted(
        set(_STUDIO_HOST_PATH_RE.findall(vfs_env_txt)) | set(_STUDIO_TEXT_TILDE_PATH_RE.findall(vfs_env_txt))
    )
    if env_host_hits:
        errors.append(f"host filesystem path leaked in #silicon-offline-vfs envelope: {', '.join(env_host_hits[:4])}")
    env_excl_docs = sorted(set(_STUDIO_EXCLUDED_M1_DOC_RE.findall(vfs_env_txt)))
    if env_excl_docs:
        errors.append(f"excluded legacy M1 document link leaked in #silicon-offline-vfs envelope: {', '.join(env_excl_docs[:4])}")
    env_bad_words = sorted({m.group(0).lower() for m in _FORBIDDEN_WORD_RE.finditer(vfs_env_txt)})
    if env_bad_words:
        errors.append(f"forbidden words in #silicon-offline-vfs envelope: {', '.join(env_bad_words)}")
    for env_url in re.findall(r"(?:https?|wss?|file)://[^\s\"'<>)\]`]+", vfs_env_txt, flags=re.I):
        low_eu = env_url.lower()
        if not (low_eu.startswith("http://www.w3.org/2000/svg") or low_eu.startswith("http://127.0.0.1")):
            errors.append(f"external URL leaked in #silicon-offline-vfs envelope: {env_url}")

    embedded_asset_count = len(files_map)
    decoded_files: dict[str, bytes] = {}
    for vpath, entry in files_map.items():
        if not isinstance(vpath, str) or not isinstance(entry, Mapping):
            errors.append(f"invalid VFS entry structure for {vpath!r}")
            continue
        try:
            raw_bytes = _decode_vfs_entry(entry)
        except (ValueError, zlib.error, binascii.Error) as exc:
            errors.append(f"failed decoding VFS entry {vpath}: {exc}")
            continue
        if len(raw_bytes) != entry.get("size"):
            errors.append(f"VFS size mismatch on {vpath}: expected {entry.get('size')}, got {len(raw_bytes)}")
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != entry.get("sha256"):
            errors.append(f"VFS SHA-256 mismatch on {vpath}")
        decoded_files[vpath] = raw_bytes

        dec_u8 = raw_bytes.decode("utf-8", errors="replace")
        dec_l1 = raw_bytes.decode("latin1")
        bin_host_hits = sorted(
            set(_STUDIO_HOST_PATH_RE.findall(dec_u8))
            | set(_STUDIO_HOST_PATH_RE.findall(dec_l1))
            | set(_STUDIO_BIN_TILDE_PATH_RE.findall(dec_u8))
            | set(_STUDIO_BIN_TILDE_PATH_RE.findall(dec_l1))
        )
        if bin_host_hits:
            errors.append(f"host filesystem path leaked in VFS asset {vpath}: {', '.join(bin_host_hits[:4])}")
        bin_excl_docs = sorted(
            set(_STUDIO_EXCLUDED_M1_DOC_RE.findall(dec_u8)) | set(_STUDIO_EXCLUDED_M1_DOC_RE.findall(dec_l1))
        )
        if bin_excl_docs:
            errors.append(f"excluded legacy M1 document link leaked in VFS asset {vpath}: {', '.join(bin_excl_docs[:4])}")

        if vpath.endswith((".json", ".sv", ".v", ".ino", ".yaml", ".txt", ".lib")):
            try:
                txt = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                errors.append(f"non-UTF8 text asset in VFS {vpath}: {exc}")
                continue
            bad_vfs_words = sorted({m.group(0).lower() for m in _FORBIDDEN_WORD_RE.finditer(txt)})
            if bad_vfs_words:
                errors.append(f"forbidden words in VFS asset {vpath}: {', '.join(bad_vfs_words)}")
            txt_tilde_hits = sorted(set(_STUDIO_TEXT_TILDE_PATH_RE.findall(txt)))
            if txt_tilde_hits:
                errors.append(f"host tilde path leaked in VFS asset {vpath}: {', '.join(txt_tilde_hits[:4])}")
            txt_excl_docs = sorted(set(_STUDIO_EXCLUDED_M1_DOC_RE.findall(txt)))
            if txt_excl_docs:
                errors.append(f"excluded legacy M1 document link leaked in VFS asset {vpath}: {', '.join(txt_excl_docs[:4])}")
            if vpath.endswith(".json"):
                try:
                    parsed_vfs_json = json.loads(
                        txt,
                        parse_constant=_reject_json_constant,
                        object_pairs_hook=_reject_duplicate_json_keys,
                    )
                    unesc_json_str = json.dumps(parsed_vfs_json, ensure_ascii=False, allow_nan=False)
                    json_host_hits = sorted(
                        set(_STUDIO_HOST_PATH_RE.findall(unesc_json_str))
                        | set(_STUDIO_TEXT_TILDE_PATH_RE.findall(unesc_json_str))
                    )
                    if json_host_hits and not bin_host_hits:
                        errors.append(
                            f"host filesystem path leaked in decoded JSON VFS asset {vpath}: {', '.join(json_host_hits[:4])}"
                        )
                    json_excl_docs = sorted(set(_STUDIO_EXCLUDED_M1_DOC_RE.findall(unesc_json_str)))
                    if json_excl_docs and not txt_excl_docs:
                        errors.append(
                            f"excluded legacy M1 document link leaked in decoded JSON VFS asset {vpath}: {', '.join(json_excl_docs[:4])}"
                        )
                except (json.JSONDecodeError, ValueError) as exc:
                    errors.append(f"invalid JSON inside VFS asset {vpath}: {exc}")

    # Verify M2 & M3 embedded manifests seal every embedded file
    for prefix, manifest_vpath, pointer_vpath in (
        ("/data_m2/", "/data_m2/manifest.json", "/data_m2/latest_m2.txt"),
        ("/data_m3/", "/data_m3/manifest.json", "/data_m3/latest_m3.txt"),
    ):
        if manifest_vpath not in decoded_files:
            errors.append(f"missing {manifest_vpath} in offline VFS")
            continue
        m_map = json.loads(
            decoded_files[manifest_vpath].decode("utf-8"),
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
        for rel_k, exp_sha in m_map.items():
            full_vp = prefix + rel_k
            if full_vp not in decoded_files:
                errors.append(f"{manifest_vpath} references unembedded file {full_vp}")
            elif hashlib.sha256(decoded_files[full_vp]).hexdigest() != exp_sha:
                errors.append(f"{manifest_vpath} digest mismatch on {full_vp}")
        for vp in decoded_files:
            if vp.startswith(prefix) and vp not in (manifest_vpath, pointer_vpath):
                rel_k = vp[len(prefix) :]
                if rel_k not in m_map:
                    errors.append(f"embedded VFS asset {vp} missing from {manifest_vpath}")

    # Pin every required M2 & M3 boot, RTL, CMOS library, model, and firmware VFS asset
    required_vfs_paths = (
        "/data_m2/latest_m2.txt",
        "/data_m2/manifest.json",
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
        "/data_m3/latest_m3.txt",
        "/data_m3/manifest.json",
        "/data_m3/summary_m3.json",
        "/data_m3/ir/ir_logicnet_model.json",
        "/data_m3/ir/scenarios/samsung_vol_down_sunlight_drift.json",
        "/data_m3/rtl_m3/ir_classical_core.sv",
        "/data_m3/rtl_m3/ir_logicnet_core.sv",
        "/data_m3/rtl_m3/ir_cloner_top.sv",
        "/data_m3/rtl_m3/ir_tick_capture.sv",
        "/data_m3/firmware/crunchlabs_ir_bench.ino",
        "/data_m3/asic/cmos130.lib",
        "/data_m3/asic/cmos130_cells.sv",
        "/data_m3/asic/tiny_tapeout/tt_um_silicon_ai.v",
        "/data_m3/asic/tiny_tapeout/info.yaml",
        "/data_m3/asic/tiny_tapeout/logicnet_core.sv",
    )
    for req_vp in required_vfs_paths:
        if req_vp not in decoded_files:
            errors.append(f"missing required offline VFS asset {req_vp}")

    if "/data_m2/summary.json" in decoded_files:
        try:
            m2_sum_obj = json.loads(
                decoded_files["/data_m2/summary.json"].decode("utf-8"),
                parse_constant=_reject_json_constant,
                object_pairs_hook=_reject_duplicate_json_keys,
            )
            if isinstance(m2_sum_obj, Mapping):
                for sc_ent in m2_sum_obj.get("scenarios", ()):
                    sc_id = sc_ent.get("id") if isinstance(sc_ent, Mapping) else sc_ent
                    if isinstance(sc_id, str) and sc_id:
                        sc_vp = f"/data_m2/scenarios/{sc_id}.json"
                        if sc_vp not in decoded_files:
                            errors.append(f"/data_m2/summary.json references missing scenario {sc_vp}")
                for ota_p in m2_sum_obj.get("ota_presets", ()):
                    if isinstance(ota_p, Mapping) and isinstance(ota_p.get("wav_file"), str):
                        wav_vp = "/data_m2/" + ota_p["wav_file"].lstrip("/")
                        if wav_vp not in decoded_files:
                            errors.append(f"/data_m2/summary.json references missing WAV preset {wav_vp}")
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f"invalid /data_m2/summary.json payload: {exc}")

    if "/data_m3/summary_m3.json" in decoded_files:
        try:
            m3_sum_obj = json.loads(
                decoded_files["/data_m3/summary_m3.json"].decode("utf-8"),
                parse_constant=_reject_json_constant,
            )
            if isinstance(m3_sum_obj, Mapping):
                ir_cl_obj = m3_sum_obj.get("ir_cloner")
                if isinstance(ir_cl_obj, Mapping):
                    for ir_sc in ir_cl_obj.get("scenarios", ()):
                        ir_id = ir_sc.get("id") if isinstance(ir_sc, Mapping) else ir_sc
                        if isinstance(ir_id, str) and ir_id:
                            if (
                                f"/data_m3/ir/scenarios/{ir_id}.json" not in decoded_files
                                and f"/data_m3/ir_scenarios/{ir_id}.json" not in decoded_files
                            ):
                                errors.append(f"/data_m3/summary_m3.json references missing IR scenario {ir_id}")
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f"invalid /data_m3/summary_m3.json payload: {exc}")

    # Check all 4 CMOS 3D dies + gate_dag schemas + synthesized CMOS gate netlists
    parsed_die_views: dict[str, Mapping[str, Any]] = {}
    for die_id in REQUIRED_DIES:
        die_gv_vp = f"/data_m3/asic/dies/{die_id}.cmos_gates.v"
        if die_gv_vp not in decoded_files:
            errors.append(f"missing required CMOS gate netlist {die_gv_vp}")
        die_vp = f"/data_m3/asic/dies/{die_id}_view.json"
        if die_vp not in decoded_files:
            errors.append(f"missing required 3D CMOS die view {die_vp}")
            continue
        die_obj = json.loads(decoded_files[die_vp].decode("utf-8"), parse_constant=_reject_json_constant)
        dies_embedded.append(die_id)
        if isinstance(die_obj, Mapping):
            parsed_die_views[die_id] = die_obj
        _validate_gate_dag(die_id, die_obj.get("gate_dag"), errors, die_obj=die_obj if isinstance(die_obj, Mapping) else None)

    # Check all 10 M2 RF scenarios & all 8 M3 IR scenarios
    m2_rf_scenarios = [k for k in decoded_files if k.startswith("/data_m2/scenarios/") and k.endswith(".json")]
    if len(m2_rf_scenarios) < 10:
        errors.append(f"expected >= 10 M2 RF scenarios in VFS, found {len(m2_rf_scenarios)}")

    m3_ir_scenarios = [
        k
        for k in decoded_files
        if (k.startswith("/data_m3/ir/scenarios/") or k.startswith("/data_m3/ir_scenarios/")) and k.endswith(".json")
    ]
    if len(m3_ir_scenarios) < 8:
        errors.append(f"expected >= 8 M3 IR cloner scenarios in VFS, found {len(m3_ir_scenarios)}")

    # Check binary .gds wafers & valid GDSII HEADER (00 06 00 02) + ENDLIB (00 04 04 00) + 5-layer 3D LVS
    import asic
    from silicon_foundry.foundry import _verify_and_extract_gdsii_decomposed, _verify_wafer_gds_matches_view_die

    gds_vpaths = [k for k in decoded_files if k.startswith("/data_m3/asic/dies/") and k.endswith(".gds")]
    for req_gds_die in REQUIRED_GDS_DIES:
        req_gds_vp = f"/data_m3/asic/dies/{req_gds_die}.gds"
        if req_gds_vp not in decoded_files:
            errors.append(f"missing required binary GDSII wafer {req_gds_vp}")
        req_gv_vp = f"/data_m3/asic/dies/{req_gds_die}.cmos_gates.v"
        if req_gv_vp not in decoded_files:
            errors.append(f"missing required structural CMOS gate netlist {req_gv_vp}")
    for gds_vp in sorted(gds_vpaths):
        gds_bytes = decoded_files[gds_vp]
        # GDSII binary stream starts with 6-byte HEADER record: length 0x0006 + record/type 0x0002
        if len(gds_bytes) < 16 or gds_bytes[0:4] != b"\x00\x06\x00\x02":
            errors.append(f"binary GDSII wafer {gds_vp} missing valid GDSII HEADER record (00 06 00 02)")
        elif gds_bytes[-4:] != b"\x00\x04\x04\x00":
            errors.append(f"binary GDSII wafer {gds_vp} missing valid GDSII ENDLIB trailer (00 04 04 00)")
        else:
            gds_host_hits = sorted(set(_STUDIO_HOST_PATH_RE.findall(gds_bytes.decode("latin1"))))
            if gds_host_hits:
                errors.append(f"host filesystem path leaked in binary GDSII wafer {gds_vp}: {', '.join(gds_host_hits[:4])}")
            die_stem = Path(gds_vp).stem
            if die_stem in parsed_die_views:
                try:
                    _, canon_gds = _verify_and_extract_gdsii_decomposed(gds_bytes)
                    gds_parsed = asic.parse_gdsii_structures(canon_gds)
                    die_gv_key = f"/data_m3/asic/dies/{die_stem}.cmos_gates.v"
                    gv_txt_for_lvs = (
                        decoded_files[die_gv_key].decode("utf-8", errors="replace")
                        if die_gv_key in decoded_files
                        else None
                    )
                    _verify_wafer_gds_matches_view_die(
                        gds_parsed,
                        parsed_die_views[die_stem],
                        gate_verilog_text=gv_txt_for_lvs,
                    )
                except (ValueError, TypeError, KeyError, AttributeError, RecursionError, binascii.Error, struct.error) as exc:
                    errors.append(f"binary GDSII wafer {gds_vp} failed 3D DRC/LVS verification: {exc}")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "byte_size": byte_size,
        "embedded_asset_count": embedded_asset_count,
        "dies_embedded": dies_embedded,
    }


def export_silicon_studio(
    out_path: str | Path = DEFAULT_OUT_PATH,
    *,
    include_all_scenarios: bool = False,
    build_dir: Path | None = None,
    viewer_dir: Path | None = None,
) -> dict[str, Any]:
    """Compile, self-verify, and write the single-file offline 3D Silicon & Wave Studio HTML."""
    rendered_html = compile_silicon_studio_html(
        build_dir=build_dir,
        viewer_dir=viewer_dir,
        include_all_scenarios=include_all_scenarios,
    )
    verdict = verify_silicon_studio_html(rendered_html)
    if not verdict["passed"]:
        raise ValueError(
            "Compiled silicon-studio.html failed contract verification:\n  - "
            + "\n  - ".join(verdict["errors"])
        )

    dest = Path(out_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    html_bytes = rendered_html.encode("utf-8")
    dest.write_bytes(html_bytes)
    return {
        "out_path": str(dest),
        "sha256": hashlib.sha256(html_bytes).hexdigest(),
        **verdict,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Compile or verify the single-file offline 3D Silicon & Wave Studio HTML."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output path for compiled studio HTML (or target file when --verify is passed).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify an existing silicon-studio.html file instead of compiling.",
    )
    parser.add_argument(
        "--include-all-scenarios",
        action="store_true",
        help="Include additional optional synthesis stat JSON artifacts alongside all 18 RF+IR scenarios.",
    )
    args = parser.parse_args(argv)

    if args.verify:
        target = args.out.resolve()
        if not target.is_file():
            raise ValueError(f"Cannot --verify missing HTML file: {target}")
        verdict = verify_silicon_studio_html(target)
        if not verdict["passed"]:
            raise ValueError(
                f"Verification failed for {target}:\n  - " + "\n  - ".join(verdict["errors"])
            )
        print(
            f"VERIFIED {target} ({verdict['byte_size']:,} bytes, "
            f"{verdict['embedded_asset_count']} offline VFS assets, "
            f"dies={','.join(verdict['dies_embedded'])})",
            flush=True,
        )
        return verdict

    result = export_silicon_studio(
        args.out,
        include_all_scenarios=bool(args.include_all_scenarios),
    )
    print(
        f"EXPORTED {result['out_path']} ({result['byte_size']:,} bytes, "
        f"{result['embedded_asset_count']} offline VFS assets, "
        f"sha256={result['sha256'][:16]}…)",
        flush=True,
    )
    return result


if __name__ == "__main__":
    main()
