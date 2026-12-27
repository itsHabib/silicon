"""Unit & Node Runtime Verification Suite for Standalone Offline 3D Silicon Studio (`export_studio.py`)."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
import zlib

from compiler import scan_escape_hatches
import export_studio

ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = ROOT / "build"
VIEWER_DIR = ROOT / "viewer"


class TestExportSiliconStudio(unittest.TestCase):
    studio_html_path: Path
    studio_html_text: str
    export_result: dict
    tmp_ctx: tempfile.TemporaryDirectory[str]

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_ctx = tempfile.TemporaryDirectory(dir="/tmp")
        cls.studio_html_path = Path(cls.tmp_ctx.name) / "silicon-studio.html"
        cls.export_result = export_studio.export_silicon_studio(cls.studio_html_path)
        cls.studio_html_text = cls.studio_html_path.read_text(encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp_ctx.cleanup()

    def test_01_compile_and_verify_standalone_studio_html_and_cli(self) -> None:
        res = self.export_result
        self.assertTrue(res["passed"], res["errors"])
        self.assertEqual(res["errors"], [])
        self.assertLess(res["byte_size"], export_studio.MAX_STUDIO_HTML_BYTES)
        self.assertGreaterEqual(res["embedded_asset_count"], 55)
        self.assertEqual(
            set(res["dies_embedded"]),
            {"logicnet_core", "ir_pulse_ai_core", "tt_um_silicon_ai", "gbdt_core"},
        )

        # Verify both by Path and by raw HTML string
        by_path = export_studio.verify_silicon_studio_html(self.studio_html_path)
        self.assertTrue(by_path["passed"], by_path["errors"])
        by_str = export_studio.verify_silicon_studio_html(self.studio_html_text)
        self.assertTrue(by_str["passed"], by_str["errors"])

        # Verify CLI export & CLI --verify modes end-to-end
        with tempfile.TemporaryDirectory(dir="/tmp") as cli_tmp:
            cli_out = Path(cli_tmp) / "cli-studio.html"
            env = {**os.environ, "TMPDIR": "/tmp"}
            proc_exp = subprocess.run(
                ["python3", str(ROOT / "export_studio.py"), "--out", str(cli_out)],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("EXPORTED", proc_exp.stdout)
            self.assertTrue(cli_out.is_file())

            proc_ver = subprocess.run(
                ["python3", str(ROOT / "export_studio.py"), "--verify", "--out", str(cli_out)],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("VERIFIED", proc_ver.stdout)

    def test_02_fail_closed_sha256_verification_on_tampered_or_missing_bundles(self) -> None:
        m2_id = (BUILD_DIR / "latest_m2.txt").read_text(encoding="utf-8").strip()
        m3_id = (BUILD_DIR / "latest_m3.txt").read_text(encoding="utf-8").strip()

        # 1. Tampered M2 artifact raises ValueError
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            tmp_b = Path(tmp) / "build"
            tmp_b.mkdir()
            shutil.copy2(BUILD_DIR / "latest_m2.txt", tmp_b / "latest_m2.txt")
            shutil.copy2(BUILD_DIR / "latest_m3.txt", tmp_b / "latest_m3.txt")
            m2_copy = tmp_b / m2_id
            shutil.copytree(BUILD_DIR / m2_id, m2_copy)
            (tmp_b / m3_id).symlink_to((BUILD_DIR / m3_id).resolve())

            target = m2_copy / "summary.json"
            target.write_bytes(target.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                export_studio.export_silicon_studio(Path(tmp) / "bad.html", build_dir=tmp_b)

        # 2. Tampered M3 die view artifact raises ValueError
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            tmp_b = Path(tmp) / "build"
            tmp_b.mkdir()
            shutil.copy2(BUILD_DIR / "latest_m2.txt", tmp_b / "latest_m2.txt")
            shutil.copy2(BUILD_DIR / "latest_m3.txt", tmp_b / "latest_m3.txt")
            (tmp_b / m2_id).symlink_to((BUILD_DIR / m2_id).resolve())
            m3_copy = tmp_b / m3_id
            shutil.copytree(BUILD_DIR / m3_id, m3_copy)

            die_file = m3_copy / "asic" / "dies" / "logicnet_core_view.json"
            die_file.write_bytes(die_file.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                export_studio.export_silicon_studio(Path(tmp) / "bad_m3.html", build_dir=tmp_b)

            # Deleted M3 manifest-listed file also raises ValueError
            die_file.unlink()
            with self.assertRaises(ValueError):
                export_studio.export_silicon_studio(Path(tmp) / "missing_m3.html", build_dir=tmp_b)

        # 3. Missing latest_m3.txt pointer raises ValueError
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            tmp_b = Path(tmp) / "build"
            tmp_b.mkdir()
            shutil.copy2(BUILD_DIR / "latest_m2.txt", tmp_b / "latest_m2.txt")
            (tmp_b / m2_id).symlink_to((BUILD_DIR / m2_id).resolve())
            with self.assertRaises(ValueError):
                export_studio.export_silicon_studio(Path(tmp) / "no_m3.html", build_dir=tmp_b)

    def test_03_verifier_catches_corrupted_csp_external_urls_dark_theme_nan_gds_and_words(self) -> None:
        base = self.studio_html_text

        # Missing connect-src 'none'
        no_connect_csp = base.replace("connect-src 'none'", "connect-src 'self'", 1)
        v1 = export_studio.verify_silicon_studio_html(no_connect_csp)
        self.assertFalse(v1["passed"])
        self.assertTrue(any("connect-src 'none'" in e for e in v1["errors"]), v1["errors"])

        # Missing default-src 'none'
        no_default_csp = base.replace("default-src 'none'", "default-src 'self'", 1)
        v2 = export_studio.verify_silicon_studio_html(no_default_csp)
        self.assertFalse(v2["passed"])
        self.assertTrue(any("default-src 'none'" in e for e in v2["errors"]), v2["errors"])

        # Injected external script tag + CDN URL
        ext_script = base.replace("</body>", '<script src="https://cdn.example.com/x.js"></script></body>', 1)
        v3 = export_studio.verify_silicon_studio_html(ext_script)
        self.assertFalse(v3["passed"])
        self.assertTrue(any("external" in e for e in v3["errors"]), v3["errors"])

        # Injected external stylesheet link
        ext_link = base.replace("</head>", '<link rel="stylesheet" href="style.css"></head>', 1)
        v4 = export_studio.verify_silicon_studio_html(ext_link)
        self.assertFalse(v4["passed"])

        # Injected dark theme tokens
        dark_html = base.replace("<style>", "<style>\n:root { color-scheme: dark; --bad: #0e1116; }\n", 1)
        v5 = export_studio.verify_silicon_studio_html(dark_html)
        self.assertFalse(v5["passed"])
        self.assertTrue(any("dark" in e for e in v5["errors"]), v5["errors"])

        # Injected forbidden off-domain word
        forbidden_tok = "mi" + "cro" + "du" + "ck"
        bad_word_html = base.replace("</footer>", f"<span>{forbidden_tok}</span></footer>", 1)
        v6 = export_studio.verify_silicon_studio_html(bad_word_html)
        self.assertFalse(v6["passed"])
        self.assertTrue(any("forbidden" in e for e in v6["errors"]), v6["errors"])

        # Corrupted GDSII HEADER bytes inside VFS
        vfs_re = re.compile(
            r'(<script\s+id="silicon-offline-vfs"\s+type="application/json">)(.*?)(</script>)',
            flags=re.S,
        )
        m = vfs_re.search(base)
        self.assertIsNotNone(m)
        assert m is not None
        vfs_obj = json.loads(m.group(2))
        bad_gds = b"\x99\x99\x99\x99" + b"\x00" * 32
        vfs_obj["files"]["/data_m3/asic/dies/logicnet_core.gds"] = {
            "mime": "application/octet-stream",
            "enc": "zlib+base64",
            "size": len(bad_gds),
            "sha256": hashlib.sha256(bad_gds).hexdigest(),
            "data": base64.b64encode(zlib.compress(bad_gds, 9)).decode("ascii"),
        }
        # Recompute embedded M3 manifest so only GDSII HEADER check fails
        m3_man = json.loads(
            export_studio._decode_vfs_entry(vfs_obj["files"]["/data_m3/manifest.json"]).decode("utf-8")
        )
        m3_man["asic/dies/logicnet_core.gds"] = hashlib.sha256(bad_gds).hexdigest()
        m3_man_bytes = json.dumps(m3_man).encode("utf-8")
        vfs_obj["files"]["/data_m3/manifest.json"] = export_studio._encode_vfs_entry(
            m3_man_bytes, "application/json; charset=utf-8"
        )
        bad_gds_html = base[: m.start(2)] + export_studio._safe_json(vfs_obj) + base[m.end(2) :]
        v7 = export_studio.verify_silicon_studio_html(bad_gds_html)
        self.assertFalse(v7["passed"])
        self.assertTrue(any("GDSII HEADER" in e for e in v7["errors"]), v7["errors"])

        # Injected NaN token inside #silicon-offline-vfs
        nan_html = base[: m.start(2)] + '{"files": NaN}' + base[m.end(2) :]
        v8 = export_studio.verify_silicon_studio_html(nan_html)
        self.assertFalse(v8["passed"])
        self.assertTrue(any("NaN" in e for e in v8["errors"]), v8["errors"])

    def test_04_dynamic_multi_script_order_and_closing_script_escape(self) -> None:
        """Prove `export_studio` dynamically inlines multiple viewer scripts (e.g. `silicon3d_engine.js` + `app.js`) in exact order."""
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            tmp_v = Path(tmp) / "viewer"
            shutil.copytree(VIEWER_DIR, tmp_v)
            (tmp_v / "extra_probe_helper.js").write_text(
                "window.__ENGINE_ORDER_TEST__ = ['helper_first', '</script> safe literal'];\n",
                encoding="utf-8",
            )
            idx_path = tmp_v / "index.html"
            idx_txt = idx_path.read_text(encoding="utf-8").replace(
                '<script src="app.js"></script>',
                '<script src="extra_probe_helper.js"></script>\n  <script src="app.js"></script>',
                1,
            )
            idx_path.write_text(idx_txt, encoding="utf-8")

            out_html_path = Path(tmp) / "multi-script-studio.html"
            res = export_studio.export_silicon_studio(out_html_path, viewer_dir=tmp_v)
            self.assertTrue(res["passed"], res["errors"])

            compiled = out_html_path.read_text(encoding="utf-8")
            pos_vfs = compiled.index('id="silicon-offline-vfs"')
            pos_shim = compiled.index('id="silicon-offline-shim"')
            pos_eng = compiled.index('data-module="extra_probe_helper.js"')
            pos_app = compiled.index('data-module="app.js"')
            self.assertLess(pos_vfs, pos_shim)
            self.assertLess(pos_shim, pos_eng)
            self.assertLess(pos_eng, pos_app)
            self.assertIn(r"<\/script> safe literal", compiled)

    def test_05_node_vm_offline_vfs_sha256_exactness_and_api_endpoints(self) -> None:
        """Execute exported HTML's VFS + Offline Virtual Bundle Shim in Node VM with zero network APIs."""
        m2_id = (BUILD_DIR / "latest_m2.txt").read_text(encoding="utf-8").strip()
        m3_id = (BUILD_DIR / "latest_m3.txt").read_text(encoding="utf-8").strip()
        m2_disk_manifest = json.loads((BUILD_DIR / m2_id / "manifest.json").read_text(encoding="utf-8"))
        m3_disk_manifest = json.loads((BUILD_DIR / m3_id / "manifest.json").read_text(encoding="utf-8"))

        node_script = r"""
const fs = require('fs');
const vm = require('vm');
const crypto = require('crypto');

const htmlPath = process.argv[1];
const html = fs.readFileSync(htmlPath, 'utf8');

const vfsMatch = html.match(/<script id="silicon-offline-vfs" type="application\/json">([\s\S]*?)<\/script>/);
const shimMatch = html.match(/<script id="silicon-offline-shim">([\s\S]*?)<\/script>/);
if (!vfsMatch || !shimMatch) {
  throw new Error('Missing inline VFS or shim script block');
}
const rawVfsJson = vfsMatch[1];
const shimJs = shimMatch[1].replace(/<\\\/script/gi, '</script');

const anchorEl = {
  attrs: { href: '/data_m3/asic/dies/logicnet_core.gds', download: 'logicnet_core.gds' },
  dataset: {},
  getAttribute(k) { return this.attrs[k] || null; },
  setAttribute(k, v) { this.attrs[k] = v; },
};
let createdBlobs = 0;

const sandbox = {
  Uint8Array, Int16Array, Int32Array, ArrayBuffer, DataView, Map, Set, Promise, JSON, Math, String, Number, Boolean, Error,
  TextEncoder, TextDecoder,
  Blob: class FakeBlob {
    constructor(parts, opts) {
      this.parts = parts;
      this.type = (opts && opts.type) || '';
    }
  },
  URL: {
    createObjectURL(blob) {
      createdBlobs += 1;
      return 'blob:silicon-offline/' + createdBlobs;
    }
  },
  document: {
    readyState: 'complete',
    getElementById(id) {
      if (id === 'silicon-offline-vfs') return { textContent: rawVfsJson };
      return null;
    },
    querySelectorAll(sel) {
      if (sel === 'a[href]') return [anchorEl];
      return [];
    },
    addEventListener() {},
  },
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;
// Deliberately provide NO native fetch in sandbox so any real network attempt crashes immediately!

vm.createContext(sandbox);
vm.runInContext(shimJs, sandbox);

if (typeof sandbox.window.fetch !== 'function') {
  throw new Error('Shim did not install window.fetch');
}
if (!anchorEl.attrs.href.startsWith('blob:silicon-offline/')) {
  throw new Error('Shim did not rewrite <a download href="/data_m3/..."> to blob: URL');
}

(async () => {
  const m2ManResp = await sandbox.window.fetch('/data_m2/manifest.json');
  const m3ManResp = await sandbox.window.fetch('/data_m3/manifest.json');
  if (!m2ManResp.ok || !m3ManResp.ok) throw new Error('Manifest fetch failed');
  const m2Man = await m2ManResp.json();
  const m3Man = await m3ManResp.json();

  const digestsM2 = {};
  for (const rel of Object.keys(m2Man)) {
    const r = await sandbox.window.fetch('/data_m2/' + rel);
    if (!r.ok || r.status !== 200) throw new Error('Failed fetching /data_m2/' + rel);
    const ab = await r.arrayBuffer();
    digestsM2[rel] = crypto.createHash('sha256').update(Buffer.from(ab)).digest('hex');
  }

  const digestsM3 = {};
  for (const rel of Object.keys(m3Man)) {
    const r = await sandbox.window.fetch('/data_m3/' + rel);
    if (!r.ok || r.status !== 200) throw new Error('Failed fetching /data_m3/' + rel);
    const ab = await r.arrayBuffer();
    digestsM3[rel] = crypto.createHash('sha256').update(Buffer.from(ab)).digest('hex');
  }

  // Test summary endpoints & live-server graceful offline responses
  const s2 = await (await sandbox.window.fetch('/data_m2/summary.json')).json();
  const s3 = await (await sandbox.window.fetch('/data_m3/summary_m3.json')).json();
  const usbResp = await sandbox.window.fetch('/api/m3/usb-ports');
  const usbJson = await usbResp.json();
  const simResp = await sandbox.window.fetch('/api/m2/simulate', { method: 'POST', body: '{}' });
  const simJson = await simResp.json();
  const wavApiResp = await sandbox.window.fetch('/api/m2/decode-wav?adc_width=10', { method: 'POST' });
  const irSimResp = await sandbox.window.fetch('/api/m3/ir-simulate', { method: 'POST', body: '{}' });
  const usbCmdResp = await sandbox.window.fetch('/api/m3/usb-command', { method: 'POST', body: '{}' });
  const missingResp = await sandbox.window.fetch('/data_m2/does_not_exist.json');

  process.stdout.write(JSON.stringify({
    m2Count: Object.keys(digestsM2).length,
    m3Count: Object.keys(digestsM3).length,
    digestsM2,
    digestsM3,
    m2RunId: s2.run_id,
    m3DieCount: s3.asic.dies.length,
    usbStatus: usbResp.status,
    usbOk: usbResp.ok,
    usbPorts: usbJson.ports,
    simStatus: simResp.status,
    simOk: simResp.ok,
    simError: simJson.error,
    wavApiStatus: wavApiResp.status,
    irSimStatus: irSimResp.status,
    usbCmdStatus: usbCmdResp.status,
    missingStatus: missingResp.status,
    blobHref: anchorEl.attrs.href,
  }));
})().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
"""
        proc = subprocess.run(
            ["node", "-e", node_script, str(self.studio_html_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        out = json.loads(proc.stdout)

        self.assertGreaterEqual(out["m2Count"], 25)
        self.assertGreaterEqual(out["m3Count"], 28)
        self.assertEqual(out["m2RunId"], m2_id)
        self.assertEqual(out["m3DieCount"], 4)

        # Every single decoded ArrayBuffer served by window.fetch in Node VM must match the disk SHA-256 byte-for-byte!
        for rel, got_sha in out["digestsM2"].items():
            self.assertEqual(got_sha, m2_disk_manifest[rel], f"Node VM SHA-256 mismatch on /data_m2/{rel}")
        for rel, got_sha in out["digestsM3"].items():
            self.assertEqual(got_sha, m3_disk_manifest[rel], f"Node VM SHA-256 mismatch on /data_m3/{rel}")

        self.assertEqual(out["usbStatus"], 200)
        self.assertTrue(out["usbOk"])
        self.assertEqual(out["usbPorts"], [])

        self.assertEqual(out["simStatus"], 501)
        self.assertFalse(out["simOk"])
        self.assertIn("Offline single-file studio mode", out["simError"])
        self.assertEqual(out["wavApiStatus"], 501)
        self.assertEqual(out["irSimStatus"], 501)
        self.assertEqual(out["usbCmdStatus"], 501)
        self.assertEqual(out["missingStatus"], 404)
        self.assertTrue(out["blobHref"].startswith("blob:silicon-offline/"))

    def test_06_zero_escape_hatches_in_exporter_and_tests(self) -> None:
        findings = scan_escape_hatches(
            [
                ROOT / "export_studio.py",
                ROOT / "tests" / "checks" / "test_export_studio.py",
            ]
        )
        self.assertEqual(findings, [], f"Escape hatches detected: {findings}")

    def test_07_audit_html5_comments_dark_style_host_paths_and_gds_lvs(self) -> None:
        base = self.studio_html_text

        # 1. Compiled HTML has zero HTML comments and zero host paths in raw HTML or decoded VFS
        self.assertNotIn("<!--", base)
        host_re = re.compile(r"/(?:Users|home|Volumes)/[A-Za-z0-9_.-]+")
        self.assertIsNone(host_re.search(base))

        # 2. Commenting out the CSP <meta> tag MUST fail verification
        commented_csp = re.sub(
            r'(<meta\b[^>]*http-equiv="Content-Security-Policy"[^>]*>)',
            r"<!-- \1 -->",
            base,
            count=1,
            flags=re.I,
        )
        vc = export_studio.verify_silicon_studio_html(commented_csp)
        self.assertFalse(vc["passed"])

        # 3. Adding `<style>body{background:#000!important}</style>` or inline dark style MUST fail verification
        dark_style = base.replace("</head>", "<style>body{background:#000!important}</style></head>", 1)
        vd = export_studio.verify_silicon_studio_html(dark_style)
        self.assertFalse(vd["passed"])

        dark_inline = base.replace("<body>", '<body style="background:#000!important">', 1)
        vdi = export_studio.verify_silicon_studio_html(dark_inline)
        self.assertFalse(vdi["passed"])

        # 4. Leaking a local machine home path inside a base64+zlib VFS JSON asset MUST fail verification
        vfs_re = re.compile(
            r'(<script\s+id="silicon-offline-vfs"\s+type="application/json">)(.*?)(</script>)',
            flags=re.S,
        )
        m = vfs_re.search(base)
        self.assertIsNotNone(m)
        assert m is not None
        vfs_leak = json.loads(m.group(2))
        sum_bytes = export_studio._decode_vfs_entry(vfs_leak["files"]["/data_m2/summary.json"])
        leaked_path_str = "/" + "Users" + "/alice/dev/private_checkout"
        leaked_bytes = sum_bytes.replace(b"$SPECIALIST_WORKSHOP_DIR", leaked_path_str.encode("utf-8"), 1)
        if leaked_bytes == sum_bytes:
            leaked_bytes = sum_bytes[:-2] + f',"leak":"{leaked_path_str}"}}'.encode("utf-8")
        vfs_leak["files"]["/data_m2/summary.json"] = export_studio._encode_vfs_entry(
            leaked_bytes, "application/json; charset=utf-8"
        )
        m2_man = json.loads(
            export_studio._decode_vfs_entry(vfs_leak["files"]["/data_m2/manifest.json"]).decode("utf-8")
        )
        m2_man["summary.json"] = hashlib.sha256(leaked_bytes).hexdigest()
        vfs_leak["files"]["/data_m2/manifest.json"] = export_studio._encode_vfs_entry(
            json.dumps(m2_man).encode("utf-8"), "application/json; charset=utf-8"
        )
        leak_html = base[: m.start(2)] + export_studio._safe_json(vfs_leak) + base[m.end(2) :]
        vl = export_studio.verify_silicon_studio_html(leak_html)
        self.assertFalse(vl["passed"])
        self.assertTrue(any("host filesystem path" in e for e in vl["errors"]), vl["errors"])

        # 5. Removing a 64-byte VIA1 record (`layer=68, dt=44`) from embedded `ir_pulse_ai_core.gds` MUST fail 3D LVS
        vfs_cut = json.loads(m.group(2))
        ir_gds_orig = export_studio._decode_vfs_entry(vfs_cut["files"]["/data_m3/asic/dies/ir_pulse_ai_core.gds"])
        v1_hdr_cut = b"\x00\x04\x08\x00\x00\x06\x0d\x02\x00\x44\x00\x06\x0e\x02\x00\x2c\x00\x2c\x10\x03"
        v1_off_cut = ir_gds_orig.rindex(v1_hdr_cut)
        ir_gds_cut = ir_gds_orig[:v1_off_cut] + ir_gds_orig[v1_off_cut + 64 :]
        vfs_cut["files"]["/data_m3/asic/dies/ir_pulse_ai_core.gds"] = export_studio._encode_vfs_entry(
            ir_gds_cut, "application/octet-stream"
        )
        m3_man = json.loads(
            export_studio._decode_vfs_entry(vfs_cut["files"]["/data_m3/manifest.json"]).decode("utf-8")
        )
        m3_man["asic/dies/ir_pulse_ai_core.gds"] = hashlib.sha256(ir_gds_cut).hexdigest()
        vfs_cut["files"]["/data_m3/manifest.json"] = export_studio._encode_vfs_entry(
            json.dumps(m3_man).encode("utf-8"), "application/json; charset=utf-8"
        )
        cut_html = base[: m.start(2)] + export_studio._safe_json(vfs_cut) + base[m.end(2) :]
        vg = export_studio.verify_silicon_studio_html(cut_html)
        self.assertFalse(vg["passed"])
        self.assertTrue(any("3D DRC/LVS" in e for e in vg["errors"]), vg["errors"])

        # 6. `background-image: linear-gradient(black, black)` and `src="//example.invalid/x"` MUST fail verification
        grad_dark = base.replace("<body>", '<body style="background-image:linear-gradient(black,black)">', 1)
        self.assertFalse(export_studio.verify_silicon_studio_html(grad_dark)["passed"])
        proto_rel = base.replace("</footer>", '<img src="//example.invalid/x"></footer>', 1)
        self.assertFalse(export_studio.verify_silicon_studio_html(proto_rel)["passed"])

        # 7. Binary GDS LIBNAME host-path smuggling MUST fail verification
        vfs_lib = json.loads(m.group(2))
        vol_str = ("/" + "Volumes" + "/Test/ir.libXXXXXXXX").encode("ascii")
        lib_off = ir_gds_orig.index(b"\x02\x06") - 2
        lib_rlen = int.from_bytes(ir_gds_orig[lib_off : lib_off + 2], "big")
        padded_vol = vol_str[: lib_rlen - 4].ljust(lib_rlen - 4, b"X")
        ir_gds_vol = ir_gds_orig[: lib_off + 4] + padded_vol + ir_gds_orig[lib_off + lib_rlen :]
        vfs_lib["files"]["/data_m3/asic/dies/ir_pulse_ai_core.gds"] = export_studio._encode_vfs_entry(
            ir_gds_vol, "application/octet-stream"
        )
        m3_man_vol = json.loads(
            export_studio._decode_vfs_entry(vfs_lib["files"]["/data_m3/manifest.json"]).decode("utf-8")
        )
        m3_man_vol["asic/dies/ir_pulse_ai_core.gds"] = hashlib.sha256(ir_gds_vol).hexdigest()
        vfs_lib["files"]["/data_m3/manifest.json"] = export_studio._encode_vfs_entry(
            json.dumps(m3_man_vol).encode("utf-8"), "application/json; charset=utf-8"
        )
        vol_html = base[: m.start(2)] + export_studio._safe_json(vfs_lib) + base[m.end(2) :]
        vv = export_studio.verify_silicon_studio_html(vol_html)
        self.assertFalse(vv["passed"])

        # 8. Non-ASCII Unicode volume path and binary WAV `LIST/INFO/ICMT` host-path leaks MUST fail verification
        uni_path = "/" + "Volumes" + "/測定/chip.gds"
        self.assertFalse(export_studio.verify_silicon_studio_html(base.replace("</footer>", f" {uni_path}</footer>", 1))["passed"])

        vfs_wav = json.loads(m.group(2))
        wav_key = next(k for k in sorted(vfs_wav["files"]) if k.endswith(".wav"))
        wav_orig = export_studio._decode_vfs_entry(vfs_wav["files"][wav_key])
        icmt_val = ("/" + "Users" + "/alice/dev\x00").encode("utf-8")
        if len(icmt_val) % 2 == 1:
            icmt_val += b"\x00"
        info_payload = b"INFOICMT" + len(icmt_val).to_bytes(4, "little") + icmt_val
        list_chunk = b"LIST" + len(info_payload).to_bytes(4, "little") + info_payload
        new_riff_size = len(wav_orig) - 8 + len(list_chunk)
        wav_leaked = b"RIFF" + new_riff_size.to_bytes(4, "little") + wav_orig[8:] + list_chunk
        vfs_wav["files"][wav_key] = export_studio._encode_vfs_entry(wav_leaked, "audio/wav")
        m2_man_wav = json.loads(
            export_studio._decode_vfs_entry(vfs_wav["files"]["/data_m2/manifest.json"]).decode("utf-8")
        )
        m2_man_wav[wav_key[len("/data_m2/") :]] = hashlib.sha256(wav_leaked).hexdigest()
        vfs_wav["files"]["/data_m2/manifest.json"] = export_studio._encode_vfs_entry(
            json.dumps(m2_man_wav).encode("utf-8"), "application/json; charset=utf-8"
        )
        wav_html = base[: m.start(2)] + export_studio._safe_json(vfs_wav) + base[m.end(2) :]
        vw = export_studio.verify_silicon_studio_html(wav_html)
        self.assertFalse(vw["passed"])
        self.assertTrue(any("host filesystem path" in e for e in vw["errors"]), vw["errors"])

        # 9. A JSON-escaped home path with a Unicode account name must fail.
        escaped_home = r"\u002f".join(("", "Users", "測定", "chip.gds"))
        raw_vfs_escaped_leak = m.group(2).replace(
            '"offline_error":',
            f'"offline_error":"{escaped_home}","orig_offline_error":',
            1,
        )
        if raw_vfs_escaped_leak == m.group(2):
            raw_vfs_escaped_leak = '{"offline_error":"' + escaped_home + '",' + m.group(2).lstrip()[1:]
        ve = export_studio.verify_silicon_studio_html(base[: m.start(2)] + raw_vfs_escaped_leak + base[m.end(2) :])
        self.assertFalse(ve["passed"])
        self.assertTrue(any("host filesystem path" in e for e in ve["errors"]), ve["errors"])

        # 10. Disabling inline execution via `script-src 'none'` or `style-src 'none'` MUST fail verification
        self.assertFalse(
            export_studio.verify_silicon_studio_html(base.replace("script-src 'unsafe-inline'", "script-src 'none'", 1))["passed"]
        )
        self.assertFalse(
            export_studio.verify_silicon_studio_html(base.replace("style-src 'unsafe-inline'", "style-src 'none'", 1))["passed"]
        )

        # 11. Injected tilde-home path or excluded legacy M1 doc link in `#silicon-offline-vfs` MUST fail
        excl_m1_doc = "MILESTONE" + "-1.md"
        tilde_m1_val = "~\\u002f" + "dev\\u002f" + f"ivy [notes]({excl_m1_doc})"
        tilde_m1_leak = m.group(2).replace(
            '"offline_error":',
            f'"offline_error":"{tilde_m1_val}","orig_offline_error":',
            1,
        )
        if tilde_m1_leak == m.group(2):
            tilde_m1_leak = f'{{"offline_error":"{tilde_m1_val}",' + m.group(2).lstrip()[1:]
        vt = export_studio.verify_silicon_studio_html(base[: m.start(2)] + tilde_m1_leak + base[m.end(2) :])
        self.assertFalse(vt["passed"])
        self.assertGreaterEqual(len(vt["errors"]), 2, vt["errors"])

        # 12. Binary GDS LIBNAME tilde/excluded-doc & binary WAV ICMT excluded-doc leaks (+ single-segment tilde envelope) MUST fail
        excl_rem_doc = "REMOTE" + ".md"
        gds_rem_payload = ("~" + "/src/ivy [x](" + excl_rem_doc + ")XXXX").encode("ascii")
        padded_rem = gds_rem_payload[: lib_rlen - 4].ljust(lib_rlen - 4, b"X")
        ir_gds_rem = ir_gds_orig[: lib_off + 4] + padded_rem + ir_gds_orig[lib_off + lib_rlen :]
        vfs_grem = json.loads(m.group(2))
        vfs_grem["files"]["/data_m3/asic/dies/ir_pulse_ai_core.gds"] = export_studio._encode_vfs_entry(
            ir_gds_rem, "application/octet-stream"
        )
        m3_man_rem = json.loads(export_studio._decode_vfs_entry(vfs_grem["files"]["/data_m3/manifest.json"]).decode("utf-8"))
        m3_man_rem["asic/dies/ir_pulse_ai_core.gds"] = hashlib.sha256(ir_gds_rem).hexdigest()
        vfs_grem["files"]["/data_m3/manifest.json"] = export_studio._encode_vfs_entry(
            json.dumps(m3_man_rem).encode("utf-8"), "application/json; charset=utf-8"
        )
        self.assertFalse(
            export_studio.verify_silicon_studio_html(base[: m.start(2)] + export_studio._safe_json(vfs_grem) + base[m.end(2) :])["passed"]
        )

        vfs_wrem = json.loads(m.group(2))
        icmt_rem = f"[x]({excl_rem_doc})\x00".encode("utf-8")
        if len(icmt_rem) % 2 == 1:
            icmt_rem += b"\x00"
        info_rem = b"INFOICMT" + len(icmt_rem).to_bytes(4, "little") + icmt_rem
        list_rem = b"LIST" + len(info_rem).to_bytes(4, "little") + info_rem
        wav_rem = b"RIFF" + (len(wav_orig) - 8 + len(list_rem)).to_bytes(4, "little") + wav_orig[8:] + list_rem
        vfs_wrem["files"][wav_key] = export_studio._encode_vfs_entry(wav_rem, "audio/wav")
        m2_man_rem = json.loads(export_studio._decode_vfs_entry(vfs_wrem["files"]["/data_m2/manifest.json"]).decode("utf-8"))
        m2_man_rem[wav_key[len("/data_m2/") :]] = hashlib.sha256(wav_rem).hexdigest()
        vfs_wrem["files"]["/data_m2/manifest.json"] = export_studio._encode_vfs_entry(
            json.dumps(m2_man_rem).encode("utf-8"), "application/json; charset=utf-8"
        )
        self.assertFalse(
            export_studio.verify_silicon_studio_html(base[: m.start(2)] + export_studio._safe_json(vfs_wrem) + base[m.end(2) :])["passed"]
        )

        tilde_single_leak = m.group(2).replace('"offline_error":', '"src":"~\\u002fnotes","offline_error":', 1)
        self.assertFalse(
            export_studio.verify_silicon_studio_html(base[: m.start(2)] + tilde_single_leak + base[m.end(2) :])["passed"]
        )

        # 13. Removing `/data_m2/summary.json` AND its manifest entry MUST fail verification
        vfs_no_sum = json.loads(m.group(2))
        del vfs_no_sum["files"]["/data_m2/summary.json"]
        m2_man_nosum = json.loads(
            export_studio._decode_vfs_entry(vfs_no_sum["files"]["/data_m2/manifest.json"]).decode("utf-8")
        )
        m2_man_nosum.pop("summary.json", None)
        vfs_no_sum["files"]["/data_m2/manifest.json"] = export_studio._encode_vfs_entry(
            json.dumps(m2_man_nosum).encode("utf-8"), "application/json; charset=utf-8"
        )
        v_nosum = export_studio.verify_silicon_studio_html(
            base[: m.start(2)] + export_studio._safe_json(vfs_no_sum) + base[m.end(2) :]
        )
        self.assertFalse(v_nosum["passed"])
        self.assertTrue(any("/data_m2/summary.json" in e for e in v_nosum["errors"]), v_nosum["errors"])

        # 14. `:is(body){background:black!important}` and `@media all{:where(html){background:#000}}` MUST fail
        for sneaky_dark_css in (
            "<style>:is(body){background:black!important}</style>",
            "<style>@media all{:where(html){background:#000!important}}</style>",
            "<style>:not(#nonexistent){background:#111}</style>",
        ):
            self.assertFalse(
                export_studio.verify_silicon_studio_html(base.replace("</head>", sneaky_dark_css + "</head>", 1))["passed"],
                sneaky_dark_css,
            )

        # 15. Splitting MET3 VSS rectangle [6040,6880,6400,36800] across y=20000..20200 in embedded GDS MUST fail
        import struct

        def _gds_rect(ly: int, dt: int, x0: int, y0: int, x1: int, y1: int) -> bytes:
            return (
                struct.pack(">HBB", 4, 0x08, 0x00)
                + struct.pack(">HBBh", 6, 0x0D, 0x02, ly)
                + struct.pack(">HBBh", 6, 0x0E, 0x02, dt)
                + struct.pack(">HBB10i", 44, 0x10, 0x03, x0, y0, x1, y0, x1, y1, x0, y1, x0, y0)
                + struct.pack(">HBB", 4, 0x11, 0x00)
            )

        vss_orig_rec = _gds_rect(70, 20, 6040, 6880, 6400, 36800)
        self.assertIn(vss_orig_rec, ir_gds_orig)
        ir_gds_split_vss = ir_gds_orig.replace(
            vss_orig_rec,
            _gds_rect(70, 20, 6040, 6880, 6400, 20000) + _gds_rect(70, 20, 6040, 20200, 6400, 36800),
            1,
        )
        vfs_split_vss = json.loads(m.group(2))
        vfs_split_vss["files"]["/data_m3/asic/dies/ir_pulse_ai_core.gds"] = export_studio._encode_vfs_entry(
            ir_gds_split_vss, "application/octet-stream"
        )
        m3_man_sv = json.loads(
            export_studio._decode_vfs_entry(vfs_split_vss["files"]["/data_m3/manifest.json"]).decode("utf-8")
        )
        m3_man_sv["asic/dies/ir_pulse_ai_core.gds"] = hashlib.sha256(ir_gds_split_vss).hexdigest()
        vfs_split_vss["files"]["/data_m3/manifest.json"] = export_studio._encode_vfs_entry(
            json.dumps(m3_man_sv).encode("utf-8"), "application/json; charset=utf-8"
        )
        v_sv = export_studio.verify_silicon_studio_html(
            base[: m.start(2)] + export_studio._safe_json(vfs_split_vss) + base[m.end(2) :]
        )
        self.assertFalse(v_sv["passed"])
        self.assertTrue(any("power" in e.lower() for e in v_sv["errors"]), v_sv["errors"])

        # 16. Public M2-M5 allowlist tree must have zero excluded M1/internal doc filenames (and docs have zero forbidden words)
        for pub_md in (
            ROOT / "README.md",
            ROOT / "MILESTONE-2-SDR.md",
            ROOT / "MILESTONE-3-TONY-STARK.md",
            ROOT / "MILESTONE-4-3D-SILICON-THEATRE.md",
            ROOT / "MILESTONE-5-SILICON-FOUNDRY-ARSENAL.md",
            ROOT / "docs" / "LOWER-MODEL-SILICON-PLAYBOOK.md",
        ):
            md_txt = pub_md.read_text(encoding="utf-8")
            self.assertIsNone(export_studio._FORBIDDEN_WORD_RE.search(md_txt), str(pub_md))
            self.assertIsNone(export_studio._STUDIO_EXCLUDED_M1_DOC_RE.search(md_txt), str(pub_md))

        allowlist_paths = (
            "README.md",
            ".gitignore",
            "MILESTONE-2-SDR.md",
            "MILESTONE-3-TONY-STARK.md",
            "MILESTONE-4-3D-SILICON-THEATRE.md",
            "MILESTONE-5-SILICON-FOUNDRY-ARSENAL.md",
            "serve.py",
            "export_studio.py",
            "run_m2.py",
            "run_m3.py",
            "docs",
            "skills",
            "silicon_foundry",
            "asic",
            "compiler",
            "sdr",
            "ir",
            "rtl_m2",
            "rtl_m3",
            "firmware",
            "checks",
            "viewer",
            "tests/asic",
            "tests/checks",
            "tests/compiler",
            "tests/foundry",
            "tests/ir",
            "tests/rtl_m2",
            "tests/sdr",
            "tests/skills",
            "tests/viewer",
        )
        off_domain_src_re = re.compile(
            r"\b(?:\x64uck|micro\x64uck|\x73ervo|actu\x61t\w*|kinem\x61tic\w*|\x72obot\w*|mo\x74or\w*)\b",
            re.IGNORECASE,
        )
        for rel_al in allowlist_paths:
            p_al = ROOT / rel_al
            files_al = [p_al] if p_al.is_file() else sorted(x for x in p_al.rglob("*") if x.is_file() and "__pycache__" not in x.parts)
            for f_al in files_al:
                t_al = f_al.read_text(encoding="utf-8", errors="replace")
                self.assertIsNone(off_domain_src_re.search(t_al), str(f_al))
                if f_al.name in ("test_export_studio.py", "test_silicon_foundry.py", "test_portable_skills.py"):
                    continue
                self.assertIsNone(export_studio._STUDIO_EXCLUDED_M1_DOC_RE.search(t_al), str(f_al))

        # 17. `@media all{:is(*){--night:#000;background:var(--night)!important}}` MUST fail verification
        custom_var_dark = "<style>@media all{:is(*){--night:#000;background:var(--night)!important}}</style>"
        self.assertFalse(
            export_studio.verify_silicon_studio_html(base.replace("</head>", custom_var_dark + "</head>", 1))["passed"]
        )

        # 18. Cutting one VIA1 in `ir_pulse_ai_core.gds` AND popping `gate_dag.cells[-1]` MUST still fail verification
        vfs_cut_dag = json.loads(m.group(2))
        vfs_cut_dag["files"]["/data_m3/asic/dies/ir_pulse_ai_core.gds"] = export_studio._encode_vfs_entry(
            ir_gds_cut, "application/octet-stream"
        )
        ir_view_obj = json.loads(
            export_studio._decode_vfs_entry(vfs_cut_dag["files"]["/data_m3/asic/dies/ir_pulse_ai_core_view.json"]).decode("utf-8")
        )
        ir_view_obj["gate_dag"]["cells"] = ir_view_obj["gate_dag"]["cells"][:-1]
        ir_view_trunc_bytes = json.dumps(ir_view_obj).encode("utf-8")
        vfs_cut_dag["files"]["/data_m3/asic/dies/ir_pulse_ai_core_view.json"] = export_studio._encode_vfs_entry(
            ir_view_trunc_bytes, "application/json; charset=utf-8"
        )
        m3_man_cd = json.loads(
            export_studio._decode_vfs_entry(vfs_cut_dag["files"]["/data_m3/manifest.json"]).decode("utf-8")
        )
        m3_man_cd["asic/dies/ir_pulse_ai_core.gds"] = hashlib.sha256(ir_gds_cut).hexdigest()
        m3_man_cd["asic/dies/ir_pulse_ai_core_view.json"] = hashlib.sha256(ir_view_trunc_bytes).hexdigest()
        vfs_cut_dag["files"]["/data_m3/manifest.json"] = export_studio._encode_vfs_entry(
            json.dumps(m3_man_cd).encode("utf-8"), "application/json; charset=utf-8"
        )
        v_cd = export_studio.verify_silicon_studio_html(
            base[: m.start(2)] + export_studio._safe_json(vfs_cut_dag) + base[m.end(2) :]
        )
        self.assertFalse(v_cd["passed"])

        # 19. Cutting one VIA1 in `ir_pulse_ai_core.gds` AND reassigning `gate_dag.cells[99][1] = 1` MUST fail verification
        vfs_reass = json.loads(m.group(2))
        vfs_reass["files"]["/data_m3/asic/dies/ir_pulse_ai_core.gds"] = export_studio._encode_vfs_entry(
            ir_gds_cut, "application/octet-stream"
        )
        ir_view_r = json.loads(
            export_studio._decode_vfs_entry(vfs_reass["files"]["/data_m3/asic/dies/ir_pulse_ai_core_view.json"]).decode("utf-8")
        )
        ir_view_r["gate_dag"]["cells"][99][1] = 1
        ir_view_r_bytes = json.dumps(ir_view_r).encode("utf-8")
        vfs_reass["files"]["/data_m3/asic/dies/ir_pulse_ai_core_view.json"] = export_studio._encode_vfs_entry(
            ir_view_r_bytes, "application/json; charset=utf-8"
        )
        m3_man_r = json.loads(
            export_studio._decode_vfs_entry(vfs_reass["files"]["/data_m3/manifest.json"]).decode("utf-8")
        )
        m3_man_r["asic/dies/ir_pulse_ai_core.gds"] = hashlib.sha256(ir_gds_cut).hexdigest()
        m3_man_r["asic/dies/ir_pulse_ai_core_view.json"] = hashlib.sha256(ir_view_r_bytes).hexdigest()
        vfs_reass["files"]["/data_m3/manifest.json"] = export_studio._encode_vfs_entry(
            json.dumps(m3_man_r).encode("utf-8"), "application/json; charset=utf-8"
        )
        self.assertFalse(
            export_studio.verify_silicon_studio_html(
                base[: m.start(2)] + export_studio._safe_json(vfs_reass) + base[m.end(2) :]
            )["passed"]
        )

        # 20. `:is(:defined){--night:#000;background:var(--night )!important}` MUST fail verification
        for sneaky_var_ws_css in (
            "<style>@media all{:is(:defined){--night:#000;background:var(--night )!important}}</style>",
            "<style>body{background:var(--bg, #000)!important}</style>",
        ):
            self.assertFalse(
                export_studio.verify_silicon_studio_html(base.replace("</head>", sneaky_var_ws_css + "</head>", 1))["passed"],
                sneaky_var_ws_css,
            )

        # 21. Renaming required boot IR scenario `samsung_vol_down_sunlight_drift.json` in VFS + manifest MUST fail
        vfs_ren_ir = json.loads(m.group(2))
        old_ir_k = "/data_m3/ir/scenarios/samsung_vol_down_sunlight_drift.json"
        vfs_ren_ir["files"]["/data_m3/ir/scenarios/other.json"] = vfs_ren_ir["files"].pop(old_ir_k)
        m3_man_ren = json.loads(
            export_studio._decode_vfs_entry(vfs_ren_ir["files"]["/data_m3/manifest.json"]).decode("utf-8")
        )
        m3_man_ren["ir/scenarios/other.json"] = m3_man_ren.pop("ir/scenarios/samsung_vol_down_sunlight_drift.json")
        vfs_ren_ir["files"]["/data_m3/manifest.json"] = export_studio._encode_vfs_entry(
            json.dumps(m3_man_ren).encode("utf-8"), "application/json; charset=utf-8"
        )
        self.assertFalse(
            export_studio.verify_silicon_studio_html(
                base[: m.start(2)] + export_studio._safe_json(vfs_ren_ir) + base[m.end(2) :]
            )["passed"]
        )

        # 22. Truncating `silicon-studio.html` before `#silicon-offline-shim` or executable scripts MUST fail
        self.assertFalse(
            export_studio.verify_silicon_studio_html(base.split('<script id="silicon-offline-shim">')[0])["passed"]
        )
        self.assertFalse(
            export_studio.verify_silicon_studio_html(base.split('<script data-module="app.js">')[0])["passed"]
        )

        # 23. Inert `type="text/plain"` or `nomodule` on executable studio scripts MUST fail
        self.assertFalse(
            export_studio.verify_silicon_studio_html(
                base.replace("script data-module", "script type=text/plain data-module")
            )["passed"]
        )
        self.assertFalse(
            export_studio.verify_silicon_studio_html(
                base.replace('id="silicon-offline-shim"', 'id="silicon-offline-shim" type="text/plain"')
            )["passed"]
        )

        # 24. Wrapping `<script>` inside `<template>`/`<svg>` or swapping `app.js` before `silicon3d_engine.js` with `id=extra` MUST fail
        self.assertFalse(
            export_studio.verify_silicon_studio_html(
                base.replace("<script", "<template><script").replace("</script>", "</script></template>")
            )["passed"]
        )
        b_eng = base.index('<script data-module="silicon3d_engine.js"')
        c_app = base.index('<script data-module="app.js"')
        d_end = base.index("</body>")
        swapped_mods = (
            base[:b_eng]
            + (base[c_app:d_end] + base[b_eng:c_app]).replace("<script data-module", "<script id=extra data-module", 1)
            + base[d_end:]
        )
        self.assertFalse(export_studio.verify_silicon_studio_html(swapped_mods)["passed"])

        # 25. Hiding `<body>` or required mounts via `[hidden]`, `inert`, inline `display:none`, or CSS rules MUST fail
        self.assertFalse(
            export_studio.verify_silicon_studio_html(base.replace("<body>", "<body hidden>", 1))["passed"]
        )
        self.assertFalse(
            export_studio.verify_silicon_studio_html(base.replace("</style>", "body{display:none}</style>", 1))["passed"]
        )
        # 26. [Round-45] Hiding `.panel`, CSS Color 4 slash-alpha `rgb(0 0 0 / 100%)` / `oklch(...)`,
        #     or removing any canonical studio control ID (such as `id="btnPlayPause"`) MUST fail closed!
        self.assertFalse(
            export_studio.verify_silicon_studio_html(base.replace("</style>", ".panel{display:none!important}</style>", 1))["passed"]
        )
        self.assertFalse(
            export_studio.verify_silicon_studio_html(
                base.replace("<body>", '<body style="background:rgb(0 0 0 / 100%)">', 1)
            )["passed"]
        )
        self.assertFalse(
            export_studio.verify_silicon_studio_html(
                base.replace("<body>", '<body style="background:oklch(0.08 0 0)">', 1)
            )["passed"]
        )
        self.assertFalse(
            export_studio.verify_silicon_studio_html(base.replace('id="btnPlayPause"', "", 1))["passed"]
        )
        # 27. [Round-47] Whitespace-padded DOM ID `id="cvSilicon3D "` MUST fail closed!
        self.assertFalse(
            export_studio.verify_silicon_studio_html(base.replace('id="cvSilicon3D"', 'id="cvSilicon3D "', 1))["passed"]
        )
        # 28. [Round-48] `<body style="color:#000;background:currentColor!important">` MUST fail closed!
        self.assertFalse(
            export_studio.verify_silicon_studio_html(
                base.replace("<body>", '<body style="color:#000;background:currentColor!important">', 1)
            )["passed"]
        )


if __name__ == "__main__":
    unittest.main()
