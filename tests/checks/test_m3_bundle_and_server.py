"""End-to-End Verification Suite for Milestone 3 Sealed Bundle & Loopback Server Endpoints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import socket
import tempfile
import threading
import unittest

from asic import read_gdsii_summary
import serve

ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = ROOT / "build"


def _socketpair_http(
    srv: serve.SiliconBenchServer,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    client_ip: str = "127.0.0.1",
) -> tuple[int, dict[str, str], bytes]:
    hdr_map = dict(headers or {})
    if body is not None and "Content-Length" not in hdr_map:
        hdr_map["Content-Length"] = str(len(body))
    hdr_map["Connection"] = "close"
    lines = [f"{method} {path} HTTP/1.1"] + [f"{k}: {v}" for k, v in hdr_map.items()]
    payload = ("\r\n".join(lines) + "\r\n\r\n").encode("iso-8859-1") + (body or b"")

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
        t.join(timeout=25.0)
    finally:
        c_sock.close()

    raw = b"".join(chunks)
    head_b, _, resp_body = raw.partition(b"\r\n\r\n")
    head_lines = head_b.decode("iso-8859-1").split("\r\n")
    status = int(head_lines[0].split(" ", 2)[1])
    resp_hdrs = {}
    for ln in head_lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            resp_hdrs[k.strip().lower()] = v.strip()
    return status, resp_hdrs, resp_body


class TestM3BundleAndServer(unittest.TestCase):
    server: serve.SiliconBenchServer
    host_hdr: str
    origin_hdr: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = serve.create_server("127.0.0.1", 0, prewarm=True, quiet_logs=True)
        port = int(cls.server.server_address[1])
        cls.host_hdr = f"127.0.0.1:{port}"
        cls.origin_hdr = f"http://127.0.0.1:{port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.server_close()

    def test_01_m3_manifest_seals_all_dies_gds_and_ir_scenarios(self) -> None:
        latest_m3 = (BUILD_DIR / "latest_m3.txt").read_text(encoding="utf-8").strip()
        m3_dir = BUILD_DIR / latest_m3
        manifest = json.loads((m3_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(manifest), 40)

        for rel, exp_sha in manifest.items():
            disk_bytes = (m3_dir / rel).read_bytes()
            self.assertEqual(hashlib.sha256(disk_bytes).hexdigest(), exp_sha, f"Digest mismatch on {rel}")

        summary = json.loads((m3_dir / "summary_m3.json").read_text(encoding="utf-8"))
        dies = {d["die_id"]: d for d in summary["asic"]["dies"]}
        self.assertEqual(
            set(dies.keys()),
            {"logicnet_core", "ir_pulse_ai_core", "tt_um_silicon_ai", "gbdt_core"},
        )
        for did, d in dies.items():
            self.assertEqual(d["gate_vvp_mismatches"], 0, did)
            self.assertTrue(d["drc_passed"], did)
            gds_bytes = (m3_dir / d["paths"]["gds"]).read_bytes()
            gds_sum = read_gdsii_summary(gds_bytes)
            self.assertAlmostEqual(gds_sum["dbu_meters"], 1e-9, places=15)

        # LUT-LogicNet must decisively beat GBDT on physical CMOS transistor count & area
        self.assertGreater(
            dies["gbdt_core"]["transistor_count"],
            5 * dies["logicnet_core"]["transistor_count"],
        )

    def test_02_m3_tamper_detection_in_load_verified_bundle(self) -> None:
        latest_m2 = (BUILD_DIR / "latest_m2.txt").read_text(encoding="utf-8").strip()
        latest_m3 = (BUILD_DIR / "latest_m3.txt").read_text(encoding="utf-8").strip()
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            tmp_b = Path(tmp) / "build"
            tmp_b.mkdir()
            shutil.copy2(BUILD_DIR / "latest_m2.txt", tmp_b / "latest_m2.txt")
            shutil.copy2(BUILD_DIR / "latest_m3.txt", tmp_b / "latest_m3.txt")
            os_symlink_m2 = tmp_b / latest_m2
            os_symlink_m2.symlink_to((BUILD_DIR / latest_m2).resolve())
            m3_copy = tmp_b / latest_m3
            shutil.copytree(BUILD_DIR / latest_m3, m3_copy)

            # Corrupt 1 byte inside summary_m3.json
            s_path = m3_copy / "summary_m3.json"
            s_path.write_bytes(s_path.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                serve.load_verified_bundle(build_dir=tmp_b)

    def test_03_get_m3_gds_and_usb_ports_and_post_ir_simulate(self) -> None:
        st_gds, hdr_gds, gds_body = _socketpair_http(
            self.server,
            "GET",
            "/data_m3/asic/dies/ir_pulse_ai_core.gds",
            headers={"Host": self.host_hdr},
        )
        self.assertEqual(st_gds, 200)
        self.assertEqual(hdr_gds["content-type"], "application/octet-stream")
        self.assertGreater(len(gds_body), 50_000)

        st_usb, _, usb_body = _socketpair_http(
            self.server,
            "GET",
            "/api/m3/usb-ports",
            headers={"Host": self.host_hdr},
        )
        self.assertEqual(st_usb, 200)
        self.assertIn("ports", json.loads(usb_body.decode("utf-8")))

        # Non-loopback client IP rejected on /api/m3/usb-ports
        st_usb_bad, _, _ = _socketpair_http(
            self.server,
            "GET",
            "/api/m3/usb-ports",
            headers={"Host": self.host_hdr},
            client_ip="10.0.0.9",
        )
        self.assertEqual(st_usb_bad, 403)

        # Live POST /api/m3/ir-simulate under harsh drift + sunlight mark-shrinkage
        req_body = json.dumps({
            "remote_name": "samsung_tv",
            "button_id": 2,
            "clock_drift_pct": -15.5,
            "mark_shrink_us": -135.0,
            "glitch_ticks": 1,
            "corrupt_integrity": False,
            "enable_clone_replay": True,
        }).encode("utf-8")
        st_ir, _, ir_raw = _socketpair_http(
            self.server,
            "POST",
            "/api/m3/ir-simulate",
            body=req_body,
            headers={
                "Host": self.host_hdr,
                "Origin": self.origin_hdr,
                "Content-Type": "application/json",
            },
        )
        self.assertEqual(st_ir, 200)
        ir_resp = json.loads(ir_raw.decode("utf-8"))
        self.assertEqual(ir_resp["outcomes"]["ir_classical"]["exact_match"], 0)
        self.assertEqual(ir_resp["outcomes"]["ir_pulse_ai"]["exact_match"], 1)
        self.assertEqual(ir_resp["outcomes"]["ir_pulse_ai"]["clone_done"], 1)
        self.assertTrue(ir_resp["pronto_hex"].startswith("0000 "))

        # Re-feed the returned Pronto Hex into custom pulse cloner mode!
        custom_body = json.dumps({
            "raw_pulses_text": ir_resp["pronto_hex"],
            "enable_clone_replay": True,
        }).encode("utf-8")
        st_cust, _, cust_raw = _socketpair_http(
            self.server,
            "POST",
            "/api/m3/ir-simulate",
            body=custom_body,
            headers={
                "Host": self.host_hdr,
                "Origin": self.origin_hdr,
                "Content-Type": "application/json",
            },
        )
        self.assertEqual(st_cust, 200)
        cust_resp = json.loads(cust_raw.decode("utf-8"))
        self.assertEqual(cust_resp["outcomes"]["ir_pulse_ai"]["clone_done"], 1)

    def test_04_adversarial_m3_api_rejections(self) -> None:
        # Path traversal / non-USB device paths on /api/m3/usb-command must return 400
        for bad_usb in (
            {"port": "/etc/passwd", "cmd": "ping"},
            {"port": "/dev/null", "cmd": "ping"},
            {"port": "/dev/cu.usbmodem_../../etc/hosts", "cmd": "ping"},
            {"port": "/dev/cu.usbmodem_nonexistent99", "cmd": "blast", "khz": 38, "pulses_us": [9000, 4500]},
        ):
            st, _, _ = _socketpair_http(
                self.server,
                "POST",
                "/api/m3/usb-command",
                body=json.dumps(bad_usb).encode("utf-8"),
                headers={
                    "Host": self.host_hdr,
                    "Origin": self.origin_hdr,
                    "Content-Type": "application/json",
                },
            )
            self.assertEqual(st, 400, f"Expected 400 for {bad_usb}")

        for bad_ir in (
            b'{"clock_drift_pct": 99.0}',
            b'{"corrupt_integrity": "yes"}',
            b'{"glitch_ticks": true}',
            b'{"raw_pulses_text": "not_pronto_or_numbers"}',
            b'{"raw_pulses_text": "5, 5"}',
            b'{"raw_pulses_text": "[null, 500]"}',
            b'{"raw_pulses_text": "{\\"pulses_us\\": true}"}',
            b'{"raw_pulses_text": "[[500], [500]]"}',
            b'{"raw_pulses_text": "9000, nan"}',
            b'{"raw_pulses_text": "[true, 500]"}',
        ):
            st, _, _ = _socketpair_http(
                self.server,
                "POST",
                "/api/m3/ir-simulate",
                body=bad_ir,
                headers={
                    "Host": self.host_hdr,
                    "Origin": self.origin_hdr,
                    "Content-Type": "application/json",
                },
            )
            self.assertEqual(st, 400, f"Expected 400 for {bad_ir!r}")

    def test_05_blind_breaker_round1_regressions(self) -> None:
        import os
        import pty
        from ir import classical_ir_core_decide, parse_user_pulses_us, pulses_us_to_tick_stream, send_nano_json_command
        from rtl_m3.runner_ir import IR_CLASSICAL_CORE_SV, verify_ir_stream_parity

        # 1. Simultaneous clone_fire + clone_arm + maj_rx_n == 0 edge: 0 vvp parity mismatches & 0 underflow
        stream = [1] * 10 + [0] * 8 + [1] * 460 + [0, 0] + [0] * 500 + [1] * 500
        arms = [1] * len(stream)
        fires = [1 if i == 480 else 0 for i in range(len(stream))]
        par_edge = verify_ir_stream_parity(
            stream,
            core_sv_path=IR_CLASSICAL_CORE_SV,
            core_fn=classical_ir_core_decide,
            clone_arms=arms,
            clone_fires=fires,
        )
        self.assertEqual(par_edge["mismatch_count"], 0)

        # 2. >68-pair (70-pair) overflow burst preserves first 68 cloned pairs & replays all 68 pairs
        overflow_pulses = [3456.0, 1728.0] + [432.0, 864.0] * 67 + [432.0, 8000.0]
        rx_70 = pulses_us_to_tick_stream(overflow_pulses, lead_idle_ticks=20, tail_idle_ticks=490)
        pad = len(rx_70) + 60
        full_rx = rx_70 + [1] * pad
        arms_70 = [1] * len(rx_70) + [0] * pad
        fires_70 = [0] * len(rx_70) + [1] + [0] * (pad - 1)
        par_70 = verify_ir_stream_parity(
            full_rx,
            core_sv_path=IR_CLASSICAL_CORE_SV,
            core_fn=classical_ir_core_decide,
            clone_arms=arms_70,
            clone_fires=fires_70,
        )
        self.assertEqual(par_70["mismatch_count"], 0)
        self.assertEqual(par_70["rtl_trace"][-1]["clone_len"], 68)
        self.assertEqual(par_70["rtl_trace"][-1]["ood_alert"], 1)
        # Count rising edges of clone_tx_env during replay: must equal all 68 cloned pairs!
        tx_env = [r["clone_tx_env"] for r in par_70["rtl_trace"][len(rx_70):]]
        replayed_pairs = sum(
            1 for i in range(len(tx_env)) if tx_env[i] == 1 and (i == 0 or tx_env[i - 1] == 0)
        )
        self.assertEqual(replayed_pairs, 68)

        # 3. Direct parse_user_pulses_us NaN/bool rejection
        for bad_txt in ("9000, nan", "[true, 500]", "[null, 500]"):
            with self.assertRaises(ValueError):
                parse_user_pulses_us(bad_txt)

        # 4. DTR boot banner resend handshake over pty
        master_fd, slave_fd = pty.openpty()
        slave_name = os.ttyname(slave_fd)

        def _fake_optiboot_nano() -> None:
            # Drain initial command lost during Optiboot reset, emit boot + async ir_capture, then read resent command
            _ = os.read(master_fd, 256)
            os.write(master_fd, b'{"event":"boot","board":"ATmega328P_Nano"}\n')
            os.write(master_fd, b'{"event":"ir_capture","pin":9,"count":2,"pulses_us":[9000,4500]}\n')
            cmd2 = os.read(master_fd, 256)
            if b"ping" in cmd2:
                os.write(master_fd, b'{"event":"pong","locked_rx_pin":9,"tx_pin":3}\n')

        t_nano = threading.Thread(target=_fake_optiboot_nano, daemon=True)
        t_nano.start()
        try:
            reply = send_nano_json_command(slave_name, {"cmd": "ping"}, timeout_s=1.5, settle_s=0.01)
            self.assertEqual(reply["event"], "pong")
        finally:
            t_nano.join(timeout=2.0)
            os.close(master_fd)
            os.close(slave_fd)

        # 5. All 4 CMOS dies in sealed M3 bundle have >= 512 gate-vvp vectors, 0 VIA1-rail shorts,
        # 0 unlanded VIA1s, 0 disconnected routes, and 0 inter-net MET2/MET3 shorts
        latest_m3 = (BUILD_DIR / "latest_m3.txt").read_text(encoding="utf-8").strip()
        m3_dir = BUILD_DIR / latest_m3
        summary = json.loads((m3_dir / "summary_m3.json").read_text(encoding="utf-8"))
        for d in summary["asic"]["dies"]:
            self.assertGreaterEqual(d["gate_vvp_vectors"], 512, d["die_id"])
            die_json = json.loads((m3_dir / d["paths"]["layout_json"]).read_text(encoding="utf-8"))
            drc_chk = die_json["verification"]["drc_checks"]
            self.assertEqual(drc_chk["via1_rail_short_count"], 0, d["die_id"])
            self.assertEqual(drc_chk["unlanded_via1_count"], 0, d["die_id"])
            self.assertEqual(drc_chk["disconnected_route_count"], 0, d["die_id"])
            self.assertEqual(drc_chk["inter_net_m2_short_count"], 0, d["die_id"])
            self.assertEqual(drc_chk["inter_net_m3_short_count"], 0, d["die_id"])

    def test_06_raw_gds_whole_wafer_3d_lvs_zero_opens_zero_shorts(self) -> None:
        from asic.cell_geometries import CELL_LIBRARY, GDS_LAYERS
        from asic.gdsii import parse_gdsii_structures
        from asic.place_route import _parse_yosys_netlist

        def _sweep_touching_pairs(
            boxes_a: list[list[int]],
            boxes_b: list[list[int]],
            same_list: bool = False,
        ) -> list[tuple[int, int]]:
            b_bins: dict[int, list[tuple[int, int, int, int, int]]] = {}
            for j, bx in enumerate(boxes_b):
                for by in range(bx[1] // 200, bx[3] // 200 + 1):
                    b_bins.setdefault(by, []).append((j, bx[0], bx[1], bx[2], bx[3]))
            pairs: list[tuple[int, int]] = []
            for i, ax in enumerate(boxes_a):
                ax0, ay0, ax1, ay1 = ax
                seen: set[int] = set()
                for by in range(ay0 // 200, ay1 // 200 + 1):
                    for j, bx0, by0, bx1, by1 in b_bins.get(by, ()):
                        if same_list and j <= i:
                            continue
                        if j not in seen and ax0 <= bx1 and ax1 >= bx0 and ay0 <= by1 and ay1 >= by0:
                            seen.add(j)
                            pairs.append((i, j))
            return pairs

        latest_m3 = (BUILD_DIR / "latest_m3.txt").read_text(encoding="utf-8").strip()
        m3_dir = BUILD_DIR / latest_m3
        summary = json.loads((m3_dir / "summary_m3.json").read_text(encoding="utf-8"))

        l_m1 = GDS_LAYERS["MET1"]
        l_v1 = GDS_LAYERS["VIA1"]
        l_m2 = GDS_LAYERS["MET2"]
        l_v2 = GDS_LAYERS["VIA2"]
        l_m3 = GDS_LAYERS["MET3"]

        for d in summary["asic"]["dies"]:
            did = d["die_id"]
            gds_b = (m3_dir / d["paths"]["gds"]).read_bytes()
            die_j = json.loads((m3_dir / d["paths"]["layout_json"]).read_text(encoding="utf-8"))
            nl_path = m3_dir / "asic" / "dies" / f"{did}.cmos.json"
            _cells_nl, _pins_nl, nets_nl = _parse_yosys_netlist(nl_path, d["top_module"])

            parsed = parse_gdsii_structures(gds_b)
            top_st = parsed["structures"][parsed["top_structures"][-1]]

            m1_boxes: list[list[int]] = []
            for sr in top_st["srefs"]:
                st = parsed["structures"][sr["sname"]]
                sx, sy = int(sr["x"]), int(sr["y"])
                for b in st["boundaries"]:
                    if (b["layer"], b["datatype"]) == l_m1:
                        x0, y0, x1, y1 = b["bbox"]
                        if (x1 - x0) == 220 and (y1 - y0) == 220:
                            m1_boxes.append([sx + x0, sy + y0, sx + x1, sy + y1])

            v1_boxes: list[list[int]] = []
            m2_boxes: list[list[int]] = []
            v2_boxes: list[list[int]] = []
            m3_boxes: list[list[int]] = []
            for b in top_st["boundaries"]:
                lp = (b["layer"], b["datatype"])
                if lp == l_v1:
                    v1_boxes.append(b["bbox"])
                elif lp == l_m2:
                    m2_boxes.append(b["bbox"])
                elif lp == l_v2:
                    v2_boxes.append(b["bbox"])
                elif lp == l_m3:
                    m3_boxes.append(b["bbox"])

            off_m1 = 0
            off_v1 = off_m1 + len(m1_boxes)
            off_m2 = off_v1 + len(v1_boxes)
            off_v2 = off_m2 + len(m2_boxes)
            off_m3 = off_v2 + len(v2_boxes)
            parent = list(range(off_m3 + len(m3_boxes)))

            def _find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def _union(a: int, b: int) -> None:
                ra, rb = _find(a), _find(b)
                if ra != rb:
                    parent[rb] = ra

            v1_m2 = _sweep_touching_pairs(v1_boxes, m2_boxes)
            landed_v1 = {i for i, _ in v1_m2}
            self.assertEqual(len(v1_boxes) - len(landed_v1), 0, f"Unlanded VIA1 in raw GDS on {did}")

            for i, j in _sweep_touching_pairs(m1_boxes, v1_boxes):
                _union(off_m1 + i, off_v1 + j)
            for i, j in v1_m2:
                _union(off_v1 + i, off_m2 + j)
            for i, j in _sweep_touching_pairs(m2_boxes, m2_boxes, same_list=True):
                _union(off_m2 + i, off_m2 + j)
            for i, j in _sweep_touching_pairs(v2_boxes, m2_boxes):
                _union(off_v2 + i, off_m2 + j)
            for i, j in _sweep_touching_pairs(v2_boxes, m3_boxes):
                _union(off_v2 + i, off_m3 + j)
            for i, j in _sweep_touching_pairs(m3_boxes, m3_boxes, same_list=True):
                _union(off_m3 + i, off_m3 + j)

            inst_by_id = {str(inst["id"]): inst for inst in die_j["instances"]}
            pin_by_name = {p["name"]: p for p in die_j["pins"]}

            def _point_comp(px: int, py: int, layer: str) -> int | None:
                if layer == "MET1":
                    arr, off = m1_boxes, off_m1
                elif layer == "MET2":
                    arr, off = m2_boxes, off_m2
                else:
                    arr, off = m3_boxes, off_m3
                for idx_b, bx in enumerate(arr):
                    if bx[0] <= px <= bx[2] and bx[1] <= py <= bx[3]:
                        return _find(off + idx_b)
                return None

            open_nets = 0
            comp_to_nids: dict[int, set[int]] = {}
            for nid, net in nets_nl.items():
                terms: list[tuple[int, int, str]] = []
                if net.driver_io and net.driver_io in pin_by_name:
                    p = pin_by_name[net.driver_io]
                    terms.append((p["x"], p["y"], p["layer"]))
                elif net.driver_cell:
                    inst = inst_by_id[str(net.driver_cell[0])]
                    ps = CELL_LIBRARY[inst["cell"]].pins[net.driver_cell[1]]
                    terms.append((inst["x"] + ps.x_nm, inst["y"] + ps.y_nm, "MET1"))
                for scid, spin in net.cell_sinks:
                    inst = inst_by_id[str(scid)]
                    ps = CELL_LIBRARY[inst["cell"]].pins[spin]
                    terms.append((inst["x"] + ps.x_nm, inst["y"] + ps.y_nm, "MET1"))
                for io_s in net.io_sinks:
                    if io_s in pin_by_name:
                        p = pin_by_name[io_s]
                        terms.append((p["x"], p["y"], p["layer"]))
                terms = list(dict.fromkeys(terms))
                if len(terms) < 2:
                    continue
                comps = {_point_comp(tx, ty, tl) for tx, ty, tl in terms}
                if None in comps or len(comps) != 1:
                    open_nets += 1
                for c_id in comps:
                    if c_id is not None:
                        comp_to_nids.setdefault(c_id, set()).add(nid)

            shorted_comps = sum(1 for s in comp_to_nids.values() if len(s) > 1)
            self.assertEqual(open_nets, 0, f"Open nets in raw GDS 3D LVS on {did}: {open_nets}")
            self.assertEqual(shorted_comps, 0, f"Inter-net shorts in raw GDS 3D LVS on {did}: {shorted_comps}")


if __name__ == "__main__":
    unittest.main()
