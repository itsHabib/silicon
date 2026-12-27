"""Record, inspect and replay one 38 kHz TV button on a classic Nano."""
from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import stat
import termios

from .dsp_ir_ref import classical_ir_core_decide, simulate_ir_stream
from .protocols import (
    IR_BUTTONS, IR_PROTO_NAMES, IR_PROTO_NEC, IR_PROTO_SAMSUNG32, MUTE,
    encode_remote_button_pulses_us, pulses_us_to_tick_stream,
)
from .train_ir_ai import evaluate_ir_logicnet_python
from .usb_bridge import list_macos_usb_serial_ports, nano_port, send_nano_json_command


def inspect_frame(frame: dict) -> list[int]:
    """Check one complete burst before saving it or opening a port to send it."""
    if not isinstance(frame, dict) or frame.get("khz") != 38:
        raise ValueError("Expected a 38 kHz bench recording")
    p = frame.get("pulses_us")
    if (frame.get("count") != 68 or not isinstance(p, list) or len(p) != 68
            or any(type(x) is not int for x in p)):
        raise ValueError("Need one full NEC or Samsung32 frame of 34 mark/space pairs in whole µs")
    # Guard the original envelope too. The receiver models quantize to 16 µs.
    if not ((3800 <= p[0] <= 5200 or 8000 <= p[0] <= 10000) and 3800 <= p[1] <= 5200
            and all(250 <= x <= 900 for x in p[2::2])
            and all(200 <= x <= 900 or 1300 <= x <= 2100 for x in p[3:-1:2])
            and 7500 <= p[-1] <= 8000):
        raise ValueError("Incomplete or out-of-range timing. Try a single tap closer to the sensor.")

    ticks = pulses_us_to_tick_stream(p)
    model = json.loads(Path(__file__).with_name("ir_logicnet_model.json").read_text(encoding="utf-8"))
    answers = set()
    print(f"34 pairs, {sum(p) / 1000:.1f} ms including the last gap. Assumed carrier 38 kHz.")
    for name, fn in (("Fixed", classical_ir_core_decide),
                     ("LogicNet", partial(evaluate_ir_logicnet_python, model))):
        events = simulate_ir_stream(ticks, core_fn=fn, only_events=True)
        frames = [e for e in events if e["frame_valid"] and e["integrity_ok"]]
        if len(frames) != 1 or frames[0]["rx_proto"] not in (IR_PROTO_NEC, IR_PROTO_SAMSUNG32):
            print(f"{name:<9} rejected")
            continue
        e = frames[0]
        proto, addr, cmd = e["rx_proto"], e["rx_addr"], e["rx_cmd"]
        answers.add((proto, addr, cmd))
        label = f" (example profile {IR_BUTTONS[e['rx_button']]})" if e["rx_button"] else ""
        print(f"{name:<9} {IR_PROTO_NAMES[proto]} address 0x{addr:02X}, command 0x{cmd:02X}{label}")
    if not answers:
        raise ValueError("Neither model verified a complete standard NEC or Samsung32 command")
    if len(answers) > 1:
        raise ValueError("Receiver models disagree. Record a fresh tap.")
    return p


def _check_port(port: str) -> None:
    if port not in {p["device"] for p in list_macos_usb_serial_ports()} or not stat.S_ISCHR(Path(port).stat().st_mode):
        raise ValueError("Choose the bench Nano explicitly from 'python3 -m ir.bench ports'")


def _record(port: str, path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"{path} already exists. Choose a new filename.")
    _check_port(port)
    with nano_port(port) as board:
        board.identify()
        print("Ready. Tap one button on your own 38 kHz NEC or Samsung32 remote within 15 seconds.", flush=True)
        event = board.capture(15.0)
    frame = {"khz": 38, "count": event.get("count"), "pulses_us": event.get("pulses_us")}
    inspect_frame(frame)
    with path.open("x", encoding="utf-8") as f:
        json.dump(frame, f)
        f.write("\n")
    print(f"Saved {path}. No transmission.")


def _replay(port: str, pulses: list[int]) -> None:
    _check_port(port)
    payload = {"cmd": "blast", "khz": 38, "pulses_us": pulses}
    send_nano_json_command(port, payload, timeout_s=3.2, handshake=True)
    print("Nano confirmed one D3 transmission. Check the response on your device.")


def run(args: argparse.Namespace) -> None:
    if args.action == "ports":
        ports = list_macos_usb_serial_ports()
        print("\n".join(p["device"] for p in ports) or "No macOS USB serial ports found.")
    elif args.action == "record":
        _record(args.port, args.file)
    elif args.action == "preview" and args.file is None:
        print("Synthetic Mute. No USB access.")
        demo = encode_remote_button_pulses_us("crunchlabs_nec17", MUTE)
        inspect_frame({"khz": 38, "count": 68, "pulses_us": [round(v) for v in demo["pulses_us"]]})
    else:
        pulses = inspect_frame(json.loads(args.file.read_text(encoding="utf-8")))
        if args.action == "replay":
            _replay(args.port, pulses)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="One TV button on a classic Nano. Standard 38 kHz NEC or Samsung32 only.")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("ports", help="list macOS USB serial ports without opening them")
    preview = actions.add_parser("preview", help="inspect a saved frame or try synthetic Mute, with no USB access")
    preview.add_argument("file", nargs="?", type=Path, help="omit to simulate Mute")
    for action, help_text in (("record", "save a single tap to a new JSON file"),
                              ("replay", "transmit a saved command once to your own device")):
        sub = actions.add_parser(action, help=help_text)
        sub.add_argument("--port", required=True, help="bench Nano path from 'ports'")
        sub.add_argument("file", type=Path, help="recording.json")
    args = parser.parse_args(argv)
    try:
        run(args)
    except (OSError, termios.error, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
