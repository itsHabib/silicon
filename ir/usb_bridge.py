"""Mac USB Serial Bridge, Pronto-Hex Codec & Raw Pulse Converters (ir/usb_bridge.py).

Pure-stdlib macOS `/dev/cu.usbserial*` & `/dev/cu.usbmodem*` non-blocking serial
bridge (`termios` / `select` — zero `pyserial` dependency), Philips Pronto Hex
(`0000 006D ...`) encoder/decoder, flexible CSV/JSON/Pronto user input parser,
and `62.5 kHz` (`16.0 us`) hardware tick-stream converters.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import select
import termios
import time
import tty
from typing import Any, Iterator, Mapping, Sequence

from .protocols import CARRIER_HZ_DEFAULT, NOMINAL_TRAIL_SPACE_US, pulses_us_to_tick_stream, tick_stream_to_pulses_us

PRONTO_CLOCK_HZ: float = 4_145_146.0  # Philips Pronto 4.145146 MHz carrier reference crystal

_BAUD_MAP: dict[int, int] = {
    9600: termios.B9600,
    19200: termios.B19200,
    38400: termios.B38400,
    57600: termios.B57600,
    115200: termios.B115200,
    230400: termios.B230400,
}


def list_macos_usb_serial_ports(dev_root: str | Path = "/dev") -> list[dict[str, Any]]:
    """Scan `/dev/cu.usbserial*` and `/dev/cu.usbmodem*` safely without opening/blocking."""
    root = Path(dev_root)
    if not root.is_dir():
        return []

    found: list[dict[str, Any]] = []
    for pattern, kind in (("cu.usbserial*", "usbserial"), ("cu.usbmodem*", "usbmodem")):
        for entry in sorted(root.glob(pattern)):
            name = entry.name
            found.append({
                "device": str(entry),
                "name": name,
                "kind": kind,
                "likely_nano": kind == "usbserial" or "usbmodem" in name,
            })
    found.sort(key=lambda item: str(item["device"]))
    return found


def _configure_posix_serial(fd: int, baud: int = 115200) -> None:
    """Configure raw 8N1 POSIX `termios` attributes without DTR hangup blocking."""
    if baud not in _BAUD_MAP:
        raise ValueError(f"Unsupported baud rate {baud}; expected one of {sorted(_BAUD_MAP)}")
    speed = _BAUD_MAP[baud]
    tty.setraw(fd, when=termios.TCSANOW)
    attrs = termios.tcgetattr(fd)
    attrs[0] = 0  # iflag
    attrs[1] = 0  # oflag
    attrs[2] = (termios.CS8 | termios.CREAD | termios.CLOCAL) & (~getattr(termios, "HUPCL", 0))  # cflag: 8N1, local, no DTR drop on close
    attrs[3] = 0  # lflag
    attrs[4] = speed  # ispeed
    attrs[5] = speed  # ospeed
    attrs[6][termios.VMIN] = 0
    attrs[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSANOW, attrs)


class _NanoPort:
    """Keep one descriptor and preserve events that share a USB read with the reply."""

    def __init__(self, fd: int, timeout_s: float):
        self.fd = fd
        self.timeout_s = timeout_s
        self.buf = bytearray()

    def _write(self, payload: dict[str, Any]) -> None:
        line = (json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n").encode()
        while line:
            if not select.select([], [self.fd], [], self.timeout_s)[1]:
                raise TimeoutError("Timed out writing a command to the Nano")
            n = os.write(self.fd, line)
            if not n:
                raise OSError("Nano disconnected during write")
            line = line[n:]

    def _read(self, deadline: float) -> dict[str, Any]:
        while time.monotonic() < deadline:
            if b"\n" not in self.buf:
                if len(self.buf) > 4096:
                    raise ValueError("Oversized serial event")
                remaining = max(0.0, deadline - time.monotonic())
                if not select.select([self.fd], [], [], remaining)[0]:
                    break
                chunk = os.read(self.fd, 512)
                if not chunk:
                    raise OSError("Nano disconnected during read")
                self.buf.extend(chunk)
                continue
            raw, _, self.buf = self.buf.partition(b"\n")
            line = raw.strip()
            if line.startswith(b"{") and line.endswith(b"}"):
                msg = json.loads(line)
                if isinstance(msg, dict):
                    return msg
        raise TimeoutError("Timed out waiting for the Nano. Check the port and bench sketch.")

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        wire = dict(payload)
        if isinstance(wire.get("pulses_us"), (list, tuple)):
            wire["pulses_us"] = [round(_coerce_pulse_us(v)) for v in wire["pulses_us"]]
        self._write(wire)
        deadline = time.monotonic() + self.timeout_s
        retry_ping = wire.get("cmd") == "ping"
        while True:
            msg = self._read(deadline)
            if msg.get("event") == "ir_capture" or (msg.get("event") == "pong" and wire.get("cmd") != "ping"):
                continue
            if msg.get("event") != "boot":
                return msg
            # A USB reset may eat the first ping. Never send a second blast.
            if not retry_ping:
                raise OSError("Nano reset during the command. No automatic retry.")
            retry_ping = False
            self._write(wire)
            deadline = time.monotonic() + self.timeout_s

    def identify(self) -> None:
        reply = self.request({"cmd": "ping"})
        if reply.get("event") != "pong" or reply.get("bench") != 2 or reply.get("tx_pin") != 3:
            raise ValueError("Expected the current crunchlabs_ir_bench sketch with D3 output")

    def capture(self, timeout_s: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        msg = self._read(deadline)
        while msg.get("event") == "pong":  # A delayed reply to a pre-boot ping.
            msg = self._read(deadline)
        if msg.get("event") != "ir_capture":
            raise ValueError("Expected one ir_capture event from the Nano")
        return msg


@contextmanager
def nano_port(
    device_path: str | Path, *, baud: int = 115200, timeout_s: float = 3.2, settle_s: float = 0.05
) -> Iterator[_NanoPort]:
    """Open once so a DTR reset cannot separate a ping and its subsequent command."""
    fd = os.open(device_path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        _configure_posix_serial(fd, baud=baud)
        termios.tcflush(fd, termios.TCIFLUSH)
        if settle_s > 0.0:
            time.sleep(settle_s)
        yield _NanoPort(fd, max(0.05, float(timeout_s)))
    finally:
        os.close(fd)


def send_nano_json_command(
    device_path: str | Path,
    payload: dict[str, Any],
    *,
    baud: int = 115200,
    timeout_s: float = 1.5,
    settle_s: float = 0.05,
    handshake: bool = False,
) -> dict[str, Any]:
    """Exchange one command. A handshake before a blast absorbs a possible USB reset."""
    with nano_port(device_path, baud=baud, timeout_s=timeout_s, settle_s=settle_s) as board:
        if not handshake or payload.get("cmd") != "blast":
            return board.request(payload)
        board.identify()
        reply = board.request(payload)
        if (reply.get("event") != "blast_done" or reply.get("tx_pin") != 3
                or reply.get("khz") != payload.get("khz", 38)
                or reply.get("count") != len(payload["pulses_us"])):
            raise ValueError("Replay unconfirmed. Check the device before retrying.")
        return reply


def pulses_us_to_pronto_hex(
    pulses_us: Sequence[float],
    *,
    carrier_hz: int = CARRIER_HZ_DEFAULT,
) -> str:
    """Encode `[mark0, space0, ...]` us into standard learned Pronto Hex (`0000 006D ...`)."""
    if not pulses_us:
        raise ValueError("pulses_us must be non-empty")
    hz = int(carrier_hz)
    if not (20_000 <= hz <= 60_000):
        raise ValueError(f"carrier_hz {hz} must be in 20..60 kHz")

    clean = [float(p) for p in pulses_us]
    if any(p <= 0.0 for p in clean):
        raise ValueError("All pulse durations in pulses_us must be > 0")
    if (len(clean) % 2) == 1:
        clean.append(NOMINAL_TRAIL_SPACE_US)

    freq_code = max(1, int(round(PRONTO_CLOCK_HZ / float(hz))))
    eff_carrier_hz = PRONTO_CLOCK_HZ / float(freq_code)
    num_pairs = len(clean) // 2
    if num_pairs > 0xFFFF:
        raise ValueError(f"Too many Pronto pairs: {num_pairs}")

    words: list[int] = [0x0000, freq_code, num_pairs, 0x0000]
    for dur_us in clean:
        cycles = max(1, min(0xFFFF, int(round(dur_us * eff_carrier_hz / 1_000_000.0))))
        words.append(cycles)
    return " ".join(f"{w:04X}" for w in words)


def pronto_hex_to_pulses_us(pronto_hex: str) -> dict[str, Any]:
    """Parse learned Pronto Hex (`0000 006D ...`) back into `carrier_hz` and `pulses_us`."""
    tokens = pronto_hex.strip().split()
    if len(tokens) < 6:
        raise ValueError("Pronto Hex requires at least 6 four-digit hex words")
    if any(not re.fullmatch(r"[0-9A-Fa-f]{4}", tok) for tok in tokens):
        raise ValueError("Every Pronto Hex word must be an exact 4-digit hexadecimal token")

    words = [int(tok, 16) for tok in tokens]
    if words[0] != 0x0000:
        raise ValueError(f"Only learned modulated Pronto Hex (0000) is supported, got {words[0]:04X}")
    freq_code = words[1]
    if freq_code <= 0:
        raise ValueError("Pronto frequency divisor word must be > 0")

    seq1_pairs = words[2]
    seq2_pairs = words[3]
    total_pairs = seq1_pairs + seq2_pairs
    expected_words = 4 + 2 * total_pairs
    if total_pairs <= 0 or len(words) != expected_words:
        raise ValueError(
            f"Pronto pair count mismatch: header declares {total_pairs} pairs "
            f"({expected_words} words), got {len(words)} words"
        )

    carrier_hz = PRONTO_CLOCK_HZ / float(freq_code)
    carrier_hz_int = int(round(carrier_hz))
    if not (20_000 <= carrier_hz_int <= 60_000):
        raise ValueError(f"Pronto carrier_hz {carrier_hz_int} must be in 20..60 kHz")
    us_per_cycle = 1_000_000.0 / carrier_hz
    pulses_us = [round(w * us_per_cycle, 1) for w in words[4:]]
    return {
        "carrier_hz": carrier_hz_int,
        "freq_word": f"{freq_code:04X}",
        "pair_count": total_pairs,
        "pulses_us": pulses_us,
    }


def _coerce_pulse_us(item: Any) -> float:
    if isinstance(item, bool) or not isinstance(item, (int, float, str)):
        raise ValueError(f"Invalid pulse duration element: {item!r}")
    val = abs(float(item))
    if not math.isfinite(val) or val <= 0.0 or val > 250_000.0:
        raise ValueError(f"Pulse duration must be finite in (0, 250000] us, got {item!r}")
    return val


def parse_user_pulses_us(raw_input: str | Sequence[float] | Mapping[str, Any]) -> list[float]:
    """Parse user IR timing from JSON array/object, Pronto Hex (`0000 006D ...`), or CSV/LIRC text."""
    if isinstance(raw_input, dict):
        if "pulses_us" not in raw_input or not isinstance(raw_input["pulses_us"], (list, tuple)):
            raise ValueError("Mapping input must contain a 'pulses_us' array")
        vals = [_coerce_pulse_us(x) for x in raw_input["pulses_us"]]
    elif isinstance(raw_input, (list, tuple)):
        vals = [_coerce_pulse_us(x) for x in raw_input]
    elif isinstance(raw_input, str):
        s = raw_input.strip()
        if not s:
            raise ValueError("Empty pulse string")
        if s.startswith("[") or s.startswith("{"):
            parsed = json.loads(s)
            if not isinstance(parsed, (list, dict)):
                raise ValueError("JSON pulse input must be an array or object")
            return parse_user_pulses_us(parsed)
        # Check Pronto Hex (`0000 XXXX YYYY ZZZZ ...`)
        toks = s.split()
        if (
            len(toks) >= 6
            and toks[0] == "0000"
            and all(re.fullmatch(r"[0-9A-Fa-f]{4}", t) for t in toks)
        ):
            vals = [_coerce_pulse_us(x) for x in pronto_hex_to_pulses_us(s)["pulses_us"]]
        else:
            # CSV / space-separated / signed LIRC (`+9000 -4500 +562 -562`)
            num_tokens = [tok for tok in re.split(r"[\s,;]+", s) if tok]
            if not num_tokens:
                raise ValueError("No numeric pulse durations found")
            vals = [_coerce_pulse_us(tok) for tok in num_tokens]
    else:
        raise ValueError(f"Unsupported raw_input type: {type(raw_input).__name__}")

    if len(vals) < 2:
        raise ValueError(f"Need at least 2 pulse durations (1 mark + 1 space), got {len(vals)}")
    if len(vals) > 256:
        raise ValueError(f"Too many pulse durations ({len(vals)} > 256)")
    if any(not math.isfinite(v) or v <= 0.0 or v > 250_000.0 for v in vals):
        raise ValueError("All pulse durations must be in (0, 250000] us")
    return vals


__all__ = [
    "PRONTO_CLOCK_HZ",
    "list_macos_usb_serial_ports",
    "nano_port",
    "parse_user_pulses_us",
    "pronto_hex_to_pulses_us",
    "pulses_us_to_pronto_hex",
    "pulses_us_to_tick_stream",
    "send_nano_json_command",
    "tick_stream_to_pulses_us",
]
