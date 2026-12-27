"""Frozen Universal Remote RF Packet Protocol & Modulation Constants for Silicon Lab M2.

32-bit Frame Layout (MSB transmitted first):
  [31:24] SYNC_BYTE = 0xD3 (1101_0011)
  [23:16] device_id (default 0x42)
  [15:8]  button_id (0x01..0x08 matching Remote Scan controls)
  [7:0]   CRC-8 (polynomial x^8 + x^2 + x + 1 = 0x07, init 0x00, over [23:8])
"""

from __future__ import annotations

SPS = 16  # Baseband complex I/Q samples per symbol
GUARD_LEAD_SAMPLES = 32
GUARD_TAIL_SAMPLES = 24
PREAMBLE_SYMBOLS = 8

SYNC_BYTE = 0xD3
DEFAULT_DEVICE_ID = 0x42
CRC8_POLY = 0x07
CRC8_INIT = 0x00

# Modulation class codes (3-bit hardware bus mod_class[2:0])
MOD_IDLE = 0
MOD_OOK_PWM = 1
MOD_OOK_MANCH = 2
MOD_FSK2 = 3
MOD_BPSK = 4
MOD_QPSK = 5

MOD_NAMES: dict[int, str] = {
    MOD_IDLE: "IDLE",
    MOD_OOK_PWM: "OOK_PWM",
    MOD_OOK_MANCH: "OOK_MANCH",
    MOD_FSK2: "FSK2",
    MOD_BPSK: "BPSK",
    MOD_QPSK: "QPSK",
}
MOD_BY_NAME: dict[str, int] = {v: k for k, v in MOD_NAMES.items()}

# Remote button codes matching Silicon Lab Remote Scan 8-key layout
BUTTONS: dict[int, str] = {
    0x01: "POWER",
    0x02: "MUTE",
    0x03: "VOL_UP",
    0x04: "VOL_DOWN",
    0x05: "CH_UP",
    0x06: "CH_DOWN",
    0x07: "OK",
    0x08: "HOME",
}
BUTTON_BY_NAME: dict[str, int] = {v: k for k, v in BUTTONS.items()}

# Competing hardware architectures
ARCH_CLASSICAL = "classical_slicer"
ARCH_GBDT = "gbdt_ensemble"
ARCH_LOGICNET = "lut_logicnet_fsm"
ARCHITECTURES = (ARCH_CLASSICAL, ARCH_GBDT, ARCH_LOGICNET)

SUPPORTED_WIDTHS = (10, 6, 4)

# Balanced 8-symbol wakeup preambles (zero net DC frequency bias for CFO lock + immediate t=0 carrier onset)
# Note: OOK_MANCH uses G.E. Thomas RF convention (1 = HIGH->LOW, 0 = LOW->HIGH) so leading '1' rises at t=0.
PREAMBLE_BITS_1B: tuple[int, ...] = (1, 0, 1, 0, 1, 0, 1, 0)
# For pi/4-DQPSK: dibit (0,0) = +45 deg (+32 brads), dibit (1,0) = -45 deg (-32 brads) -> net 0 CFO bias!
PREAMBLE_DIBITS_2B: tuple[tuple[int, int], ...] = (
    (0, 0), (1, 0), (0, 0), (1, 0), (0, 0), (1, 0), (0, 0), (1, 0),
)

# Gray-coded pi/4-DQPSK differential phase increments in 8-bit brads (256 brads = 2*pi)
QPSK_DIBIT_TO_BRADS: dict[tuple[int, int], int] = {
    (0, 0): 32,    # +45 deg (+pi/4):   cos > 0, sin > 0
    (0, 1): 96,    # +135 deg (+3pi/4): cos < 0, sin > 0
    (1, 1): -96,   # -135 deg (-3pi/4): cos < 0, sin < 0
    (1, 0): -32,   # -45 deg (-pi/4):   cos > 0, sin < 0
}

# Acoustic Over-the-Air Quadrature SDR parameters
ACOUSTIC_SAMPLE_RATE = 48_000
ACOUSTIC_CARRIER_HZ = 9_600
ACOUSTIC_DECIMATION = 12  # 48,000 / 12 = 4,000 Hz complex baseband -> 250 Baud at SPS=16


def crc8_step_bit(crc: int, bit: int) -> int:
    """One MSB-first serial LFSR clock step for x^8 + x^2 + x + 1 (0x07)."""
    fb = ((crc >> 7) & 1) ^ (bit & 1)
    nxt = ((crc << 1) & 0xFF) ^ (CRC8_POLY if fb else 0)
    return nxt


def crc8_07(payload_bytes: bytes | list[int] | tuple[int, ...]) -> int:
    """Compute CRC-8 (poly 0x07, init 0x00) MSB-first over byte sequence."""
    crc = CRC8_INIT
    for byte in payload_bytes:
        b = int(byte) & 0xFF
        for shift in range(7, -1, -1):
            crc = crc8_step_bit(crc, (b >> shift) & 1)
    return crc


def pack_frame_32(button_id: int, device_id: int = DEFAULT_DEVICE_ID) -> tuple[int, list[int]]:
    """Build 32-bit Universal Remote frame (int, 32 MSB-first bits)."""
    dev = int(device_id) & 0xFF
    btn = int(button_id) & 0xFF
    crc = crc8_07((dev, btn))
    word = ((SYNC_BYTE & 0xFF) << 24) | (dev << 16) | (btn << 8) | crc
    bits = [(word >> shift) & 1 for shift in range(31, -1, -1)]
    return word, bits


def unpack_frame_32(word_or_bits: int | list[int] | tuple[int, ...]) -> dict[str, int | str | bool]:
    """Decode a 32-bit word or 32-bit MSB-first sequence and check sync + CRC-8."""
    if isinstance(word_or_bits, int):
        word = word_or_bits & 0xFFFFFFFF
    else:
        if len(word_or_bits) != 32:
            raise ValueError(f"Expected 32 bits, got {len(word_or_bits)}")
        word = 0
        for b in word_or_bits:
            word = (word << 1) | (int(b) & 1)
    sync = (word >> 24) & 0xFF
    dev = (word >> 16) & 0xFF
    btn = (word >> 8) & 0xFF
    rx_crc = word & 0xFF
    calc_crc = crc8_07((dev, btn))
    crc_ok = rx_crc == calc_crc
    return {
        "word_hex": f"0x{word:08X}",
        "sync": sync,
        "sync_ok": sync == SYNC_BYTE,
        "device_id": dev,
        "button_id": btn,
        "button_name": BUTTONS.get(btn, f"UNKNOWN_0x{btn:02X}"),
        "rx_crc": rx_crc,
        "calc_crc": calc_crc,
        "crc_ok": crc_ok,
        "valid_packet": (sync == SYNC_BYTE) and crc_ok,
    }


def frame_to_dibits(bits: list[int] | tuple[int, ...]) -> list[tuple[int, int]]:
    """Pair MSB-first bits into 2-bit symbols (b_hi, b_lo) for pi/4-DQPSK."""
    if len(bits) % 2 != 0:
        raise ValueError("Bit count must be even for QPSK dibits")
    return [(int(bits[i]) & 1, int(bits[i + 1]) & 1) for i in range(0, len(bits), 2)]
