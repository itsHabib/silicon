"""How much survives if we keep just the signs of I and Q? No RF hardware needed.

The simulator tells us which bursts are 2-FSK and where each one starts.
We deliberately use nominal 16-sample windows even under clock drift.
This experiment measures the bit decision in isolation, without acquisition.
"""

from __future__ import annotations

import json

from checks.pareto_m2 import build_waterfall_episodes
from sdr.protocol import GUARD_LEAD_SAMPLES, MOD_FSK2, PREAMBLE_BITS_1B, SPS

# Quadrants in counterclockwise order: (+,+), (-,+), (-,-), (+,-).
# Rows are the previous quadrant, columns the new one. A half-turn is ambiguous.
TURN = (
    (0, 1, 0, -1),
    (-1, 0, 1, 0),
    (0, -1, 0, 1),
    (1, 0, -1, 0),
)


def quadrant(i: int, q: int) -> int:
    """The two sign bits form a Gray code. Treat a zero sample as positive."""
    return (int(q < 0) << 1) | int((i < 0) != (q < 0))


def decode_at_start(iq: list[tuple[int, int]], *, signs_only: bool) -> int:
    """Score rotation within each symbol, then threshold against the alternating preamble."""
    n = len(PREAMBLE_BITS_1B)
    if len(iq) < (n + 32) * SPS:
        raise ValueError("Need an aligned 2-FSK preamble and 32 bits")
    scores = []
    for k in range(n + 32):
        window = iq[k * SPS:(k + 1) * SPS]
        if signs_only:
            codes = [quadrant(i, q) for i, q in window]
            scores.append(sum(TURN[a][b] for a, b in zip(codes, codes[1:])))
        else:
            # Reference keeps amplitudes and uses a signed cross product.
            scores.append(sum(i * qq - q * ii for (i, q), (ii, qq) in zip(window, window[1:])))
    center_sum = sum(scores[:n])
    word = 0
    for score in scores[n:]:
        word = (word << 1) | int(score * n > center_sum)
    return word


def main() -> None:
    packets = [p for p in build_waterfall_episodes(trials_per_mod=5) if p["mod_id"] == MOD_FSK2]
    report = {"packets": len(packets), "bits": len(packets) * 32, "known_start_and_modulation": True}
    for label, signs_only in (("ten_bits_per_component", False), ("one_bit_per_component", True)):
        errors = [
            decode_at_start(p["iq_by_width"][10][GUARD_LEAD_SAMPLES:], signs_only=signs_only)
            ^ p["expected_word"]
            for p in packets
        ]
        report[label] = {"exact_packets": errors.count(0), "bit_errors": sum(e.bit_count() for e in errors)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
