"""Does a centered FSK threshold recover Mute? Run python3 -m sdr.compare_center after run_m2.py.

Replay all four Python decision cores with the same fixed symbol timing and
glitch blanking disabled. The Studio's full LogicNet receiver enables both
timing recovery and blanking, so this measures a different configuration.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from typing import Callable

from checks.pareto_m2 import build_waterfall_episodes, make_arch_specs
from sdr.dsp_ref import CoreDecision, classical_core_decide, simulate_receiver_stream
from sdr.protocol import ARCH_CLASSICAL, ARCH_GBDT, ARCH_LOGICNET, DEFAULT_DEVICE_ID, MOD_FSK2, MOD_IDLE


def centered_core_decide(w: dict[str, int], locked_mod: int = MOD_IDLE) -> CoreDecision:
    """Feed only comparator c7 (the FSK bit decision) the existing centered signal."""
    return classical_core_decide({**w, "raw_dphi_sum16": w["f4_dphi_rel"]}, locked_mod)


def score_packet(
    iq: list[tuple[int, int]], width: int, button_id: int, mod_id: int,
    core: Callable[[dict[str, int], int], CoreDecision],
) -> str:
    """Apply the waterfall's final valid frame, CRC, command and modulation checks."""
    trace = simulate_receiver_stream(
        iq, width=width, core_fn=core, dynamic_timing=False, glitch_blanking=False
    )
    frame = next((r for r in reversed(trace) if r["frame_valid"]), None)
    if not frame or not frame["crc_ok"]:
        return "miss"
    if frame["rx_device"] != DEFAULT_DEVICE_ID or frame["rx_button"] != button_id:
        return "false_accept"
    return "exact" if frame["locked_mod"] == mod_id else "miss"


def main() -> None:
    from serve import load_verified_bundle

    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        files, ctx = load_verified_bundle()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    specs = make_arch_specs(
        json.loads(files["/data_m2/gbdt_model.json"]),
        json.loads(files["/data_m2/logicnet_model.json"]),
        ctx.run_dir / "cores",
    )
    cores = {
        "raw": classical_core_decide,
        "centered": centered_core_decide,
        "gbdt": specs[ARCH_GBDT]["core_fn"],
        "logicnet": specs[ARCH_LOGICNET]["core_fn"],
    }
    mute = json.loads(files["/data_m2/scenarios/cfo_fsk_mute.json"])
    trace = mute["traces"][ARCH_CLASSICAL]
    iq = list(zip(trace["i_in"], trace["q_in"], strict=True))
    width = mute["adc_width"]
    episodes = build_waterfall_episodes(trials_per_mod=5)
    report = {}
    fsk_hits = []
    for name, core in cores.items():
        results = [
            score_packet(ep["iq_by_width"][width], width, ep["button_id"], ep["mod_id"], core)
            for ep in episodes
        ]
        hits = [result == "exact" for ep, result in zip(episodes, results, strict=True)
                if ep["mod_id"] == MOD_FSK2]
        fsk_hits.append(hits)
        report[name] = {
            "cfo_fsk_mute": score_packet(iq, width, mute["button_id"], mute["mod_id"], core),
            "fsk_exact": sum(hits),
            "total_exact": results.count("exact"),
            "false_accepts": results.count("false_accept"),
        }

    # Equal totals can hide one recovered packet and one new miss.
    groups = Counter(
        tuple(name for name, hit in zip(cores, row, strict=True) if hit)
        for row in zip(*fsk_hits, strict=True)
    )
    print(json.dumps({
        "run_id": ctx.run_id, "adc_bits": width, "fixed_timing": True, "glitch_blanking": False,
        "fsk_packets": groups.total(), "total_packets": len(episodes), "python_replay": report,
        "fsk_exact_groups": [{"receivers": names, "packets": n} for names, n in groups.items()],
    }, indent=2))


if __name__ == "__main__":
    main()
