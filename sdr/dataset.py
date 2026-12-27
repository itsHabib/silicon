"""Group-split receiver data and simulated showcase scenarios.

Assign candidate episodes to train (60%), validation (20%) and holdout (20%) by
hashing the group ID:
    `sha256(f"silicon-lab-m2:{episode_group}".encode("utf-8")).digest()`

All ADC widths share one episode ID. Acoustic evaluation also excludes source
recordings already used for fitting or tuning, even under different IDs.
"""

from __future__ import annotations

import hashlib
import random
from typing import Any

from .acoustic import (
    demodulate_wav_to_iq,
    modulate_iq_to_wav_samples,
    simulate_room_acoustic_channel,
    write_wav_bytes,
)
from .channel import ChannelConfig, apply_channel
from .dsp_ref import CoreDecision, DspState, PacketFsmState, classical_core_decide, simulate_receiver_stream
from .modulator import modulate_burst
from .protocol import (
    ACOUSTIC_CARRIER_HZ,
    ACOUSTIC_DECIMATION,
    ACOUSTIC_SAMPLE_RATE,
    BUTTONS,
    DEFAULT_DEVICE_ID,
    MOD_BPSK,
    MOD_FSK2,
    MOD_IDLE,
    MOD_NAMES,
    MOD_OOK_MANCH,
    MOD_OOK_PWM,
    MOD_QPSK,
    PREAMBLE_SYMBOLS,
    SPS,
    SUPPORTED_WIDTHS,
    pack_frame_32,
)

ACTIVE_MODS: tuple[int, ...] = (
    MOD_OOK_PWM,
    MOD_OOK_MANCH,
    MOD_FSK2,
    MOD_BPSK,
    MOD_QPSK,
)
BUTTON_IDS: tuple[int, ...] = tuple(sorted(BUTTONS.keys()))

DATASET_FEATURE_KEYS: tuple[str, ...] = (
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
    "inst_spike",
)


def assign_group_split(episode_group: str) -> str:
    """Deterministically assign `episode_group` to `train` (60%), `val` (20%), or `holdout` (20%)."""
    digest = hashlib.sha256(f"silicon-lab-m2:{episode_group}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % 1000
    if bucket < 600:
        return "train"
    if bucket < 800:
        return "val"
    return "holdout"


def verify_zero_group_leakage(records: list[dict[str, Any]]) -> dict[str, int]:
    """Check episode IDs and acoustic source recordings across splits."""
    groups_by_split: dict[str, set[str]] = {
        "train": set(),
        "val": set(),
        "holdout": set(),
    }
    sources: dict[str, str] = {}
    for rec in records:
        sp = str(rec["split"])
        if sp not in groups_by_split:
            raise ValueError(f"Unexpected split={sp!r}")
        groups_by_split[sp].add(str(rec["group_id"]))
        if "source_sha256" in rec:
            source = rec["source_sha256"]
            if sources.setdefault(source, sp) != sp:
                raise AssertionError("Acoustic source reused across splits")

    tr_val = groups_by_split["train"] & groups_by_split["val"]
    tr_ho = groups_by_split["train"] & groups_by_split["holdout"]
    val_ho = groups_by_split["val"] & groups_by_split["holdout"]
    if tr_val or tr_ho or val_ho:
        raise AssertionError(
            f"Group leakage detected! train&val={len(tr_val)}, "
            f"train&holdout={len(tr_ho)}, val&holdout={len(val_ho)}"
        )
    return {sp: len(gset) for sp, gset in groups_by_split.items()}


def _extract_feature_dict(w_out: dict[str, int]) -> dict[str, int]:
    return {k: int(w_out[k]) for k in DATASET_FEATURE_KEYS}


def _step_and_collect_episode_records(
    *,
    iq_int: list[tuple[int, int]],
    width: int,
    split: str,
    group_id: str,
    true_mod: int,
    true_ood: int,
    button_id: int,
    snr_db: float,
    cfo_brads: float,
    echo_amp: float,
    ook_pedestal: float,
    lead_guard: int,
    symbol_labels: list[tuple[int, int]],
) -> list[dict[str, Any]]:
    """Step `DspState(width)` matching hardware lifecycle and sample decision-strobe records."""
    dsp = DspState(width=width)
    records: list[dict[str, Any]] = []

    if true_ood == 1:
        # Jammer / wideband OOD episode: sample every 16 cycles after 48-cycle tracker warmup
        strobe_set = set(range(lead_guard + 31, len(iq_int) - 16, SPS))
        for idx, (i_val, q_val) in enumerate(iq_int):
            w_out = dsp.outputs()
            if idx in strobe_set and (w_out["f5_dphi_mad"] >= 380 or w_out["inst_spike"] == 1):
                records.append({
                    "split": split,
                    "group_id": group_id,
                    "width": width,
                    "true_mod": MOD_IDLE,
                    "true_b1": 0,
                    "true_b0": 0,
                    "true_ood": 1,
                    "button_id": 0,
                    "sym_idx": (idx - lead_guard) // SPS,
                    "is_preamble": 0,
                    "snr_db": round(float(snr_db), 3),
                    "cfo_brads": round(float(cfo_brads), 3),
                    "echo_amp": round(float(echo_amp), 3),
                    "ook_pedestal": round(float(ook_pedestal), 3),
                    "features": _extract_feature_dict(w_out),
                })
            dsp.step(0, 1, i_val, q_val, freeze_trackers=0, carrier_active=1)
        return records

    if true_mod == MOD_IDLE:
        # Silent ambient noise episode: trackers stay in idle decay mode (`carrier_active=0`)
        strobe_set = set(range(lead_guard + 15, len(iq_int) - 16, SPS))
        for idx, (i_val, q_val) in enumerate(iq_int):
            w_out = dsp.outputs()
            if idx in strobe_set:
                records.append({
                    "split": split,
                    "group_id": group_id,
                    "width": width,
                    "true_mod": MOD_IDLE,
                    "true_b1": 0,
                    "true_b0": 0,
                    "true_ood": 0,
                    "button_id": 0,
                    "sym_idx": (idx - lead_guard) // SPS,
                    "is_preamble": 0,
                    "snr_db": round(float(snr_db), 3),
                    "cfo_brads": round(float(cfo_brads), 3),
                    "echo_amp": round(float(echo_amp), 3),
                    "ook_pedestal": round(float(ook_pedestal), 3),
                    "features": _extract_feature_dict(w_out),
                })
            dsp.step(0, 1, i_val, q_val, freeze_trackers=0, carrier_active=0)
        return records

    # Active modulated packet burst:
    # Step `DspState` alongside `PacketFsmState(dynamic_timing=True)` so symbol decision
    # strobes match the exact post-edge 16-sample hardware window (including CDR phase nudges
    # under fractional TX symbol clock drift) with zero label leakage into DSP registers.
    n_syms = len(symbol_labels)
    fsm = PacketFsmState(dynamic_timing=True, glitch_blanking=False)
    sym_idx = 0

    for idx, (i_val, q_val) in enumerate(iq_int):
        w_pre = dsp.outputs()
        if idx < max(0, lead_guard - 2) and fsm.state == 0:
            w_fsm = {**w_pre, "env_onset": 0}
        else:
            w_fsm = w_pre
        cur_b1, cur_b0 = symbol_labels[sym_idx] if sym_idx < n_syms else (0, 0)
        oracle_core = CoreDecision(
            mod_vote=true_mod,
            bit_b1=int(cur_b1),
            bit_b0=int(cur_b0),
            ood_vote=0,
        )
        freeze = fsm.freeze_trackers
        active = fsm.carrier_active
        fsm.step(0, 1, w_fsm, oracle_core)
        dsp.step(0, 1, i_val, q_val, freeze_trackers=freeze, carrier_active=active)

        if fsm.sym_strobe_pin and sym_idx < n_syms:
            w_out = dsp.outputs()
            if sym_idx >= 2:
                b1, b0 = symbol_labels[sym_idx]
                records.append({
                    "split": split,
                    "group_id": group_id,
                    "width": width,
                    "true_mod": true_mod,
                    "true_b1": int(b1),
                    "true_b0": int(b0),
                    "true_ood": int(w_out["inst_spike"]),
                    "button_id": int(button_id),
                    "sym_idx": sym_idx,
                    "is_preamble": int(sym_idx < PREAMBLE_SYMBOLS),
                    "snr_db": round(float(snr_db), 3),
                    "cfo_brads": round(float(cfo_brads), 3),
                    "echo_amp": round(float(echo_amp), 3),
                    "ook_pedestal": round(float(ook_pedestal), 3),
                    "features": _extract_feature_dict(w_out),
                })
            sym_idx += 1

    return records


def generate_training_dataset(
    seed: int = 20261225,
    episodes_per_mod: int = 45,
    widths: tuple[int, ...] = SUPPORTED_WIDTHS,
) -> list[dict[str, Any]]:
    """Generate leak-free SHA-256 group-split symbol & preamble dataset across widths."""
    if episodes_per_mod < 5:
        raise ValueError(f"episodes_per_mod={episodes_per_mod} must be >= 5")
    for w in widths:
        if w not in SUPPORTED_WIDTHS:
            raise ValueError(f"Unsupported width={w}; expected {SUPPORTED_WIDTHS}")

    rng = random.Random(seed)
    all_records: list[dict[str, Any]] = []

    # 1. Active modulated bursts across all 5 modulations
    for mod_id in ACTIVE_MODS:
        mod_tag = MOD_NAMES[mod_id].lower()
        for ep_idx in range(episodes_per_mod):
            group_id = f"ep_{mod_tag}_{ep_idx:04d}"
            split = assign_group_split(group_id)
            btn_id = BUTTON_IDS[ep_idx % len(BUTTON_IDS)]
            dev_id = DEFAULT_DEVICE_ID if (ep_idx % 5 != 4) else rng.randint(0x01, 0xFE)

            # Stratified physical RF regimes: clean, CFO-stressed, multipath/pedestal, low-SNR, drifted
            regime = ep_idx % 5
            is_ook_mod = mod_id in (MOD_OOK_PWM, MOD_OOK_MANCH)
            drift_pct = (
                rng.uniform(-1.6, 1.6)
                if (mod_id in (MOD_OOK_MANCH, MOD_FSK2) and (ep_idx % 3 == 1))
                else 0.0
            )
            if regime == 0:
                snr_db = rng.uniform(14.0, 20.0)
                cfo_brads = rng.uniform(-2.0, 2.0)
                echo_amp = rng.uniform(0.0, 0.12)
                pedestal = 0.0
            elif regime == 1:
                snr_db = rng.uniform(8.0, 20.0)
                if mod_id == MOD_FSK2 and (ep_idx % 2 == 1):
                    cfo_brads = rng.choice((-1.0, 1.0)) * rng.uniform(10.0, 36.0)
                elif mod_id in (MOD_BPSK, MOD_QPSK):
                    cfo_brads = rng.choice((-1.0, 1.0)) * rng.uniform(3.0, 6.5)
                else:
                    cfo_brads = rng.choice((-1.0, 1.0)) * rng.uniform(3.5, 10.0)
                echo_amp = rng.uniform(0.0, 0.25)
                pedestal = rng.uniform(0.0, 0.12) if is_ook_mod else 0.0
            elif regime == 2:
                snr_db = rng.uniform(8.0, 19.0)
                cfo_lim = 5.5 if mod_id in (MOD_BPSK, MOD_QPSK) else 6.0
                cfo_brads = rng.uniform(-cfo_lim, cfo_lim)
                echo_amp = rng.uniform(0.20, 0.55)
                pedestal = rng.uniform(0.10, 0.22) if is_ook_mod else 0.0
            elif regime == 3:
                snr_db = rng.uniform(0.0, 8.5)
                cfo_lim = 5.5 if mod_id in (MOD_BPSK, MOD_QPSK) else 7.5
                cfo_brads = rng.uniform(-cfo_lim, cfo_lim)
                echo_amp = rng.uniform(0.0, 0.30)
                pedestal = rng.uniform(0.0, 0.16) if is_ook_mod else 0.0
            else:
                snr_db = rng.uniform(3.0, 16.0)
                cfo_lim = 6.2 if mod_id in (MOD_BPSK, MOD_QPSK) else 10.0
                cfo_brads = rng.uniform(-cfo_lim, cfo_lim)
                echo_amp = rng.uniform(0.05, 0.45)
                pedestal = rng.uniform(0.0, 0.22) if is_ook_mod else 0.0

            echo_delay = rng.randint(3, 8)
            echo_phase = rng.uniform(0.0, 6.283185)
            init_phase = rng.uniform(0.0, 6.283185)
            ep_seed = rng.randint(1, 2_000_000_000)

            burst = modulate_burst(
                mod_id=mod_id,
                button_id=btn_id,
                device_id=dev_id,
                amp=0.72,
                clock_drift_pct=drift_pct,
                initial_phase_rad=init_phase,
            )

            # Apply identical physical analog waveform once, then quantize at each ADC width!
            ch_base = apply_channel(
                burst.iq_float,
                ChannelConfig(
                    snr_db=snr_db,
                    cfo_brads=cfo_brads,
                    echo_amp=echo_amp,
                    echo_delay=echo_delay,
                    echo_phase_rad=echo_phase,
                    ook_pedestal=pedestal,
                    adc_width=10,
                    seed=ep_seed,
                ),
            )
            for w in widths:
                if w == 10:
                    iq_w = ch_base.iq_int
                else:
                    iq_w = apply_channel(
                        burst.iq_float,
                        ChannelConfig(
                            snr_db=snr_db,
                            cfo_brads=cfo_brads,
                            echo_amp=echo_amp,
                            echo_delay=echo_delay,
                            echo_phase_rad=echo_phase,
                            ook_pedestal=pedestal,
                            adc_width=w,
                            seed=ep_seed,
                        ),
                    ).iq_int
                all_records.extend(
                    _step_and_collect_episode_records(
                        iq_int=iq_w,
                        width=w,
                        split=split,
                        group_id=group_id,
                        true_mod=mod_id,
                        true_ood=0,
                        button_id=btn_id,
                        snr_db=snr_db,
                        cfo_brads=cfo_brads,
                        echo_amp=echo_amp,
                        ook_pedestal=pedestal,
                        lead_guard=burst.lead_guard,
                        symbol_labels=burst.symbol_labels,
                    )
                )

    # 2. Pure-noise IDLE episodes
    n_idle_eps = max(10, episodes_per_mod // 2)
    for ep_idx in range(n_idle_eps):
        group_id = f"ep_idle_{ep_idx:04d}"
        split = assign_group_split(group_id)
        snr_db = rng.uniform(6.0, 20.0)
        ep_seed = rng.randint(1, 2_000_000_000)
        idle_burst = modulate_burst(MOD_IDLE, idle_symbols=24)
        for w in widths:
            ch_idle = apply_channel(
                idle_burst.iq_float,
                ChannelConfig(snr_db=snr_db, adc_width=w, seed=ep_seed),
            )
            all_records.extend(
                _step_and_collect_episode_records(
                    iq_int=ch_idle.iq_int,
                    width=w,
                    split=split,
                    group_id=group_id,
                    true_mod=MOD_IDLE,
                    true_ood=0,
                    button_id=0,
                    snr_db=snr_db,
                    cfo_brads=0.0,
                    echo_amp=0.0,
                    ook_pedestal=0.0,
                    lead_guard=idle_burst.lead_guard,
                    symbol_labels=[],
                )
            )

    # 3. Wideband Jammer / Out-of-Domain (OOD) anomaly episodes
    n_jam_eps = max(10, episodes_per_mod // 2)
    for ep_idx in range(n_jam_eps):
        group_id = f"ep_jammer_{ep_idx:04d}"
        split = assign_group_split(group_id)
        snr_db = rng.uniform(0.0, 20.0)
        cfo_brads = rng.uniform(-10.0, 10.0)
        ep_seed = rng.randint(1, 2_000_000_000)
        under_mod = ACTIVE_MODS[ep_idx % len(ACTIVE_MODS)] if (ep_idx % 2 == 0) else MOD_IDLE
        base_burst = modulate_burst(under_mod, button_id=BUTTON_IDS[ep_idx % len(BUTTON_IDS)], idle_symbols=24)
        for w in widths:
            ch_jam = apply_channel(
                base_burst.iq_float,
                ChannelConfig(
                    snr_db=snr_db,
                    cfo_brads=cfo_brads,
                    jammer_active=True,
                    impulse_prob=0.08,
                    adc_width=w,
                    seed=ep_seed,
                ),
            )
            all_records.extend(
                _step_and_collect_episode_records(
                    iq_int=ch_jam.iq_int,
                    width=w,
                    split=split,
                    group_id=group_id,
                    true_mod=MOD_IDLE,
                    true_ood=1,
                    button_id=0,
                    snr_db=snr_db,
                    cfo_brads=cfo_brads,
                    echo_amp=0.0,
                    ook_pedestal=0.0,
                    lead_guard=base_burst.lead_guard,
                    symbol_labels=[],
                )
            )

    # 4. Bandlimited 48 kHz (9.6 kHz carrier) Acoustic OTA Quadrature Loopback episodes
    n_ac_eps = max(6, episodes_per_mod // 4)
    # An eight-button deck repeats under fresh episode IDs. Identify its source
    # before applying a room response or quantizing to different ADC widths.
    acoustic: list[tuple[str, str, list[dict[str, Any]]]] = []
    for mod_id in ACTIVE_MODS:
        for ep_idx in range(n_ac_eps):
            group_id = f"ep_acoustic_m{mod_id}_{ep_idx:04d}"
            split = assign_group_split(group_id)
            btn_id = BUTTON_IDS[(mod_id + ep_idx) % len(BUTTON_IDS)]
            ac_burst = modulate_burst(mod_id, button_id=btn_id, device_id=DEFAULT_DEVICE_ID)
            tx_pcm = modulate_iq_to_wav_samples(
                ac_burst.iq_float,
                sample_rate=ACOUSTIC_SAMPLE_RATE,
                carrier_hz=ACOUSTIC_CARRIER_HZ,
                decimation=ACOUSTIC_DECIMATION,
            )
            source = hashlib.sha256(write_wav_bytes(tx_pcm, sample_rate=ACOUSTIC_SAMPLE_RATE)).hexdigest()
            if ep_idx % 2 == 1:
                rx_pcm = simulate_room_acoustic_channel(
                    tx_pcm,
                    reverb_alpha=rng.uniform(0.10, 0.28),
                    reverb_delay_ms=rng.uniform(1.0, 1.8),
                    mic_snr_db=rng.uniform(20.0, 30.0),
                    seed=rng.randint(1, 1_000_000),
                )
            else:
                rx_pcm = tx_pcm
            wav_b = write_wav_bytes(rx_pcm, sample_rate=ACOUSTIC_SAMPLE_RATE)
            episode: list[dict[str, Any]] = []
            for w in widths:
                dem_w = demodulate_wav_to_iq(
                    wav_b,
                    carrier_hz=ACOUSTIC_CARRIER_HZ,
                    decimation=ACOUSTIC_DECIMATION,
                    adc_width=w,
                )
                episode.extend(
                    _step_and_collect_episode_records(
                        iq_int=dem_w.iq_int,
                        width=w,
                        split=split,
                        group_id=group_id,
                        true_mod=mod_id,
                        true_ood=0,
                        button_id=btn_id,
                        snr_db=24.0,
                        cfo_brads=0.0,
                        echo_amp=0.18 if (ep_idx % 2 == 1) else 0.0,
                        ook_pedestal=0.0,
                        lead_guard=ac_burst.lead_guard,
                        symbol_labels=ac_burst.symbol_labels,
                    )
                )
            acoustic.append((split, source, episode))

    # Keep the fitted corpus fixed. Tuning may use only previously unseen
    # sources. Evaluate each remaining recording once, including all widths.
    seen: set[str] = set()
    for partition in ("train", "val", "holdout"):
        for split, source, episode in acoustic:
            if split != partition or (split != "train" and source in seen):
                continue
            seen.add(source)
            for rec in episode:
                rec["source_sha256"] = source
            all_records.extend(episode)

    verify_zero_group_leakage(all_records)
    return all_records


def _summarize_classical_run(
    iq_int: list[tuple[int, int]],
    width: int,
    expected_button: int,
    expected_mod: int,
) -> dict[str, int]:
    trace = simulate_receiver_stream(iq_int, width=width, core_fn=classical_core_decide)
    valid_rows = [row for row in trace if row["frame_valid"] == 1]
    last = valid_rows[-1] if valid_rows else trace[-1]
    crc_ok = int(bool(valid_rows) and last["crc_ok"] == 1)
    exact_match = int(
        crc_ok == 1
        and last["rx_device"] == DEFAULT_DEVICE_ID
        and last["rx_button"] == expected_button
        and last["locked_mod"] == expected_mod
    )
    ood_alert = max(row["ood_alert"] for row in trace) if trace else 0
    return {
        "frame_valid": int(bool(valid_rows)),
        "crc_ok": crc_ok,
        "exact_match": exact_match,
        "rx_button": int(last["rx_button"]),
        "rx_device": int(last["rx_device"]),
        "locked_mod": int(last["locked_mod"]),
        "ood_alert": int(ood_alert),
    }


def build_showcase_scenarios() -> dict[str, dict[str, Any]]:
    """Build deterministic named physical RF & acoustic OTA test bursts for RTL & oscilloscope."""
    scenarios: dict[str, dict[str, Any]] = {}

    def register(
        name: str,
        title: str,
        description: str,
        burst_mod: int,
        button_id: int,
        width: int,
        clock_drift_pct: float,
        ch_cfg: ChannelConfig | None,
        iq_int: list[tuple[int, int]],
        iq_float: list[tuple[float, float]],
        clip_count: int,
        expect_ood: bool = False,
        extra_meta: dict[str, Any] | None = None,
    ) -> None:
        word, _ = pack_frame_32(button_id, DEFAULT_DEVICE_ID)
        classical_summary = _summarize_classical_run(
            iq_int=iq_int,
            width=width,
            expected_button=button_id,
            expected_mod=burst_mod,
        )
        entry: dict[str, Any] = {
            "name": name,
            "title": title,
            "description": description,
            "mod_id": burst_mod,
            "mod_name": MOD_NAMES[burst_mod],
            "button_id": button_id,
            "button_name": BUTTONS.get(button_id, "NONE"),
            "device_id": DEFAULT_DEVICE_ID,
            "expected_word_hex": f"0x{word:08X}" if burst_mod != MOD_IDLE else "0x00000000",
            "adc_width": width,
            "clock_drift_pct": clock_drift_pct,
            "sample_count": len(iq_int),
            "clip_count": clip_count,
            "expect_ood_alert": expect_ood,
            "channel_config": (
                {
                    "snr_db": ch_cfg.snr_db,
                    "cfo_brads": ch_cfg.cfo_brads,
                    "echo_amp": ch_cfg.echo_amp,
                    "echo_delay": ch_cfg.echo_delay,
                    "echo_phase_rad": ch_cfg.echo_phase_rad,
                    "ook_pedestal": ch_cfg.ook_pedestal,
                    "impulse_prob": ch_cfg.impulse_prob,
                    "jammer_active": ch_cfg.jammer_active,
                    "adc_width": ch_cfg.adc_width,
                    "seed": ch_cfg.seed,
                }
                if ch_cfg is not None
                else None
            ),
            "classical_baseline": classical_summary,
            "iq_int": iq_int,
            "iq_float": iq_float,
        }
        if extra_meta:
            entry.update(extra_meta)
        scenarios[name] = entry

    # 1. clean_fsk_mute: high-SNR clean 2-FSK MUTE (0x02) baseline anchor
    b1 = modulate_burst(MOD_FSK2, button_id=0x02)
    cfg1 = ChannelConfig(snr_db=20.0, cfo_brads=0.0, adc_width=10, seed=5)
    out1 = apply_channel(b1.iq_float, cfg1)
    register(
        name="clean_fsk_mute",
        title="Clean 2-FSK · MUTE (20 dB SNR)",
        description="High-SNR 10-bit CPFSK reference burst with zero crystal offset; all three hardware cores decode MUTE (0x02) with CRC-8 OK.",
        burst_mod=MOD_FSK2,
        button_id=0x02,
        width=10,
        clock_drift_pct=0.0,
        ch_cfg=cfg1,
        iq_int=out1.iq_int,
        iq_float=out1.iq_float,
        clip_count=out1.clip_count,
    )

    # 2. cfo_fsk_mute: crystal-offset 2-FSK MUTE (0x02) where both tones shift below DC
    b2 = modulate_burst(MOD_FSK2, button_id=0x02)
    cfg2 = ChannelConfig(
        snr_db=18.0,
        cfo_brads=-34.0,
        echo_amp=0.0,
        adc_width=10,
        seed=5,
    )
    out2 = apply_channel(b2.iq_float, cfg2)
    register(
        name="cfo_fsk_mute",
        title="Crystal-Offset 2-FSK · MUTE (-34 brads/sample CFO)",
        description="A frequency offset of −34 shifts the two tones from −32 and +32 to −66 and −2. Both now sit below the fixed cutoff of zero. The learned circuits can also use the difference from a running estimate of the center frequency.",
        burst_mod=MOD_FSK2,
        button_id=0x02,
        width=10,
        clock_drift_pct=0.0,
        ch_cfg=cfg2,
        iq_int=out2.iq_int,
        iq_float=out2.iq_float,
        clip_count=out2.clip_count,
    )

    # 3. multipath_pwm_power: OOK-PWM POWER (0x01) with diffuse multipath pedestal breaking fixed c5<=185 slicer
    b3 = modulate_burst(MOD_OOK_PWM, button_id=0x01)
    cfg3 = ChannelConfig(
        snr_db=18.0,
        echo_amp=0.38,
        echo_delay=6,
        echo_phase_rad=0.4,
        ook_pedestal=0.20,
        adc_width=10,
        seed=303,
    )
    out3 = apply_channel(b3.iq_float, cfg3)
    register(
        name="multipath_pwm_power",
        title="Multipath Pedestal OOK-PWM · POWER (0x01)",
        description="Diffuse multipath + AGC floor lift (+0.20 pedestal) pushes 25%-duty '0' bits above fixed classical threshold 185, while mean-relative f1_env_rel preserves +95 vs -94 separation.",
        burst_mod=MOD_OOK_PWM,
        button_id=0x01,
        width=10,
        clock_drift_pct=0.0,
        ch_cfg=cfg3,
        iq_int=out3.iq_int,
        iq_float=out3.iq_float,
        clip_count=out3.clip_count,
    )

    # 4. drift_manch_volup: OOK-Manchester VOL_UP (0x03) with -1.4% TX symbol clock drift
    b4 = modulate_burst(MOD_OOK_MANCH, button_id=0x03, clock_drift_pct=-1.4)
    cfg4 = ChannelConfig(snr_db=25.0, cfo_brads=0.0, ook_pedestal=0.16, adc_width=10, seed=7)
    out4 = apply_channel(b4.iq_float, cfg4)
    register(
        name="drift_manch_volup",
        title="Clock-Drifted OOK-Manchester · VOL_UP (-1.4% skew)",
        description="Free-running RC oscillator running -1.4% slow shifts symbol boundaries past half a bit over 40 symbols; fixed 16-clock strobing fails CRC-8 while dynamic edge-nudge FSM stays phase-locked.",
        burst_mod=MOD_OOK_MANCH,
        button_id=0x03,
        width=10,
        clock_drift_pct=-1.4,
        ch_cfg=cfg4,
        iq_int=out4.iq_int,
        iq_float=out4.iq_float,
        clip_count=out4.clip_count,
    )

    # 5. trunc4_bpsk_ok: 4-bit ADC truncated DBPSK OK (0x07) under +5.5 brads/sample CFO
    b5 = modulate_burst(MOD_BPSK, button_id=0x07)
    cfg5 = ChannelConfig(snr_db=18.0, cfo_brads=5.5, adc_width=4, seed=5)
    out5 = apply_channel(b5.iq_float, cfg5)
    register(
        name="trunc4_bpsk_ok",
        title="4-Bit ADC + CFO DBPSK · OK (+5.5 brads/sample)",
        description="Coarse 4-bit [-8..7] I/Q lattice combined with +5.5 brads/sample CFO rotates 16-sample differential phase by +88 brads (>90 deg), inverting uncompensated raw_psk_cos while f6_psk_cos recovers OK.",
        burst_mod=MOD_BPSK,
        button_id=0x07,
        width=4,
        clock_drift_pct=0.0,
        ch_cfg=cfg5,
        iq_int=out5.iq_int,
        iq_float=out5.iq_float,
        clip_count=out5.clip_count,
    )

    # 6. jammer_ood_burst: Wideband phase-hopping jammer triggering hardware ood_alert
    b6 = modulate_burst(MOD_FSK2, button_id=0x04)
    cfg6 = ChannelConfig(snr_db=10.0, jammer_active=True, impulse_prob=0.10, adc_width=10, seed=606)
    out6 = apply_channel(b6.iq_float, cfg6)
    register(
        name="jammer_ood_burst",
        title="Wideband Phase-Hopping Jammer · OOD Alert",
        description="High-power wideband phase-hopping interference spikes both envelope f0_env and L1 frequency deviation f5_dphi_mad (>410), asserting hardware ood_alert without emitting a false remote command.",
        burst_mod=MOD_FSK2,
        button_id=0x04,
        width=10,
        clock_drift_pct=0.0,
        ch_cfg=cfg6,
        iq_int=out6.iq_int,
        iq_float=out6.iq_float,
        clip_count=out6.clip_count,
        expect_ood=True,
    )

    # 7. acoustic_ota_qpsk_home: 48 kHz (9.6 kHz carrier) WAV room-echo loopback pi/4-DQPSK HOME (0x08)
    b7 = modulate_burst(MOD_QPSK, button_id=0x08)
    tx_pcm = modulate_iq_to_wav_samples(
        b7.iq_float,
        sample_rate=ACOUSTIC_SAMPLE_RATE,
        carrier_hz=ACOUSTIC_CARRIER_HZ,
        decimation=ACOUSTIC_DECIMATION,
    )
    rx_pcm = simulate_room_acoustic_channel(
        tx_pcm,
        reverb_alpha=0.28,
        reverb_delay_ms=1.5,
        mic_snr_db=22.0,
        seed=7,
    )
    wav_bytes = write_wav_bytes(rx_pcm, sample_rate=ACOUSTIC_SAMPLE_RATE)
    demod7 = demodulate_wav_to_iq(
        wav_bytes,
        carrier_hz=ACOUSTIC_CARRIER_HZ,
        decimation=ACOUSTIC_DECIMATION,
        adc_width=10,
    )
    register(
        name="acoustic_ota_qpsk_home",
        title="Acoustic 9.6 kHz OTA Loopback · π/4-DQPSK HOME (0x08)",
        description="48 kHz 16-bit WAV burst transmitted on a 9.6 kHz audio carrier across simulated 1.5 ms room echo (alpha=0.28, 22 dB mic SNR), quadrature-downconverted and decoded as HOME (0x08).",
        burst_mod=MOD_QPSK,
        button_id=0x08,
        width=10,
        clock_drift_pct=0.0,
        ch_cfg=None,
        iq_int=demod7.iq_int,
        iq_float=demod7.iq_float,
        clip_count=demod7.clip_count,
        extra_meta={
            "acoustic_sample_rate": ACOUSTIC_SAMPLE_RATE,
            "acoustic_carrier_hz": ACOUSTIC_CARRIER_HZ,
            "acoustic_wav_frames": len(rx_pcm),
            "acoustic_agc_gain": round(demod7.agc_gain, 4),
        },
    )

    return scenarios
