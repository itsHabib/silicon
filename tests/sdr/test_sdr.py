"""Comprehensive unit tests for Silicon Lab M2 `sdr` modules (Builder A)."""

from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
import wave

from sdr.acoustic import (
    demodulate_wav_to_iq,
    design_lowpass_fir,
    modulate_iq_to_wav_samples,
    read_wav_pcm,
    save_wav,
    simulate_room_acoustic_channel,
    write_wav_bytes,
)
from sdr.channel import ChannelConfig, apply_channel, find_active_window
from sdr.dataset import (
    ACTIVE_MODS,
    DATASET_FEATURE_KEYS,
    assign_group_split,
    build_showcase_scenarios,
    generate_training_dataset,
    verify_zero_group_leakage,
)
from sdr.dsp_ref import CoreDecision, classical_core_decide, simulate_receiver_stream
from sdr.modulator import generate_baseband_iq, modulate_burst
from sdr.protocol import (
    ACOUSTIC_CARRIER_HZ,
    ACOUSTIC_DECIMATION,
    ACOUSTIC_SAMPLE_RATE,
    BUTTONS,
    DEFAULT_DEVICE_ID,
    GUARD_LEAD_SAMPLES,
    GUARD_TAIL_SAMPLES,
    MOD_BPSK,
    MOD_FSK2,
    MOD_IDLE,
    MOD_NAMES,
    MOD_OOK_MANCH,
    MOD_OOK_PWM,
    MOD_QPSK,
    SPS,
)


def _compensated_reference_core(w: dict[str, int], locked_mod: int = MOD_IDLE) -> CoreDecision:
    """Reference CFO- and pedestal-compensated decision core using `dsp_ref` adaptive wires."""
    f0 = w["f0_env"]
    f1 = w["f1_env_rel"]
    f2 = w["f2_manch_delta"]
    f3 = w["f3_env_mad"]
    f4 = w["f4_dphi_rel"]
    f5 = w["f5_dphi_mad"]
    f6 = w["f6_psk_cos"]
    f7 = w["f7_psk_sin"]

    ood = int(f5 > 430 and f0 > 150)
    if f0 <= 70:
        mod_vote = MOD_IDLE
    elif f5 > 145:
        mod_vote = MOD_FSK2
    elif f3 > 95:
        mod_vote = MOD_OOK_PWM if (abs(f2) - (abs(f1) << 1)) <= 80 else MOD_OOK_MANCH
    else:
        mod_vote = MOD_BPSK if (f5 >= 24 or abs(f7) <= 56) else MOD_QPSK

    active_mod = locked_mod if locked_mod != MOD_IDLE else mod_vote
    if active_mod == MOD_OOK_PWM:
        b1, b0 = int(f1 > 0), 0
    elif active_mod == MOD_OOK_MANCH:
        b1, b0 = int(f2 > 0), 0
    elif active_mod == MOD_FSK2:
        b1, b0 = int(f4 > 0), 0
    elif active_mod == MOD_BPSK:
        b1, b0 = int(f6 <= 0), 0
    elif active_mod == MOD_QPSK:
        b1, b0 = int(f7 <= 0), int(f6 <= 0)
    else:
        b1, b0 = 0, 0
    return CoreDecision(mod_vote=mod_vote, bit_b1=b1, bit_b0=b0, ood_vote=ood)


def _sinc_resample_pcm(pcm: list[int], src_rate: int, dst_rate: int) -> list[int]:
    """Bandlimited windowed-sinc audio resampler to mimic browser AudioContext 44.1 kHz ADC."""
    ratio = float(src_rate) / float(dst_rate)
    n_out = int(len(pcm) / ratio)
    half_win = 18
    cutoff = min(1.0, 1.0 / ratio) * 0.92
    out: list[int] = []
    n_in = len(pcm)
    for m in range(n_out):
        t = m * ratio
        k0 = int(math.floor(t))
        j_lo = max(0, k0 - half_win)
        j_hi = min(n_in - 1, k0 + half_win)
        acc = 0.0
        w_sum = 0.0
        for j in range(j_lo, j_hi + 1):
            x = t - j
            ax = abs(x)
            if ax < 1e-9:
                sinc = cutoff
            else:
                sinc = math.sin(math.pi * cutoff * x) / (math.pi * x)
            win = 0.54 + 0.46 * math.cos(math.pi * x / (half_win + 1.0)) if ax <= half_win else 0.0
            tap = sinc * win
            acc += pcm[j] * tap
            w_sum += tap
        val = acc / w_sum if abs(w_sum) > 1e-9 else 0.0
        out.append(max(-32768, min(32767, int(round(val)))))
    return out


class TestBasebandModulator(unittest.TestCase):
    """Tests for `sdr.modulator` waveform physics and bit-exact clean receiver recovery."""

    def test_frame_guards_and_symbol_counts(self) -> None:
        for mod_id in ACTIVE_MODS:
            burst = modulate_burst(mod_id, button_id=0x01, extra_tail=8)
            expected_syms = 24 if mod_id == MOD_QPSK else 40
            self.assertEqual(len(burst.symbol_labels), expected_syms)
            expected_len = GUARD_LEAD_SAMPLES + expected_syms * SPS + GUARD_TAIL_SAMPLES + 8
            self.assertEqual(len(burst.iq_float), expected_len)
            self.assertEqual(burst.iq_float[:GUARD_LEAD_SAMPLES], [(0.0, 0.0)] * GUARD_LEAD_SAMPLES)
            self.assertEqual(
                burst.iq_float[-(GUARD_TAIL_SAMPLES + 8) :],
                [(0.0, 0.0)] * (GUARD_TAIL_SAMPLES + 8),
            )
            for iv, qv in burst.iq_float:
                self.assertGreaterEqual(iv, -1.0)
                self.assertLessEqual(iv, 1.0)
                self.assertGreaterEqual(qv, -1.0)
                self.assertLessEqual(qv, 1.0)

        # G.E. Thomas Manchester preamble bit 0 ('1') turns carrier ON immediately at active_start
        manch = modulate_burst(MOD_OOK_MANCH, button_id=0x02)
        i0, q0 = manch.iq_float[manch.active_start]
        self.assertAlmostEqual(math.hypot(i0, q0), 0.72, places=6)

        # Symmetric DBPSK alternates +128 / -128 brads on successive '1's -> small per-sample dphi
        bpsk = modulate_burst(MOD_BPSK, button_id=0x07)
        act = bpsk.iq_float[bpsk.active_start : bpsk.active_end]
        max_step_rad = 0.0
        for idx in range(1, len(act)):
            p_prev = math.atan2(act[idx - 1][1], act[idx - 1][0])
            p_curr = math.atan2(act[idx][1], act[idx][0])
            diff = (p_curr - p_prev + math.pi) % (2.0 * math.pi) - math.pi
            max_step_rad = max(max_step_rad, abs(diff))
        # 32 brads = pi/4 (~0.7854 rad), strictly far away from +/-pi branch cut
        self.assertLess(max_step_rad, 0.90)

    def test_all_5_clean_modulations_decode_100pct_at_10bit_and_6bit(self) -> None:
        for width in (10, 6):
            for mod_id in ACTIVE_MODS:
                for btn_id in sorted(BUTTONS):
                    burst = modulate_burst(
                        mod_id=mod_id,
                        button_id=btn_id,
                        device_id=0x5A,
                        initial_phase_rad=0.73,
                    )
                    ch = apply_channel(
                        burst.iq_float,
                        ChannelConfig(snr_db=None, adc_width=width),
                    )
                    trace = simulate_receiver_stream(ch.iq_int, width=width)
                    valid = [row for row in trace if row["frame_valid"] == 1]
                    self.assertEqual(
                        len(valid),
                        1,
                        f"Expected 1 valid frame for width={width} mod={MOD_NAMES[mod_id]} btn={btn_id:#x}",
                    )
                    pkt = valid[0]
                    self.assertEqual(pkt["crc_ok"], 1)
                    self.assertEqual(pkt["rx_button"], btn_id)
                    self.assertEqual(pkt["rx_device"], 0x5A)
                    self.assertEqual(pkt["locked_mod"], mod_id)
                    self.assertEqual(max(row["ood_alert"] for row in trace), 0)

    def test_idle_burst_stays_below_squelch(self) -> None:
        idle = modulate_burst(MOD_IDLE, idle_symbols=30)
        ch = apply_channel(idle.iq_float, ChannelConfig(snr_db=18.0, adc_width=10, seed=42))
        trace = simulate_receiver_stream(ch.iq_int, width=10)
        self.assertTrue(all(row["frame_valid"] == 0 for row in trace))
        self.assertTrue(all(row["ood_alert"] == 0 for row in trace))
        self.assertTrue(all(row["locked_mod"] == MOD_IDLE for row in trace))
        raw_iq = generate_baseband_iq(MOD_OOK_PWM, button_id=0x01, edge_smooth=False)
        self.assertEqual(len(raw_iq), GUARD_LEAD_SAMPLES + 40 * SPS + GUARD_TAIL_SAMPLES)


class TestRfChannelAndImpairments(unittest.TestCase):
    """Tests for `sdr.channel` AWGN calibration, multi-width quantization, and physical cliffs."""

    def test_calibrated_awgn_power_matches_requested_snr_within_035_db(self) -> None:
        for mod_id in ACTIVE_MODS:
            # Use extra tail so noise sample count across burst+guards gives tight variance estimate
            burst = modulate_burst(mod_id, button_id=0x06, lead_guard=64, tail_guard=64)
            act_start, act_end = find_active_window(burst.iq_float)
            p_sig_true = sum(
                burst.iq_float[k][0] ** 2 + burst.iq_float[k][1] ** 2
                for k in range(act_start, act_end)
            ) / float(act_end - act_start)

            for target_snr_db in (-4.0, 0.0, 8.0, 15.0, 20.0):
                iq_int, iq_noisy, _ = apply_channel(
                    burst.iq_float,
                    ChannelConfig(snr_db=target_snr_db, adc_width=10, seed=9001 + mod_id),
                )
                self.assertEqual(len(iq_int), len(burst.iq_float))
                noise_sq = [
                    (iq_noisy[k][0] - burst.iq_float[k][0]) ** 2
                    + (iq_noisy[k][1] - burst.iq_float[k][1]) ** 2
                    for k in range(len(burst.iq_float))
                ]
                p_noise_emp = sum(noise_sq) / float(len(noise_sq))
                emp_snr_db = 10.0 * math.log10(p_sig_true / p_noise_emp)
                self.assertAlmostEqual(
                    emp_snr_db,
                    target_snr_db,
                    delta=0.35,
                    msg=f"SNR mismatch on {MOD_NAMES[mod_id]} at {target_snr_db} dB: got {emp_snr_db:.3f} dB",
                )
                # Confirm AWGN is genuinely applied across lead and tail guards too
                lead_noise_p = sum(noise_sq[:64]) / 64.0
                tail_noise_p = sum(noise_sq[-64:]) / 64.0
                self.assertGreater(lead_noise_p, 0.25 * p_noise_emp)
                self.assertGreater(tail_noise_p, 0.25 * p_noise_emp)

    def test_multi_width_adc_bounds_and_clipping(self) -> None:
        burst = modulate_burst(MOD_QPSK, button_id=0x04, amp=0.95)
        for width, lo, hi in ((10, -512, 511), (6, -32, 31), (4, -8, 7)):
            out = apply_channel(
                burst.iq_float,
                ChannelConfig(snr_db=0.0, echo_amp=0.45, adc_width=width, seed=77),
            )
            self.assertGreater(out.clip_count, 0)
            for qi, qq in out.iq_int:
                self.assertGreaterEqual(qi, lo)
                self.assertLessEqual(qi, hi)
                self.assertGreaterEqual(qq, lo)
                self.assertLessEqual(qq, hi)

    def test_cfo_and_multipath_physically_break_classical_while_compensated_passes(self) -> None:
        # 1. DBPSK under CFO (+5.5 brads/sample): clean passes classical; CFO breaks classical
        bpsk = modulate_burst(MOD_BPSK, button_id=0x07)
        clean_bpsk = apply_channel(bpsk.iq_float, ChannelConfig(snr_db=20.0, cfo_brads=0.0, seed=11))
        tr_clean = simulate_receiver_stream(clean_bpsk.iq_int, width=10, core_fn=classical_core_decide)
        self.assertEqual([r["crc_ok"] for r in tr_clean if r["frame_valid"]], [1])

        cfo_bpsk = apply_channel(bpsk.iq_float, ChannelConfig(snr_db=20.0, cfo_brads=5.5, seed=11))
        tr_cfo_cls = simulate_receiver_stream(cfo_bpsk.iq_int, width=10, core_fn=classical_core_decide)
        tr_cfo_cmp = simulate_receiver_stream(
            cfo_bpsk.iq_int, width=10, core_fn=_compensated_reference_core
        )
        self.assertNotEqual([r["crc_ok"] for r in tr_cfo_cls if r["frame_valid"]], [1])
        valid_cmp = [r for r in tr_cfo_cmp if r["frame_valid"] == 1]
        self.assertEqual(len(valid_cmp), 1)
        self.assertEqual(valid_cmp[0]["crc_ok"], 1)
        self.assertEqual(valid_cmp[0]["rx_button"], 0x07)

        # 2. OOK-PWM under multipath echo + pedestal: clean passes classical; pedestal breaks classical
        pwm = modulate_burst(MOD_OOK_PWM, button_id=0x01)
        clean_pwm = apply_channel(pwm.iq_float, ChannelConfig(snr_db=20.0, seed=22))
        tr_pwm_clean = simulate_receiver_stream(clean_pwm.iq_int, width=10, core_fn=classical_core_decide)
        self.assertEqual([r["crc_ok"] for r in tr_pwm_clean if r["frame_valid"]], [1])

        mp_pwm = apply_channel(
            pwm.iq_float,
            ChannelConfig(snr_db=18.0, echo_amp=0.38, echo_delay=6, ook_pedestal=0.20, seed=303),
        )
        tr_mp_cls = simulate_receiver_stream(mp_pwm.iq_int, width=10, core_fn=classical_core_decide)
        tr_mp_cmp = simulate_receiver_stream(
            mp_pwm.iq_int, width=10, core_fn=_compensated_reference_core
        )
        self.assertNotEqual([r["crc_ok"] for r in tr_mp_cls if r["frame_valid"]], [1])
        valid_mp = [r for r in tr_mp_cmp if r["frame_valid"] == 1]
        self.assertEqual(len(valid_mp), 1)
        self.assertEqual(valid_mp[0]["crc_ok"], 1)
        self.assertEqual(valid_mp[0]["rx_button"], 0x01)

    def test_clock_drift_and_jammer_ood_alert(self) -> None:
        # Fractional symbol clock drift (-1.4% Manchester & -2.2% 2-FSK): fixed clock fails, dynamic recovers
        drifted = modulate_burst(MOD_OOK_MANCH, button_id=0x03, clock_drift_pct=-1.4)
        ch_drift = apply_channel(
            drifted.iq_float,
            ChannelConfig(snr_db=25.0, ook_pedestal=0.16, adc_width=10, seed=7),
        )
        tr_fixed = simulate_receiver_stream(ch_drift.iq_int, width=10, dynamic_timing=False)
        tr_dyn = simulate_receiver_stream(
            ch_drift.iq_int, width=10, dynamic_timing=True, glitch_blanking=True
        )
        self.assertNotEqual([r["crc_ok"] for r in tr_fixed if r["frame_valid"]], [1])
        valid_dyn = [r for r in tr_dyn if r["frame_valid"] == 1]
        self.assertEqual(len(valid_dyn), 1)
        self.assertEqual(valid_dyn[0]["crc_ok"], 1)
        self.assertEqual(valid_dyn[0]["rx_button"], 0x03)

        drifted_fsk = modulate_burst(MOD_FSK2, button_id=0x05, clock_drift_pct=-2.2)
        ch_fsk = apply_channel(drifted_fsk.iq_float, ChannelConfig(snr_db=18.0, adc_width=10, seed=7))
        tr_fsk_fix = simulate_receiver_stream(ch_fsk.iq_int, width=10, dynamic_timing=False)
        tr_fsk_dyn = simulate_receiver_stream(
            ch_fsk.iq_int, width=10, dynamic_timing=True, glitch_blanking=True
        )
        self.assertNotEqual([r["crc_ok"] for r in tr_fsk_fix if r["frame_valid"]], [1])
        valid_fsk = [r for r in tr_fsk_dyn if r["frame_valid"] == 1]
        self.assertEqual(len(valid_fsk), 1)
        self.assertEqual(valid_fsk[0]["crc_ok"], 1)
        self.assertEqual(valid_fsk[0]["rx_button"], 0x05)

        # Wideband jammer asserts hardware ood_alert across all 3 ADC widths
        base = modulate_burst(MOD_FSK2, button_id=0x04)
        for width in (10, 6, 4):
            jam = apply_channel(
                base.iq_float,
                ChannelConfig(snr_db=10.0, jammer_active=True, impulse_prob=0.08, adc_width=width, seed=606),
            )
            tr_jam = simulate_receiver_stream(jam.iq_int, width=width, glitch_blanking=True)
            self.assertEqual(max(r["ood_alert"] for r in tr_jam), 1)

    def test_impulsive_interference_spike_detection_and_seed_determinism(self) -> None:
        burst = modulate_burst(MOD_QPSK, button_id=0x08)
        cfg = ChannelConfig(snr_db=18.0, impulse_prob=0.03, impulse_amp=0.98, adc_width=10, seed=4242)
        out_a = apply_channel(burst.iq_float, cfg)
        out_b = apply_channel(burst.iq_float, cfg)
        self.assertEqual(out_a.iq_int, out_b.iq_int)
        self.assertTrue(bool(out_a.impulse_indices))

        # Verify invalid config rejections
        with self.assertRaises(ValueError):
            modulate_burst(99, button_id=0x01)
        with self.assertRaises(ValueError):
            apply_channel(burst.iq_float, ChannelConfig(adc_width=8))
        with self.assertRaises(ValueError):
            modulate_iq_to_wav_samples(burst.iq_float, carrier_hz=15000)
        with self.assertRaises(ValueError):
            design_lowpass_fir(1500.0, 48000.0, num_taps=64)


class TestAcousticQuadratureOta(unittest.TestCase):
    """Tests for `sdr.acoustic` 48 kHz / 44.1 kHz WAV quadrature transceiver."""

    def test_clean_48khz_wav_roundtrip_all_5_modulations(self) -> None:
        taps = design_lowpass_fir(cutoff_hz=1500.0, sample_rate=48000.0, num_taps=97)
        self.assertEqual(len(taps), 97)
        self.assertAlmostEqual(sum(taps), 1.0, places=9)

        with tempfile.TemporaryDirectory() as tmpdir:
            for idx, mod_id in enumerate(ACTIVE_MODS):
                btn_id = 0x01 + idx
                burst = modulate_burst(mod_id, button_id=btn_id, device_id=DEFAULT_DEVICE_ID)
                pcm = modulate_iq_to_wav_samples(
                    burst.iq_float,
                    sample_rate=ACOUSTIC_SAMPLE_RATE,
                    carrier_hz=ACOUSTIC_CARRIER_HZ,
                    decimation=ACOUSTIC_DECIMATION,
                )
                self.assertEqual(len(pcm), len(burst.iq_float) * ACOUSTIC_DECIMATION)
                self.assertLessEqual(max(abs(s) for s in pcm), 28000)

                wav_path = save_wav(Path(tmpdir) / f"ota_{MOD_NAMES[mod_id]}.wav", pcm)
                demod = demodulate_wav_to_iq(
                    wav_path,
                    carrier_hz=ACOUSTIC_CARRIER_HZ,
                    decimation=ACOUSTIC_DECIMATION,
                    adc_width=10,
                )
                trace = simulate_receiver_stream(demod.iq_int, width=10)
                valid = [row for row in trace if row["frame_valid"] == 1]
                self.assertEqual(len(valid), 1, f"Clean WAV round-trip failed on {MOD_NAMES[mod_id]}")
                self.assertEqual(valid[0]["crc_ok"], 1)
                self.assertEqual(valid[0]["rx_button"], btn_id)
                self.assertEqual(valid[0]["rx_device"], DEFAULT_DEVICE_ID)
                self.assertEqual(valid[0]["locked_mod"], mod_id)

    def test_room_acoustic_echo_and_noise_roundtrip_all_5_modulations(self) -> None:
        for idx, mod_id in enumerate(ACTIVE_MODS):
            btn_id = 0x08 - idx
            burst = modulate_burst(mod_id, button_id=btn_id)
            tx_pcm = modulate_iq_to_wav_samples(
                burst.iq_float,
                sample_rate=ACOUSTIC_SAMPLE_RATE,
                carrier_hz=ACOUSTIC_CARRIER_HZ,
                decimation=ACOUSTIC_DECIMATION,
            )
            rx_pcm = simulate_room_acoustic_channel(
                tx_pcm,
                reverb_alpha=0.28,
                reverb_delay_ms=1.5,
                mic_snr_db=22.0,
                seed=7 + idx,
            )
            wav_bytes = write_wav_bytes(rx_pcm, sample_rate=ACOUSTIC_SAMPLE_RATE)
            demod = demodulate_wav_to_iq(
                wav_bytes,
                carrier_hz=ACOUSTIC_CARRIER_HZ,
                decimation=ACOUSTIC_DECIMATION,
                adc_width=10,
            )
            trace = simulate_receiver_stream(demod.iq_int, width=10)
            valid = [row for row in trace if row["frame_valid"] == 1]
            self.assertEqual(len(valid), 1, f"Room acoustic round-trip failed on {MOD_NAMES[mod_id]}")
            self.assertEqual(valid[0]["crc_ok"], 1)
            self.assertEqual(valid[0]["rx_button"], btn_id)
            self.assertEqual(valid[0]["rx_device"], DEFAULT_DEVICE_ID)
            self.assertEqual(valid[0]["locked_mod"], mod_id)

    def test_44100hz_browser_rate_stereo_wav_and_alt_carriers(self) -> None:
        # 1. All 5 modulations captured at 44,100 Hz AudioContext WAV sample rate
        for mod_id in ACTIVE_MODS:
            burst = modulate_burst(mod_id, button_id=0x05)
            pcm_48k = modulate_iq_to_wav_samples(
                burst.iq_float,
                sample_rate=48000,
                carrier_hz=9600,
                decimation=12,
            )
            pcm_44k1 = _sinc_resample_pcm(pcm_48k, src_rate=48000, dst_rate=44100)
            wav_44k1 = write_wav_bytes(pcm_44k1, sample_rate=44100)
            demod = demodulate_wav_to_iq(wav_44k1, carrier_hz=9600, decimation=12, adc_width=10)
            self.assertEqual(demod.input_sample_rate, 44100)
            trace = simulate_receiver_stream(demod.iq_int, width=10)
            valid = [row for row in trace if row["frame_valid"] == 1]
            self.assertEqual(len(valid), 1, f"44.1 kHz WAV round-trip failed on {MOD_NAMES[mod_id]}")
            self.assertEqual(valid[0]["crc_ok"], 1)
            self.assertEqual(valid[0]["rx_button"], 0x05)

        # 2. Stereo 16-bit WAV at alternate 7,200 Hz carrier + async leading silence offset
        burst_qpsk = modulate_burst(MOD_QPSK, button_id=0x08)
        mono_pcm = [0] * 17 + modulate_iq_to_wav_samples(
            burst_qpsk.iq_float, sample_rate=48000, carrier_hz=7200, decimation=12
        )
        stereo_buf = io.BytesIO()
        interleaved: list[int] = []
        for s in mono_pcm:
            interleaved.extend((int(round(0.25 * s)), int(round(0.15 * s))))
        with wave.open(stereo_buf, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            wf.writeframes(struct.pack(f"<{len(interleaved)}h", *interleaved))

        parsed_mono, sr = read_wav_pcm(stereo_buf.getvalue())
        self.assertEqual(sr, 48000)
        self.assertEqual(len(parsed_mono), len(mono_pcm))
        demod_st = demodulate_wav_to_iq(stereo_buf.getvalue(), carrier_hz=7200, decimation=12)
        tr_st = simulate_receiver_stream(demod_st.iq_int, width=10)
        valid_st = [row for row in tr_st if row["frame_valid"] == 1]
        self.assertEqual(len(valid_st), 1)
        self.assertEqual(valid_st[0]["crc_ok"], 1)
        self.assertEqual(valid_st[0]["rx_button"], 0x08)

    def test_24bit_wav_and_1ms_speaker_pop_ahead_of_9600hz_burst(self) -> None:
        # Build a 24-bit PCM WAV containing a loud 1 ms (48-sample) 9.6 kHz speaker pop
        # 40 ms (1,920 samples) ahead of a half-amplitude FSK2 MUTE (0x02) packet burst.
        burst = modulate_burst(MOD_FSK2, button_id=0x02)
        pkt_pcm = modulate_iq_to_wav_samples(
            burst.iq_float, sample_rate=48000, carrier_hz=9600, decimation=12, peak_pcm=15000
        )
        pop_pcm = [
            int(round(31000.0 * math.cos(2.0 * math.pi * 9600.0 * k / 48000.0)))
            for k in range(48)
        ]
        full_16 = [0] * 240 + pop_pcm + [0] * 1920 + pkt_pcm + [0] * 240

        buf24 = io.BytesIO()
        raw24 = bytearray()
        for s16 in full_16:
            s24 = max(-8388608, min(8388607, int(s16) << 8))
            raw24.extend(int(s24).to_bytes(3, "little", signed=True))
        with wave.open(buf24, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(3)
            wf.setframerate(48000)
            wf.writeframes(bytes(raw24))

        dem = demodulate_wav_to_iq(buf24.getvalue(), carrier_hz=9600, decimation=12, adc_width=10)
        tr = simulate_receiver_stream(dem.iq_int, width=10, dynamic_timing=True, glitch_blanking=True)
        valid = [r for r in tr if r["frame_valid"] == 1]
        self.assertEqual(len(valid), 1)
        self.assertEqual(valid[0]["crc_ok"], 1)
        self.assertEqual(valid[0]["rx_button"], 0x02)
        self.assertEqual(valid[0]["locked_mod"], MOD_FSK2)

        # Truncated 24-bit WAV headers (including cksize amplification & mid-sample truncation) MUST raise ValueError
        def _make_trunc_wav24(claimed_frames: int, payload: bytes) -> bytes:
            cksize = claimed_frames * 3
            fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, 48000, 144000, 3, 24)
            data = struct.pack("<4sI", b"data", cksize)
            return struct.pack("<4sI4s", b"RIFF", 4 + len(fmt) + len(data) + len(payload), b"WAVE") + fmt + data + payload

        for bad24 in (
            _make_trunc_wav24(100_000, b"\x00\x00\x7f\x00\x00\x80"),
            _make_trunc_wav24(1, b"\xff"),
            _make_trunc_wav24(1_431_655_764, b"\x00\x00\x00"),
        ):
            with self.assertRaises(ValueError):
                read_wav_pcm(bad24)


class TestLeakFreeDatasetAndScenarios(unittest.TestCase):
    """Tests for `sdr.dataset` SHA-256 group folding, dataset schema, and showcase bursts."""

    def test_acoustic_source_cannot_reappear_under_a_new_episode_id(self) -> None:
        # The default deck wraps after eight buttons. Episodes 2 and 10 used
        # to put identical clean audio in holdout and train, respectively.
        rows = generate_training_dataset(episodes_per_mod=45, widths=(10,))
        audio = [r for r in rows if r["group_id"].startswith("ep_acoustic_")]
        ids = {r["group_id"] for r in audio}
        self.assertIn("ep_acoustic_m1_0010", ids)
        self.assertNotIn("ep_acoustic_m1_0002", ids)
        # Also exclude a second simulated room derived from the same source.
        self.assertIn("ep_acoustic_m2_0001", ids)
        self.assertNotIn("ep_acoustic_m2_0009", ids)
        self.assertEqual(len({r["source_sha256"] for r in audio}), len(ACTIVE_MODS) * len(BUTTONS))
        for split in ("train", "val", "holdout"):
            self.assertTrue(any(r["split"] == split for r in audio))
        forged = dict(audio[0], group_id="another_session", split="holdout")
        with self.assertRaisesRegex(AssertionError, "source reused"):
            verify_zero_group_leakage([audio[0], forged])

    def test_canonical_sha256_group_split_zero_overlap(self) -> None:
        # Verify canonical UTF-8 SHA-256 formula directly
        sample_group = "ep_fsk2_0007"
        digest = hashlib.sha256(f"silicon-lab-m2:{sample_group}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "big") % 1000
        expected = "train" if bucket < 600 else ("val" if bucket < 800 else "holdout")
        self.assertEqual(assign_group_split(sample_group), expected)

        records = generate_training_dataset(seed=20261225, episodes_per_mod=20, widths=(10, 6, 4))
        self.assertGreater(len(records), 5000)
        group_counts = verify_zero_group_leakage(records)
        self.assertGreater(group_counts["train"], 0)
        self.assertGreater(group_counts["val"], 0)
        self.assertGreater(group_counts["holdout"], 0)

        seen_widths = {rec["width"] for rec in records}
        seen_mods = {rec["true_mod"] for rec in records}
        seen_ood = {rec["true_ood"] for rec in records}
        self.assertEqual(seen_widths, {10, 6, 4})
        self.assertEqual(seen_mods, {MOD_IDLE, MOD_OOK_PWM, MOD_OOK_MANCH, MOD_FSK2, MOD_BPSK, MOD_QPSK})
        self.assertEqual(seen_ood, {0, 1})

        # Check exact schema keys on records
        sample = records[0]
        for key in ("split", "group_id", "width", "true_mod", "true_b1", "true_b0", "true_ood", "snr_db", "cfo_brads", "features"):
            self.assertIn(key, sample)
        self.assertEqual(tuple(sample["features"].keys()), DATASET_FEATURE_KEYS)

        # Confirm leakage detector catches synthetic cross-split group contamination
        corrupted = list(records[:10]) + [{**records[0], "split": "holdout" if records[0]["split"] != "holdout" else "train"}]
        with self.assertRaises(AssertionError):
            verify_zero_group_leakage(corrupted)

    def test_showcase_scenarios_physical_outcomes_and_json_serializability(self) -> None:
        scenarios = build_showcase_scenarios()
        expected_names = {
            "clean_fsk_mute",
            "cfo_fsk_mute",
            "multipath_pwm_power",
            "drift_manch_volup",
            "trunc4_bpsk_ok",
            "jammer_ood_burst",
            "acoustic_ota_qpsk_home",
        }
        self.assertEqual(set(scenarios.keys()), expected_names)
        # Ensure JSON-serializable for oscilloscope bundle export
        encoded = json.dumps(scenarios)
        self.assertGreater(len(encoded), 10_000)

        # Verify clean & acoustic OTA scenarios pass classical baseline
        self.assertEqual(scenarios["clean_fsk_mute"]["classical_baseline"]["exact_match"], 1)
        self.assertEqual(scenarios["acoustic_ota_qpsk_home"]["classical_baseline"]["exact_match"], 1)

        # Verify impaired RF scenarios break classical baseline while compensated core / dynamic FSM pass
        for name in ("cfo_fsk_mute", "multipath_pwm_power", "trunc4_bpsk_ok"):
            sc = scenarios[name]
            self.assertEqual(sc["classical_baseline"]["exact_match"], 0, f"{name} should break classical")
            tr_cmp = simulate_receiver_stream(
                sc["iq_int"],
                width=sc["adc_width"],
                core_fn=_compensated_reference_core,
            )
            valid = [r for r in tr_cmp if r["frame_valid"] == 1]
            self.assertEqual(len(valid), 1, f"Compensated core failed on {name}")
            self.assertEqual(valid[0]["crc_ok"], 1)
            self.assertEqual(valid[0]["rx_button"], sc["button_id"])

        # Verify clock-drifted Manchester breaks fixed clock and passes dynamic timing FSM
        sc_drift = scenarios["drift_manch_volup"]
        self.assertEqual(sc_drift["classical_baseline"]["exact_match"], 0)
        tr_dyn = simulate_receiver_stream(
            sc_drift["iq_int"],
            width=sc_drift["adc_width"],
            core_fn=_compensated_reference_core,
            dynamic_timing=True,
            glitch_blanking=True,
        )
        valid_drift = [r for r in tr_dyn if r["frame_valid"] == 1]
        self.assertEqual(len(valid_drift), 1)
        self.assertEqual(valid_drift[0]["crc_ok"], 1)
        self.assertEqual(valid_drift[0]["rx_button"], sc_drift["button_id"])

        # Verify jammer burst asserts ood_alert
        self.assertEqual(scenarios["jammer_ood_burst"]["classical_baseline"]["ood_alert"], 1)


if __name__ == "__main__":
    unittest.main()
