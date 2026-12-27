"""Check the one-wire FSK comparison without a prebuilt bundle or hardware tools."""

import unittest

from sdr.compare_center import centered_core_decide, score_packet
from sdr.dataset import build_showcase_scenarios
from sdr.dsp_ref import classical_core_decide, simulate_receiver_stream
from sdr.protocol import MOD_BPSK, MOD_FSK2


class CenterComparisonTest(unittest.TestCase):
    def test_centering_alone_recovers_mute(self):
        case = build_showcase_scenarios()["cfo_fsk_mute"]
        packet = case["iq_int"], case["adc_width"], case["button_id"], case["mod_id"]
        self.assertEqual(score_packet(*packet, classical_core_decide), "miss")
        self.assertEqual(score_packet(*packet, centered_core_decide), "exact")
        self.assertEqual(score_packet(*packet[:2], 1, MOD_FSK2, centered_core_decide), "false_accept")

    def test_only_fsk_changes_and_zero_maps_to_zero(self):
        w = dict(simulate_receiver_stream([(0, 0)])[0], raw_dphi_sum16=-36, f4_dphi_rel=725)
        raw = classical_core_decide(w, MOD_FSK2)
        centered = centered_core_decide(w, MOD_FSK2)
        self.assertEqual((raw.bit_b1, centered.bit_b1), (0, 1))
        self.assertEqual(raw.cmp_mask ^ centered.cmp_mask, 1 << 7)
        self.assertEqual(centered_core_decide(w, MOD_BPSK).bit_b1, classical_core_decide(w, MOD_BPSK).bit_b1)
        self.assertEqual(centered_core_decide(dict(w, f4_dphi_rel=0), MOD_FSK2).bit_b1, 0)
        self.assertEqual(w["raw_dphi_sum16"], -36)


class QuadrantTest(unittest.TestCase):
    def test_every_transition_matches_signed_rotation(self):
        from itertools import product
        from sdr.quadrants import TURN, quadrant

        for i, q, ii, qq in product((-1, 1), repeat=4):
            self.assertEqual(TURN[quadrant(i, q)][quadrant(ii, qq)], (i * qq - q * ii) // 2)
        self.assertEqual(quadrant(0, 0), quadrant(1, 1))

    def test_clean_burst_and_incomplete_window(self):
        from sdr.modulator import modulate_burst
        from sdr.quadrants import decode_at_start

        burst = modulate_burst(MOD_FSK2, button_id=2)
        samples = [(round(i * 400), round(q * 400)) for i, q in burst.iq_float[burst.active_start:]]
        for signs in (False, True):
            self.assertEqual(decode_at_start(samples, signs_only=signs), burst.frame_word)
            with self.assertRaises(ValueError):
                decode_at_start(samples[:40], signs_only=signs)
