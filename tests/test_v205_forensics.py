"""v2.0.5 forensics: hybrid label (3D set + flat 2D characters).

The prison-tunnel video (known hybrid: 3D-rendered sets + flat 2D stick
characters) read "unknown" on 23/24 shots in v2.0.4 because no rule fired.
The hybrid rule (forensics._score_shot_metrics rule 3b) fires on:
  rectilinear_edge_ratio >= 0.65 (hard 2D outlines)
  AND color_entropy < 0.55 (shaded set, not a flat template)
  AND flat_region_ratio >= 0.15
  AND 1.0 <= sensor_noise < 3.5 (textured set, not an ultra-clean vector)
  AND top8_color_coverage <= 0.70 (colour not concentrated in a few fills)

Tests use the RECORDED per-shot metric dicts from the v2.0.4
blueprint.json outputs (top8 from the v2.0.5 probe at 160x90).

Run from the repo root:
    .venv/bin/python -m unittest tests.test_v205_forensics -v
"""

from __future__ import annotations

import unittest

import numpy as np

from videodna.forensics import _score_shot_metrics, _top8_color_coverage

PROBE = {"forensic_signals": {}, "is_vfr": False, "avg_fps": 30}


def _metrics(noise, flat, rect, bw, ent, diff, dup, coh, top8):
    return {
        "sensor_noise": noise,
        "flat_region_ratio": flat,
        "rectilinear_edge_ratio": rect,
        "extreme_bw_ratio": bw,
        "color_entropy": ent,
        "mean_frame_diff": diff,
        "duplicate_frame_ratio": dup,
        "planar_coherence": coh,
        "top8_color_coverage": top8,
    }


class TestTop8ColorCoverage(unittest.TestCase):
    def test_solid_colour_is_one(self):
        red = np.zeros((90, 160, 3), dtype=np.float32)
        red[..., 0] = 255.0
        self.assertAlmostEqual(_top8_color_coverage(red), 1.0)

    def test_two_colour_split_is_one(self):
        frame = np.zeros((90, 160, 3), dtype=np.float32)
        frame[:, :80, 0] = 255.0
        frame[:, 80:, 2] = 255.0
        self.assertAlmostEqual(_top8_color_coverage(frame), 1.0)

    def test_random_noise_is_tiny(self):
        rng = np.random.default_rng(0)
        frame = rng.random((90, 160, 3)).astype(np.float32) * 255
        self.assertLess(_top8_color_coverage(frame), 0.05)


class TestHybridRule(unittest.TestCase):
    """Recorded prison / Body Count / pachinko shots through the scorer."""

    def test_prison_shot1_is_hybrid(self):
        # Prison shot 1 (v2.0.4: unknown): noise 2.89, flat 0.359,
        # rect 0.677, bw 0.013, ent 0.445, diff 2.59, dup 0.0, coh 0.0,
        # top8 0.573. No other rule fires; hybrid must win.
        probs, top, conf, ev = _score_shot_metrics(
            _metrics(2.89, 0.359, 0.677, 0.013, 0.445, 2.59, 0.0, 0.0, 0.573),
            PROBE,
        )
        self.assertEqual(top, "hybrid")
        self.assertGreaterEqual(conf, 0.5)
        self.assertIn("hybrid", probs)
        self.assertTrue(any("Hybrid signature" in e for e in ev))

    def test_prison_shot14_stays_unknown(self):
        # Prison shot 14 (rect 0.649, flat 0.105 — both below the gates):
        # noise 2.80, ent 0.521, top8 0.294. No rule fires -> unknown.
        probs, top, conf, ev = _score_shot_metrics(
            _metrics(2.80, 0.105, 0.649, 0.0, 0.521, 3.89, 0.0, 0.018, 0.294),
            PROBE,
        )
        self.assertEqual(top, "unknown")

    def test_bodycount_shot5_stays_code_motion(self):
        # Body Count shot 5 (v2.0.4: code_motion 0.88): noise 1.48,
        # flat 0.588, rect 0.664, bw 0.012, ent 0.310, diff 0.0, dup 1.0,
        # coh 0.0, top8 0.855 — the top8 gate (<= 0.70) blocks hybrid,
        # and the flat-fill rule still fires code_motion.
        probs, top, conf, ev = _score_shot_metrics(
            _metrics(1.48, 0.588, 0.664, 0.012, 0.310, 0.0, 1.0, 0.0, 0.855),
            PROBE,
        )
        self.assertEqual(top, "code_motion")
        # 0.70, not the v2.0.4 0.88: the softmax now spreads over 7
        # categories (the hybrid logit dilutes every shot's top_prob),
        # so per-shot confidences drop a little across the board.
        # The label is unchanged — only the confidence scale shifts.
        self.assertEqual(conf, 0.70)

    def test_pachinko_shot15_is_hybrid_known_false_positive(self):
        # Pachinko shot 15 (v2.0.4: unknown): noise 2.81, flat 0.210,
        # rect 0.693, bw 0.035, ent 0.536, diff 2.11, dup 0.0, coh 0.011,
        # top8 0.419. It DOES fire the hybrid rule — this is the known
        # 1/16 misfire: a painterly 2D frame that happens to satisfy the
        # hybrid gates. Pinned deliberately: if a future fix separates
        # it, update this test AND the fixture expectation together.
        probs, top, conf, ev = _score_shot_metrics(
            _metrics(2.81, 0.210, 0.693, 0.035, 0.536, 2.11, 0.0, 0.011, 0.419),
            PROBE,
        )
        self.assertEqual(top, "hybrid")

    def test_pachinko_shot2_stays_live(self):
        # Pachinko shot 2 (v2.0.4: live 0.72): noise 3.04, flat 0.166,
        # rect 0.555, bw 0.003, ent 0.589, diff 14.30, dup 0.0, coh 0.0,
        # top8 0.407. The live rule still fires (rect < 0.65 blocks
        # hybrid, ent >= 0.55 blocks it too) — v2.0.5 does NOT fix the
        # live mislabel; see test_v205_fixtures.py and CHANGELOG (b).
        probs, top, conf, ev = _score_shot_metrics(
            _metrics(3.04, 0.166, 0.555, 0.003, 0.589, 14.30, 0.0, 0.0, 0.407),
            PROBE,
        )
        self.assertEqual(top, "live")

    def test_missing_top8_fails_closed(self):
        # Hand-built dicts without top8_color_coverage must never call a
        # shot hybrid — the default (1.0) is above the 0.70 gate.
        m = _metrics(2.89, 0.359, 0.677, 0.013, 0.445, 2.59, 0.0, 0.0, 0.573)
        del m["top8_color_coverage"]
        probs, top, conf, ev = _score_shot_metrics(m, PROBE)
        self.assertNotEqual(top, "hybrid")
        self.assertEqual(top, "unknown")

    def test_ultraclean_template_blocked_by_noise_floor(self):
        # M3 shot 1 (synthetic testsrc/smptebars): noise 0.0, flat 0.735,
        # rect 0.732, bw 0.0, ent 0.35, diff 4.2, dup 0.0, coh 0.012,
        # top8 0.5 (below the gate) — the noise floor (1.0) alone blocks
        # hybrid; the flat-fill rule still fires code_motion.
        probs, top, conf, ev = _score_shot_metrics(
            _metrics(0.0, 0.735, 0.732, 0.0, 0.35, 4.2, 0.0, 0.012, 0.5),
            PROBE,
        )
        self.assertEqual(top, "code_motion")


if __name__ == "__main__":
    unittest.main()
