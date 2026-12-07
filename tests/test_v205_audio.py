"""v2.0.5 audio fix: pause-first branch — narration no longer music/ambient.

v2.0.4 mislabelled narration 3/3 times on the ground-truth videos:
  Body Count 30s -> music_only (bass 0.293 fired before pause 0.546 was seen)
  Pachinko-Japan -> ambient_or_sfx (speech 0.449, 0.001 below branch 2's gate)
  Prison-tunnel  -> ambient_or_sfx (speech 0.545, 0.005 below branch 1's gate)
The fix adds branch 1b (audio._classify_from_features): speech_e >= 0.44
AND pause >= 0.12 -> speech_plus_bgm, placed AFTER branch 1 (so speech1
and click trains are unchanged) and BEFORE the bass/music branches.

These tests assert on the RECORDED feature vectors (from the v2.0.4
blueprint.json outputs — the video files are not fixtures in this repo),
so a threshold regression shows up as a failing test. The real-file tests
below run here (files present) and skip gracefully on a fresh checkout.

Run from the repo root:
    .venv/bin/python -m pytest tests/test_v205_audio.py -q
    .venv/bin/python -m unittest tests.test_v205_audio -v
"""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from videodna.audio import (
    _classify_audio_content,
    _classify_from_features,
    _estimate_bpm,
    analyze_audio,
)

SR = 16000

BODYCOUNT = Path("/home/hatch/workspace/bodycount-30s/bodycount-30s.mp4")
PACHINKO = Path(
    "/home/hatch/workspace/user/media_library/video/9a/"
    "9a9724553b21406c91df8020c43696ea2c3f62e6e7508aff99575c02b1e163e7.mp4"
)
PRISON = Path(
    "/home/hatch/workspace/user/media_library/video/fc/"
    "fcb9314abb6d572e77cc01756f82df22c45c1a3847e696a10b57bd01c23c0d2f.mp4"
)


def _decode(path: Path, sr: int = SR) -> np.ndarray:
    """Decode a video's audio track to 16kHz mono float samples."""
    res = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error",
         "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
         "-f", "s16le", "-"],
        capture_output=True,
    )
    return np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0


class TestPauseFirstDecisionTable(unittest.TestCase):
    """Branch logic on recorded feature vectors.

    (speech_e, bass_e, pause, dead_air_ratio, bpm_conf) -> class.
    Vectors: speech1/U4 from the v2.0.3 CHANGELOG; Body Count / pachinko /
    prison from their v2.0.4 blueprint.json spectral_features.
    """

    def test_speech1_still_speech_only_via_branch1(self):
        # Hindi dialogue: speech 0.583, bass 0.171, pause 0.095, dead 0.0,
        # bpm_conf 0.11. Branch 1 fires first; the new branch is never
        # reached (pause 0.095 < 0.12 anyway).
        self.assertEqual(
            _classify_from_features(0.583, 0.171, 0.095, 0.0, 0.11),
            "speech_only",
        )

    def test_u4_still_not_speech(self):
        # Music, no speech: speech 0.572, pause 0.005, dead 0.0, bpm 0.19.
        # The new branch is blocked by the pause gate (0.005 < 0.12) for
        # ANY bass value; U4's bass is only known to be < 0.22 (proven by
        # its recorded ambient_or_sfx outcome — bass >= 0.22 would have
        # fired branch 2), so sweep the whole allowed range.
        for bass in (0.0, 0.10, 0.15, 0.20):
            self.assertEqual(
                _classify_from_features(0.572, bass, 0.005, 0.0, 0.19),
                "ambient_or_sfx",
                f"U4 flipped to speech at bass={bass}",
            )

    def test_bodycount_now_speech(self):
        # speech 0.477, bass 0.293, pause 0.546, dead 6.04/30 = 0.201,
        # bpm_conf 0.05. Branch 1 fails on bass; the new branch fires.
        self.assertEqual(
            _classify_from_features(0.477, 0.293, 0.546, 0.201, 0.05),
            "speech_plus_bgm",
        )

    def test_pachinko_now_speech_thin_margins(self):
        # speech 0.449, bass 0.169, pause 0.131, dead 0.0, bpm 0.0.
        # New-branch margins are THIN (speech +0.009, pause +0.011) —
        # a re-encode could move this sample across the gate; the test
        # pins the recorded vector so any drift is visible, not silent.
        self.assertEqual(
            _classify_from_features(0.449, 0.169, 0.131, 0.0, 0.0),
            "speech_plus_bgm",
        )

    def test_prison_now_speech(self):
        # speech 0.545, bass 0.244, pause 0.193, dead 0.0, bpm 0.0.
        # Branch 1 misses by 0.005 on speech; the new branch fires.
        self.assertEqual(
            _classify_from_features(0.545, 0.244, 0.193, 0.0, 0.0),
            "speech_plus_bgm",
        )

    def test_new_branch_gate_boundaries(self):
        # Exactly on the gates -> speech; just below either gate -> the
        # track falls through (no bass/beat, speech < 0.48) to ambient.
        self.assertEqual(
            _classify_from_features(0.44, 0.0, 0.12, 0.0, 0.0),
            "speech_plus_bgm",
        )
        self.assertEqual(
            _classify_from_features(0.439, 0.0, 0.12, 0.0, 0.0),
            "ambient_or_sfx",
        )
        self.assertEqual(
            _classify_from_features(0.50, 0.0, 0.119, 0.0, 0.0),
            "ambient_or_sfx",
        )


class TestGroundTruthVideosAreSpeech(unittest.TestCase):
    """End-to-end on the real files: all three narrations must read a
    speech class in v2.0.5 (they read music_only / ambient_or_sfx in
    v2.0.4). Skips when the files are absent (fresh checkout)."""

    def _check(self, path: Path, duration: float, dead_air_ratio: float, expect_feats: dict):
        if not path.exists():
            self.skipTest(f"file missing: {path}")
        samples = _decode(path)
        bpm, bpm_conf = _estimate_bpm(samples, SR)
        audio_type, feats = _classify_audio_content(samples, SR, dead_air_ratio, bpm_conf)
        for key, val in expect_feats.items():
            self.assertAlmostEqual(feats[key], val, delta=0.02, msg=key)
        self.assertIn(audio_type, ("speech_only", "speech_plus_bgm"))
        with tempfile.TemporaryDirectory() as td:
            res = analyze_audio(path, duration, [], Path(td))
        self.assertIn(res["audio_type"], ("speech_only", "speech_plus_bgm"))
        self.assertIsNone(res["estimated_bpm"])

    def test_bodycount_full_pipeline(self):
        self._check(BODYCOUNT, 30.0, 0.201, {
            "speech_band_ratio": 0.477,
            "bass_band_ratio": 0.293,
            "modulation_pause_ratio": 0.546,
        })

    def test_pachinko_full_pipeline(self):
        self._check(PACHINKO, 45.09, 0.0, {
            "speech_band_ratio": 0.449,
            "bass_band_ratio": 0.169,
            "modulation_pause_ratio": 0.131,
        })

    def test_prison_full_pipeline(self):
        self._check(PRISON, 45.23, 0.0, {
            "speech_band_ratio": 0.545,
            "bass_band_ratio": 0.244,
            "modulation_pause_ratio": 0.193,
        })


if __name__ == "__main__":
    unittest.main()
