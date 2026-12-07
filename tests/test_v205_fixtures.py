"""v2.0.5 ground-truth fixtures: the 3 videos from the 2026-12-07 round.

Manifest: tests/ground_truth_fixtures.json. The videos are NOT committed
(prison is 34.7 MB; the others live in the user's media library), so each
test SKIPS cleanly when its file is absent — run the full fixture check on
a machine that has the files.

Truth (verified by a human watching the video) vs v2.0.5 behaviour:
  bodycount-30s  code_motion, narration  -> code_motion 91%, conf 0.84,
                                audio speech_plus_bgm (PASS)
  pachinko-japan 2D animation, narration -> live 43%, conf 0.54,
                                audio speech_plus_bgm (KNOWN FAILURE:
                                still reads live; see (b) in CHANGELOG)
  prison-tunnel  hybrid 3D+2D, narration -> hybrid 48%, conf 0.53,
                                audio speech_plus_bgm (PASS)

The pachinko test pins the CURRENT (wrong) verdict deliberately: the
failure is the product's known error, and the test must be updated — not
weakened — when the live rule is fixed. See the manifest for details.

Run from the repo root:
    .venv/bin/python -m unittest tests.test_v205_fixtures -v
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VENV_BIN = REPO_ROOT / ".venv" / "bin" / "videodna"
VIDEODNA_BIN = str(VENV_BIN if VENV_BIN.exists() else shutil.which("videodna"))
MANIFEST = json.loads(
    (REPO_ROOT / "tests" / "ground_truth_fixtures.json").read_text(encoding="utf-8")
)


def _fixture(name: str) -> dict:
    for f in MANIFEST["fixtures"]:
        if f["name"] == name:
            return f
    raise KeyError(name)


def _analyze(video: Path, out_dir: Path) -> dict:
    subprocess.run(
        [VIDEODNA_BIN, "analyze", str(video), "-o", str(out_dir), "--mode", "short"],
        check=True, capture_output=True, text=True,
    )
    return json.loads((out_dir / "blueprint.json").read_text(encoding="utf-8"))


class TestGroundTruthFixtures(unittest.TestCase):
    def _run(self, name: str) -> dict:
        fx = _fixture(name)
        video = Path(fx["path"])
        if not video.exists():
            self.skipTest(f"ground-truth fixture missing: {video}")
        with tempfile.TemporaryDirectory() as td:
            return _analyze(video, Path(td) / name)

    def test_bodycount_reads_code_motion_and_speech(self):
        bp = self._run("bodycount-30s")
        verdict = bp["forensics"]["verdict_summary"]
        self.assertTrue(verdict.startswith("code_motion"), verdict)
        self.assertIn("code_motion 91%", verdict)
        self.assertGreaterEqual(bp["forensics"]["overall_confidence"], 0.7)
        self.assertEqual(bp["audio"]["audio_type"], "speech_plus_bgm")
        labels = Counter(s["predicted_type"] for s in bp["forensics"]["per_shot"])
        self.assertEqual(labels["code_motion"], 5)
        self.assertEqual(len(bp["forensics"]["per_shot"]), 5)

    def test_pachinko_audio_fixed_but_visual_still_reads_live(self):
        # KNOWN FAILURE (v2.0.5): the audio fix lands (narration now reads
        # speech_plus_bgm) but the visual verdict still reads live on top
        # — 10/16 shots called live, 1 hybrid, 5 unknown. The flat-colour /
        # hard-edge investigation (b) found no signal that cleanly
        # separates painterly 2D backgrounds from live footage, so no rule
        # was forced. When (b) is solved, flip this test to assert a
        # non-live top verdict AND update the manifest + the shot-2 unit
        # test in tests/test_v205_forensics.py together.
        bp = self._run("pachinko-japan")
        verdict = bp["forensics"]["verdict_summary"]
        self.assertTrue(verdict.startswith("live"), verdict)
        self.assertIn("live 43%", verdict)
        self.assertEqual(bp["audio"]["audio_type"], "speech_plus_bgm")
        labels = Counter(s["predicted_type"] for s in bp["forensics"]["per_shot"])
        self.assertEqual(labels["live"], 10)
        self.assertEqual(labels["hybrid"], 1)

    def test_prison_reads_hybrid_and_speech(self):
        bp = self._run("prison-tunnel")
        verdict = bp["forensics"]["verdict_summary"]
        self.assertTrue(verdict.startswith("hybrid"), verdict)
        self.assertIn("hybrid 48%", verdict)
        self.assertGreaterEqual(bp["forensics"]["overall_confidence"], 0.5)
        self.assertEqual(bp["audio"]["audio_type"], "speech_plus_bgm")
        labels = Counter(s["predicted_type"] for s in bp["forensics"]["per_shot"])
        self.assertEqual(labels["hybrid"], 19)
        self.assertEqual(len(bp["forensics"]["per_shot"]), 24)


if __name__ == "__main__":
    unittest.main()
