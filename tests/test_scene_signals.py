import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tools import scene_signals as ss  # noqa: E402

try:
    import cv2
except Exception:
    cv2 = None
try:
    import soundfile as sf
except Exception:
    sf = None


def utts():
    return [
        {"start": 0.0, "end": 1.5, "speaker": "A", "text": "Wait, I--"},
        {"start": 1.4, "end": 3.0, "speaker": "B", "text": "No.", "orig_rel_db": -3},
        {"start": 4.0, "end": 5.0, "speaker": "A", "text": "Fine."},
    ]


class SceneSignalsTest(unittest.TestCase):
    def test_missing_media_fallback(self):
        u = utts()
        s = ss.enrich(u, "/nonexistent.mp4", None)
        self.assertFalse(s["video"])
        self.assertFalse(s["audio"])
        for x in u:
            json.dumps(x["scene_signal"])
            self.assertIn("video", x["scene_signal"]["missing"])
        self.assertEqual(u[1]["scene_signal"]["rel_db"], -3.0)
        self.assertEqual(u[1]["scene_signal"]["db_src"], "orig_rel_db")
        self.assertIsNone(u[0]["scene_signal"]["cut_after"])

    def test_overlap_interruption(self):
        u = utts()
        s = ss.enrich(u, None, None)
        self.assertGreater(u[1]["scene_signal"]["overlap_s"], 0.05)
        self.assertEqual(u[1]["scene_signal"]["interrupted"], "prev_cut_off")
        self.assertEqual(s["interruptions"], 1)
        self.assertIsNone(u[2]["scene_signal"]["interrupted"])

    def test_empty(self):
        self.assertEqual(ss.enrich([], None, None)["n"], 0)

    @unittest.skipIf(sf is None, "no soundfile")
    def test_audio_relative_db(self):
        sr = 8000
        x = np.zeros(sr * 6, dtype="float32")
        x[: sr * 2] = 0.1
        x[sr * 4 : sr * 5] = 0.4
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "v.wav")
            sf.write(p, x, sr)
            u = [{"start": 0.0, "end": 1.0}, {"start": 1.0, "end": 2.0}, {"start": 4.0, "end": 5.0}]
            s = ss.enrich(u, None, p)
        self.assertTrue(s["audio"])
        self.assertAlmostEqual(u[2]["scene_signal"]["rel_db"], 12.0, delta=0.3)
        self.assertAlmostEqual(u[0]["scene_signal"]["rel_db"], 0.0, delta=0.3)

    @unittest.skipIf(cv2 is None, "no cv2")
    def test_visual_cut(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "v.avi")
            w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 10, (128, 72))
            if not w.isOpened():
                self.skipTest("no writer")
            for i in range(60):
                f = np.zeros((72, 128, 3), np.uint8)
                if i < 30:
                    f[:] = (200, 40, 40)
                else:
                    f[:] = (30, 30, 230)
                w.write(f)
            w.release()
            u = [{"start": 0.5, "end": 2.0}, {"start": 4.0, "end": 5.5}, {"start": 5.6, "end": 5.9}]
            s = ss.enrich(u, p, None)
        self.assertTrue(s["video"])
        self.assertTrue(u[1]["scene_signal"]["cut_before"])
        self.assertFalse(u[2]["scene_signal"]["cut_before"])
        self.assertIsNotNone(u[0]["scene_signal"]["bright"])


if __name__ == "__main__":
    unittest.main()
