import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from phonetic_names import normalize_tts_text, explain


class PhoneticNamesTest(unittest.TestCase):
    def test_longest_name_wins(self):
        self.assertEqual(normalize_tts_text("Steve Rogers va Rogers"), "Stiv Rojers va Rojers")

    def test_tags_are_untouched(self):
        self.assertEqual(normalize_tts_text("[Rogers] Rogers"), "[Rogers] Rojers")

    def test_word_boundary(self):
        self.assertEqual(normalize_tts_text("Carterton Carter"), "Carterton Karter")

    def test_subtitle_can_remain_original(self):
        source = "Agent Carter."
        self.assertEqual(source, "Agent Carter.")
        self.assertEqual(normalize_tts_text(source), "Agent Karter.")

    def test_explain_is_audit_friendly(self):
        self.assertEqual(explain("Hodge"), [{"match": "Hodge", "tts": "Hodj"}])

    def test_job_has_one_delivery_tag(self):
        import dub
        voices = {"elevenlabs": {"speaker_0": {"voice_id": "v"}, "model_id": "m"}}
        line = {
            "id": "1", "speaker": "speaker_0", "start": 0, "end": 2,
            "uz": "Agent Carter", "tts_text": "[serious] Agent Carter",
            "emotion": {"el_tags": "[serious]"},
            "delivery_plan": {"delivery_style": "normal", "orig_rel_db": 0},
        }
        job = dub.job_for("elevenlabs", voices, line)
        self.assertEqual(job["text"], "[serious] Agent Karter")


if __name__ == "__main__":
    unittest.main()
