from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import auto_cast
import casting_policy


class TestMaturePriorityAndLegacyBank(unittest.TestCase):
    def test_mature_self_id_outranks_compatible_adult_role_and_dialogue(self) -> None:
        ev = casting_policy.infer_speaker_age_evidence(
            [
                {"src": "They said they needed a sub for Roberta."},
                {"src": "What do they think, it's easy for a woman my age and all the money that it costs?"},
            ],
            character_name="O\u2018rinbosar muallima",
            av_status="av_not_run",
            gender="female",
            f0_med_hz=314.8,
            f0_p25_hz=274.5,
            voiced_sec=14.65,
        )
        self.assertEqual(ev["age_band"], "mature_adult")
        self.assertEqual(ev["evidence_level"], "high")
        self.assertFalse(ev["verified"])
        self.assertTrue(ev["needs_review"])
        self.assertIn("AV_NOT_RUN", ev["flags"])

    def test_adult_role_without_mature_cue_stays_adult(self) -> None:
        ev = casting_policy.infer_speaker_age_evidence(
            [{"src": "Open your books to page ten."}],
            character_name="Muallima",
            av_status="av_not_run",
            gender="female",
        )
        self.assertEqual(ev["age_band"], "adult")
        self.assertFalse(ev["verified"])

    def test_weak_mature_vision_does_not_override_adult_role(self) -> None:
        ev = casting_policy.infer_speaker_age_evidence(
            [{"src": "Please sit down."}],
            character_name="Muallima",
            vision_age_band="mature_adult",
            vision_confidence="low",
            av_status="av_not_run",
            gender="female",
        )
        self.assertEqual(ev["age_band"], "adult")
        self.assertFalse(ev["verified"])

    def test_conflicting_youth_evidence_is_conservative(self) -> None:
        ev = casting_policy.infer_speaker_age_evidence(
            [
                {"src": "It's hard for a woman my age, and my homework is due tomorrow."},
            ],
            character_name="Muallima",
            av_status="verified",
            gender="female",
        )
        self.assertTrue(ev["conflict"])
        self.assertEqual(ev["evidence_level"], "low")
        self.assertFalse(ev["verified"])
        self.assertTrue(ev["needs_review"])
        self.assertIn("AGE_EVIDENCE_CONFLICT", ev["flags"])

    def test_legacy_bank_without_metadata_preserves_young_adult_for_female_studio(self) -> None:
        legacy_bank = {
            "archetypes": {
                "female_mid": {
                    "gender": "female",
                    "age_band": "adult",
                    "voice_id": "kKlD8o1eNHDvE6cDap6N",
                    "voice_name": "UzBank_dub_female_1",
                    "voices": [
                        {
                            "voice_id": "kKlD8o1eNHDvE6cDap6N",
                            "voice_name": "UzBank_dub_female_1",
                        },
                        {
                            "voice_id": "HFR5wbmYTYP6fhDb1BHG",
                            "voice_name": "UzBank_female_studio",
                        },
                    ],
                }
            }
        }
        band = auto_cast.get_voice_age_band(
            voice_id="HFR5wbmYTYP6fhDb1BHG",
            voice_name="UzBank_female_studio",
            archetype="female_mid",
            bank_cfg=legacy_bank,
        )
        self.assertEqual(band, "young_adult")

        picked_id, picked_name = auto_cast.match_elevenlabs_voice(
            "female_mid",
            legacy_bank,
            [],
            used_ids={"kKlD8o1eNHDvE6cDap6N"},
            age_band="mature_adult",
        )
        self.assertNotEqual(picked_id, "HFR5wbmYTYP6fhDb1BHG")
        self.assertEqual(picked_id, "kKlD8o1eNHDvE6cDap6N")
        self.assertEqual(picked_name, "UzBank_dub_female_1")

    def test_voice_bank_female_young_label_has_no_studio_2_reference(self) -> None:
        bank = json.loads((ROOT / "voice_bank.json").read_text(encoding="utf-8"))
        label = bank["archetypes"]["female_young"]["label"]
        self.assertNotIn("#2", label)
        self.assertNotIn("Studiya #2", label)
        self.assertNotIn("Studio #2", label)


if __name__ == "__main__":
    unittest.main()
