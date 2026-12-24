#!/usr/bin/env python3
"""Targeted regression tests for idiomatic expressions and natural transliteration
in tools/scene_editor.py validate_candidate()."""
from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
TOOLS_DIR = os.path.join(ROOT, "tools")
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from tools.scene_editor import validate_candidate


class TestSceneIdiomsAndTransliteration(unittest.TestCase):
    def test_positive_suggestion_why_dont_you_passes_with_imperative(self) -> None:
        line = {"id": "1", "text": "Brad, why don't you get up here"}
        res = validate_candidate(
            "Bred, qani, chiqing.",
            "Bred, qani, chiqing.",
            line=line,
            glossary={"Brad": "Bred"},
        )
        self.assertTrue(res["ok"], f"Expected pass, got codes={res['codes']} reasons={res['reasons']}")

    def test_real_negative_question_why_dont_you_know_stays_blocked(self) -> None:
        line = {"id": "2", "text": "Why don't you know?"}
        res = validate_candidate(
            "Biling.",
            "Biling.",
            line=line,
        )
        self.assertFalse(res["ok"])
        self.assertIn("NEGATION_LOST", res["codes"])

    def test_why_dont_you_without_imperative_marker_stays_blocked(self) -> None:
        line = {"id": "3", "text": "Brad, why don't you get up here"}
        res = validate_candidate(
            "Bred, bu yerda.",
            "Bred, bu yerda.",
            line=line,
            glossary={"Brad": "Bred"},
        )
        self.assertFalse(res["ok"])
        self.assertIn("NEGATION_LOST", res["codes"])

    def test_actual_negation_remains_blocked(self) -> None:
        line = {"id": "4", "text": "I don't want to go."}
        res = validate_candidate(
            "Men borishni xohlayman.",
            "Men borishni xohlayman.",
            line=line,
        )
        self.assertFalse(res["ok"])
        self.assertIn("NEGATION_LOST", res["codes"])

    def test_idiomatic_first_thing_with_darrov_passes(self) -> None:
        line = {"id": "5", "text": "The first thing you do is call me."}
        res = validate_candidate(
            "Darrov menga qo'ng'iroq qiling.",
            "Darrov menga qo'ng'iroq qiling.",
            line=line,
        )
        self.assertTrue(res["ok"], f"Expected pass, got codes={res['codes']} reasons={res['reasons']}")

    def test_idiomatic_first_thing_still_blocks_other_omitted_number(self) -> None:
        line = {"id": "6", "text": "The first thing you do is call 3 people."}
        res = validate_candidate(
            "Darrov odamlarga qo'ng'iroq qiling.",
            "Darrov odamlarga qo'ng'iroq qiling.",
            line=line,
        )
        self.assertFalse(res["ok"])
        self.assertIn("NUMBER_LOST", res["codes"])

    def test_literal_first_period_remains_blocked(self) -> None:
        line = {"id": "7", "text": "First period starts now."}
        res = validate_candidate(
            "Darrov boshlanadi.",
            "Darrov boshlanadi.",
            line=line,
        )
        self.assertFalse(res["ok"])
        self.assertIn("NUMBER_LOST", res["codes"])

    def test_transliteration_dixon_x_to_ks_passes(self) -> None:
        line = {"id": "8", "text": "I came all the way from Dixon."}
        res = validate_candidate(
            "Diksondan keldim!",
            "Diksondan keldim!",
            line=line,
        )
        self.assertTrue(res["ok"], f"Expected pass, got codes={res['codes']} reasons={res['reasons']}")

    def test_transliteration_frankie_to_frenki_passes(self) -> None:
        line = {"id": "9", "text": "You're Frankie."}
        res = validate_candidate(
            "Frenki.",
            "Frenki.",
            line=line,
        )
        self.assertTrue(res["ok"], f"Expected pass, got codes={res['codes']} reasons={res['reasons']}")

    def test_wrong_name_and_glossary_remain_blocked(self) -> None:
        line_place = {"id": "10", "text": "I came all the way from Dixon."}
        res_place = validate_candidate(
            "Bostondan keldim!",
            "Bostondan keldim!",
            line=line_place,
        )
        self.assertFalse(res_place["ok"])
        self.assertIn("NAME_OR_GLOSSARY_LOST", res_place["codes"])

        line_gloss = {"id": "11", "text": "You're Frankie."}
        res_gloss = validate_candidate(
            "Tom.",
            "Tom.",
            line=line_gloss,
            glossary={"Frankie": "Frenki"},
        )
        self.assertFalse(res_gloss["ok"])
        self.assertIn("NAME_OR_GLOSSARY_LOST", res_gloss["codes"])


if __name__ == "__main__":
    unittest.main()
