"""TTS-only phonetic normalization for foreign names.

The subtitle/script text remains unchanged. Rules are whole-word, Unicode-aware,
case-insensitive, and longest-first so ``Steve Rogers`` wins over ``Rogers``.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES_FILE = ROOT / "pronunciation_names.json"
TAG_RE = re.compile(r"(\[[^\[\]]*\])")


def load_entries(path: Path = NAMES_FILE) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    entries = raw.get("entries", [])
    return [e for e in entries if isinstance(e, dict) and e.get("match") and e.get("tts")]


def _pattern(entries: list[dict[str, str]]) -> tuple[re.Pattern[str], dict[str, str]] | tuple[None, dict[str, str]]:
    ordered = sorted(entries, key=lambda e: len(str(e["match"])), reverse=True)
    if not ordered:
        return None, {}
    lookup = {str(e["match"]).casefold(): str(e["tts"]) for e in ordered}
    rx = re.compile(
        r"(?<![\w])(?:" + "|".join(re.escape(str(e["match"])) for e in ordered) + r")(?![\w])",
        re.IGNORECASE | re.UNICODE,
    )
    return rx, lookup


def normalize_tts_text(text: str, entries: list[dict[str, str]] | None = None) -> str:
    """Replace names outside ElevenLabs tags, preserving capitalization of tags."""
    if not isinstance(text, str) or not text:
        return text
    rx, lookup = _pattern(load_entries() if entries is None else entries)
    if rx is None:
        return text

    def replace_plain(chunk: str) -> str:
        return rx.sub(lambda m: lookup.get(m.group(0).casefold(), m.group(0)), chunk)

    return "".join(chunk if TAG_RE.fullmatch(chunk) else replace_plain(chunk)
                   for chunk in TAG_RE.split(text))


def explain(text: str) -> list[dict[str, str]]:
    """Return applied rules for QA logs without changing the input."""
    out = []
    for entry in load_entries():
        if re.search(rf"(?<![\w]){re.escape(entry['match'])}(?![\w])", text, re.I | re.U):
            out.append({"match": entry["match"], "tts": entry["tts"]})
    return out
