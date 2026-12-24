#!/usr/bin/env python3
"""
translation_qa.py — Umumiy (filmga bog'lanmagan) o'zbekcha dublyaj tarjima va
qisqartirish (auto-shorten) validatsiya, prompt va oflayn QA moduli.

Hech qanday film nomi, replika ID si yoki qahramon nomi hardcode qilinmaydi.
Tekshiruvlar:
  - Begona / dublikat ID, bo'sh matn, qisqarmagan/uzunroq javobni rad etish
  - manual_translation, locked, per-line overrides va override WAV himoyasi
  - Son/raqam va inkor (negation) ma'nosi yo'qolishini aniqlash
  - Umumiy o'zbekcha imlo (x/h, o'/g' tutuq belgisi, begona to'ldiruvchilar, tts_text dagi raqam)
"""
from __future__ import annotations

import json
import re
from typing import Any

from asr_dialogue import count_uz_syllables, estimate_uz_duration_sec

# Umumiy ingliz/rus/o'zbek raqam so'zlari -> kanonik son qiymati
_NUM_WORDS: dict[str, int] = {
    # English cardinals & ordinals
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000,
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    # Uzbek cardinals & ordinals (roots)
    "nol": 0, "bir": 1, "ikki": 2, "uch": 3, "to'rt": 4, "besh": 5,
    "olti": 6, "yetti": 7, "sakkiz": 8, "to'qqiz": 9, "o'n": 10,
    "yigirma": 20, "o'ttiz": 30, "qirq": 40, "ellik": 50, "oltmish": 60,
    "yetmish": 70, "sakson": 80, "to'qson": 90, "yuz": 100, "ming": 1000,
    "birinchi": 1, "ikkinchi": 2, "uchinchi": 3, "to'rtinchi": 4, "beshinchi": 5,
    "oltinchi": 6, "yettinchi": 7, "sakkizinchi": 8, "to'qqizinchi": 9, "o'ninchi": 10,
}

# O'zbek tilidagi keng tarqalgan x/h imlo xatolari (umumiy lug'at)
UZ_COMMON_SPELLING_RULES: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\bhohla\w*", flags=re.I), "xohla*", "O'zbek imlosida 'hohla-' emas, 'xohla-' yoziladi"),
    (re.compile(r"\bxam\b", flags=re.I), "ham", "O'zbek imlosida 'xam' emas, 'ham' yoziladi"),
    (re.compile(r"\bxamma\w*", flags=re.I), "hamma*", "O'zbek imlosida 'xamma' emas, 'hamma' yoziladi"),
    (re.compile(r"\bxozir\w*", flags=re.I), "hozir*", "O'zbek imlosida 'xozir' emas, 'hozir' yoziladi"),
    (re.compile(r"\bxech\b", flags=re.I), "hech", "O'zbek imlosida 'xech' emas, 'hech' yoziladi"),
    (re.compile(r"\bxali\b", flags=re.I), "hali", "O'zbek imlosida 'xali' emas, 'hali' yoziladi"),
    (re.compile(r"\bxayot\w*", flags=re.I), "hayot*", "O'zbek imlosida 'xayot' emas, 'hayot' yoziladi"),
]

# Inglizcha tarjima qilinmay qolib ketgan to'ldiruvchi so'zlar
LEAKED_FILLER_RE = re.compile(r"(?:^|[\s,;:.!?])(uh|um|erm|uhh|umm)(?=$|[\s,;:.!?])", flags=re.I)

# Inkor (negation) belgilari — ingliz, rus va o'zbek tillari uchun
EN_NEG_RE = re.compile(
    r"\b(?:no|not|never|none|nothing|nobody|nowhere|neither|nor|cannot|can't|won't|wouldn't|"
    r"don't|doesn't|didn't|isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't|shouldn't|couldn't|mustn't|ain't)\b",
    flags=re.I,
)
RU_NEG_RE = re.compile(r"\b(?:не|нет|ни|никогда|ничего|никто|нельзя)\b", flags=re.I)
UZ_NEG_RE = re.compile(
    r"(?:\b(?:yo['’`]?q|emas|hech|aslo|zinhar|bo['’`]?lmaydi|mumkin\s+emas|kerak\s+emas|shart\s+emas)\b|"
    r"\w+(?:mayman|maysan|maysiz|maydi|maymiz|maydilar|mayapman|mayapsan|mayapsiz|mayapti|mayapmiz|mayapsizlar|"
    r"magan\w*|mab\w*|madim|mading\w*|madi|madik|madilar|mang\w*|mas\w*|ma(?:\b|[!?.…,-])))",
    flags=re.I,
)

# Inglizcha inkor bo'lmagan ko'p uchraydigan frazalar ("no problem" dan tashqari asosiy inkorlar saqlanadi)
_APOSTROPHE_OG_RE = re.compile(r"[oOgG]['’ʻ`]")


BLOCKING_QA_CODES: set[str] = {
    "INVALID_TYPE",
    "EMPTY_TRANSLATION",
    "UZ_TTS_CONTRADICTION",
    "UZ_TTS_NUMBER_MISMATCH",
    "UZ_TTS_MISMATCH",
    "NUMBER_LOST",
    "NEGATION_LOST",
    "UZ_SPELLING",
    "LEAKED_FILLER",
    "UNSPELLED_DIGIT_TTS",
}


def _norm_apostrophe(text: str) -> str:
    return re.sub(r"[\u2018\u2019\u02BC\u02BB`]", "'", str(text or ""))


def _content_word_roots(text: str) -> set[str]:
    clean = _norm_apostrophe(re.sub(r"\[[^\]]+\]", " ", text)).lower()
    words = [w.strip("'") for w in re.findall(r"[a-z']+", clean) if len(w.strip("'")) >= 3]
    return {w[:3] for w in words if w}


def _uz_tts_divergent(uz_s: str, tts_s: str) -> bool:
    """uz va tts_text bir-biridan tubdan farq qiluvchi zid/aloqasiz matn ekanini aniqlaydi."""
    if uz_s.lower() == tts_s.lower():
        return False
    # Agar uz ichida raqam bo'lib, tts_text uni so'zga aylantirgan bo'lsa — uzunlik oshadi, bu normal
    uz_has_digit = bool(re.search(r"\d", re.sub(r"\[[^\]]+\]", "", uz_s)))
    uz_roots = _content_word_roots(uz_s)
    tts_roots = _content_word_roots(tts_s)
    if len(uz_roots) >= 2 and len(tts_roots) >= 1 and not uz_has_digit:
        if len(uz_roots & tts_roots) == 0:
            return True
    if not uz_has_digit and len(uz_s) >= 8 and len(tts_s) < len(uz_s) * 0.45:
        return True
    return False


def extract_numeric_tokens(text: str) -> set[int]:
    """Matndagi barcha sonlarni (raqamlar va ingliz/o'zbek son so'zlari) kanonik to'plamga yig'adi."""
    s = _norm_apostrophe(re.sub(r"\[[^\]]+\]", " ", str(text or ""))).lower()
    nums: set[int] = set()
    for m in re.finditer(r"\b\d+\b", s):
        try:
            nums.add(int(m.group(0)))
        except ValueError:
            pass
    def _tok_val(tok: str) -> int | None:
        v = _NUM_WORDS.get(tok)
        if v is not None:
            return v
        for suf in ("inchi", "nchi", "lik", "ta", "dan", "ga", "da", "ni", "lar"):
            if tok.endswith(suf) and len(tok) > len(suf) + 1:
                stem = tok[: -len(suf)]
                if stem in _NUM_WORDS:
                    return _NUM_WORDS[stem]
        return None

    # O'zbekcha tartib/qo'shma sonlar: "o'n yettinchi" -> 17, "besh yuz" -> 500, "beshlik" -> 5
    tokens = re.findall(r"[a-z']+", s)
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        # Inglizcha "a second" / "one second" — vaqt birligi (soniya), 2-tartib soni emas!
        if tok == "second" and i > 0 and tokens[i - 1] in ("a", "one", "per", "every"):
            i += 1
            continue
        val = _tok_val(tok)
        if val is not None:
            # Ko'paytma sonlar: "besh yuz" -> 500, "ikki ming" -> 2000, "five hundred" -> 500
            if 1 <= val <= 99 and i + 1 < len(tokens):
                nv = _tok_val(tokens[i + 1])
                if nv in (100, 1000):
                    nums.add(val * nv)
                    i += 2
                    continue
            # 11..19 va 21..99 qo'shma sonlar: "o'n yetti" -> 17, "twenty five" -> 25
            if val in (10, 20, 30, 40, 50, 60, 70, 80, 90) and i + 1 < len(tokens):
                nv = _tok_val(tokens[i + 1])
                if nv is not None and 1 <= nv <= 9:
                    nums.add(val + nv)
                    i += 2
                    continue
            nums.add(val)
        i += 1
    return nums


def has_negation(text: str) -> bool:
    """Matnda aniq inkor (negation) ma'nosi borligini tekshiradi."""
    s = _norm_apostrophe(re.sub(r"\[[^\]]+\]", " ", str(text or "")))
    return bool(EN_NEG_RE.search(s) or RU_NEG_RE.search(s) or UZ_NEG_RE.search(s))


def check_uz_spelling_and_style(uz: Any, tts_text: Any = None, src: str = "") -> list[dict[str, Any]]:
    """O'zbekcha dublyaj matnidagi umumiy tur, imlo, raqam, inkor, zid ma'no va TTS muammolarini
    `uz` va `tts_text` ning HAR IKKISIDA ALOHIDA tekshiradi."""
    issues: list[dict[str, Any]] = []
    if not isinstance(uz, str):
        issues.append({"code": "INVALID_TYPE", "severity": "error", "detail": f"uz maydoni satr (str) emas: {type(uz).__name__}"})
        return issues
    if tts_text is not None and not isinstance(tts_text, str):
        issues.append({"code": "INVALID_TYPE", "severity": "error", "detail": f"tts_text maydoni satr (str) emas: {type(tts_text).__name__}"})
        return issues

    uz_s = _norm_apostrophe(uz).strip()
    tts_s = _norm_apostrophe(tts_text if tts_text is not None else uz_s).strip()
    src_s = str(src or "").strip() if isinstance(src, str) else ""

    if not uz_s or not tts_s:
        issues.append({"code": "EMPTY_TRANSLATION", "severity": "error", "detail": "Tarjima yoki tts_text matni bo'sh"})
        return issues

    # 1) O'zbekcha x/h imlo xatolari (har ikki matnda alohida)
    for pat, fix_hint, msg in UZ_COMMON_SPELLING_RULES:
        m = pat.search(uz_s) or pat.search(tts_s)
        if m:
            issues.append({
                "code": "UZ_SPELLING",
                "severity": "warn",
                "detail": f"{msg} ('{m.group(0)}' -> {fix_hint})",
            })

    # 2) Tarjima qilinmay qolib ketgan inglizcha to'ldiruvchilar ('uh', 'um')
    if uz_s.lower() != src_s.lower():
        mf = LEAKED_FILLER_RE.search(uz_s) or LEAKED_FILLER_RE.search(tts_s)
        if mf:
            issues.append({
                "code": "LEAKED_FILLER",
                "severity": "warn",
                "detail": f"Tarjimada inglizcha to'ldiruvchi ('{mf.group(1)}') qolib ketgan",
            })

    # 3) tts_text ichida yozuvga aylantirilmagan raqamlar
    if re.search(r"\d", re.sub(r"\[[^\]]+\]", "", tts_s)):
        issues.append({
            "code": "UNSPELLED_DIGIT_TTS",
            "severity": "warn",
            "detail": "tts_text ichida raqam so'z bilan yozilmagan (TTS talaffuzi buzilishi mumkin)",
        })

    # 4) Sonlar: uz va tts_text ning HAR IKKISIDA alohida tekshirish + o'zaro muvofiqlik
    uz_nums = extract_numeric_tokens(uz_s)
    tts_nums = extract_numeric_tokens(tts_s)
    if uz_nums != tts_nums:
        issues.append({
            "code": "UZ_TTS_NUMBER_MISMATCH",
            "severity": "error",
            "detail": f"uz ({sorted(uz_nums)}) va tts_text ({sorted(tts_nums)}) dagi sonlar mos emas",
        })
    if src_s:
        src_nums = extract_numeric_tokens(src_s)
        strict_nums = {n for n in src_nums if n >= 2 or bool(re.search(r"\b(?:0|1|first)\b", src_s, flags=re.I))}
        if strict_nums:
            miss_uz = sorted(strict_nums - uz_nums)
            miss_tts = sorted(strict_nums - tts_nums)
            if miss_uz or miss_tts:
                miss_all = sorted(set(miss_uz) | set(miss_tts))
                where = "uz va tts_text" if (miss_uz and miss_tts) else ("uz" if miss_uz else "tts_text")
                issues.append({
                    "code": "NUMBER_LOST",
                    "severity": "warn",
                    "detail": f"Manbadagi son(lar) {where} da topilmadi: {miss_all}",
                })

    # 5) Inkor: uz va tts_text ning HAR IKKISIDA alohida tekshirish + zid ma'no nazorati
    uz_neg = has_negation(uz_s)
    tts_neg = has_negation(tts_s)
    if uz_neg != tts_neg:
        issues.append({
            "code": "UZ_TTS_CONTRADICTION",
            "severity": "error",
            "detail": "uz va tts_text o'zaro zid (birida inkor bor, ikkinchisida yo'q)",
        })
    elif src_s and has_negation(src_s) and (not uz_neg or not tts_neg):
        issues.append({
            "code": "NEGATION_LOST",
            "severity": "warn",
            "detail": "Manbadagi inkor ma'nosi tarjimada yo'qolgan bo'lishi mumkin",
        })

    # 6) uz va tts_text mazmunan tubdan ajralib qolmasligi
    if _uz_tts_divergent(uz_s, tts_s):
        issues.append({
            "code": "UZ_TTS_MISMATCH",
            "severity": "error",
            "detail": "uz va tts_text mazmunan bir-biriga mos emas",
        })

    return issues


def build_auto_shorten_prompt(payload: list[dict[str, Any]]) -> str:
    """Studio auto-shorten uchun kontekstli, haqiqiy vaqt byudjetli va ma'no-himoyali umumiy prompt."""
    return (
        "You are an elite Uzbek cinema dubbing ADR editor (lip-sync tightener).\n"
        "Each Uzbek dubbing line below overflowed its REAL time budget ('tts_seconds' > 'available_seconds').\n"
        "Rewrite EACH line into vivid, natural spoken Uzbek (Latin script) while obeying EVERY rule:\n"
        "1. STRICT BUDGET: Stay within 'target_max_chars' characters AND 'target_max_syllables' syllables "
        "(computed for <= 1.25x total speed cap including safe start shift and neighbor lines).\n"
        "2. PRESERVE FULL MEANING: Keep EVERY number/ordinal, negation, sarcasm/irony, character name, "
        "profession/role distinction, intentional dramatic repetition, and formal/informal address ('sen' vs 'siz').\n"
        "3. USE CONTEXT: Read 'prev_context' and 'next_context' so split turns stay grammatically seamless and never lose a replica.\n"
        "4. UZBEK ORTHOGRAPHY & TTS: Always preserve every o' and g' apostrophe, distinguish x/h properly "
        "(e.g. 'xohlamayman', never 'hohlamayman'), never leave English fillers ('uh', 'um'), "
        "spell out numbers in Uzbek words in 'tts_text', and avoid unnecessary pauses/hyphens in 'tts_text'.\n"
        "5. SHORT RESPONSES BY CONTEXT: When someone acknowledges being addressed/summoned (e.g. 'Excuse me.' -> 'Oh, yeah?' or 'Hey.' -> 'Yes?'), "
        "prefer natural 'Labbay?' if time fits, or 'Ha, eshitaman.' ONLY if enough time (>0.95s); NEVER leave bare fragile 'Ha?'. "
        "Do NOT blanket-convert confirming 'Yes.'/'Yeah.', interrupted directions ('Yeah, it's-'), negatives ('No.'), or proper names into 'Labbay'.\n"
        "6. EXACT IDs ONLY: Return ONLY IDs present in the input, with NO duplicates and NO foreign IDs. "
        "Every rewritten line MUST be strictly shorter than 'current_uz' or omitted if it cannot be shortened safely.\n"
        "Return ONLY a valid JSON array: [{\"id\":\"1\",\"uz\":\"...\",\"tts_text\":\"...\"}].\n\n"
        f"Lines:\n{json.dumps(payload, ensure_ascii=False)}"
    )


def validate_shorten_candidates(
    raw_items: list[dict[str, Any]],
    targets_by_id: dict[str, dict[str, Any]],
    line_by_id: dict[str, dict[str, Any]],
    budget_by_id: dict[str, dict[str, Any]],
    *,
    override_wav_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Auto-shorten LLM javoblarini yozishdan OLDIN qat'iy tekshiradi.
    Begona ID, dublikat ID, bo'sh matn, uzunroq/qisqarmagan matn, son/inkor/tutuq/imlo yo'qolishi,
    shuningdek manual_translation / locked / overrides / override WAV qatorlarini HECH QACHON yozmaydi!"""
    ov_wavs = override_wav_ids or set()
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    review_flags: dict[str, str] = {}

    if not isinstance(raw_items, list):
        return {
            "accepted": [],
            "rejected": [{"id": "", "reason": "invalid_payload_type"}],
            "review_flags": {lid: "Qisqartirish javobi noto'g'ri formatda — qo'lda tekshiring" for lid in targets_by_id},
        }

    # Dublikat ID larni oldindan aniqlaymiz: dublikat bo'lsa ikkalasini ham yozmaymiz!
    id_counts: dict[str, int] = {}
    for item in raw_items:
        if isinstance(item, dict):
            raw_id = item.get("id", "")
            if isinstance(raw_id, (bool, list, dict)) or raw_id is None:
                continue
            lid = str(raw_id).strip()
            if lid:
                id_counts[lid] = id_counts.get(lid, 0) + 1

    seen_dup: set[str] = set()
    for item in raw_items:
        if not isinstance(item, dict):
            rejected.append({"id": "", "reason": "non_object_item"})
            continue
        raw_id = item.get("id", "")
        if isinstance(raw_id, (bool, list, dict)) or raw_id is None:
            rejected.append({"id": "", "reason": "invalid_id_type"})
            continue
        lid = str(raw_id).strip()
        if not lid or lid not in targets_by_id:
            rejected.append({"id": lid, "reason": "foreign_id"})
            continue
        if id_counts.get(lid, 0) > 1:
            if lid not in seen_dup:
                seen_dup.add(lid)
                rejected.append({"id": lid, "reason": "duplicate_id"})
                review_flags[lid] = "Qisqartirish javobida dublikat ID qaytgan — yozilmadi"
            continue

        line = line_by_id.get(lid)
        if not line:
            rejected.append({"id": lid, "reason": "missing_line"})
            continue

        # Himoyalangan qatorlarni (manual, locked, per-line overrides, override WAV) hech qachon yozmaymiz!
        if (
            line.get("manual_translation")
            or line.get("locked")
            or bool(line.get("overrides"))
            or lid in ov_wavs
        ):
            rejected.append({"id": lid, "reason": "protected_line"})
            continue

        # Qat'iy tur tekshiruvi: uz va (agar berilsa) tts_text faqat str bo'lishi SHART! (masalan 123, True, list/dict rad etiladi)
        raw_uz = item.get("uz")
        has_tts_key = "tts_text" in item and item.get("tts_text") is not None
        raw_tts = item.get("tts_text") if has_tts_key else raw_uz
        if not isinstance(raw_uz, str) or not isinstance(raw_tts, str):
            rejected.append({
                "id": lid,
                "reason": "invalid_type",
                "uz_type": type(raw_uz).__name__,
                "tts_type": type(raw_tts).__name__,
            })
            review_flags[lid] = "Qisqartirish javobida uz/tts_text satr (str) emas — rad etildi"
            continue

        old_uz = _norm_apostrophe(line.get("uz") or "").strip()
        old_tts = _norm_apostrophe(line.get("tts_text") or old_uz).strip()
        src = str(line.get("src") or "").strip()
        new_uz = _norm_apostrophe(raw_uz).strip()
        new_tts = _norm_apostrophe(raw_tts).strip()

        if not new_uz or not new_tts:
            rejected.append({"id": lid, "reason": "empty_text"})
            review_flags[lid] = "Bo'sh qisqartirish javobi rad etildi"
            continue

        if new_uz == old_uz and new_tts == old_tts:
            rejected.append({"id": lid, "reason": "unchanged"})
            continue

        # 1) Uzunroq yoki qisqarmagan javobni rad etish
        old_syl = count_uz_syllables(old_tts)
        new_syl = count_uz_syllables(new_tts)
        old_est = estimate_uz_duration_sec(old_tts)
        new_est = estimate_uz_duration_sec(new_tts)
        if len(new_tts) >= len(old_tts) and new_syl >= old_syl and new_est >= old_est:
            rejected.append({
                "id": lid,
                "reason": "not_shorter",
                "old_chars": len(old_tts),
                "new_chars": len(new_tts),
            })
            review_flags[lid] = "Taklif qilingan matn qisqarmagan (yoki uzunroq) — rad etildi"
            continue

        # 2) Raqam/son: HAR IKKI matnda (`new_uz` VA `new_tts`) alohida tekshirish + o'zaro moslik!
        ref_nums = extract_numeric_tokens(src) | extract_numeric_tokens(old_uz)
        strict_ref_nums = {n for n in ref_nums if n >= 2 or bool(re.search(r"\b(?:0|1|first|birinchi)\b", f"{src} {old_uz}", flags=re.I))}
        uz_nums = extract_numeric_tokens(new_uz)
        tts_nums = extract_numeric_tokens(new_tts)
        missing_uz_nums = sorted(strict_ref_nums - uz_nums)
        missing_tts_nums = sorted(strict_ref_nums - tts_nums)
        if missing_uz_nums or missing_tts_nums:
            rejected.append({
                "id": lid, "reason": "number_lost",
                "missing_uz": missing_uz_nums, "missing_tts": missing_tts_nums,
            })
            review_flags[lid] = f"Qisqartirishda son(lar) yo'qolgan (uz={missing_uz_nums}, tts={missing_tts_nums}) — rad etildi"
            continue
        if uz_nums != tts_nums:
            rejected.append({
                "id": lid, "reason": "uz_tts_number_mismatch",
                "uz_numbers": sorted(uz_nums), "tts_numbers": sorted(tts_nums),
            })
            review_flags[lid] = "uz va tts_text dagi sonlar o'zaro mos emas — rad etildi"
            continue

        # 3) Inkor: HAR IKKI matnda (`new_uz` VA `new_tts`) alohida tekshirish + o'zaro zidlik nazorati!
        uz_neg = has_negation(new_uz)
        tts_neg = has_negation(new_tts)
        if uz_neg != tts_neg:
            rejected.append({"id": lid, "reason": "uz_tts_contradiction"})
            review_flags[lid] = "uz va tts_text o'zaro zid (inkor/tasdiq mos emas) — rad etildi"
            continue
        if (has_negation(src) or has_negation(old_uz)) and (not uz_neg or not tts_neg):
            rejected.append({"id": lid, "reason": "negation_lost"})
            review_flags[lid] = "Qisqartirishda inkor ma'nosi yo'qolgan — rad etildi"
            continue

        # 4) uz va tts_text mazmunan aloqasiz/zid emasligi
        if _uz_tts_divergent(new_uz, new_tts):
            rejected.append({"id": lid, "reason": "uz_tts_mismatch"})
            review_flags[lid] = "uz va tts_text mazmunan mos emas — rad etildi"
            continue

        # 5) O'/g' tutuq belgisi tushirilmasligi, x/h imlo xatosi va tts_text raqami kiritilmasligi
        if len(_APOSTROPHE_OG_RE.findall(new_uz)) > len(_APOSTROPHE_OG_RE.findall(new_tts)) and not re.search(r"\d", new_uz):
            new_tts = new_uz
        style_errs = [
            e for e in check_uz_spelling_and_style(new_uz, new_tts, src="")
            if e["code"] in ("UZ_SPELLING", "LEAKED_FILLER", "UNSPELLED_DIGIT_TTS", "INVALID_TYPE", "UZ_TTS_CONTRADICTION", "UZ_TTS_NUMBER_MISMATCH", "UZ_TTS_MISMATCH")
        ]
        if style_errs:
            rejected.append({"id": lid, "reason": "uz_spelling_error", "details": style_errs})
            review_flags[lid] = f"Imlo/TTS tekshiruvi sabab rad etildi: {style_errs[0]['detail']}"
            continue

        # 6) Juda qisqa / ma'no yo'qotilgan qisqartirish (har ikki matnda tekshiriladi)
        old_wc = len(re.findall(r"[a-zA-Z0-9']+", old_uz))
        new_uz_wc = len(re.findall(r"[a-zA-Z0-9']+", new_uz))
        new_tts_wc = len(re.findall(r"[a-zA-Z0-9']+", new_tts))
        if old_wc >= 6 and (new_uz_wc <= 1 or new_tts_wc <= 1):
            rejected.append({"id": lid, "reason": "meaning_over_truncated"})
            review_flags[lid] = "Qisqartirish matn ma'nosini haddan ortiq kesib yuborgan — rad etildi"
            continue

        budget = budget_by_id.get(lid) or {}
        still_tight = bool(budget.get("max_cap_tts_s") and new_est > float(budget["max_cap_tts_s"]) * 1.10)
        accepted.append({
            "id": lid,
            "old_uz": old_uz,
            "new_uz": new_uz,
            "new_tts": new_tts,
            "old_est_s": old_est,
            "new_est_s": new_est,
            "still_tight": still_tight,
        })
        if still_tight:
            review_flags[lid] = f"Qisqartirildi, lekin byudjet hali ham tor (~{new_est:.2f}s > {budget['max_cap_tts_s']}s)"

    return {
        "accepted": accepted,
        "rejected": rejected,
        "review_flags": review_flags,
    }


def validate_translation_batch_items(
    mapped: dict[str, dict[str, Any]],
    expected_ids: list[str],
    utts_by_id: dict[str, dict[str, Any]],
    budget_by_id: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Yangi tarjima bo'lagi chiqishini oflayn tekshirib, muammoli qatorlarga `needs_review`,
    `review_blocking` (pullik TTS oldidan to'xtatish) va sabab beradi."""
    out: dict[str, dict[str, Any]] = {}
    budgets = budget_by_id or {}
    for gid in expected_ids:
        item = mapped.get(gid)
        if not isinstance(item, dict):
            continue
        u = utts_by_id.get(gid) or {}
        src = str(u.get("text") or "")
        raw_uz = item.get("uz")
        raw_tts = item.get("tts_text") if ("tts_text" in item and item.get("tts_text") is not None) else raw_uz
        issues = check_uz_spelling_and_style(raw_uz, raw_tts, src=src)
        blocking = any(x["code"] in BLOCKING_QA_CODES for x in issues)
        reasons = [x["detail"] for x in issues]
        est = 0.0
        if isinstance(raw_tts, str) and raw_tts.strip():
            tts_clean = _norm_apostrophe(raw_tts).strip()
            b = budgets.get(gid) or {}
            est = estimate_uz_duration_sec(tts_clean, u.get("delivery", "NATURAL"))
            if b.get("max_cap_tts_s") and est > float(b["max_cap_tts_s"]) * 1.12:
                reasons.append(f"Tarjima vaqt byudjetidan uzun (~{est:.2f}s > {b['max_cap_tts_s']}s)")
        out[gid] = {
            "issues": issues,
            "needs_review": bool(reasons),
            "review_blocking": bool(blocking),
            "review_reason": "; ".join(reasons),
            "estimated_sec": est,
        }
    return out


# ==================== QISQA JAVOBLAR KONTEKST VA SIFAT NAZORATI ====================

_SUMMONS_PREV_RE = re.compile(
    r"(?:^\s*(?:excuse\s+me|pardon\s+me|hey(?:\s+there)?|yo|listen|wait(?:\s+a\s+(?:sec|second|minute|moment))?|"
    r"miss|ma['’]?am|sir|mister|madam|mom|mother|dad|father|teacher|professor|doctor|officer|"
    r"kechirasiz\w*|uzr|hoy|hey|oyi\w*|dada\w*|ustoz|xonim|janob)\b"
    r"|^\s*(?:mr\.?|mrs\.?|ms\.?|dr\.?)\s+[A-Z][a-z]+[\s,.!?]*$)",
    flags=re.I,
)

_VOCATIVE_NAME_PREV_RE = re.compile(
    r"^\s*(?:hey\s+|excuse\s+me[, ]+)?[A-Z][a-zA-Z'’-]{2,20}(?:\s+[A-Z][a-zA-Z'’-]{2,20})?[.!?]?\s*$"
)

_ACK_CANDIDATE_SRC_RE = re.compile(
    r"^\s*(?:oh,?\s*)?(?:yeah|yes|yep|uh-?huh|hmm*|huh|mhm|pardon)(?:,?\s*(?:sir|ma['’]?am|miss|please))?\s*\?\s*$",
    flags=re.I,
)

_POLITE_WHAT_ACK_SRC_RE = re.compile(r"^\s*(?:what|yes\s+what)\s*\?\s*$", flags=re.I)

_CONFIRM_SRC_RE = re.compile(
    r"^\s*(?:oh,?\s*)?(?:yes|yeah|yep|yup|uh-?huh|sure|right|okay|ok|alright|indeed|of\s+course)[.!]?\s*$",
    flags=re.I,
)

_INTERRUPTED_DIR_RE = re.compile(
    r"(?:[-—…]\s*$|\.{3}\s*$|\b(?:yeah|yes),?\s+(?:it['’]?s|that['’]?s|over|right|go|down|up|turn)\b)",
    flags=re.I,
)

_CLARIFY_SRC_RE = re.compile(
    r"^\s*(?:(?:he|she|they|you|we|it)\s+)?(?:what|who|where|when|why|how|really|seriously)\s*[?!]+\s*$",
    flags=re.I,
)

_FRAGILE_UZ_ACK_RE = re.compile(
    r"^\s*(?:ha+|hm+|hmm+|a+|uh+|eh+|xa+)\s*[?!.]*\s*$",
    flags=re.I,
)

_ASPIRATED_OR_FRAGILE_TAG_RE = re.compile(
    r"\[\s*(?:whispers?|whispering|softly|sighs?|curious|nervous|apologetic)\s*\]",
    flags=re.I,
)

_NON_NAME_SHORT_WORDS = {
    "yes", "yeah", "yep", "yup", "no", "nope", "never", "what", "who", "where", "why", "how",
    "hey", "hello", "hi", "bye", "okay", "ok", "sure", "right", "wait", "stop", "come", "go",
    "really", "huh", "hmm", "excuse", "pardon", "sorry", "thanks", "please", "good", "fine",
    "ha", "yo'q", "nima", "kim", "qani", "hoy", "salom", "xayr", "mana", "rahmat", "uzr", "labbay",
}


def _is_proper_name_reply(src_s: str, uz_s: str) -> bool:
    """Qisqa qator shaxs/personaj ismi (masalan 'You're Frankie.' -> 'Frenki.' yoki 'Sarah.') ekanini aniqlaydi."""
    s_clean = re.sub(r"[^\w\s'’-]", "", src_s).strip()
    u_clean = re.sub(r"[^\w\s'’-]", "", uz_s).strip()
    if re.match(r"^(?:you['’]?re|it['’]?s|that['’]?s|i['’]?m)\s+[A-Z][a-z'’-]{2,}$", s_clean):
        return True
    s_words = s_clean.split()
    if 1 <= len(s_words) <= 2 and all(w[:1].isupper() and w.lower() not in _NON_NAME_SHORT_WORDS for w in s_words):
        # Bosh harf bilan yozilgan oddiy gap boshi ('No.', 'Yes.', 'Stop.') yuqorida chiqarib tashlandi
        if not src_s.endswith("?"):
            return True
    u_words = u_clean.split()
    if len(u_words) == 1 and u_words[0][:1].isupper() and u_words[0].lower() not in _NON_NAME_SHORT_WORDS:
        if re.search(r"\b[A-Z][a-z]{2,}\b", src_s[1:]):  # ism manba gap ichida ham katta harf bilan kelgan
            return True
    return False


def classify_short_response_context(
    line: dict[str, Any],
    prev_line: dict[str, Any] | None = None,
    next_line: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Qisqa replikani kontekstiga ko'ra umumiy (filmga bog'lanmagan) toifalarga ajratadi:
      - address_acknowledgment: chaqiriq/murojaatga javoban e'tibor berish ('Excuse me.' -> 'Oh, yeah?', 'Hey.' -> 'Yes?')
      - interrupted_direction: uzilgan ko'rsatma/tushuntirish ('Yeah, it's-' -> 'Ha, ana...')
      - negative_refusal: inkor ('No.' -> 'Yo'q!')
      - proper_name_or_call: ism/murojaat ('You're Frankie.' -> 'Frenki.')
      - confirming_agreement: tasdiq/rozilik ('Yeah.' -> 'Ha.', 'Did you go?' -> 'Yes.')
      - challenge_or_disbelief: kinoyali e'tiroz ('You can't beat me.' -> 'Oh, yeah?' -> 'Shunaqami?')
      - clarification_question: aniqlashtiruvchi savol ('What?', 'He what?')
      - other_short: boshqa qisqa replika
    Hech qachon ko'r-ko'rona Yes -> Labbay qilmaydi."""
    src_s = str(line.get("src") or line.get("text") or line.get("en") or line.get("ru") or "").strip()
    uz_s = _norm_apostrophe(str(line.get("uz") or "")).strip()
    src_words = re.findall(r"[A-Za-z0-9'’-]+", src_s)
    uz_words = re.findall(r"[A-Za-z0-9'’-]+", uz_s)
    dur = max(0.0, float(line.get("end", 0.0)) - float(line.get("start", 0.0)))

    is_short = bool((0 < len(src_words) <= 3 and len(src_s) <= 24) or (0 < len(uz_words) <= 2 and len(uz_s) <= 14 and dur <= 1.2))
    if not is_short:
        return {"is_short_response": False, "kind": "not_short", "allow_labbay": False, "reason": ""}

    # 1) Inkor (No. / Nope. / Yo'q!)
    if has_negation(src_s) or (not src_s and has_negation(uz_s)):
        return {
            "is_short_response": True, "kind": "negative_refusal", "allow_labbay": False,
            "reason": "Inkor javob — 'Labbay' ishlatilmaydi.",
        }

    # 2) Uzilgan yo'nalish / davomli tasdiq ('Yeah, it's-' -> 'Ha, ana...')
    if _INTERRUPTED_DIR_RE.search(src_s) or (uz_s.endswith(("...", "…", "-")) and len(uz_words) >= 2):
        return {
            "is_short_response": True, "kind": "interrupted_direction", "allow_labbay": False,
            "reason": "Uzilgan ko'rsatma/tushuntirish — tasdiq+yo'nalish saqlanadi, 'Labbay' qilinmaydi.",
        }

    # 3) Shaxs ismi ('You're Frankie.' -> 'Frenki.', 'Sarah.')
    if _is_proper_name_reply(src_s, uz_s):
        return {
            "is_short_response": True, "kind": "proper_name_or_call", "allow_labbay": False,
            "reason": "Personaj ismi — 'Labbay' qilinmaydi.",
        }

    # Oldingi qator tahlili: boshqa spiker yaqin vaqtda murojaat/chaqiriq qilganmi?
    prev_is_summons = False
    prev_is_polite_summons = False
    prev_is_question = False
    prev_src = ""
    if isinstance(prev_line, dict):
        prev_sid = str(prev_line.get("scene_id") or "").strip()
        cur_sid = str(line.get("scene_id") or "").strip()
        same_scene = not (prev_sid and cur_sid and prev_sid != cur_sid)
        prev_src = str(prev_line.get("src") or prev_line.get("text") or prev_line.get("en") or prev_line.get("ru") or "").strip()
        diff_spk = str(prev_line.get("speaker") or "") != str(line.get("speaker") or "")
        gap = float(line.get("start", 0.0)) - float(prev_line.get("end", 0.0))
        if same_scene and diff_spk and -0.35 <= gap <= 3.2 and prev_src:
            prev_is_question = prev_src.endswith("?")
            if _SUMMONS_PREV_RE.search(prev_src):
                prev_is_summons = True
                if re.search(r"\b(?:excuse\s+me|pardon\s+me|miss|ma['’]?am|sir|kechirasiz|uzr)\b", prev_src, flags=re.I):
                    prev_is_polite_summons = True
            elif _VOCATIVE_NAME_PREV_RE.match(prev_src):
                w0 = re.sub(r"[^\w]", "", prev_src.split()[0]).lower()
                if w0 not in _NON_NAME_SHORT_WORDS:
                    prev_is_summons = True

    # 4) Murojaatga/chaqiriqqa e'tibor berib javob qaytarish ('Excuse me.' -> 'Oh, yeah?', 'Hey.' -> 'Yes?')
    if prev_is_summons and (
        _ACK_CANDIDATE_SRC_RE.match(src_s)
        or (prev_is_polite_summons and _POLITE_WHAT_ACK_SRC_RE.match(src_s))
    ):
        return {
            "is_short_response": True, "kind": "address_acknowledgment", "allow_labbay": True,
            "reason": f"Boshqa spiker murojaatiga ('{prev_src[:32]}') e'tibor javobi — 'Labbay?' (yoki vaqt yetarli bo'lsa 'Ha, eshitaman.') mos.",
        }

    # 5) Murojaatsiz 'Oh, yeah?' (e'tiroz / kinoya / hayrat)
    if _ACK_CANDIDATE_SRC_RE.match(src_s):
        if re.match(r"^\s*oh,?\s*yeah\s*\?\s*$", src_s, flags=re.I) and prev_src:
            return {
                "is_short_response": True, "kind": "challenge_or_disbelief", "allow_labbay": False,
                "reason": "Bayonot/e'tirozdan keyingi 'Oh, yeah?' — chaqiriq emas ('Shunaqami?'/'Rostdanmi?'), 'Labbay' qilinmaydi.",
            }
        if prev_is_question:
            return {
                "is_short_response": True, "kind": "confirming_agreement", "allow_labbay": False,
                "reason": "Savolga javob — tasdiq/aniqlashtirish, ko'r-ko'rona 'Labbay' qilinmaydi.",
            }
        return {
            "is_short_response": True, "kind": "clarification_question", "allow_labbay": False,
            "reason": "Oldingi chaqiriq tasdiqlanmagan qisqa savol — ko'r-ko'rona 'Labbay' qilinmaydi.",
        }

    # 6) Aniqlashtiruvchi savol ('What?', 'He what?', 'Really?')
    if _CLARIFY_SRC_RE.match(src_s):
        return {
            "is_short_response": True, "kind": "clarification_question", "allow_labbay": False,
            "reason": "Aniqlashtiruvchi savol ('Nima?'/'Nima qilibdi?') — 'Labbay' qilinmaydi.",
        }

    # 7) Tasdiq / rozilik ('Yeah.', 'Yes.', 'Sure.')
    if _CONFIRM_SRC_RE.match(src_s):
        return {
            "is_short_response": True, "kind": "confirming_agreement", "allow_labbay": False,
            "reason": "Tasdiq/rozilik javobi ('Ha.') — 'Labbay' qilinmaydi.",
        }

    return {"is_short_response": True, "kind": "other_short", "allow_labbay": False, "reason": ""}


def evaluate_short_response_line(
    line: dict[str, Any],
    prev_line: dict[str, Any] | None = None,
    next_line: dict[str, Any] | None = None,
    *,
    avail_s: float | None = None,
    max_cap_tts_s: float | None = None,
) -> dict[str, Any]:
    """Qisqa javobning tarjima mosligi, vaqt sig'imi va aspiratsiyalangan teg xavfini oflayn baholaydi."""
    ctx = classify_short_response_context(line, prev_line, next_line)
    if not ctx["is_short_response"]:
        return {"context": ctx, "issues": [], "suggested_uz": None, "suggested_tags": None}

    st = float(line.get("start", 0.0))
    en = float(line.get("end", st))
    mx = float(line.get("max_end") if line.get("max_end") is not None else en)
    slot_s = float(avail_s) if avail_s is not None else max(0.0, mx - st)
    cap_s = float(max_cap_tts_s) if max_cap_tts_s is not None else max(slot_s * 1.25, slot_s)

    uz_s = _norm_apostrophe(str(line.get("uz") or "")).strip()
    tts_s = _norm_apostrophe(str(line.get("tts_text") or uz_s)).strip()
    tags_s = str(((line.get("overrides") or {}).get("elevenlabs") or {}).get("el_tags")
                 or (line.get("emotion") or {}).get("el_tags")
                 or line.get("el_tags") or "").strip()
    dstyle = str((line.get("delivery_plan") or {}).get("delivery_style") or "normal")

    issues: list[dict[str, Any]] = []
    suggested_uz: str | None = None
    suggested_tags: str | None = None

    kind = ctx["kind"]
    if kind == "address_acknowledgment":
        # Vaqtga qarab tabiiy tanlov: Labbay? (~0.42-0.50s) va yetarli joy bo'lsa Ha, eshitaman. (~0.95s+)
        long_fits = slot_s >= 0.95 and cap_s >= 1.05
        labbay_fits = slot_s >= 0.34 or cap_s >= 0.42
        preferred = "Labbay?" if labbay_fits else None
        alt_long = "Ha, eshitaman." if long_fits else ""
        if _FRAGILE_UZ_ACK_RE.match(tts_s) or _FRAGILE_UZ_ACK_RE.match(uz_s):
            suggested_uz = preferred
            suggested_tags = "[casual]"
            if preferred:
                extra_opt = " (yoki yetarli vaqt bo'lgani uchun 'Ha, eshitaman.')" if alt_long else " ('Ha, eshitaman.' bu oynaga uzun)"
                detail = (
                    f"Murojaatga qisqa javob '{uz_s}' ({tags_s or 'tegsiz'}) TTS da nafasli 'hhh' ga aylanib qolish xavfi yuqori; "
                    f"oyna={slot_s:.2f}s uchun '{preferred}' tavsiya etiladi{extra_opt}."
                )
                rec_msg = f"Matnni '{preferred}' (tegi '[casual]') ga o'zgartirib, pullik TTS oldidan tasdiqlang."
            else:
                detail = (
                    f"Murojaatga qisqa javob '{uz_s}' ({tags_s or 'tegsiz'}) TTS da nafasli 'hhh' ga aylanib qolish xavfi yuqori, "
                    f"lekin oyna juda tor (slot={slot_s:.2f}s, cap={cap_s:.2f}s) — 'Labbay?' ham avtomatik sig'masligi mumkin."
                )
                rec_msg = "Vaqt oynasini qo'lda tekshiring va aspiratsiyalangan teg o'rniga '[casual]' ishlating."
            issues.append({
                "code": "SHORT_REPLY_RISK",
                "subcode": "FRAGILE_ADDRESS_ACK",
                "severity": "warn",
                "detail": detail,
                "recommendation": rec_msg,
            })
        elif re.search(r"\beshitaman\b", uz_s, flags=re.I) and not long_fits:
            suggested_uz = "Labbay?"
            issues.append({
                "code": "SHORT_REPLY_RISK",
                "subcode": "LONG_ACK_TOO_TIGHT",
                "severity": "warn",
                "detail": f"'{uz_s}' qisqa oyna ({slot_s:.2f}s) uchun uzun — 'Labbay?' qisqaroq va tabiiyroq sig'adi.",
                "recommendation": "Qisqa oynada 'Labbay?' dan foydalaning; 'Ha, eshitaman.' ni faqat >=0.95s bo'sh joyda ishlating.",
            })
    elif not ctx["allow_labbay"] and re.search(r"\blabbay\b", f"{uz_s} {tts_s}", flags=re.I):
        issues.append({
            "code": "SHORT_REPLY_RISK",
            "subcode": "MISAPPLIED_LABBAY",
            "severity": "warn",
            "detail": f"'{kind}' kontekstida 'Labbay' noto'g'ri ishlatilgan ({ctx['reason']}).",
            "recommendation": "Tasdiq/ko'rsatma/inkor/ism uchun 'Labbay' emas, kontekstga mos qisqa javob ishlating.",
        })

    # Har qanday mo'rt bir bo'g'inli aspirat javobda ('Ha?', 'Ha.', 'Hm?') nafasli/aspiratsiyalangan teg xavfi
    if _FRAGILE_UZ_ACK_RE.match(tts_s) and _ASPIRATED_OR_FRAGILE_TAG_RE.search(tags_s) and dstyle != "whisper":
        if suggested_tags is None:
            suggested_tags = "[casual]"
        issues.append({
            "code": "SHORT_REPLY_RISK",
            "subcode": "ASPIRATED_SHORT_REPLY_TAG",
            "severity": "warn",
            "detail": f"Bir bo'g'inli '{tts_s}' qatorida '{tags_s}' tegi nafasli/ovozsiz ('hhh') chiqish xavfini oshiradi.",
            "recommendation": "Qisqa javobda aspiratsiyalangan teg o'rniga '[casual]' va aniq undoshli shakl ishlating.",
        })

    return {
        "context": ctx,
        "avail_s": round(slot_s, 3),
        "issues": issues,
        "suggested_uz": suggested_uz,
        "suggested_tags": suggested_tags,
    }
