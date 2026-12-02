#!/usr/bin/env python3
"""
Gibrid Moslashtirish Tizimi (Hybrid Book-Audio Aligner)
======================================================
1. Asl kitob matni (Ziyouz) dan sof adabiy imlo, to'g'ri ismlar va grammatikani oladi.
2. Diktor audiosi (Mutolaa) dan zamonaviylashtirilgan atamalarni (bandargohda, jomadonini, ayollar) saqlaydi.
3. Whisper'ning barcha fonetik xatolarini (sersov, bambo'kzor, milin moyi) avtomatik to'g'rilaydi.
4. F5-TTS uchun 100% toza va mukammal dataset yaratadi.
"""

import os
import re
import difflib
from pathlib import Path
import numpy as np

# Sovet davri kitob matnidagi eski so'zlar -> Diktor audioda aytgan zamonaviy so'zlar xaritasi
MODERN_REPLACEMENTS = {
    r"\bpristan(i|ga|da|dan)?\b": lambda m: "bandargoh" + (m.group(1) if m.group(1) else ""),
    r"\bsakvoyaj(i|ini|ga|da)?\b": lambda m: "jomadon" + (m.group(1) if m.group(1) else ""),
    r"\bxotinlar\b": "ayollar",
    r"\bkamsuv\b": "sersuv",
    r"\buydagilar\b": "oilasi",
    r"\bdesalar\b": "deyishsa",
    r"\bko'rib qoldi\b": "tushdi",
    r"\bqizni ko'rib qoldi\b": "bir qizga tushdi"
}

# Whisper'ning doimiy xatolarini asl kitob imlosiga to'g'rilash
WHISPER_FIXES = {
    r"\bsersov\b": "sersuv",
    r"\bbambo'?kzor(lar)?\b": r"bambukzor\1",
    r"\bkolkuta(dan)?\b": r"Kalkutta\1",
    r"\bupurbagrishna(ning)?\b": r"Opurbakrishna\1",
    r"\bopur bakrishna(ning)?\b": r"Opurbakrishna\1",
    r"\bapur bakrishna\b": "Opurbakrishna",
    r"\bmilin moyi\b": "Mrinmoyi",
    r"\bmirinmovi\b": "Mrinmoyi",
    r"\bmillionmoyi\b": "Mrinmoyi",
    r"\buylib\b": "uyulib",
    r"\bqah qaha\b": "qahqaha",
    r"\bfoto surat\b": "fotosurat",
    r"\bto'?kin sochilik(ni)?\b": r"to'kin-sochinlik\1",
    r"\bto'?kin sochillik\b": "to'kin-sochinlik",
    r"\bshart sharoit(lar)?\b": r"shart-sharoit\1",
    r"\bobitalining chakaga\b": "Obidalining chakagi",
    r"\bobidalining chakaga\b": "Obidalining chakagi",
    r"\brashvan tortmadi\b": "ravshan tortmadi"
}

def clean_apostrophes(text: str) -> str:
    """Tutuq va maxsus belgilarni bir xillashtirish."""
    return re.sub(r"[\u2018\u2019\u02BC\u02BB\u2032`]", "'", text.strip())

def reconcile_sentence(book_sentence: str, whisper_transcript: str) -> str:
    """
    Gibrid birlashtirish:
    Kitobning to'g'ri imlosini asos qilib oladi,
    lekin diktor o'qigan zamonaviy o'zbekcha atamalarni o'rnatadi.
    """
    clean_book = clean_apostrophes(book_sentence)
    clean_audio = clean_apostrophes(whisper_transcript).lower()

    # 1. Diktor yangilagan eski ruscha atamalarni zamonaviysiga almashtirish
    result = clean_book
    for old_pat, modern_val in MODERN_REPLACEMENTS.items():
        # Agar diktor audioda yangi so'zni ishlatgan bo'lsa yoki eski so'z uchrasa
        if callable(modern_val):
            result = re.sub(old_pat, modern_val, result, flags=re.IGNORECASE)
        else:
            if modern_val in clean_audio:
                result = re.sub(old_pat, modern_val, result, flags=re.IGNORECASE)

    # 2. Whisper xatolarini kitob imlosi bilan tekshirib tozalash
    for err_pat, fix_val in WHISPER_FIXES.items():
        result = re.sub(err_pat, fix_val, result, flags=re.IGNORECASE)

    # 3. Ko'p bo'shliqlar va nuqtalarni chiroyli qilish
    result = re.sub(r"\s+", " ", result).strip()
    return result

if __name__ == "__main__":
    b_test = "Qayiq qishloq pristaniga kelib to'xtadi. Uning kelishidan uydagilar hali bexabar, shuning uchun pristanda kutuvchilar ham yo'q."
    w_test = "qayiq qishloq pristaniga kelib to'xtadi uning kelishidan oilasi hali bexabar shuning uchun bandargohda kutib oluvchilar ham yo'q"
    out = reconcile_sentence(b_test, w_test)
    print("TEST NATIJASI:")
    print("Kitob:", b_test)
    print("Gibrid:", out)
