#!/usr/bin/env python3
"""
casting_policy.py — `speaker_id -> character_id -> voice_id` ajratilgan kasting siyosati:
  - Audio va vizual dalillar ziddiyatini aniqlaydi (modelning 'high' javobini ko'r-ko'rona qabul qilmaydi).
  - Tinglovchi yuzi / orqasi bilan turgan / kadr orti ovozi / olomon uchun vizual dalil vaznini pasaytiradi.
  - Bir sahnada o'zaro gaplashadigan personajlarga bir xil voice_id berilishini cheklaydi.
  - Ustuvorlik: qo'lda tanlangan & voice_lock -> tasdiqlangan personaj -> asosiy rollar -> ikkinchi rollar -> olomon.
  - Yosh rolga asossiz juda chuqur bass tushmasligini kafolatlaydi.
"""
from __future__ import annotations

from collections import defaultdict
import inspect
import re
from typing import Any

# Umumiy (film/ID hardcode qilinmagan) yosh va rol dalillari qoidalari
VALID_AGE_BANDS = ("child", "young", "young_adult", "adult", "mature_adult", "unknown")

_DIALOGUE_MATURE_SELF_RE = re.compile(
    r"(?:\b(?:a\s+(?:woman|man|lady|person|guy)\s+my\s+age|at\s+my\s+age|for\s+someone\s+my\s+age|"
    r"my\s+age|when\s+i\s+was\s+your\s+age|old\s+enough\s+to\s+be\s+your|"
    r"in\s+my\s+(?:forties|fifties|sixties|seventies|eighties)|retired\s+(?:teacher|officer|colonel|doctor)|"
    r"my\s+grandchildren|my\s+grandson|my\s+granddaughter)\b|"
    r"\b(?:shu\s+yoshimda|mening\s+yoshimda|bu\s+yoshimda|bu\s+yoshda|nevaram\w*|nabiram\w*|keksa\s+bo['’`]?lib)\b)",
    flags=re.I,
)

_DIALOGUE_ADULT_AUTHORITY_RE = re.compile(
    r"(?:\b(?:your\s+son|your\s+daughter|my\s+son|my\s+daughter|my\s+husband|my\s+wife|"
    r"needed\s+a\s+sub\s+for|sub\s+for\s+[a-z]+|always\s+sub\s+for|i['’]?m\s+the\s+(?:teacher|principal|doctor|manager)|"
    r"regret\s+to\s+inform\s+you|teacher-parent\s+conference|parent-teacher\s+conference)\b|"
    r"\b(?:o['’`]?g['’`]?lingiz\w*|qizingiz\w*|o['’`]?g['’`]?lim|qizim|o['’`]?rinbosar\s+o['’`]?qituvchi|"
    r"ota-onalar\s+majlisi)\b)",
    flags=re.I,
)

_DIALOGUE_YOUNG_STUDENT_RE = re.compile(
    r"(?:\b(?:note\s+from\s+my\s+(?:mom|mother|dad|father|parents)|from\s+my\s+(?:mom|mother|dad|father)|"
    r"my\s+(?:mom|mother|dad|father)\s+(?:wrote|gave|said|told|signed)|"
    r"miss\s+(?:\w+\s+){0,4}period|skip\s+class|my\s+homework|my\s+teacher)\b|"
    r"\b(?:buni\s+oyim\s+yozgan|oyim\s+yozgan|dadam\s+yozgan|darsdan\s+ozodman)\b)",
    flags=re.I,
)

_ROLE_CHILD_RE = re.compile(
    r"\b(?:child|kid|toddler|little\s+boy|little\s+girl|kichkina\s+bola|bolakay|qizaloq|go['’`]?dak)\b",
    flags=re.I,
)

_ROLE_MATURE_RE = re.compile(
    r"\b(?:grandmother|grandma|grandfather|grandpa|elder|elderly|senior|older\s+(?:woman|man|lady|teacher|substitute)|"
    r"middle[\s-]?aged|old\s+(?:woman|man|lady)|buvi|bobo|qariya|keksa|katta\s+yosh\w*)\b",
    flags=re.I,
)

_ROLE_ADULT_RE = re.compile(
    r"(?:\b(?:teacher|substitute|professor|principal|headmaster|headmistress|dean|director|"
    r"mother|mom|mama|father|dad|mrs\.?|ms\.?|madam|ma['’]?am|lady|boss|judge|senator|chief|captain|"
    r"doctor|nurse|secretary|aunt|uncle|officer|detective|inspector|agent|minister|manager|counselor|"
    r"muallima|muallim|o['’`]?qituvchi|o['’`]?rinbosar|direktor|ona|oyi|ota|xonim|janob|shifokor|doktor|amaki|xola|toga)\b)",
    flags=re.I,
)

_ROLE_YOUNG_RE = re.compile(
    r"\b(?:student|schoolgirl|schoolboy|pupil|teen|teenager|girl|boy|freshman|sophomore|junior|high\s+school\w*|"
    r"o['’`]?quvchi|talaba|qiz|yigit|o['’`]?spirin)\b",
    flags=re.I,
)

_VISION_AGE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("child", re.compile(r"\b(?:small\s+child|young\s+child|little\s+(?:boy|girl)|kid|pre-?teen|under\s+10)\b", flags=re.I)),
    ("mature_adult", re.compile(r"\b(?:elderly|older\s+(?:woman|man|lady|female|male|teacher)|middle[\s-]?aged|mature\s+(?:woman|man|adult)|senior|grandmother|grandfather|50s|60s|70s)\b", flags=re.I)),
    ("young", re.compile(r"\b(?:teenage\w*|teen\s+(?:girl|boy)|schoolgirl|schoolboy|high\s+school\s+student|young\s+girl|adolescent)\b", flags=re.I)),
    ("young_adult", re.compile(r"\b(?:young\s+adult|young\s+woman|early\s+20s|twenties|college\s+student)\b", flags=re.I)),
    ("adult", re.compile(r"\b(?:adult\s+(?:woman|man|female|male)|grown\s+(?:woman|man)|mother|father|30s|40s)\b", flags=re.I)),
]


def _get_retired_and_age_helpers():
    from auto_cast import get_voice_age_band, is_retired_voice
    return is_retired_voice, get_voice_age_band


def infer_speaker_age_evidence(
    lines_for_spk: list[dict[str, Any]],
    *,
    character_name: str = "",
    role_hint: str = "",
    vision_age_band: str = "",
    vision_reason: str = "",
    vision_confidence: str = "",
    cast_source: str = "",
    av_status: str = "av_not_run",
    f0_med_hz: float = 0.0,
    f0_p25_hz: float = 0.0,
    voiced_sec: float = 0.0,
    gender: str = "",
) -> dict[str, Any]:
    """Yosh diapazoni va rol dalillarini umumiy (film/ID hardcode qilmasdan) birlashtiradi:
      1) Dialog matnidagi aniq yosh/rol ishoralari ('a woman my age', 'from my mom', 'your son', ...)
      2) Personaj roli/unvoni (teacher/muallima, mother/ona, Mrs./xonim vs student/schoolgirl/qiz)
      3) Vision yosh bahosi (mavjud bo'lsa, faol gapiruvchi AV dalili bilan vaznlanadi)
      4) F0 faqat zaif signal (hech qachon yolg'iz o'zi yetuk/yosh hukmini bermaydi va rolni bosib o'tmaydi)

    Qat'iy qoida: AV_NOT_RUN, noma'lum yosh ('unknown') yoki past dalil hech qachon `verified=True` deb ko'rsatilmaydi!
    """
    signals: list[dict[str, Any]] = []
    av_st = str(av_status or "av_not_run").strip().lower()
    if av_st not in ("verified", "av_not_run", "unverified", "conflict"):
        av_st = "unverified"

    combined_text = " ".join(
        f"{str(l.get('src') or '')} {str(l.get('uz') or '')}"
        for l in (lines_for_spk or [])
    )
    role_text = f"{str(character_name or '').strip()} {str(role_hint or '').strip()}".strip()

    # 1) Dialog matni (yuqori ustuvorlik)
    m_mat_dlg = _DIALOGUE_MATURE_SELF_RE.search(combined_text)
    if m_mat_dlg:
        signals.append({
            "source": "dialogue_age_cue",
            "age_band": "mature_adult",
            "weight": 0.92,
            "detail": f"Dialogda aniq yosh ishorasi: '{m_mat_dlg.group(0)}'",
        })
    m_adult_dlg = _DIALOGUE_ADULT_AUTHORITY_RE.search(combined_text)
    if m_adult_dlg:
        signals.append({
            "source": "dialogue_role_cue",
            "age_band": "adult",
            "weight": 0.72,
            "detail": f"Dialogda katta/mas'ul rol ishorasi: '{m_adult_dlg.group(0)}'",
        })
    m_young_dlg = _DIALOGUE_YOUNG_STUDENT_RE.search(combined_text)
    if m_young_dlg:
        signals.append({
            "source": "dialogue_student_cue",
            "age_band": "young",
            "weight": 0.86,
            "detail": f"Dialogda o'quvchi/yosh ishorasi: '{m_young_dlg.group(0)}'",
        })

    # 2) Personaj roli / unvoni
    if role_text:
        m_rc = _ROLE_CHILD_RE.search(role_text)
        m_rm = _ROLE_MATURE_RE.search(role_text)
        m_ra = _ROLE_ADULT_RE.search(role_text)
        m_ry = _ROLE_YOUNG_RE.search(role_text)
        if m_rc:
            signals.append({
                "source": "character_role",
                "age_band": "child",
                "weight": 0.85,
                "detail": f"Rol/nom bola ekanini ko'rsatadi: '{m_rc.group(0)}'",
            })
        elif m_rm:
            signals.append({
                "source": "character_role",
                "age_band": "mature_adult",
                "weight": 0.88,
                "detail": f"Rol/nom katta/yetuk yoshni ko'rsatadi: '{m_rm.group(0)}'",
            })
        elif m_ra:
            signals.append({
                "source": "character_role",
                "age_band": "adult",
                "weight": 0.80,
                "detail": f"Rol/unvon katta yoshli personajni ko'rsatadi: '{m_ra.group(0)}'",
            })
        elif m_ry:
            signals.append({
                "source": "character_role",
                "age_band": "young",
                "weight": 0.80,
                "detail": f"Rol/nom yosh/o'quvchi ekanini ko'rsatadi: '{m_ry.group(0)}'",
            })

    # 3) Vision dalili (faol gapiruvchi AV dalili bilan chegaralangan!)
    v_age = str(vision_age_band or "").strip().lower()
    if v_age not in VALID_AGE_BANDS or v_age == "unknown":
        v_age = ""
        vr = str(vision_reason or "")
        for band, pat in _VISION_AGE_PATTERNS:
            if pat.search(vr):
                v_age = band
                break
    if v_age:
        vconf = str(vision_confidence or "").strip().lower()
        if av_st == "verified":
            vw = 0.85 if vconf == "high" else (0.60 if vconf == "medium" else 0.35)
        elif av_st == "conflict":
            vw = 0.20
        else:
            # AV_NOT_RUN yoki unverified: Vision tinglovchi kadriga aldanishi mumkin, vazni pasaytiriladi
            vw = 0.40 if vconf == "high" else 0.25
        signals.append({
            "source": "vision_age",
            "age_band": v_age,
            "weight": round(vw, 2),
            "detail": f"Vision yosh bahosi='{v_age}' (conf={vconf or 'unknown'}, av={av_st})",
        })

    # 4) F0 faqat ZAIF yordamchi signal (hech qachon asosiy hukm bermaydi!)
    f0 = float(f0_med_hz or 0.0)
    p25 = float(f0_p25_hz or 0.0)
    vsec = float(voiced_sec or 0.0)
    if f0 > 0 and vsec >= 0.4:
        f0_hint = "unknown"
        if p25 >= 255.0 and f0 >= 285.0:
            f0_hint = "child"
        elif gender == "female" and f0 < 215.0:
            f0_hint = "adult"
        elif gender == "female" and f0 >= 255.0:
            f0_hint = "young"
        elif gender == "male" and f0 < 115.0:
            f0_hint = "mature_adult"
        if f0_hint != "unknown":
            signals.append({
                "source": "f0_weak",
                "age_band": f0_hint,
                "weight": 0.15,
                "detail": f"F0 zaif ishora (f0={f0:.0f}Hz, p25={p25:.0f}Hz -> {f0_hint}; yolg'iz o'zi yetarli emas)",
            })

    # Kuchli va o'rta (F0 bo'lmagan) signallarni umumlashtirish
    non_f0 = [s for s in signals if s["source"] != "f0_weak"]
    if not non_f0:
        flags = ["UNKNOWN_AGE", "LOW_AGE_EVIDENCE"]
        if av_st == "av_not_run":
            flags.append("AV_NOT_RUN")
        return {
            "age_band": "unknown",
            "evidence_level": "low",
            "verified": False,
            "av_status": av_st,
            "signals": signals,
            "conflict": False,
            "needs_review": True,
            "flags": flags,
            "reason": (
                "Yosh bo'yicha aniq rol/dialog/Vision dalili yo'q (F0 faqat zaif signal)"
                + ("; AV_NOT_RUN" if av_st == "av_not_run" else "")
            ),
        }

    # Kuchli signallar o'rtasida ziddiyat bormi? (masalan, adult/mature_adult vs young/child)
    def _broad_group(band: str) -> str:
        if band in ("mature_adult", "adult"):
            return "adult_mature"
        if band == "young_adult":
            return "young_adult"
        if band in ("young", "child"):
            return "young_child"
        return "unknown"

    strong_sigs = [s for s in non_f0 if float(s["weight"]) >= 0.40]
    broad_groups = {_broad_group(s["age_band"]) for s in strong_sigs if _broad_group(s["age_band"]) != "unknown"}
    conflict = ("adult_mature" in broad_groups and "young_child" in broad_groups)

    scores: dict[str, float] = defaultdict(float)
    for s in non_f0:
        scores[s["age_band"]] += float(s["weight"])

    # Agar aniq mature_adult dalili (masalan 'a woman my age') va umumiy mos adult dalillar
    # (masalan rol + dialog) birga kelsa, ziddiyat bo'lmasa mature_adult ustunlik qiladi.
    has_strong_mature = any(
        s["age_band"] == "mature_adult" and float(s["weight"]) >= 0.85
        for s in non_f0
    )
    if has_strong_mature and not conflict and scores.get("adult", 0.0) > 0.0:
        scores["mature_adult"] = max(
            scores["mature_adult"] + 0.35 * scores["adult"],
            scores["adult"] + 0.05,
        )

    best_band = max(scores.items(), key=lambda kv: (kv[1], 1 if kv[0] == "mature_adult" else 0))[0]
    max_w = max(float(s["weight"]) for s in non_f0)
    if conflict:
        ev_level = "low"
    elif max_w >= 0.80:
        ev_level = "high"
    elif max_w >= 0.50:
        ev_level = "medium"
    else:
        ev_level = "low"

    flags: list[str] = []
    if av_st == "av_not_run":
        flags.append("AV_NOT_RUN")
    elif av_st in ("unverified", "conflict"):
        flags.append("ACTIVE_SPEAKER_UNVERIFIED")
    if ev_level == "low":
        flags.append("LOW_AGE_EVIDENCE")
    if conflict:
        flags.append("AGE_EVIDENCE_CONFLICT")

    # Faqat kuchli dalil + AV active-speaker tasdiqlanganda va ziddiyatsiz bo'lganda verified=True!
    verified = bool(best_band != "unknown" and ev_level == "high" and av_st == "verified" and not conflict)
    needs_review = bool(conflict or ev_level == "low" or av_st in ("av_not_run", "conflict"))
    top_details = "; ".join(s["detail"] for s in non_f0[:3])
    if av_st == "av_not_run":
        top_details = f"{top_details} (AV_NOT_RUN — vizual faol gapiruvchi tekshirilmagan)"

    return {
        "age_band": best_band,
        "evidence_level": ev_level,
        "verified": verified,
        "av_status": av_st,
        "signals": signals,
        "conflict": conflict,
        "needs_review": needs_review,
        "flags": flags,
        "reason": top_details,
    }


def evaluate_voice_age_fit(
    want_age_band: str,
    cand_age_band: str,
    *,
    want_arch: str = "",
    cand_arch: str = "",
    voice_id: str = "",
    voice_name: str = "",
    locked: bool = False,
    av_status: str = "av_not_run",
    age_evidence: dict[str, Any] | None = None,
    bank_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Tanlangan ovozning personaj yosh diapazoniga mosligini baholaydi.
    Qulflangan (locked) tanlovni buzmaydi, lekin yosh/retired ziddiyati bo'lsa aniq ogohlantirish qaytaradi."""
    is_retired_voice, get_voice_age_band = _get_retired_and_age_helpers()
    explicit_w_age = str(want_age_band or "unknown").strip().lower()
    w_age = explicit_w_age
    c_age = str(cand_age_band or "unknown").strip().lower()
    if c_age == "unknown":
        c_age = get_voice_age_band(voice_id, voice_name, cand_arch, bank_cfg=bank_cfg)

    if is_retired_voice(voice_id, voice_name, bank_cfg=bank_cfg):
        return {
            "compatible": False,
            "exact_age_match": False,
            "status": "retired_voice",
            "needs_review": True,
            "warning": f"'{voice_name or voice_id}' nafaqaga chiqarilgan (retired) — faol ovozga almashtiring.",
        }

    compat = age_group_compatible(
        want_arch or "female_mid",
        cand_arch or want_arch or "female_mid",
        voice_name,
        want_age_band=w_age,
        cand_age_band=c_age,
        cand_voice_id=voice_id,
        bank_cfg=bank_cfg,
    )
    if not compat:
        if locked:
            return {
                "compatible": False,
                "exact_age_match": False,
                "status": "locked_age_mismatch_warning",
                "needs_review": True,
                "warning": (
                    f"Qulflangan ovoz '{voice_name or voice_id}' (yosh={c_age}) personaj yoshiga "
                    f"({w_age}/{want_arch}) mos emas — qulf saqlandi, lekin tekshirish tavsiya etiladi."
                ),
            }
        return {
            "compatible": False,
            "exact_age_match": False,
            "status": "age_mismatch_blocked",
            "needs_review": True,
            "warning": f"Ovoz '{voice_name or voice_id}' (yosh={c_age}) personaj yoshi ({w_age}) uchun bloklandi.",
        }

    if w_age == "mature_adult" and c_age == "adult":
        return {
            "compatible": True,
            "exact_age_match": False,
            "status": "adult_backup_for_mature",
            "needs_review": True,
            "warning": (
                f"Bankda aniq keksa/yetuk tembr yo'q — katta ayol/erkak ovozi '{voice_name or voice_id}' "
                f"({c_age}) tanlandi; eshitib tasdiqlang."
            ),
        }

    if w_age in ("adult", "young") and c_age == "young_adult":
        return {
            "compatible": True,
            "exact_age_match": False,
            "status": "youthful_backup_review",
            "needs_review": True,
            "warning": (
                f"{'Yosh' if w_age == 'young' else 'Katta yoshli'} rol uchun yoshroq zaxira ovoz "
                f"'{voice_name or voice_id}' ({c_age}) tanlandi — eshitib tasdiqlang."
            ),
        }

    ev_low = bool(age_evidence and age_evidence.get("evidence_level") == "low")
    if w_age == "unknown" or ev_low or av_status == "av_not_run":
        return {
            "compatible": True,
            "exact_age_match": True,
            "status": "unverified_evidence",
            "needs_review": bool(w_age == "unknown" or ev_low),
            "warning": "",
        }

    return {
        "compatible": True,
        "exact_age_match": True,
        "status": "compatible",
        "needs_review": False,
        "warning": "",
    }


def detect_scene_cooccurrences(lines: list[dict[str, Any]], window_sec: float = 18.0) -> dict[str, set[str]]:
    """Bir sahnada (window_sec ichida) o'zaro gaplashadigan yoki ustma-ust keladigan spikerlar juftligini topadi."""
    cooc: dict[str, set[str]] = defaultdict(set)
    for i, a in enumerate(lines):
        sa = str(a.get("speaker") or "")
        ta = float(a.get("start", 0.0))
        if not sa:
            continue
        for j in range(i + 1, len(lines)):
            b = lines[j]
            tb = float(b.get("start", 0.0))
            if tb - ta > window_sec:
                break
            sb = str(b.get("speaker") or "")
            if sb and sb != sa:
                cooc[sa].add(sb)
                cooc[sb].add(sa)
    return dict(cooc)


def fuse_audio_and_vision_evidence(
    audio_gender: str,
    audio_f0: float,
    audio_voiced_sec: float,
    vision_gender: str | None,
    vision_confidence: str | None,
    vision_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Audio va vizual dalillarni vaznlab birlashtiradi.
    Agar audio va vision zid bo'lsa, hatto vision='high' bo'lsa ham yakuniy hukm qilmaydi —
    `needs_review=True` va 2 ta nomzodni qaytaradi."""
    vctx = vision_context or {}
    # Tinglovchi yuzi, orqasi bilan turgan, kadr orti, niqob, telefon, anime uchun vizual vaznni pasaytirish
    vis_weight = 0.75 if str(vision_confidence or "").lower() == "high" else 0.45
    if vctx.get("off_screen") or vctx.get("back_turned") or vctx.get("listener_only") or vctx.get("masked") or vctx.get("is_phone_or_radio"):
        vis_weight *= 0.25
    if vctx.get("is_anime_or_cartoon"):
        vis_weight *= 0.65

    # Audio ishonchi: kamida 1.5s toza ovozli nutq bo'lsa kuchli; qisqa "Ha" (<0.6s) bo'lsa past!
    aud_weight = 0.85 if audio_voiced_sec >= 1.8 else (0.55 if audio_voiced_sec >= 0.7 else 0.25)

    vg = str(vision_gender or "").lower().strip()
    ag = str(audio_gender or "").lower().strip()

    if not vg or vg == "unknown" or vg == ag:
        return {
            "resolved_gender": ag or vg or "unknown",
            "needs_review": (aud_weight < 0.40 and vis_weight < 0.40),
            "conflict": False,
            "reason": "Audio va vizual dalillar mos yoki faqat bitta manba mavjud",
            "candidates": [ag or vg or "unknown"],
            "audio_weight": round(aud_weight, 2),
            "vision_weight": round(vis_weight, 2),
        }

    # Ziddiyat bor (masalan: audio='male' 145Hz, lekin kadrdagi tinglovchi ayol -> vision='female' high!)
    conflict = (ag in ("male", "female") and vg in ("male", "female") and ag != vg)
    if conflict:
        winner = ag if aud_weight >= vis_weight else vg
        runner_up = vg if winner == ag else ag
        return {
            "resolved_gender": winner,
            "needs_review": True,
            "conflict": True,
            "reason": (
                f"Audio ({ag}, F0={audio_f0:.0f}Hz, {audio_voiced_sec:.1f}s, vazn={aud_weight:.2f}) va "
                f"vizual ({vg}, conf={vision_confidence}, vazn={vis_weight:.2f}) zid — qo'lda tekshirish tavsiya etiladi."
            ),
            "candidates": [winner, runner_up],
            "audio_weight": round(aud_weight, 2),
            "vision_weight": round(vis_weight, 2),
        }

    return {
        "resolved_gender": ag or vg or "unknown",
        "needs_review": False,
        "conflict": False,
        "reason": "Default",
        "candidates": [ag or vg or "unknown"],
        "audio_weight": round(aud_weight, 2),
        "vision_weight": round(vis_weight, 2),
    }


def assign_voices_scene_aware(
    speakers_meta: list[dict[str, Any]],
    lines: list[dict[str, Any]],
    bank_cfg: dict[str, Any],
    iter_arch_voices_fn,
    arch_gender_fn,
) -> dict[str, dict[str, Any]]:
    """`speaker_id -> character_id -> voice_id` ni sahna to'qnashuvisiz va yosh diapazoniga mos taqsimlaydi:
    - Ustuvorlik: locked -> confirmed -> asosiy davomiylik -> ikkinchi rollar -> olomon.
    - Bir sahnada gaplashadigan 2 personajga bir xil voice_id bermaslikka qat'iy intiladi.
    - Nafaqaga chiqarilgan (retired) ovozlarni va yoshiga zid (yetuk <-> yosh/bola) ovozlarni
      hatto fallback orqali ham bermaydi.
    - Qulflangan (locked) tanlov saqlanadi, ammo yosh/retired ziddiyati bo'lsa ogohlantirish chiqariladi."""
    is_retired_voice, get_voice_age_band = _get_retired_and_age_helpers()
    cooc = detect_scene_cooccurrences(lines, window_sec=18.0)
    archs = bank_cfg.get("archetypes", {})

    deep_ids = {vid for vid, _ in iter_arch_voices_fn("male_deep", archs.get("male_deep"))}

    # Ustuvorlik tartibi bo'yicha saralash
    def _prio(item: dict[str, Any]) -> tuple:
        return (
            1 if item.get("locked") else 0,
            1 if item.get("confirmed") else 0,
            1 if item.get("is_lead") else 0,
            0 if item.get("is_crowd") else 1,
            float(item.get("total_dur", 0.0)),
            int(item.get("scene_count", 1)),
        )

    ordered = sorted(speakers_meta, key=_prio, reverse=True)
    assigned: dict[str, dict[str, Any]] = {}
    used_globally: set[str] = set()

    for spk_info in ordered:
        spk = str(spk_info["speaker_id"])
        char_id = str(spk_info.get("character_id") or spk)
        arch = str(spk_info.get("archetype") or "male_mid")
        want_age = str(spk_info.get("age_band") or (spk_info.get("age_evidence") or {}).get("age_band") or "unknown").strip().lower()
        av_st = str(spk_info.get("av_status") or (spk_info.get("age_evidence") or {}).get("av_status") or "av_not_run")

        if spk_info.get("locked") and spk_info.get("voice_id"):
            vid = str(spk_info["voice_id"])
            vname = str(spk_info.get("voice_name") or spk)
            cand_age = get_voice_age_band(vid, vname, arch, bank_cfg=bank_cfg)
            age_fit = evaluate_voice_age_fit(
                want_age, cand_age, want_arch=arch, cand_arch=arch,
                voice_id=vid, voice_name=vname, locked=True, av_status=av_st,
                age_evidence=spk_info.get("age_evidence"), bank_cfg=bank_cfg,
            )
            assigned[spk] = {
                "speaker_id": spk, "character_id": char_id, "archetype": arch,
                "age_band": want_age,
                "voice_id": vid, "voice_name": vname, "locked": True, "fallback_used": False,
                "age_fit": age_fit,
                "locked_warning": age_fit.get("warning", ""),
                "retired_voice": is_retired_voice(vid, vname, bank_cfg=bank_cfg),
            }
            used_globally.add(vid)
            continue

        existing = next((r for r in assigned.values() if r["character_id"] == char_id and r.get("voice_id")), None)
        if existing:
            assigned[spk] = {**existing, "speaker_id": spk, "locked": False}
            continue

        # Shu sahnadagi suhbatdoshlari ishlatayotgan voice_id lar
        neighbor_vids = {
            assigned[nb]["voice_id"]
            for nb in cooc.get(spk, set())
            if nb in assigned and assigned[nb].get("voice_id")
        }

        want_gender = arch_gender_fn(arch)
        forbid_deep = arch in ("male_young", "male_mid", "boy", "child")

        # Nomzodlar ro'yxati: avval aniq arxetip, keyin shu jinsdagi faqat YOSHIGA MOS boshqa arxetiplar
        # (vid, vname, is_fallback, cand_arch, cand_age, exact_age_match)
        cands: list[tuple[str, str, bool, str, str, bool]] = []
        seen: set[str] = set()

        def _push(vid: str, vname: str, is_fb: bool, cand_arch: str) -> None:
            if not vid or vid in seen:
                return
            if is_retired_voice(vid, vname, bank_cfg=bank_cfg):
                return
            if forbid_deep and (vid in deep_ids or "deep" in vname.lower()):
                return
            cand_age = get_voice_age_band(vid, vname, cand_arch, bank_cfg=bank_cfg)
            if not age_group_compatible(
                arch, cand_arch, vname,
                want_age_band=want_age, cand_age_band=cand_age, cand_voice_id=vid, bank_cfg=bank_cfg,
            ):
                return
            seen.add(vid)
            exact_age = (want_age == "unknown") or (cand_age == want_age) or (want_age == "adult" and cand_age == "mature_adult")
            cands.append((vid, vname, is_fb, cand_arch, cand_age, exact_age))

        for vid, vname in iter_arch_voices_fn(arch, archs.get(arch)):
            _push(vid, vname, False, arch)
        for akey, acfg in archs.items():
            if akey == arch or arch_gender_fn(akey) != want_gender:
                continue
            for vid, vname in iter_arch_voices_fn(akey, acfg):
                _push(vid, vname, True, akey)

        # Aniq yosh mosligini zaxira/yoshroq backup'dan ustun qo'yish
        cands.sort(key=lambda c: (0 if c[5] else 1, 1 if c[2] else 0))

        # 1) Global bo'sh va sahnada bo'sh ovoz
        pick = next((c for c in cands if c[0] not in used_globally and c[0] not in neighbor_vids), None)
        # 2) Global band bo'lsa ham, aynan shu sahnada suhbatdosh bilan to'qnashmaydigan ovoz
        if pick is None:
            pick = next((c for c in cands if c[0] not in neighbor_vids), None)
        # 3) Oxirgi chora: yoshiga mos birinchi nomzod (hech qachon yosh/jins blokini chetlab o'tmaydi!)
        if pick is None and cands:
            pick = cands[0]

        if pick:
            vid, vname, is_fb, cand_arch, cand_age, _exact_age = pick
            age_fit = evaluate_voice_age_fit(
                want_age, cand_age, want_arch=arch, cand_arch=cand_arch,
                voice_id=vid, voice_name=vname, locked=False, av_status=av_st,
                age_evidence=spk_info.get("age_evidence"), bank_cfg=bank_cfg,
            )
            used_globally.add(vid)
        else:
            vid, vname, is_fb = "", "", True
            age_fit = {
                "compatible": False,
                "exact_age_match": False,
                "status": "no_compatible_voice",
                "needs_review": True,
                "warning": f"'{want_age}/{arch}' uchun yosh va jinsga mos faol ovoz topilmadi — qo'lda ko'rik kerak.",
            }
        assigned[spk] = {
            "speaker_id": spk,
            "character_id": char_id,
            "archetype": arch,
            "age_band": want_age,
            "voice_id": vid,
            "voice_name": vname,
            "locked": False,
            "fallback_used": bool(is_fb or not age_fit.get("exact_age_match", True)),
            "scene_collision": bool(vid and vid in neighbor_vids),
            "age_fit": age_fit,
            "no_compatible_voice": not bool(vid),
        }

    return assigned


def age_group_compatible(
    want_arch: str,
    cand_arch: str,
    cand_voice_name: str = "",
    *,
    want_age_band: str = "unknown",
    cand_age_band: str = "unknown",
    cand_voice_id: str = "",
    bank_cfg: dict[str, Any] | None = None,
) -> bool:
    """Yosh/diapazon mosligini qat'iy tekshiradi (fallback orqali chetlab o'tilmaydi!):
    - Retired ovoz hech qachon mos emas.
    - child/boy faqat child/boy bilan mos (kattalarga bola, bolaga katta ovoz berilmaydi).
    - male_young/male_mid hech qachon male_deep ('deep') ovoziga tushmaydi.
    - mature_adult (yetuk/keksa ayol/erkak) uchun yosh/o'quvchi/yoshroq (child, young, young_adult)
      ovozlari (jumladan female_young va studio_female_1 / UzBank_female_studio) BLOKLANADI.
    - adult (female_mid) uchun child va female_young (maktab o'quvchi qizi) BLOKLANADI.
    - young/teen uchun mature_adult / elder / male_deep ovozlari BLOKLANADI."""
    is_retired_voice, get_voice_age_band = _get_retired_and_age_helpers()
    if is_retired_voice(cand_voice_id, cand_voice_name, bank_cfg=bank_cfg):
        return False

    w = str(want_arch or "").strip().lower()
    c = str(cand_arch or "").strip().lower()
    vn = str(cand_voice_name or "").strip().lower()
    explicit_w_age = str(want_age_band or "unknown").strip().lower()
    w_age = explicit_w_age
    c_age = str(cand_age_band or "unknown").strip().lower()
    if c_age == "unknown":
        c_age = get_voice_age_band(cand_voice_id, cand_voice_name, c, bank_cfg=bank_cfg)
    if w_age == "unknown":
        if w in ("child", "boy"):
            w_age = "child"
        elif w in ("female_young", "male_young"):
            w_age = "young"
        elif w in ("female_mid", "male_mid"):
            w_age = "adult"
        elif w in ("male_deep",):
            w_age = "mature_adult"

    child_set = {"child", "boy"}
    if w in child_set or c in child_set or w_age == "child" or c_age == "child":
        return (w in child_set or w_age == "child") and (c in child_set or c_age == "child")

    if w in ("male_young", "male_mid") and (c == "male_deep" or "deep" in vn):
        return False

    # Yetuk/katta yoshli (mature_adult): hech qanday yosh/o'quvchi/yoshroq ovoz berilmaydi!
    if w_age == "mature_adult":
        if c in ("female_young", "male_young") or c_age in ("child", "young", "young_adult"):
            return False
        if "young" in vn or "girl" in vn:
            return False

    # Katta ayol (female_mid / adult): hech qachon maktab qizi (female_young) ovozi berilmaydi!
    if w_age == "adult":
        if c == "female_young" or c_age in ("child", "young"):
            return False
        if w.startswith("female") and ("young" in vn or "girl" in vn):
            return False

    # Aniq yosh qiz/o'spirin (young): keksa/yetuk (mature_adult / deep / elder) ovozi bloklanadi;
    # aniq yosh dalili ('young') bo'lganda katta (adult) ovoz ham bloklanadi (young_adult zaxiraga ruxsat).
    if w_age == "young":
        if c == "male_deep" or c_age == "mature_adult" or "deep" in vn or "elder" in vn:
            return False
        if explicit_w_age == "young" and c_age == "adult":
            return False

    return True


def detect_scene_cooccurrence_details(
    lines: list[dict[str, Any]],
    window_sec: float = 18.0,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Bir sahnada (window_sec ichida yoki kesishib) qatnashgan har bir spiker juftligi uchun eng yaqin vaqtlarni qaytaradi."""
    pairs: dict[tuple[str, str], dict[str, Any]] = {}
    ordered = sorted(
        [(float(l.get("start", 0.0)), float(l.get("end", l.get("start", 0.0))), str(l.get("speaker") or ""), str(l.get("id", "")))
         for l in lines if l.get("speaker")],
        key=lambda x: (x[0], x[1]),
    )
    for i in range(len(ordered)):
        sa, ea, spka, ida = ordered[i]
        for j in range(i + 1, len(ordered)):
            sb, eb, spkb, idb = ordered[j]
            if sb - ea > window_sec:
                break
            if spka == spkb:
                continue
            gap = max(0.0, max(sa, sb) - min(ea, eb))
            if gap > window_sec:
                continue
            key = (spka, spkb) if spka < spkb else (spkb, spka)
            rec = pairs.get(key)
            if rec is None or gap < rec["min_gap_s"]:
                pairs[key] = {
                    "speaker_a": key[0],
                    "speaker_b": key[1],
                    "min_gap_s": round(gap, 3),
                    "example_times": [round(sa, 2), round(sb, 2)],
                    "example_lines": [ida, idb],
                }
    return pairs


def evaluate_speculative_name_sharing(
    cinfo: dict[str, Any],
    fused_evidence: dict[str, Any],
    generic_names: set[str],
) -> tuple[bool, str]:
    """Vizual taxminiy personaj nomi bo'yicha ovoz ulashishga ruxsat beriladimi?
    Jins dalillari zid (`fused_evidence["conflict"] == True`) bo'lsa QAT'IYAN taqiqlanadi."""
    cname_norm = re.sub(r"\s+", " ", str(cinfo.get("character_name") or "").strip()).lower()
    is_named = bool(
        cname_norm
        and len(cname_norm) >= 2
        and cname_norm not in generic_names
        and not cname_norm.startswith("speaker")
        and not cname_norm.startswith("cam_")
    )
    if not is_named:
        return False, "generic_or_missing_name"
    if fused_evidence.get("conflict"):
        return False, "gender_conflict_blocks_speculative_name_merge"
    if cinfo.get("cast_source") != "gemini_vision" or cinfo.get("visual_confidence") != "high":
        return False, "low_visual_confidence"
    return True, ""


def select_batch_speaker_voice(
    spk: str,
    cinfo: dict[str, Any],
    script_char_arch: str,
    lines_for_spk: list[dict[str, Any]],
    *,
    generic_names: set[str],
    locks_map: dict[str, Any],
    emb_by_spk: dict[str, list[float]],
    match_voice_lock_fn,
    named_char_voices: dict[tuple[str, str], tuple[str, str, str]],
    cam_same_map: dict[str, list[str]],
    assigned_voices: dict[str, dict[str, Any]],
    used_bank_ids: set[str],
    bank_cfg: dict[str, Any],
    all_el_voices: list[dict[str, Any]],
    match_el_voice_fn,
    arch_gender_fn,
    auto_clone: bool = False,
    total_d: float = 0.0,
    min_clone_sec: float = 18.0,
) -> dict[str, Any]:
    """Yangi avtomatik batchda bitta spiker uchun dastlabki ovoz tanlov siyosati.

    Umumiy qoidalar (hech qanday ID yoki film nomi hardcode qilinmaydi):
      - Audio va vizual jins dalillari zid bo'lsa:
        1) taxminiy vision ismi bo'yicha boshqa spiker bilan birlashtirmaydi;
        2) avtomatik boshqa jinsga o'tkazmaydi;
        3) ziddiyatni bahsli jinsdagi boshqa ovoz bilan yashirmaydi — `voice_id=""` qoldirib
           qatorlar va mos variantlarni TTS oldidan kasting ko'rigiga chiqaradi.
    """
    arch = str(cinfo.get("archetype") or script_char_arch or "male_mid")
    spk_gender = str(cinfo.get("gender") or arch_gender_fn(arch))
    visual = cinfo.get("cast_source") == "gemini_vision"
    fused_ev = fuse_audio_and_vision_evidence(
        cinfo.get("acoustic_gender") or (cinfo.get("gender") if not visual else "unknown"),
        float(cinfo.get("f0_med_hz") or 0),
        float(cinfo.get("voiced_sec") or 0),
        cinfo.get("gender") if visual else None,
        cinfo.get("visual_confidence"),
        cinfo.get("vision_context"),
    )
    has_gender_conflict = bool(fused_ev.get("conflict"))
    av_st = "verified" if cinfo.get("active_speaker_verified") else str(cinfo.get("av_status") or "av_not_run")
    age_ev = infer_speaker_age_evidence(
        lines_for_spk,
        character_name=str(cinfo.get("character_name") or ""),
        role_hint=str(cinfo.get("visual_role_hint") or ""),
        vision_age_band=str(cinfo.get("visual_age_band") or ""),
        vision_reason=str(cinfo.get("visual_reason") or ""),
        vision_confidence=str(cinfo.get("visual_confidence") or ""),
        cast_source=str(cinfo.get("cast_source") or ""),
        av_status=av_st,
        f0_med_hz=float(cinfo.get("f0_med_hz") or 0),
        f0_p25_hz=float(cinfo.get("f0_p25_hz") or 0),
        voiced_sec=float(cinfo.get("voiced_sec") or 0),
        gender=spk_gender,
    )
    want_age = age_ev["age_band"]
    # Bir xil jins ichida kuchli rol/dialog yosh dalili zaif F0 xatosini tuzatadi (masalan, baland F0 li katta muallima -> female_mid)
    if not has_gender_conflict and not age_ev["conflict"] and age_ev["evidence_level"] in ("high", "medium"):
        if spk_gender == "female" and want_age in ("mature_adult", "adult") and arch == "female_young":
            arch = "female_mid"
        elif spk_gender == "female" and want_age == "young" and arch == "female_mid" and not visual:
            arch = "female_young"
        elif spk_gender == "male" and want_age == "mature_adult" and arch == "male_young":
            arch = "male_mid"
    cname_norm = re.sub(r"\s+", " ", str(cinfo.get("character_name") or "").strip()).lower()
    can_share_char, share_block_reason = evaluate_speculative_name_sharing(cinfo, fused_ev, generic_names)
    is_retired_voice, get_voice_age_band = _get_retired_and_age_helpers()

    # Jins ziddiyati bo'lsa taxminiy ism bo'yicha name_lock ham ishlatilmaydi (faqat akustik CAM++ qulfi tekshiriladi)
    lock_hit = match_voice_lock_fn(
        "" if has_gender_conflict else cname_norm,
        spk_gender,
        emb_by_spk.get(spk),
        locks_map,
        generic_names,
    )
    if lock_hit:
        lock_src, lk = lock_hit
        vid = str(lk["voice_id"])
        vname = str(lk.get("voice_name") or spk)
        # Nafaqaga chiqarilgan (retired) ovozga qulflangan eski yozuv yangi kastingda ishlatilmaydi!
        if not is_retired_voice(vid, vname, bank_cfg=bank_cfg):
            arch = str(lk.get("archetype") or arch)
            stab_override = float(lk["stability"]) if lk.get("stability") is not None else None
            used_bank_ids.add(vid)
            if can_share_char and vid and (cname_norm, spk_gender) not in named_char_voices:
                named_char_voices[(cname_norm, spk_gender)] = (vid, vname, spk)
            cand_age = get_voice_age_band(vid, vname, arch, bank_cfg=bank_cfg)
            age_fit = evaluate_voice_age_fit(
                want_age, cand_age, want_arch=arch, cand_arch=arch,
                voice_id=vid, voice_name=vname, locked=True, av_status=av_st,
                age_evidence=age_ev, bank_cfg=bank_cfg,
            )
            return {
                "decision": "locked",
                "voice_id": vid,
                "voice_name": vname,
                "archetype": arch,
                "age_band": want_age,
                "age_evidence": age_ev,
                "age_fit": age_fit,
                "is_locked": True,
                "lock_source": lock_src,
                "stab_override": stab_override,
                "gender_conflict": has_gender_conflict,
                "fused_evidence": fused_ev,
                "can_share_char": can_share_char,
                "cname_norm": cname_norm,
                "spk_gender": spk_gender,
                "blocked_merge": None,
            }

    if has_gender_conflict:
        blocked_merge = None
        if (cname_norm, spk_gender) in named_char_voices:
            owner_vid, owner_vname, owner_spk = named_char_voices[(cname_norm, spk_gender)]
            blocked_merge = {
                "speaker": spk,
                "partner_speaker": owner_spk,
                "partner_voice_id": owner_vid,
                "partner_voice_name": owner_vname,
                "character_name": str(cinfo.get("character_name") or ""),
                "line_ids": [str(l["id"]) for l in lines_for_spk],
                "line_times": [[round(float(l["start"]), 2), round(float(l["end"]), 2)] for l in lines_for_spk],
                "acoustic_gender": str(cinfo.get("acoustic_gender") or ""),
                "vision_gender": str(cinfo.get("gender") or ""),
                "f0_med_hz": float(cinfo.get("f0_med_hz") or 0.0),
                "voiced_sec": float(cinfo.get("voiced_sec") or 0.0),
                "reason": share_block_reason or "gender_conflict_blocks_speculative_name_merge",
            }
        return {
            "decision": "gender_conflict_deferred",
            "voice_id": "",
            "voice_name": "",
            "archetype": arch,
            "is_locked": False,
            "lock_source": "",
            "stab_override": None,
            "gender_conflict": True,
            "fused_evidence": fused_ev,
            "can_share_char": False,
            "cname_norm": cname_norm,
            "spk_gender": spk_gender,
            "blocked_merge": blocked_merge,
        }

    # 2) Bir xil nomli personaj (faqat ziddiyatsiz high-confidence Gemini Vision)
    if can_share_char and (cname_norm, spk_gender) in named_char_voices:
        vid, vname, _owner = named_char_voices[(cname_norm, spk_gender)]
        decision = "shared_named"
    # 3) CAM++ bir xil aktyor juftligi (cos >= 0.80)
    elif any(
        p_spk in assigned_voices and str(assigned_voices[p_spk].get("voice_id") or "").strip()
        for p_spk in cam_same_map.get(spk, [])
    ):
        peer = next(
            p_spk for p_spk in cam_same_map.get(spk, [])
            if p_spk in assigned_voices and str(assigned_voices[p_spk].get("voice_id") or "").strip()
        )
        vid = str(assigned_voices[peer]["voice_id"])
        vname = str(assigned_voices[peer]["voice_name"])
        decision = "cam_same"
    elif auto_clone and total_d >= min_clone_sec:
        return {
            "decision": "auto_clone",
            "voice_id": "",
            "voice_name": spk,
            "archetype": arch,
            "is_locked": False,
            "lock_source": "",
            "stab_override": None,
            "gender_conflict": False,
            "fused_evidence": fused_ev,
            "can_share_char": can_share_char,
            "cname_norm": cname_norm,
            "spk_gender": spk_gender,
            "blocked_merge": None,
        }
    else:
        try:
            sig = inspect.signature(match_el_voice_fn)
            if "age_band" in sig.parameters:
                vid, vname = match_el_voice_fn(arch, bank_cfg, all_el_voices, used_bank_ids, age_band=want_age)
            else:
                vid, vname = match_el_voice_fn(arch, bank_cfg, all_el_voices, used_bank_ids)
        except (TypeError, ValueError):
            vid, vname = match_el_voice_fn(arch, bank_cfg, all_el_voices, used_bank_ids)
        decision = "bank_match" if vid else "age_no_compatible_voice"

    if can_share_char and vid and (cname_norm, spk_gender) not in named_char_voices:
        named_char_voices[(cname_norm, spk_gender)] = (vid, vname, spk)

    cand_age = get_voice_age_band(vid, vname, arch, bank_cfg=bank_cfg) if vid else "unknown"
    age_fit = evaluate_voice_age_fit(
        want_age, cand_age, want_arch=arch, cand_arch=arch,
        voice_id=vid, voice_name=vname, locked=False, av_status=av_st,
        age_evidence=age_ev, bank_cfg=bank_cfg,
    ) if vid else {
        "compatible": False,
        "exact_age_match": False,
        "status": "no_compatible_voice",
        "needs_review": True,
        "warning": f"'{want_age}/{arch}' uchun yosh va jinsga mos faol ovoz topilmadi — qo'lda ko'rik kerak.",
    }

    return {
        "decision": decision,
        "voice_id": vid,
        "voice_name": vname,
        "archetype": arch,
        "age_band": want_age,
        "age_evidence": age_ev,
        "age_fit": age_fit,
        "is_locked": False,
        "lock_source": "",
        "stab_override": None,
        "gender_conflict": False,
        "fused_evidence": fused_ev,
        "can_share_char": can_share_char,
        "cname_norm": cname_norm,
        "spk_gender": spk_gender,
        "blocked_merge": None,
    }


def collect_compatible_voice_options(
    want_arch: str,
    bank_cfg: dict[str, Any],
    iter_arch_voices_fn,
    arch_gender_fn,
    *,
    want_age_band: str = "unknown",
    available_voice_ids: set[str] | None = None,
    blocked_vids: set[str] | None = None,
    used_globally: set[str] | None = None,
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Berilgan arxetip va yosh diapazoni uchun mavjud, FAOL (retired bo'lmagan), mos jins va yoshdagi
    UzBank nomzodlarini tartiblab qaytaradi."""
    is_retired_voice, get_voice_age_band = _get_retired_and_age_helpers()
    archs = bank_cfg.get("archetypes", {})
    want_gender = arch_gender_fn(want_arch)
    w_age = str(want_age_band or "unknown").strip().lower()
    blocked = blocked_vids or set()
    used = used_globally or set()
    raw: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _push(vid: str, vname: str, cand_arch: str, exact: bool) -> None:
        if not vid or vid in seen:
            return
        if is_retired_voice(vid, vname, bank_cfg=bank_cfg):
            return
        if available_voice_ids is not None and vid not in available_voice_ids:
            return
        if arch_gender_fn(cand_arch) != want_gender:
            return
        cand_age = get_voice_age_band(vid, vname, cand_arch, bank_cfg=bank_cfg)
        if not age_group_compatible(
            want_arch, cand_arch, vname,
            want_age_band=w_age, cand_age_band=cand_age, cand_voice_id=vid, bank_cfg=bank_cfg,
        ):
            return
        seen.add(vid)
        exact_age = (w_age == "unknown") or (cand_age == w_age) or (w_age == "adult" and cand_age == "mature_adult")
        raw.append({
            "voice_id": vid,
            "voice_name": vname,
            "archetype": cand_arch,
            "age_band": cand_age,
            "gender": want_gender,
            "exact_archetype": bool(exact),
            "exact_age_match": bool(exact_age),
            "in_scene_free": vid not in blocked,
            "globally_free": vid not in used,
        })

    for vid, vname in iter_arch_voices_fn(want_arch, archs.get(want_arch)):
        _push(vid, vname, want_arch, True)
    for akey, acfg in archs.items():
        if akey == want_arch:
            continue
        for vid, vname in iter_arch_voices_fn(akey, acfg):
            _push(vid, vname, akey, False)

    raw.sort(
        key=lambda r: (
            0 if r["in_scene_free"] else 1,
            0 if r["globally_free"] else 1,
            0 if r["exact_age_match"] else 1,
            0 if r["exact_archetype"] else 1,
        )
    )
    return raw[:limit] if limit > 0 else raw


def resolve_final_scene_collisions(
    speakers_meta: list[dict[str, Any]],
    voices_el: dict[str, Any],
    lines: list[dict[str, Any]],
    bank_cfg: dict[str, Any],
    iter_arch_voices_fn,
    arch_gender_fn,
    *,
    available_voice_ids: set[str] | None = None,
    apply_changes: bool = False,
    window_sec: float = 18.0,
    blocked_speculative_merges: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Haqiqiy yakuniy `voices_el` xaritasida bir sahnadagi turli personajlar ovoz to'qnashuvini tekshiradi
    va faqat `apply_changes=True` (yangi avtomatik batch) bo'lganda xavfsiz tarzda ajratadi.

    Himoyalanadi (hech qachon avtomatik o'zgartirilmaydi):
      - locked, confirmed, manual, bank_*, Tmp_*
      - per-line `overrides.elevenlabs.voice_id` mavjud bo'lgan qatorlar/spikerlar
      - ikkala spikerda bir xil aniq (explicit) `character_id` belgilangan holat
      - jins dalillari zid bo'lganda:
        * avtomatik boshqa jinsga o'tkazish qat'iyan taqiqlanadi;
        * bahsli jinsdagi boshqa ovozga jim o'tkazib ziddiyatni yashirish qat'iyan taqiqlanadi —
          uning o'rniga aniq qatorlar va har ikkala jins uchun mos variantlar reviewga chiqariladi!
    """
    meta_by_spk = {str(m["speaker_id"]): m for m in speakers_meta}
    lines_by_spk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    override_vids_by_spk: dict[str, set[str]] = defaultdict(set)
    ordered_lines: list[tuple[float, float, str, str, str]] = []
    for l in lines:
        spk = str(l.get("speaker") or "")
        if not spk:
            continue
        lines_by_spk[spk].append(l)
        ov_vid = str(((l.get("overrides") or {}).get("elevenlabs") or {}).get("voice_id") or "").strip()
        if ov_vid:
            override_vids_by_spk[spk].add(ov_vid)
        sa = float(l.get("start", 0.0))
        ea = float(l.get("end", sa))
        ordered_lines.append((sa, ea, spk, str(l.get("id", "")), ov_vid))
    ordered_lines.sort(key=lambda x: (x[0], x[1], x[2], x[3]))

    def _is_protected(spk: str) -> bool:
        m = meta_by_spk.get(spk) or {}
        cur = voices_el.get(spk) if isinstance(voices_el.get(spk), dict) else {}
        vname = str(cur.get("voice_name") or m.get("voice_name") or "")
        return bool(
            m.get("locked")
            or m.get("confirmed")
            or m.get("manual")
            or cur.get("locked")
            or cur.get("confirmed")
            or cur.get("manual")
            or spk.startswith("bank_")
            or vname.startswith("Tmp_")
            or bool(override_vids_by_spk.get(spk))
        )

    def _has_gender_conflict(spk: str) -> bool:
        m = meta_by_spk.get(spk) or {}
        return bool((m.get("evidence") or {}).get("conflict") or m.get("gender_conflict"))

    def _shared_explicit_char(sa: str, sb: str) -> bool:
        ca = str((meta_by_spk.get(sa) or {}).get("explicit_character_id") or "").strip()
        cb = str((meta_by_spk.get(sb) or {}).get("explicit_character_id") or "").strip()
        return bool(ca and cb and ca == cb)

    def _effective_vid(spk: str) -> str:
        cur = voices_el.get(spk) if isinstance(voices_el.get(spk), dict) else {}
        return str(cur.get("voice_id") or "").strip()

    def _effective_vname(spk: str) -> str:
        cur = voices_el.get(spk) if isinstance(voices_el.get(spk), dict) else {}
        return str(cur.get("voice_name") or "").strip()

    def _line_eff_vid(spk: str, ov_vid: str) -> tuple[str, bool]:
        if ov_vid:
            return ov_vid, True
        return _effective_vid(spk), False

    def _detect_effective_scene_collisions() -> list[dict[str, Any]]:
        """Har bir qatorning haqiqiy samarali `voice_id` si (override -> spiker ovozi)
        bo'yicha `window_sec` ichida to'qnashuvchi turli personaj juftlarini aniqlaydi."""
        hits: dict[tuple[str, str, str], dict[str, Any]] = {}
        for i in range(len(ordered_lines)):
            sa, ea, spka, ida, ova = ordered_lines[i]
            va, is_ova = _line_eff_vid(spka, ova)
            if not va:
                continue
            for j in range(i + 1, len(ordered_lines)):
                sb, eb, spkb, idb, ovb = ordered_lines[j]
                if sb - ea > window_sec:
                    break
                if spka == spkb or _shared_explicit_char(spka, spkb):
                    continue
                gap = max(0.0, max(sa, sb) - min(ea, eb))
                if gap > window_sec:
                    continue
                vb, is_ovb = _line_eff_vid(spkb, ovb)
                if not vb or va != vb:
                    continue
                s1, s2 = (spka, spkb) if spka < spkb else (spkb, spka)
                key = (s1, s2, va)
                vname = (
                    _effective_vname(spka) if (not is_ova and _effective_vid(spka) == va)
                    else (_effective_vname(spkb) if (not is_ovb and _effective_vid(spkb) == va) else va)
                )
                via_ov = bool(is_ova or is_ovb)
                rec = hits.get(key)
                if rec is None or gap < rec["min_gap_s"]:
                    hits[key] = {
                        "speaker_a": s1,
                        "speaker_b": s2,
                        "voice_id": va,
                        "voice_name": vname,
                        "min_gap_s": round(gap, 3),
                        "example_times": [round(sa, 2), round(sb, 2)],
                        "example_lines": [ida, idb],
                        "via_override": via_ov,
                    }
                elif via_ov:
                    rec["via_override"] = True
        return sorted(hits.values(), key=lambda r: (r["min_gap_s"], r["speaker_a"], r["speaker_b"], r["voice_id"]))

    def _prio(spk: str) -> tuple:
        m = meta_by_spk.get(spk) or {}
        return (
            1 if _is_protected(spk) else 0,
            0 if _has_gender_conflict(spk) else 1,
            1 if m.get("is_lead") else 0,
            0 if m.get("is_crowd") else 1,
            float(m.get("total_dur", 0.0)),
            -float(m.get("first_time", 0.0)),
        )

    def _blocked_for(spk: str) -> set[str]:
        blocked: set[str] = set()
        spk_spans = [(sa, ea) for sa, ea, sp, _id, ov in ordered_lines if sp == spk and not ov]
        if not spk_spans:
            spk_spans = [(sa, ea) for sa, ea, sp, _id, _ov in ordered_lines if sp == spk]
        for sb, eb, spkb, _idb, ovb in ordered_lines:
            if spkb == spk or _shared_explicit_char(spk, spkb):
                continue
            vb, _ = _line_eff_vid(spkb, ovb)
            if not vb:
                continue
            if any(max(0.0, max(sa, sb) - min(ea, eb)) <= window_sec for sa, ea in spk_spans):
                blocked.add(vb)
        return blocked

    def _used_globally_excl(spk: str) -> set[str]:
        used: set[str] = set()
        for _s, _e, sp, _id, ov in ordered_lines:
            if sp == spk:
                continue
            v, _ = _line_eff_vid(sp, ov)
            if v:
                used.add(v)
        for s in meta_by_spk:
            if s == spk:
                continue
            dv = _effective_vid(s)
            if dv:
                used.add(dv)
        return used

    def _candidate_options_for_gender_conflict(spk: str) -> dict[str, list[dict[str, Any]]]:
        m = meta_by_spk.get(spk) or {}
        ev = m.get("evidence") or {}
        cur = voices_el.get(spk) if isinstance(voices_el.get(spk), dict) else {}
        blocked = _blocked_for(spk)
        used = _used_globally_excl(spk)
        cands_g = [g for g in (ev.get("candidates") or []) if g in ("male", "female")]
        for g in (m.get("acoustic_gender"), m.get("vision_gender")):
            if g in ("male", "female") and g not in cands_g:
                cands_g.append(g)
        ac_arch = str(m.get("acoustic_archetype") or "")
        vis_arch = str(m.get("vision_archetype") or cur.get("archetype") or m.get("archetype") or "")
        opts_by_gender: dict[str, list[dict[str, Any]]] = {}
        for g in cands_g:
            if ac_arch and arch_gender_fn(ac_arch) == g:
                w_arch = ac_arch
            elif vis_arch and arch_gender_fn(vis_arch) == g:
                w_arch = vis_arch
            else:
                w_arch = "female_mid" if g == "female" else "male_mid"
            opts_by_gender[g] = collect_compatible_voice_options(
                w_arch,
                bank_cfg,
                iter_arch_voices_fn,
                arch_gender_fn,
                available_voice_ids=available_voice_ids,
                blocked_vids=blocked,
                used_globally=used,
                limit=4,
            )
        return opts_by_gender

    # 1) Dastlabki haqiqiy yakuniy xaritadagi barcha sahna to'qnashuvlarini per-line effective voice_id bo'yicha aniqlash
    initial_collisions: list[dict[str, Any]] = _detect_effective_scene_collisions()

    resolved: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []

    if apply_changes and initial_collisions:
        # Eng qisqa/eng yaqin to'qnashuvlardan boshlab past ustuvorlikdagi himoyalanmagan spikerni ajratamiz
        for col in initial_collisions:
            sa, sb, col_vid = col["speaker_a"], col["speaker_b"], col["voice_id"]
            still_colliding = any(
                c["speaker_a"] == sa and c["speaker_b"] == sb and c["voice_id"] == col_vid
                for c in _detect_effective_scene_collisions()
            )
            if not still_colliding:
                continue  # oldingi tuzatish orqali allaqachon ajralgan
            prot_a, prot_b = _is_protected(sa), _is_protected(sb)
            if prot_a and prot_b:
                continue
            if prot_a:
                mover, keeper = sb, sa
            elif prot_b:
                mover, keeper = sa, sb
            else:
                keeper, mover = (sa, sb) if _prio(sa) >= _prio(sb) else (sb, sa)

            # MUHIM: agar ko'chirilishi kerak bo'lgan spikerda jins ziddiyati bo'lsa,
            # uni bahsli jinsdagi boshqa ovozga o'tkazib yashirmaymiz (na boshqa jinsga o'tkazamiz)!
            if _has_gender_conflict(mover):
                continue

            blocked_vids = _blocked_for(mover)
            blocked_vids.add(col_vid)
            used_globally = _used_globally_excl(mover)

            m_mover = meta_by_spk.get(mover) or {}
            cur_mover = voices_el.get(mover) if isinstance(voices_el.get(mover), dict) else {}
            want_arch = str(m_mover.get("archetype") or cur_mover.get("archetype") or "male_mid")
            want_age = str(m_mover.get("age_band") or (m_mover.get("age_evidence") or {}).get("age_band") or "unknown")
            opts = collect_compatible_voice_options(
                want_arch,
                bank_cfg,
                iter_arch_voices_fn,
                arch_gender_fn,
                want_age_band=want_age,
                available_voice_ids=available_voice_ids,
                blocked_vids=blocked_vids,
                used_globally=used_globally,
                limit=0,
            )
            pick = next((o for o in opts if o["in_scene_free"] and o["globally_free"]), None)
            if pick is None:
                pick = next((o for o in opts if o["in_scene_free"]), None)

            if pick is not None:
                cur = voices_el.setdefault(mover, {})
                old_vid, old_vname = str(cur.get("voice_id") or ""), str(cur.get("voice_name") or "")
                cur["voice_id"] = pick["voice_id"]
                cur["voice_name"] = pick["voice_name"]
                # Mavjud arxetip jinsi saqlanadi (hech qachon boshqa jinsga o'tkazilmaydi)
                resolved.append({
                    "speaker": mover,
                    "partner": keeper,
                    "old_voice_id": old_vid,
                    "old_voice_name": old_vname,
                    "new_voice_id": pick["voice_id"],
                    "new_voice_name": pick["voice_name"],
                    "candidate_archetype": pick["archetype"],
                    "min_gap_s": col["min_gap_s"],
                    "example_times": col["example_times"],
                    "example_lines": col["example_lines"],
                })

    # 2) Yakuniy xaritada qolgan barcha hal qilinmagan sahna to'qnashuvlarini qayta tekshirish
    for col in _detect_effective_scene_collisions():
        sa, sb = col["speaker_a"], col["speaker_b"]
        prot_a, prot_b = _is_protected(sa), _is_protected(sb)
        conf_spk = ""
        if prot_a and prot_b:
            reason = "both_protected"
        else:
            if prot_a:
                mover = sb
            elif prot_b:
                mover = sa
            else:
                mover = sb if _prio(sa) >= _prio(sb) else sa
            if _has_gender_conflict(mover):
                reason = "gender_conflict_requires_review"
                conf_spk = mover
            elif not apply_changes:
                reason = "not_applied_audit_only"
            else:
                reason = "no_free_compatible_voice"
        rec: dict[str, Any] = {
            **col,
            "reason": reason,
        }
        if reason == "gender_conflict_requires_review" and conf_spk:
            rec["conflict_speaker"] = conf_spk
            rec["conflict_line_ids"] = [str(l["id"]) for l in lines_by_spk.get(conf_spk, [])]
            rec["candidate_options"] = _candidate_options_for_gender_conflict(conf_spk)
        unresolved.append(rec)

    # 3) Shubhali holatlar: jins ziddiyatlari (aniq qatorlar + mos variantlar bilan) va ASD_DISAGREE
    gender_conflicts: list[dict[str, Any]] = []
    for m in speakers_meta:
        spk = str(m["speaker_id"])
        ev = m.get("evidence") or {}
        if not ev.get("conflict"):
            continue
        cur = voices_el.get(spk) if isinstance(voices_el.get(spk), dict) else {}
        cur_vid = str(cur.get("voice_id") or "").strip()
        opts = _candidate_options_for_gender_conflict(spk)
        rec_gender = str(ev.get("resolved_gender") or "")
        spk_rows = lines_by_spk.get(spk, [])
        gender_conflicts.append({
            "speaker": spk,
            "character_name": str(m.get("character_name") or ""),
            "line_ids": [str(l["id"]) for l in spk_rows],
            "line_times": [[round(float(l["start"]), 2), round(float(l["end"]), 2)] for l in spk_rows],
            "current_voice_id": cur_vid,
            "current_voice_name": str(cur.get("voice_name") or ""),
            "current_archetype": str(cur.get("archetype") or m.get("archetype") or ""),
            "review_status": "gender_conflict_unassigned" if not cur_vid else "gender_conflict_requires_review",
            "acoustic_gender": str(m.get("acoustic_gender") or ""),
            "vision_gender": str(m.get("vision_gender") or ""),
            "recommended_gender": rec_gender,
            "evidence": ev,
            "candidate_options": opts,
            "recommended_options": opts.get(rec_gender, []),
        })

    asd_disagree = [
        {
            "speaker": str(m["speaker_id"]),
            "av_conflicts": m.get("av_conflicts") or [],
            "asd_disagree_line_ids": m.get("asd_disagree_line_ids") or [],
        }
        for m in speakers_meta
        if "ASD_DISAGREE" in (m.get("av_conflicts") or [])
    ]

    unassigned_gender_conflicts = [
        g["speaker"] for g in gender_conflicts if not g.get("current_voice_id")
    ]

    return {
        "applied": bool(apply_changes),
        "window_sec": float(window_sec),
        "initial_collision_count": len(initial_collisions),
        "resolved_count": len(resolved),
        "unresolved_count": len(unresolved),
        "initial_collisions": initial_collisions,
        "resolved": resolved,
        "unresolved": unresolved,
        "gender_conflicts": gender_conflicts,
        "unassigned_gender_conflicts": unassigned_gender_conflicts,
        "blocked_speculative_merges": list(blocked_speculative_merges or []),
        "asd_disagree_speakers": asd_disagree,
    }


def compute_placed_voice_overlaps(
    fit_lines: list[dict[str, Any]],
    voices_cfg: dict[str, Any] | None = None,
    threshold_s: float = 0.02,
    *,
    script_lines: list[dict[str, Any]] | None = None,
    manifest: dict[str, Any] | None = None,
    engine: str = "elevenlabs",
) -> dict[str, Any]:
    """Haqiqiy yakuniy `fit.placed` intervallari bo'yicha bir xil `voice_id` dagi barcha
    `> threshold_s` (standart 0.02 s) kesishuvlarni `min(end) - max(start)` bilan hisoblaydi.

    Ovoz ustuvorligi (dub.py `stage_mix` bilan 100% bir xil):
      - `source == "override"` (override WAV): eski `manifest.voice_id` ishlatilmaydi (`overrides -> fit.voice_id -> voices_cfg`).
      - `source == "tts"` (haqiqiy TTS WAV): `manifest.voice_id -> fit.voice_id -> overrides -> voices_cfg`.

    Ichma-ich (nested), oldingi va qo'shni bo'lmagan (non-adjacent) kesishuvlarni ham
    aniq juftlar, vaqtlar va `self` / `cross` turi bilan har juftni FAQAT BIR MARTA qayd qiladi.
    """
    vcfg = voices_cfg if isinstance(voices_cfg, dict) else {}
    man = manifest if isinstance(manifest, dict) else {}
    override_vid_by_lid: dict[str, str] = {}
    for sl in (script_lines or []):
        lid = str(sl.get("id", ""))
        ov_vid = str(((sl.get("overrides") or {}).get(engine) or {}).get("voice_id") or "").strip()
        if lid and ov_vid:
            override_vid_by_lid[lid] = ov_vid

    entries: list[tuple[int, str, str, str, float, float]] = []
    for idx, row in enumerate(fit_lines):
        placed = row.get("placed")
        if not isinstance(placed, (list, tuple)) or len(placed) < 2:
            continue
        sa, ea = float(placed[0]), float(placed[1])
        if ea <= sa:
            continue
        lid = str(row.get("id", idx))
        spk = str(row.get("speaker") or "")
        source = str(row.get("source") or "").strip().lower()
        row_ov_vid = str(((row.get("overrides") or {}).get(engine) or {}).get("voice_id") or "").strip()
        ov_vid = override_vid_by_lid.get(lid) or row_ov_vid
        row_vid = str(row.get("voice_id") or "").strip()
        cfg_vid = str((vcfg.get(spk) if isinstance(vcfg.get(spk), dict) else {}).get("voice_id") or "").strip()
        man_entry = man.get(lid) if isinstance(man.get(lid), dict) else {}
        man_vid = str(man_entry.get("voice_id") or "").strip()
        if source == "override":
            vid = ov_vid or row_vid or cfg_vid
        elif source == "tts":
            vid = man_vid or row_vid or ov_vid or cfg_vid
        else:
            vid = man_vid or ov_vid or row_vid or cfg_vid
        if not vid:
            continue
        entries.append((idx, lid, spk, vid, sa, ea))

    pairs: list[dict[str, Any]] = []
    per_line_self: dict[str, float] = defaultdict(float)
    per_line_cross: dict[str, float] = defaultdict(float)
    per_line_any: dict[str, float] = defaultdict(float)
    per_line_partners: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for a_pos in range(len(entries)):
        idx_a, id_a, spk_a, vid_a, sa, ea = entries[a_pos]
        for b_pos in range(a_pos + 1, len(entries)):
            idx_b, id_b, spk_b, vid_b, sb, eb = entries[b_pos]
            if vid_a != vid_b:
                continue
            ov_start = max(sa, sb)
            ov_end = min(ea, eb)
            ov_s = ov_end - ov_start
            if ov_s <= threshold_s + 1e-9:
                continue
            kind = "self" if spk_a == spk_b else "cross"
            nested = (sa <= sb and eb <= ea) or (sb <= sa and ea <= eb)
            non_adjacent = abs(idx_b - idx_a) > 1
            shifted_earlier = sb < sa
            ov_r = round(ov_s, 3)
            pair_rec = {
                "line_a": id_a,
                "line_b": id_b,
                "speaker_a": spk_a,
                "speaker_b": spk_b,
                "voice_id": vid_a,
                "kind": kind,
                "overlap_s": ov_r,
                "overlap_interval": [round(ov_start, 3), round(ov_end, 3)],
                "placed_a": [round(sa, 3), round(ea, 3)],
                "placed_b": [round(sb, 3), round(eb, 3)],
                "nested": bool(nested),
                "non_adjacent": bool(non_adjacent),
                "shifted_earlier": bool(shifted_earlier),
            }
            pairs.append(pair_rec)
            for lid, partner_id, partner_spk in ((id_a, id_b, spk_b), (id_b, id_a, spk_a)):
                per_line_any[lid] = max(per_line_any[lid], ov_r)
                if kind == "self":
                    per_line_self[lid] = max(per_line_self[lid], ov_r)
                else:
                    per_line_cross[lid] = max(per_line_cross[lid], ov_r)
                per_line_partners[lid].append({
                    "partner_id": partner_id,
                    "partner_speaker": partner_spk,
                    "kind": kind,
                    "overlap_s": ov_r,
                    "overlap_interval": pair_rec["overlap_interval"],
                })

    pairs.sort(key=lambda p: (p["overlap_interval"][0], p["line_a"], p["line_b"]))
    self_cnt = sum(1 for p in pairs if p["kind"] == "self")
    cross_cnt = sum(1 for p in pairs if p["kind"] == "cross")
    return {
        "threshold_s": float(threshold_s),
        "total_pairs": len(pairs),
        "self_pairs": self_cnt,
        "cross_pairs": cross_cnt,
        "pairs": pairs,
        "per_line": {
            lid: {
                "self_overlap_s": round(per_line_self.get(lid, 0.0), 3),
                "cross_voice_overlap_s": round(per_line_cross.get(lid, 0.0), 3),
                "voice_overlap_s": round(per_line_any.get(lid, 0.0), 3),
                "overlap_pairs": per_line_partners.get(lid, []),
            }
            for lid in set(per_line_any.keys())
        },
    }
