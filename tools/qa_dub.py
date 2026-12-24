#!/usr/bin/env python3
"""qa_dub.py — Dublyaj sifati avtomatik nazorati (Avto-QA Rejissyor Gate).

Har qanday epizodda quyidagi 2 darajali tekshiruvni bajaradi:
  A) Tezkor Rejissyor Avto-QA (`run_director_qa` — 0 kredit, <1 soniya, har bir dublyaj & remixda avtomatik!):
     1. SELF_OVERLAP (error): bir spiker o'zining oldingi gapi ustidan gapirishi.
     2. OVERRUN (error): vaqtiga sig'magan replikalar (`SIG'MADI`).
     3. BAD_TIMESTAMP (error): ASR bitta-ikkita so'zga juda uzun vaqt cho'zishi (>3.2s) yoki teskari tartib.
     4. SPEAKER_OUTLIER / SPEAKER_SUSPECT (error/warn): CAM++ yoki akustika aniqlagan boshqa jins/personaj aralashuvi.
     5. EMOTION_MISMATCH (warn): original past ovozda (`<-2 dB`) baqiriq/vahima tegi yoki normal ovozda `[whispers]`.
     6. TOO_QUIET (warn): miksda pichirlashsiz `-8.5 dB` dan pastga tushib ketgan gaplar.
     7. DUPLICATE_AUDIO (warn): dramatik/yaqin replikalarda bir xil WAV fayli robotdek takrorlanishi.
     8. HIGH_SPEED (warn): umumiy tezlashtirish (`tts_speed * atempo`) `> 1.24x`.
     9. STALE_TTS (warn): matn, emotsiya yoki ovoz o'zgargandan keyin audio qayta yaratilmagan.
    10. SUSPECT_RADIO_FX (warn): qisqa yoki baland ochiq-havo baqirig'iga `video` (telefon) FX tushib qolishi.
    11. NAME_INCONSISTENCY (warn): bir xil ism/atama har xil yozilishi (`Oogway`/`Ugvey`, `Tai Lung`/`Tay Lung`, `Ajdarho`/`Ajdaho`).
  B) Chuqur O'zbekcha Whisper STT tekshiruvi (`run_stt_qa`, ixtiyoriy `--skip-stt` bilan o'tkazib yuboriladi):
     - Tushib qolgan raqamlar, so'z boshi buzilishi va yuqori CER.

Misol:
    ./envs/core/bin/python tools/qa_dub.py --work work/ep_ru --script work/ep_ru/script.json --skip-stt
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
ALIASES_FILE = ROOT / "pronunciation_aliases.json"

UZ_NUMBERS = {
    "nol", "bir", "ikki", "uch", "to'rt", "besh", "olti", "yetti", "sakkiz", "to'qqiz",
    "o'n", "yigirma", "o'ttiz", "qirq", "ellik", "oltmish", "yetmish", "sakson", "to'qson",
    "yuz", "ming", "million", "milliard",
}

SHOUT_TAG_PAT = re.compile(r"\[\s*(?:shouting|screaming|yelling|roaring|panicked|furious)\s*\]", flags=re.I)
WHISPER_TAG_PAT = re.compile(r"\[\s*whispers?\s*\]", flags=re.I)
SOFT_TAG_PAT = re.compile(r"\[\s*softly\s*\]", flags=re.I)

# Ko'p uchraydigan nomuvofiq tarjima juftliklari (bir film ichida ikkalasi ham uchrasa ogohlantiriladi)
NAME_VARIANT_GROUPS = [
    ("Ugvey / Oogway", [r"\bugvey\b", r"\boogway\b", r"\bugvay\b"]),
    ("Tay Lung / Tai Lung", [r"\btay\s+lung\b", r"\btai\s+lung\b"]),
    ("Ajdarho / Ajdaho", [r"\bajdarho\b", r"\bajdaho\b"]),
    ("Yo'lbars / Tigrisa", [r"\byo['’`]?lbars\b", r"\btigrisa\b", r"\btigress\b"]),
    ("Shifu / Shifou", [r"\bshifu\b", r"\bshifou\b"]),
    ("Maymun / Manki", [r"\bmaymun\b", r"\bmonkey\b", r"\bmanki\b"]),
]


def norm(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\[[^\]]+\]", " ", s)
    s = re.sub(r"[\u2018\u2019\u02BC\u02BB`]", "'", s)
    s = re.sub(r"[^a-z' ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def cer(ref: str, hyp: str) -> float:
    a, b = norm(ref), norm(hyp)
    if not a:
        return 0.0
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            cur = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[n] / max(1, m)


def detect_reverb_candidates(voc_path: Path, lines: list[dict]) -> list[dict]:
    """Asl vocals.wav da qator tugagandan keyingi exo/reverb dumini baholaydi."""
    if not voc_path.exists():
        return []
    y, sr = sf.read(str(voc_path))
    if y.ndim == 2:
        y = y.mean(1)
    n = len(y)
    ratios = []
    for i, l in enumerate(lines):
        os_t = float(l.get("orig_start") if l.get("orig_start") is not None else l["start"])
        oe_t = float(l.get("orig_end") if l.get("orig_end") is not None else l["end"])
        s0, e0 = max(0, int(os_t * sr)), min(n, int(oe_t * sr))
        nxt = float(lines[i + 1].get("orig_start", lines[i + 1]["start"])) if i + 1 < len(lines) else n / sr
        if nxt - oe_t < 0.45 or e0 <= s0:
            continue
        body = y[s0:e0]
        tail = y[int((oe_t + 0.08) * sr): min(n, int((oe_t + 0.42) * sr))]
        if len(body) < 100 or len(tail) < 100:
            continue
        body_rms = float(np.sqrt(np.mean(body ** 2) + 1e-12))
        tail_rms = float(np.sqrt(np.mean(tail ** 2) + 1e-12))
        tail_db = 20.0 * np.log10(max(tail_rms / max(body_rms, 1e-6), 1e-6))
        ratios.append({"id": str(l["id"]), "tail_rel_db": round(tail_db, 1), "fx": l.get("fx", "studio")})
    if not ratios:
        return []
    med = float(np.median([r["tail_rel_db"] for r in ratios]))
    return [r for r in ratios if r["tail_rel_db"] > med + 4.5]


def _apply_aliases_local(text: str, rules: list[dict[str, Any]]) -> str:
    out = text
    for r in rules:
        if not r.get("enabled", True):
            continue
        mt, rp = r.get("match", ""), r.get("replace", "")
        if mt:
            out = re.sub(rf"(?<!\w){re.escape(mt)}(?!\w)", rp, out)
    return out


def _add_issue_struct(
    issues: list[dict[str, Any]],
    lid: str,
    start: float,
    sev: str,
    code: str,
    title: str,
    detail: str,
    *,
    speaker: str = "",
    stage: str = "mix",
    expected: str = "",
    actual: str = "",
    evidence: str = "",
    confidence: float = 0.85,
    recommendation: str = "",
    verification_status: str = "confirmed_error",  # confirmed_error | probable_issue | unverifiable
    extra: dict[str, Any] | None = None,
) -> None:
    item: dict[str, Any] = {
        "id": str(lid),
        "start": round(float(start), 2),
        "speaker": speaker,
        "severity": sev,
        "code": code,
        "title": title,
        "detail": detail,
        "stage": stage,
        "expected": expected,
        "actual": actual,
        "evidence": evidence or detail,
        "confidence": round(float(confidence), 2),
        "recommendation": recommendation,
        "verification_status": verification_status,
    }
    if extra:
        item.update(extra)
    issues.append(item)


def run_director_qa(work: Path, script: dict[str, Any], engine: str = "elevenlabs") -> dict[str, Any]:
    """0 kreditli, oflayn Rejissyor Avto-QA tekshiruvi (pre-TTS, post-TTS, post-mix).
    Barcha 9 ta standart QA kodi va tasdiqlangan / ehtimoliy / tekshirib bo'lmaydigan ajratish."""
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import auto_cast as ac_mod
    from casting_policy import (
        collect_compatible_voice_options,
        compute_placed_voice_overlaps,
        detect_scene_cooccurrences,
        evaluate_voice_age_fit,
        infer_speaker_age_evidence,
    )
    from delivery_engine import resolve_delivery_plan, verify_tts_delivery
    from translation_qa import check_uz_spelling_and_style, evaluate_short_response_line
    sys.path.insert(0,str(ROOT))
    import dub
    from pipeline_state import load_pipeline_state, verify_manifest_integrity, override_path, wav_path

    lines = script.get("lines", [])
    fit_p = work / "mix" / engine / "fit.json"
    man_p = work / "tts" / engine / "manifest.json"
    ac_p = work / "auto_cast_report.json"
    voices_p = work / "voices.json"
    react_p = work / "mix" / engine / "reactions_report.json"

    fit_raw: dict[str, Any] = {}
    fit_lines: list[dict[str, Any]] = []
    fit_map: dict[str, dict[str, Any]] = {}
    if fit_p.exists():
        try:
            fit_raw = json.loads(fit_p.read_text(encoding="utf-8"))
            fit_lines = list(fit_raw.get("lines", []))
            fit_map = {str(r["id"]): r for r in fit_lines}
        except Exception:
            pass

    manifest: dict[str, dict[str, Any]] = {}
    if man_p.exists():
        try:
            manifest = json.loads(man_p.read_text(encoding="utf-8"))
        except Exception:
            pass

    auto_cast: dict[str, Any] = {}
    if ac_p.exists():
        try:
            auto_cast = json.loads(ac_p.read_text(encoding="utf-8"))
        except Exception:
            pass

    el_voices: dict[str, Any] = {}
    if voices_p.exists():
        try:
            el_voices = json.loads(voices_p.read_text(encoding="utf-8")).get("elevenlabs", {})
        except Exception:
            pass

    alias_rules: list[dict[str, Any]] = []
    if ALIASES_FILE.exists():
        try:
            alias_rules = json.loads(ALIASES_FILE.read_text(encoding="utf-8")).get("aliases", [])
        except Exception:
            pass

    issues: list[dict[str, Any]] = []

    def _add(lid: str, start: float, sev: str, code: str, title: str, detail: str, **kw: Any) -> None:
        vstat = kw.pop("verification_status", "confirmed_error" if sev == "error" else "probable_issue")
        _add_issue_struct(issues, lid, start, sev, code, title, detail, verification_status=vstat, **kw)

    if man_p.exists() and voices_p.exists():
        try:
            check=verify_manifest_integrity(work,script,json.loads(voices_p.read_text()),engine,dub.job_for,dub.job_hash,ROOT)
            by_id={str(l["id"]):l for l in lines}
            for row in check["stale_lines"]+check["missing_lines"]:
                _add(row["id"],by_id[row["id"]]["start"],"error","STALE_AUDIO","WAV tekshirilsin",
                     row.get("reason") or ", ".join(row["reasons"]),stage="tts")
        except (OSError,ValueError,KeyError) as exc:
            _add("0",0.,"warn","STALE_AUDIO","Hisoblanmadi",str(exc),stage="tts",verification_status="unverifiable")
    for spk_k,row in auto_cast.get("scene_review",{}).items():
        if row.get("needs_review") and not el_voices.get(spk_k,{}).get("confirmed"):
            _add("0",row.get("first_time",0.),"warn","SPEAKER_UNCERTAIN","Kastingni tinglang",
                 row.get("review_reason") or row["evidence"]["reason"],speaker=spk_k,stage="cast",verification_status="unverifiable")
    # 0. Loyiha versiya va eskirganlik holati (STALE_SCRIPT)
    pstate = load_pipeline_state(work)
    if pstate.get("status") == "unknown" or "segment" not in pstate.get("stages",{}):
        _add(
            "0", 0.0, "warn", "STALE_SCRIPT", "Eski loyiha metadatasi yo'q (unknown)",
            "pipeline_state.json topilmadi — ssenariy qaysi qoida/versiya bilan yaratilgani noma'lum.",
            stage="segment", expected="pipeline_state.json v2", actual="missing",
            recommendation="Saqlangan ASR'dan qayta tahlil yoki dry-run tekshiruvini ko'ring.",
            verification_status="unverifiable", confidence=0.5,
        )

    # Bir tasdiqlangan personajga izohsiz bir nechta ovoz berilganini tekshirish (CHARACTER_VOICE_CONFLICT)
    char_to_voices: dict[str, set[str]] = {}
    for spk_k, vcfg in el_voices.items():
        if not isinstance(vcfg, dict) or not vcfg.get("voice_id"):
            continue
        cid = str(vcfg.get("character_id") or "").strip()
        if cid:
            char_to_voices.setdefault(cid, set()).add(str(vcfg["voice_id"]))
    for cid, vids in char_to_voices.items():
        if len(vids) >= 2:
            _add(
                "0", 0.0, "error", "CHARACTER_VOICE_CONFLICT", f"Personajga bir nechta ovoz berilgan: {cid}",
                f"'{cid}' personajiga {len(vids)} ta turli voice_id biriktirilgan: {sorted(vids)}",
                stage="cast", expected="1 ta voice_id", actual=f"{len(vids)} ta voice_id",
                recommendation="Voice Lock yoki kasting jadvalida bitta ovozga birlashtiring.",
                verification_status="confirmed_error", confidence=0.95,
            )

    # 0.5 Retired ovozlar va yosh/rol kasting mosligi tekshiruvi (0 kredit, oflayn)
    bank_cfg = ac_mod.load_voice_bank()
    lines_by_spk_qa: dict[str, list[dict[str, Any]]] = {}
    for l in lines:
        sk = str(l.get("speaker") or "")
        if sk:
            lines_by_spk_qa.setdefault(sk, []).append(l)
    cast_spks_qa = (auto_cast.get("casting") or {}).get("speakers") or {}
    spk_names_qa = (script.get("meta") or {}).get("speaker_names") or {}
    chars_qa = script.get("characters") or {}
    av_p_qa = work / "av_review.json"
    av_rows_qa: dict[str, Any] = {}
    if av_p_qa.exists():
        try:
            av_rows_qa = json.loads(av_p_qa.read_text(encoding="utf-8")).get("rows") or {}
        except Exception:
            av_rows_qa = {}
    cooc_qa = detect_scene_cooccurrences(lines, window_sec=18.0)

    for spk_k, spk_rows in lines_by_spk_qa.items():
        vcfg = el_voices.get(spk_k) if isinstance(el_voices.get(spk_k), dict) else {}
        vid = str(vcfg.get("voice_id") or "").strip()
        vname = str(vcfg.get("voice_name") or "").strip()
        first_t = float(spk_rows[0].get("start", 0.0)) if spk_rows else 0.0
        first_lid = str(spk_rows[0].get("id", "0")) if spk_rows else "0"
        if vid and ac_mod.is_retired_voice(vid, vname, bank_cfg=bank_cfg):
            hint = ac_mod.retired_voice_reassignment_hint(vid, vname, bank_cfg=bank_cfg)
            _add(
                first_lid, first_t, "error", "RETIRED_VOICE",
                f"Nafaqaga chiqarilgan (retired) ovoz: {vname or vid}",
                f"{spk_k} ({spk_names_qa.get(spk_k) or spk_k}) uchun retired ovoz tanlangan: {hint['message']}",
                speaker=spk_k, stage="cast",
                expected=f"Faol ovoz (masalan {hint['recommended_voice_name']})",
                actual=f"{vname or vid} (retired)",
                recommendation=f"Yangi sintezdan oldin '{hint['recommended_voice_name']}' ({hint['recommended_voice_id']}) ga almashtiring.",
                verification_status="confirmed_error", confidence=0.99,
                extra={"reassignment": hint, "line_ids": [str(r["id"]) for r in spk_rows]},
            )
            continue

        if not vid:
            continue
        c_info = cast_spks_qa.get(spk_k) or {}
        ch_m = chars_qa.get(spk_k) if isinstance(chars_qa.get(spk_k), dict) else {}
        char_name = str(c_info.get("character_name") or spk_names_qa.get(spk_k) or ch_m.get("name") or "").strip()
        want_arch = str(c_info.get("archetype") or vcfg.get("archetype") or ch_m.get("archetype") or "male_mid")
        spk_gender = str(c_info.get("gender") or ch_m.get("gender") or ac_mod.archetype_gender(want_arch))
        ev_rows = [av_rows_qa[str(r["id"])] for r in spk_rows if str(r["id"]) in av_rows_qa]
        if not av_rows_qa:
            av_st = "verified" if c_info.get("active_speaker_verified") else "av_not_run"
        elif any("ASD_DISAGREE" in (er.get("flags") or []) for er in ev_rows):
            av_st = "conflict"
        elif len(ev_rows) == len(spk_rows) and all(er.get("active") for er in ev_rows):
            av_st = "verified"
        else:
            av_st = "unverified"
        age_ev = infer_speaker_age_evidence(
            spk_rows,
            character_name=char_name,
            role_hint=str(c_info.get("visual_role_hint") or ""),
            vision_age_band=str(c_info.get("visual_age_band") or ""),
            vision_reason=str(c_info.get("visual_reason") or ""),
            vision_confidence=str(c_info.get("visual_confidence") or ""),
            cast_source=str(c_info.get("cast_source") or ""),
            av_status=av_st,
            f0_med_hz=float(c_info.get("f0_med_hz") or ch_m.get("f0_med_hz") or 0),
            f0_p25_hz=float(c_info.get("f0_p25_hz") or ch_m.get("f0_p25_hz") or 0),
            voiced_sec=float(c_info.get("voiced_sec") or 0),
            gender=spk_gender,
        )
        cand_arch = str(vcfg.get("archetype") or want_arch)
        cand_age = ac_mod.get_voice_age_band(vid, vname, cand_arch, bank_cfg=bank_cfg)
        is_locked = bool(vcfg.get("locked") or vcfg.get("confirmed") or vcfg.get("manual"))
        age_fit = evaluate_voice_age_fit(
            age_ev["age_band"], cand_age, want_arch=want_arch, cand_arch=cand_arch,
            voice_id=vid, voice_name=vname, locked=is_locked, av_status=av_st,
            age_evidence=age_ev, bank_cfg=bank_cfg,
        )
        if age_fit["status"] in ("age_mismatch_blocked", "locked_age_mismatch_warning"):
            nb_vids = {
                str((el_voices.get(nb) or {}).get("voice_id") or "")
                for nb in cooc_qa.get(spk_k, set())
                if isinstance(el_voices.get(nb), dict)
            }
            alt_opts = collect_compatible_voice_options(
                "female_mid" if spk_gender == "female" and age_ev["age_band"] in ("adult", "mature_adult") else want_arch,
                bank_cfg, ac_mod.iter_archetype_voices, ac_mod.archetype_gender,
                want_age_band=age_ev["age_band"], blocked_vids=nb_vids, limit=3,
            )
            opt_txt = ", ".join(f"{o['voice_name']}{' (sahnada bo`sh)' if o['in_scene_free'] else ' (sahna yaqinligini tekshiring)'}" for o in alt_opts)
            sev_age = "warn" if is_locked else "error"
            _add(
                first_lid, first_t, sev_age, "AGE_CAST_MISMATCH",
                f"Yosh/rol kasting ziddiyati: {char_name or spk_k}",
                f"{age_fit['warning']} Dalil: {age_ev['reason']}",
                speaker=spk_k, stage="cast",
                expected=f"age_band={age_ev['age_band']}",
                actual=f"{vname or vid} (age_band={cand_age})",
                recommendation=(f"Nomzod ovoz(lar): {opt_txt}" if opt_txt else "Bankda mos yoshdagi ovoz yo'q — qo'lda ko'rik kerak."),
                verification_status="probable_issue" if not age_ev["verified"] else "confirmed_error",
                confidence=0.88 if age_ev["evidence_level"] == "high" else 0.72,
                extra={"age_band": age_ev["age_band"], "av_status": av_st, "verified": age_ev["verified"], "candidate_options": alt_opts},
            )
        elif age_fit["status"] in ("adult_backup_for_mature", "youthful_backup_review"):
            _add(
                first_lid, first_t, "warn", "AGE_CAST_REVIEW",
                f"Yosh tembri ko'rigi: {char_name or spk_k}",
                f"{age_fit['warning']} Dalil: {age_ev['reason']}",
                speaker=spk_k, stage="cast",
                expected=f"age_band={age_ev['age_band']}",
                actual=f"{vname or vid} (age_band={cand_age})",
                recommendation="Relizdan oldin eshitib tasdiqlang.",
                verification_status="probable_issue", confidence=0.75,
                extra={"age_band": age_ev["age_band"], "av_status": av_st, "verified": age_ev["verified"]},
            )

    # Per-line override ichida retired ovoz qolib ketganini ham tekshiramiz
    for l in lines:
        ov_vid = str(((l.get("overrides") or {}).get(engine) or {}).get("voice_id") or "").strip()
        if ov_vid and ac_mod.is_retired_voice(ov_vid, bank_cfg=bank_cfg):
            hint = ac_mod.retired_voice_reassignment_hint(ov_vid, bank_cfg=bank_cfg)
            _add(
                str(l["id"]), float(l.get("start", 0.0)), "error", "RETIRED_VOICE",
                "Qator override da retired ovoz ishlatilgan",
                hint["message"],
                speaker=str(l.get("speaker", "")), stage="cast",
                expected=hint["recommended_voice_name"], actual=f"{ov_vid} (retired)",
                recommendation=f"Override voice_id ni faol ovozga ({hint['recommended_voice_name']}) almashtiring.",
                verification_status="confirmed_error", confidence=0.99,
            )

    # Reaksiya hisoboti tekshiruvi (REACTION_LOSS / SOURCE_SPEECH_LEAK / CROWD_OVER_DIALOG)
    crowd_ducking_summary: dict[str, Any] = {
        "total_crowd": 0, "kept": 0, "ducked": 0, "dynamic_ducked": 0,
        "kept_touching_placed": [], "silent_tail_kept": [], "max_duck_db": 0.0,
    }
    if react_p.exists():
        try:
            rdata = json.loads(react_p.read_text(encoding="utf-8"))
            placed_spans_qa = [
                (float(r["placed"][0]), float(r["placed"][1]), str(r["id"]))
                for r in fit_lines
                if isinstance(r.get("placed"), (list, tuple)) and len(r["placed"]) >= 2
            ]
            # Haqiqiy dialog_stem.wav bor bo'lsa, faol nutqni jim dumdan ajratib o'lchaymiz (0 kredit, oflayn)
            dlg_active_frames = None
            dlg_dt = 0.01
            dlg_stem_p = work / "mix" / engine / "dialog_stem.wav"
            if dlg_stem_p.is_file():
                try:
                    import numpy as _np, soundfile as _sf
                    _dlg, _sr = _sf.read(dlg_stem_p, always_2d=True, dtype="float32")
                    _hop = max(1, int(round(0.01 * _sr)))
                    _nf = len(_dlg) // _hop
                    if _nf > 0:
                        _m = _np.abs(_dlg[: _nf * _hop]).max(axis=1).reshape(_nf, _hop)
                        _rms = _np.sqrt((_m ** 2).mean(axis=1) + 1e-12)
                        _ddb = 20.0 * _np.log10(_np.maximum(_rms, 1e-9))
                        _base_db = float(fit_raw.get("dialog_db", -20.0))
                        dlg_active_frames = _ddb > (_base_db - 16.0)
                        dlg_dt = _hop / float(_sr)
                except Exception:
                    dlg_active_frames = None

            for cand in rdata.get("candidates", []):
                if cand.get("decision") == "needs_review":
                    _add(
                        "0", float(cand.get("start", 0.0)), "warn", "SOURCE_SPEECH_LEAK",
                        "Manba tilidagi nutq sizib chiqish xavfi (reaksiya oynasi)",
                        str(cand.get("reason") or "Uzun reaksiya oynasida manba nutqi ehtimoli"),
                        stage="mix", expected="Toza so'zsiz reaksiya", actual="uncertain/mixed",
                        recommendation="Studio A/B tinglovda tekshirib keep yoki mute tanlang.",
                        verification_status="probable_issue", confidence=float(cand.get("confidence", 0.5)),
                    )
                if cand.get("kind") == "possible_crowd":
                    crowd_ducking_summary["total_crowd"] += 1
                    dec = cand.get("decision")
                    if dec == "kept":
                        crowd_ducking_summary["kept"] += 1
                    elif dec == "ducked":
                        crowd_ducking_summary["ducked"] += 1
                    md = float(cand.get("max_duck_db") or 0.0)
                    crowd_ducking_summary["max_duck_db"] = min(crowd_ducking_summary["max_duck_db"], md)
                    if cand.get("dynamic_duck") and dec == "ducked":
                        crowd_ducking_summary["dynamic_ducked"] += 1
                    cs, ce = float(cand.get("start", 0.0)), float(cand.get("end", 0.0))
                    hits = [
                        (lid, round(min(ce, pe) - max(cs, ps_t), 3))
                        for ps_t, pe, lid in placed_spans_qa
                        if min(ce, pe) - max(cs, ps_t) > 0.02 + 1e-9
                    ]
                    act_ov_s: float | None = None
                    if cand.get("active_dialog_overlap_s") is not None:
                        act_ov_s = float(cand["active_dialog_overlap_s"])
                    elif dlg_active_frames is not None:
                        _f0 = max(0, int(cs / dlg_dt))
                        _f1 = min(len(dlg_active_frames), max(_f0 + 1, int(ce / dlg_dt)))
                        act_ov_s = round(float(dlg_active_frames[_f0:_f1].sum()) * dlg_dt, 3)
                    has_active_speech = (act_ov_s >= 0.05) if act_ov_s is not None else bool(hits)
                    if hits and not has_active_speech and dec == "kept":
                        crowd_ducking_summary["silent_tail_kept"].append({
                            "start": round(cs, 2), "end": round(ce, 2),
                            "lines": [h[0] for h in hits], "active_dialog_s": act_ov_s,
                        })
                    if hits and has_active_speech and (dec == "kept" or (cand.get("dynamic_duck") and md > -1.0)):
                        hit_ids = [h[0] for h in hits]
                        crowd_ducking_summary["kept_touching_placed"].append({
                            "start": round(cs, 2), "end": round(ce, 2),
                            "lines": hit_ids, "max_overlap_s": max(h[1] for h in hits),
                            "active_dialog_s": act_ov_s,
                        })
                        _add(
                            hit_ids[0], cs, "warn", "CROWD_OVER_DIALOG",
                            "Olomon qatlami faol dialog ustida pasaytirilmagan",
                            f"[{cs:.2f}..{ce:.2f}s] auto-crowd ({dec}, {cand.get('gain_db')} dB) #{', #'.join(hit_ids)} faol dialogiga tegmoqda"
                            + (f" (faol nutq {act_ov_s:.2f}s)" if act_ov_s is not None else ""),
                            stage="mix", expected="Faol dialog ostida dinamik duck",
                            actual=f"{dec} ({cand.get('gain_db')} dB)",
                            recommendation="Dinamik crowd ducking bilan qayta miks qiling.",
                            verification_status="probable_issue", confidence=0.88,
                        )
        except Exception:
            pass
    # Haqiqiy yakuniy `fit.placed` intervallari bo'yicha >0.02s barcha kesishuvlar (ichma-ich, oldingi va qo'shni bo'lmagan ham, har juft bir marta!)
    lines_by_lid = {str(l["id"]): l for l in lines}
    norm_fit_lines: list[dict[str, Any]] = []
    for r in fit_lines:
        if r.get("source"):
            norm_fit_lines.append(r)
        else:
            sl = lines_by_lid.get(str(r.get("id", "")))
            src_kind = "override" if (sl and override_path(work, engine, sl).exists()) else ("tts" if str(r.get("id", "")) in manifest else "")
            norm_fit_lines.append({**r, "source": src_kind} if src_kind else r)
    placed_overlaps = compute_placed_voice_overlaps(
        norm_fit_lines, el_voices, threshold_s=0.02, script_lines=lines, manifest=manifest, engine=engine,
    )
    for ovp in placed_overlaps["pairs"]:
        is_self = ovp["kind"] == "self"
        tags_ov = [t for cond, t in (
            (ovp["nested"], "ichma-ich"),
            (ovp["non_adjacent"], "qo'shni emas"),
            (ovp.get("shifted_earlier"), "oldinga surilgan"),
        ) if cond]
        suffix = f" [{', '.join(tags_ov)}]" if tags_ov else ""
        iv = ovp["overlap_interval"]
        if is_self:
            _add(
                ovp["line_b"], iv[0], "error", "VOICE_OVERLAP",
                "Bir spiker o'z ustiga tushgan",
                f"#{ovp['line_a']}/#{ovp['line_b']} ({ovp['speaker_a']}, self, voice={ovp['voice_id']}) "
                f"{ovp['overlap_s']:.3f}s ustma-ust [{iv[0]:.2f}..{iv[1]:.2f}s]{suffix}",
                speaker=ovp["speaker_b"], stage="mix",
                expected="<= 0.02s overlap", actual=f"{ovp['overlap_s']:.3f}s (self)",
                recommendation="Qatorni qisqartiring yoki boshlanish vaqtini suring.",
                verification_status="confirmed_error", confidence=0.98,
                extra={
                    "line_a": ovp["line_a"], "line_b": ovp["line_b"],
                    "speaker_a": ovp["speaker_a"], "speaker_b": ovp["speaker_b"],
                    "voice_id": ovp["voice_id"], "overlap_kind": "self",
                    "overlap_s": ovp["overlap_s"], "overlap_interval": iv,
                    "placed_a": ovp["placed_a"], "placed_b": ovp["placed_b"],
                    "nested": ovp["nested"], "non_adjacent": ovp["non_adjacent"],
                    "shifted_earlier": ovp.get("shifted_earlier", False),
                },
            )
        else:
            _add(
                ovp["line_b"], iv[0], "error", "VOICE_OVERLAP",
                "Ikki rolda bir xil ovoz parallel ustma-ust tushgan",
                f"#{ovp['line_a']} ({ovp['speaker_a']}) va #{ovp['line_b']} ({ovp['speaker_b']}) "
                f"bir xil voice_id ({ovp['voice_id']}, cross) bilan {ovp['overlap_s']:.3f}s ustma-ust [{iv[0]:.2f}..{iv[1]:.2f}s]{suffix}",
                speaker=ovp["speaker_b"], stage="cast",
                expected="Turli voice_id (<= 0.02s)", actual=f"{ovp['voice_id']} ({ovp['overlap_s']:.3f}s, cross)",
                recommendation="Suhbatdosh personajlardan biriga boshqa UzBank ovozini bering yoki jins ko'rigini tekshiring.",
                verification_status="confirmed_error", confidence=0.98,
                extra={
                    "line_a": ovp["line_a"], "line_b": ovp["line_b"],
                    "speaker_a": ovp["speaker_a"], "speaker_b": ovp["speaker_b"],
                    "voice_id": ovp["voice_id"], "overlap_kind": "cross",
                    "overlap_s": ovp["overlap_s"], "overlap_interval": iv,
                    "placed_a": ovp["placed_a"], "placed_b": ovp["placed_b"],
                    "nested": ovp["nested"], "non_adjacent": ovp["non_adjacent"],
                    "shifted_earlier": ovp.get("shifted_earlier", False),
                },
            )

    # CAM++ va akustik outlier / suspect xaritalari
    cam = auto_cast.get("campplus") or {}
    cam_out_map = {str(o["id"]): o for o in (cam.get("cam_outliers") or []) if not o.get("reassigned_to")}
    cam_sus_map = {str(o["id"]): o for o in (cam.get("cam_suspects") or [])}
    ac_out_map = {str(o["id"]): o for o in (auto_cast.get("casting", {}).get("outliers") or []) if not o.get("reassigned_to")}
    ac_lines_map = auto_cast.get("acoustics") or {}

    # Takrorlangan WAV fayllarini aniqlash
    wav_uses: dict[str, list[str]] = {}
    for l in lines:
        lid = str(l["id"])
        m = manifest.get(lid)
        if isinstance(m, dict) and m.get("hash"):
            wav_uses.setdefault(str(m["hash"]), []).append(lid)
    dup_hashes = {h: lids for h, lids in wav_uses.items() if len(lids) >= 2}

    prev_start = -1.0
    prev_line: dict[str, Any] | None = None

    # Nomuvofiq ism tarjimalarini tekshirish uchun barcha matnlar
    name_hits: dict[str, dict[str, list[str]]] = {}

    for idx_l, l in enumerate(lines):
        lid = str(l["id"])
        st = float(l.get("start", 0.0))
        en = float(l.get("end", st))
        dur = max(0.0, en - st)
        spk = str(l.get("speaker", ""))
        src = str(l.get("src") or l.get("ru") or l.get("en") or "")
        uz = str(l.get("uz") or "")
        tags = str((l.get("emotion") or {}).get("el_tags") or "")
        fx = str(l.get("fx") or "cinema_close")
        f = fit_map.get(lid)
        m = manifest.get(lid)
        ac = ac_lines_map.get(lid) or {}
        prev_l_ctx = lines[idx_l - 1] if idx_l > 0 else None
        next_l_ctx = lines[idx_l + 1] if idx_l + 1 < len(lines) else None

        # 1. ASR vaqt chegarasi xatosi (cho'zilish, nol davomiylik yoki teskari tartib)
        wcnt = max(1, len(re.findall(r"\w+", src or uz)))
        if dur > max(3.2, wcnt * 1.9):
            _add(lid, st, "error", "BAD_TIMESTAMP", "Noto'g'ri vaqt chegarasi",
                 f"{wcnt} ta so'zga {dur:.1f}s ajratilgan (ASR siljishi ehtimoli)")
        elif dur <= 0.15:
            _add(lid, st, "error", "ZERO_DURATION", "Nol / juda qisqa ASR vaqti",
                 f"Davomiylik atigi {dur:.2f}s ('{src[:28]}')")
        if prev_start >= 0 and st < prev_start - 0.05:
            _add(lid, st, "error", "BAD_TIMESTAMP", "Teskari vaqt tartibi",
                 f"Oldingi qatordan oldin boshlangan ({st:.2f}s < {prev_start:.2f}s)")
        prev_start = max(prev_start, st)

        # 1.5. Bir xil spikerning uzilgan 1-2 so'zli bo'laklari ('Did you' / 'see' / 'that?')
        if prev_line is not None:
            p_txt = str(prev_line.get("src") or "").strip()
            p_wc = len(re.findall(r"\w+", p_txt))
            c_wc = len(re.findall(r"\w+", src.strip()))
            if (
                prev_line.get("speaker") == spk
                and p_txt
                and not re.search(r"[.!?…]$", p_txt)
                and 0.0 <= st - float(prev_line.get("end", 0.0)) <= 2.2
                and (p_wc <= 2 or c_wc <= 2)
            ):
                _add(lid, st, "warn", "FRAGMENT_SPLIT", "Gap bo'linib ketgan",
                     f"#{prev_line['id']} ('{p_txt[:20]}') + #{lid} ('{src[:20]}') bitta gap bo'lishi mumkin")
        prev_line = l

        # 2. Sig'magan (OVERRUN) — nol/20ms, oldingi gapdan surilish va real ortish alohida qayd qilinadi
        if f:
            if f.get("status") == "SIG'MADI":
                ov_val = float(f.get("overrun_s") or 0.0)
                pushed_s = float(f.get("pushed_by_prev_s") or max(0.0, -float(f.get("start_shift_s") or 0.0)))
                ov_cat = f.get("overrun_category") or (
                    "tiny_20ms" if ov_val <= 0.02 + 1e-9
                    else ("pushed_by_prev" if pushed_s > 0.02 else "real_overrun")
                )
                _add(lid, st, "error", "TIMING_DRIFT", "Vaqtiga sig'madi (OVERRUN)",
                     f"TTS {f.get('tts_s')}s > oyna {f.get('avail_s')}s (ortiqcha +{ov_val:.2f}s, turi={ov_cat}, surilish={pushed_s:.2f}s)",
                     speaker=spk, stage="mix", expected=f"<= {f.get('avail_s')}s", actual=f"{f.get('tts_s')}s",
                     recommendation="Tarjimani ma'nosini saqlab qisqartiring.",
                     verification_status="confirmed_error", confidence=0.98,
                     extra={"overrun_category": ov_cat, "overrun_s": round(ov_val, 3), "pushed_by_prev_s": round(pushed_s, 3)})

            # 3. Tezlik chegarasi: >1.15x ogohlantirish, >1.20x qayta ko'rish (sozlanadigan sinov qiymatlari)
            tot_sp = float(f.get("total_speed") or f.get("atempo") or 1.0)
            if tot_sp > 1.20:
                _add(lid, st, "error", "HIGH_SPEED", "Nutq haddan tashqari tezlashgan (>1.20x)",
                     f"Umumiy tezlik {tot_sp:.2f}x (tts={f.get('tts_speed', 1.0)}x × atempo={f.get('atempo', 1.0)}x)",
                     speaker=spk, stage="mix", expected="<= 1.20x", actual=f"{tot_sp:.2f}x",
                     recommendation="Qatorni qisqartirib, tabiiy tezlikka qaytaring.",
                     verification_status="confirmed_error", confidence=0.95)
            elif tot_sp > 1.15:
                _add(lid, st, "warn", "HIGH_SPEED", "Nutq tezlashgan (>1.15x)",
                     f"Umumiy tezlik {tot_sp:.2f}x (tts={f.get('tts_speed', 1.0)}x × atempo={f.get('atempo', 1.0)}x)",
                     speaker=spk, stage="mix", expected="<= 1.15x", actual=f"{tot_sp:.2f}x",
                     recommendation="Eshitib ko'ring; tez sezilsa 1-2 so'zga qisqartiring.",
                     verification_status="probable_issue", confidence=0.85)

            # 4. Haddan tashqari pasaygan ovoz
            gain_rel = float(f.get("gain_rel_db") or 0.0)
            far_bg_ok = (
                fx == "cinema_far"
                and float(f.get("far_bg_extra_db") or 0.0) < 0.0
                and gain_rel >= -9.2
            )
            if gain_rel <= -8.5 and not WHISPER_TAG_PAT.search(tags) and not far_bg_ok:
                _add(lid, st, "warn", "TOO_QUIET", "Ovoz juda past",
                     f"Pichirlashsiz {gain_rel:.1f} dB pasaytirilgan (orig_rel={f.get('orig_rel_db')} dB)")

        # 5. Emotsiya/ijro original balandlikka va masofaga zid (DELIVERY_MISMATCH)
        orig_rel = f.get("orig_rel_db") if f else ac.get("rel_db")
        if orig_rel is not None:
            if float(orig_rel) < -2.0 and SHOUT_TAG_PAT.search(tags):
                _add(lid, st, "warn", "DELIVERY_MISMATCH", "Emotsiya originalga zid",
                     f"Original past ({float(orig_rel):+.1f} dB), lekin '{tags}' berilgan",
                     speaker=spk, stage="translate", expected="sokin/oddiy teg", actual=tags,
                     verification_status="probable_issue", confidence=0.82)
            elif float(orig_rel) > -6.0 and WHISPER_TAG_PAT.search(tags):
                _add(lid, st, "warn", "DELIVERY_MISMATCH", "Keraksiz pichirlash tegi",
                     f"Original normal ({float(orig_rel):+.1f} dB), lekin '{tags}' berilgan",
                     speaker=spk, stage="translate", expected="oddiy ijro", actual=tags,
                     verification_status="probable_issue", confidence=0.84)

        # 5.5 Post-TTS haqiqiy WAV ijrosi va vokal mazmuni tekshiruvi (0 kredit, oflayn; pullik retry yo'q!)
        wav_p=override_path(work,engine,l)
        if not wav_p.exists() and m and m.get("wav"):
            wav_p=wav_path(work,engine,m["wav"],ROOT)
        if wav_p.is_file():
            if wav_p.stat().st_size>44:
                dplan = resolve_delivery_plan(l)
                ver = verify_tts_delivery(wav_p, dplan, expected_text=str(l.get("tts_text") or uz))
                if ver["status"] == "mismatch":
                    vcode = ver.get("vocal_code")
                    if vcode in ("BREATH_ONLY_REPLY", "NO_VOCAL_CONTENT", "SILENT_OR_EMPTY", "WEAK_SHORT_VOCAL"):
                        sev_v = "warn" if vcode == "WEAK_SHORT_VOCAL" else "error"
                        _add(lid, st, sev_v, vcode,
                             "SYNTH audioda ovozli nutq yetishmaydi / faqat nafas (hhh)",
                             ver["reason"], speaker=spk, stage="tts",
                             expected=f"Aniq vokal nutq ({dplan['delivery_style']})",
                             actual=vcode,
                             recommendation=ver.get("recommendation") or "Relizdan oldin matn va tegni tuzatib qo'lda tasdiqlang (avto pullik qayta urinish qilinmaydi).",
                             verification_status="confirmed_error" if sev_v == "error" else "probable_issue",
                             confidence=0.92 if sev_v == "error" else 0.78,
                             extra={"vocal_metrics": ver.get("vocal_metrics") or {}, "automatic_retry": False})
                    else:
                        _add(lid, st, "warn", "DELIVERY_MISMATCH", "TTS WAV ijrosi rejaga mos emas",
                             ver["reason"], speaker=spk, stage="tts",
                             expected=dplan["delivery_style"], actual=ver.get("source_of_issue", "tts_delivery"),
                             recommendation="Tegni tekshiring va faqat tasdiqlangach shu qatorni qayta yarating.",
                             verification_status="probable_issue", confidence=0.78)

        # 6. CAM++ / Akustik spiker mos kelmasligi (SPEAKER_UNCERTAIN)
        if lid in cam_out_map:
            o = cam_out_map[lid]
            _add(lid, st, "error", "SPEAKER_UNCERTAIN", "Personaj ovozi mos kelmasligi (CAM++)",
                 o.get("reason") or f"Boshqa jins/personaj ({o.get('detected_label')})",
                 speaker=spk, stage="cast", verification_status="confirmed_error", confidence=0.9)
        elif lid in cam_sus_map:
            s = cam_sus_map[lid]
            _add(lid, st, "warn", "SPEAKER_UNCERTAIN", "Shubhali personaj (CAM++)",
                 s.get("reason") or "Ovoz mosligi past",
                 speaker=spk, stage="cast", verification_status="probable_issue", confidence=0.7)
        elif lid in ac_out_map:
            o = ac_out_map[lid]
            _add(lid, st, "warn", "SPEAKER_UNCERTAIN", "Shubhali ovoz chastotasi",
                 f"Asl ovoz {o.get('line_f0_hz')} Hz ({o.get('detected_label')})",
                 speaker=spk, stage="cast", verification_status="probable_issue", confidence=0.68)

        # 7. Takrorlangan aynan bir xil WAV
        if isinstance(m, dict) and m.get("hash") in dup_hashes:
            peers = [x for x in dup_hashes[str(m["hash"])] if x != lid]
            if peers:
                _add(lid, st, "warn", "DUPLICATE_AUDIO", "Bir xil audio takrorlangan",
                     f"#{', #'.join(peers[:4])} bilan aynan bir xil WAV ishlatilgan")

        # 9. Ochiq havoda noto'g'ri telefon/radio FX va uzoqdagi sun'iy [softly] pichirlashi
        if fx == "video" and (dur < 0.65 or (orig_rel is not None and float(orig_rel) > 1.5)):
            _add(lid, st, "warn", "DELIVERY_MISMATCH", "Shubhali telefon/radio effekti",
                 f"Qisqa/baland replikaga 'video' FX berilgan ({dur:.2f}s, rel={orig_rel} dB)",
                 speaker=spk, stage="cast", verification_status="probable_issue", confidence=0.75)
        if fx == "cinema_far" and not resolve_delivery_plan(l)["is_whisper"] and (SOFT_TAG_PAT.search(tags) or WHISPER_TAG_PAT.search(tags)):
            _add(lid, st, "warn", "DELIVERY_MISMATCH", "Uzoqdagi gap pichirlab qolgan (cinema_far + softly/whisper)",
                 f"cinema_far + '{tags}' birikmasi masofa o'rniga pichirlash effektini bermoqda",
                 speaker=spk, stage="translate", expected="projecting/casual + cinema_far", actual=f"{tags} + {fx}",
                 recommendation="resolve_delivery_plan orqali [softly]/[whispers] ni olib tashlang.",
                 verification_status="probable_issue", confidence=0.90)

        # 10. O'zbekcha tarjima/imlo/son/inkor oflayn QA tekshiruvi
        for t_iss in check_uz_spelling_and_style(uz, l.get("tts_text") or uz, src=src):
            _add(
                lid, st, t_iss["severity"], "TRANSLATION_QUALITY",
                f"Tarjima/imlo tekshiruvi ({t_iss['code']})", t_iss["detail"],
                speaker=spk, stage="translate",
                verification_status="probable_issue" if t_iss["severity"] == "warn" else "confirmed_error",
                confidence=0.84,
            )

        # 10.5 Qisqa javob konteksti, sig'imi va aspiratsiyalangan teg tekshiruvi (0 kredit, oflayn)
        sr_eval = evaluate_short_response_line(
            l, prev_l_ctx, next_l_ctx,
            avail_s=float(f["avail_s"]) if (f and f.get("avail_s") is not None) else None,
        )
        for sr_iss in sr_eval["issues"]:
            _add(
                lid, st, sr_iss["severity"], sr_iss["code"],
                f"Qisqa javob tekshiruvi ({sr_iss.get('subcode', 'SHORT_REPLY')})",
                sr_iss["detail"],
                speaker=spk, stage="translate",
                expected=sr_eval.get("suggested_uz") or "Kontekstga mos aniq qisqa javob",
                actual=f"{uz} ({tags or 'tegsiz'})",
                recommendation=sr_iss.get("recommendation") or "Relizdan oldin qisqa javobni tekshiring.",
                verification_status="probable_issue", confidence=0.86,
                extra={
                    "subcode": sr_iss.get("subcode"),
                    "short_response_kind": sr_eval["context"]["kind"],
                    "suggested_uz": sr_eval.get("suggested_uz"),
                    "suggested_tags": sr_eval.get("suggested_tags"),
                },
            )

        # 11. Ismlar turlicha tarjima qilinganini yig'ish
        uz_l = uz.lower()
        for gname, pats in NAME_VARIANT_GROUPS:
            for pat in pats:
                if re.search(pat, uz_l):
                    name_hits.setdefault(gname, {}).setdefault(pat, []).append(lid)

    for gname, variants in name_hits.items():
        if len(variants) >= 2:
            # Kamroq uchragan variant(lar)ni belgilaymiz
            ordered = sorted(variants.items(), key=lambda x: len(x[1]))
            minor_lids = ordered[0][1]
            first_lid = minor_lids[0]
            first_line = next((x for x in lines if str(x["id"]) == first_lid), None)
            _add(
                first_lid,
                float(first_line["start"]) if first_line else 0.0,
                "warn",
                "NAME_INCONSISTENCY",
                f"Ism turlicha yozilgan: {gname}",
                f"#{', #'.join(minor_lids[:5])} qatorlarda boshqa imlo ishlatilgan",
            )

    if engine=="elevenlabs" and (work/"director_review.json").exists():
        import director
        path=Path(script.get("meta",{}).get("source") or "source.mp4")
        if not path.is_absolute():path=ROOT/path
        if not path.is_file():path=work/"source.mp4"
        data=director.current(work,path,script,director.read(voices_p))
        if not data:
            _add("0",0.0,"warn","REVIEW_EXPIRED","Ijro tahlili eskirgan","Qayta tekshiring",verification_status="unverifiable")
        for row in data.get("rows",[]):
            for flag in set(row["flags"]) & (director.CAST|director.LISTEN|director.HARD):
                _add(row["id"],row["start"],"warn",flag,director.LABELS[flag],
                     "Tinglab tekshiring. "+row["text"][:100],stage="cast" if flag in director.CAST else "tts",
                     speaker=row["speaker"],verification_status="probable_issue")
    issues.sort(key=lambda x: (0 if x["severity"] == "error" else 1, x["start"]))
    err_cnt = sum(1 for x in issues if x["severity"] == "error")
    warn_cnt = sum(1 for x in issues if x["severity"] == "warn")
    # Sifat bahosi (0..100): qatorlar soniga nisbatan adolatli hisoblanadi
    n_lines = max(1, len(lines))
    err_pen = min(65.0, err_cnt * 1.8 + (err_cnt / n_lines) * 140.0)
    warn_pen = min(30.0, warn_cnt * 0.7 + (warn_cnt / n_lines) * 50.0)
    score = max(0, min(100, int(round(100.0 - err_pen - warn_pen))))
    by_code: dict[str, int] = {}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for x in issues:
        c = x["code"]
        by_code[c] = by_code.get(c, 0) + 1
        grouped.setdefault(c, []).append(x)

    confirmed_cnt = sum(1 for x in issues if x.get("verification_status") == "confirmed_error")
    probable_cnt = sum(1 for x in issues if x.get("verification_status") == "probable_issue")
    unverifiable_cnt = sum(1 for x in issues if x.get("verification_status") == "unverifiable")

    overrun_breakdown = {
        "total_sigmadi": 0, "zero_or_20ms": [], "real_overrun": [], "pushed_by_prev": [],
    }
    for r in fit_lines:
        if r.get("status") != "SIG'MADI":
            continue
        overrun_breakdown["total_sigmadi"] += 1
        ov_v = float(r.get("overrun_s") or 0.0)
        ps_v = float(r.get("pushed_by_prev_s") or max(0.0, -float(r.get("start_shift_s") or 0.0)))
        cat = r.get("overrun_category") or (
            "tiny_20ms" if ov_v <= 0.02 + 1e-9 else ("pushed_by_prev" if ps_v > 0.02 else "real_overrun")
        )
        if cat == "tiny_20ms":
            overrun_breakdown["zero_or_20ms"].append(str(r["id"]))
        elif cat == "pushed_by_prev":
            overrun_breakdown["pushed_by_prev"].append(str(r["id"]))
        else:
            overrun_breakdown["real_overrun"].append(str(r["id"]))

    return {
        "confirmed_errors": confirmed_cnt,
        "probable_issues": probable_cnt,
        "unverifiable": unverifiable_cnt,
        "errors": err_cnt,
        "warnings": warn_cnt,
        "total": len(issues),
        "by_code": by_code,
        "grouped_by_code": {k: {"count": len(v), "items": v} for k, v in grouped.items()},
        "issues": issues,
        "overrun_breakdown": overrun_breakdown,
        "crowd_ducking_summary": crowd_ducking_summary,
        "voice_overlaps": {
            "threshold_s": placed_overlaps["threshold_s"],
            "total_pairs": placed_overlaps["total_pairs"],
            "self_pairs": placed_overlaps["self_pairs"],
            "cross_pairs": placed_overlaps["cross_pairs"],
            "pairs": placed_overlaps["pairs"],
        },
        "score": score,  # eski UI mosligi uchun saqlanadi, lekin asosiy mezon 3-toifali taqsimot!
    }


def run_stt_qa(work: Path, script: dict, engine: str, stt_model: str, cer_thresh: float) -> list[dict]:
    import pipeline_state as ps
    ps.guard_network_call("model_download")
    import librosa
    import torch
    from transformers import pipeline

    manifest_path = work / "tts" / engine / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"Manifest topilmadi: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[QA] O'zbekcha Whisper yuklanmoqda ({stt_model}, {device})...", flush=True)
    pipe = pipeline("automatic-speech-recognition", model=stt_model, device=device)

    issues = []
    for l in script["lines"]:
        lid = str(l["id"])
        m = manifest.get(lid)
        if not m:
            continue
        wav_p = ps.override_path(work,engine,l)
        if not wav_p.exists():
            wav_p=ps.wav_path(work,engine,m["wav"],ROOT)
        if not wav_p.exists():
            continue
        y, _ = librosa.load(str(wav_p), sr=16000, mono=True)
        hyp = pipe({"raw": y, "sampling_rate": 16000}).get("text", "").strip()
        ref = l.get("tts_text") or l["uz"]
        c = cer(ref, hyp)

        ref_words = norm(ref).split()
        hyp_words = norm(hyp).split()
        ref_nums = [w for w in ref_words if w in UZ_NUMBERS]
        missing_nums = [w for w in ref_nums if w not in hyp_words]

        flags = []
        if missing_nums:
            flags.append(f"RAQAM_TUSHDI:{','.join(missing_nums)}")
        if ref_words and hyp_words and ref_words[0] != hyp_words[0] and len(ref_words[0]) >= 3:
            if cer(ref_words[0], hyp_words[0]) > 0.5:
                flags.append(f"BOSHI_BOSHQA:'{ref_words[0]}'->'{hyp_words[0]}'")
        if c > cer_thresh:
            flags.append(f"YUQORI_CER:{c:.2f}")

        status = "XATO" if flags else "OK"
        print(f"  [{status:4s}] #{lid:>2} CER={c:.2f} | kutildi: {ref} | eshitildi: {hyp}" + (f"  <-- {' | '.join(flags)}" if flags else ""), flush=True)
        if flags:
            issues.append({"id": lid, "cer": round(c, 3), "ref": ref, "hyp": hyp, "flags": flags})
    return issues


def main() -> None:
    ap = argparse.ArgumentParser(description="Dublyaj avtomatik QA tekshiruvi (Rejissyor Gate + Whisper STT)")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--script", type=Path, required=True)
    ap.add_argument("--engine", default="elevenlabs")
    ap.add_argument("--stt-model", default="islomov/rubaistt_v2_medium")
    ap.add_argument("--cer-thresh", type=float, default=0.30)
    ap.add_argument("--skip-stt", action="store_true", help="Tezkor Rejissyor Avto-QA + reverb tahlili (Whisper STT siz, <1s)")
    ap.add_argument("--offline", action="store_true", help="100% oflayn rejim (STT model yuklash bloklanadi)")
    a = ap.parse_args()
    import os
    if a.offline or str(os.environ.get("DUB_OFFLINE", "")).lower() in ("1", "true", "yes"):
        a.skip_stt = True

    work = a.work.resolve()
    script = json.loads(a.script.read_text(encoding="utf-8"))
    director = run_director_qa(work, script, engine=a.engine)
    print(
        f"\n[QA] Rejissyor Avto-QA: ball={director['score']}/100 | "
        f"xatolar={director['errors']} | ogohlantirishlar={director['warnings']} | taqsimot={director['by_code']}",
        flush=True,
    )
    for it in director["issues"][:20]:
        icon = "🔴" if it["severity"] == "error" else "🟠"
        print(f"  {icon} #{it['id']:>3} @{it['start']:6.2f}s [{it['code']}] {it['title']} — {it['detail']}", flush=True)

    reverb_hits = detect_reverb_candidates(work / "01_separate/vocals.wav", script["lines"])
    print(f"\n[QA] Exo/reverb nomzodlari: {len(reverb_hits)} ta", flush=True)

    stt_issues = [] if a.skip_stt else run_stt_qa(work, script, a.engine, a.stt_model, a.cer_thresh)
    # Agar --skip-stt bo'lsa, oldingi stt_issues bo'lsa saqlab qolamiz
    out_p = work / "qa_report.json"
    if a.skip_stt and out_p.exists():
        try:
            old_rep = json.loads(out_p.read_text(encoding="utf-8"))
            if isinstance(old_rep.get("stt_issues"), list):
                stt_issues = old_rep["stt_issues"]
        except Exception:
            pass

    report = {
        "director_qa": director,
        "stt_issues": stt_issues,
        "reverb_candidates": reverb_hits,
    }
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[QA] Yakunlandi: {director['total']} ta rejissyor topilmasi + {len(stt_issues)} ta STT muammosi. Hisobot: {out_p}", flush=True)


if __name__ == "__main__":
    main()
