#!/usr/bin/env python3
"""
pipeline_state.py — Bosqichlar versiyalash, umumiy rejalashtiruvchi (Studio + CLI),
barqaror replika identifikatori (line_uid), manifest yaxlitligi, atomik yozuv va
oflayn himoya moduli.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

STAGE_ORDER = ("separate", "asr", "segment", "translate", "cast", "tts", "mix", "qa")

# Har bir bosqich algoritm/qoida versiyasi (kod qoidalari o'zgarganda yangilanadi)
STAGE_RULE_VERSIONS: dict[str, str] = {
    "separate": "htdemucs-v2",
    "asr": "scribe-v2",
    "segment": "asr-dialogue-v2.1",
    "translate": "uz-dub-translate-v2.1",
    "cast": "autocast-v2.2",
    "tts": "tts-v2.2",
    "mix": "cinema-mix-v2.2",
    "qa": "director-qa-v2.2",
}

STAGE_DEPS: dict[str, tuple[str, ...]] = {
    "separate": (),
    "asr": ("separate",),
    "segment": ("asr", "separate"),
    "translate": ("segment",),
    "cast": ("segment", "separate"),
    "tts": ("translate", "cast"),
    "mix": ("separate", "tts"),
    "qa": ("mix",),
}

PLAN_MODES = {
    "mix_only": {
        "label_uz": "Faqat miks",
        "description_uz": "Mavjud TTS WAV va ssenariy asosida faqat miks va QA qayta yig'iladi. Hech qanday TTS yoki tarjima chaqirilmaydi.",
        "allowed_stages": ("mix", "qa"),
        "allows_paid_api": False,
    },
    "voice_swap": {
        "label_uz": "Ovozni almashtirish",
        "description_uz": "Mavjud ssenariy va tarjima saqlanadi; faqat ovozi/tegi/matni o'zgargan qatorlar qayta sintez qilinadi.",
        "allowed_stages": ("cast", "tts", "mix", "qa"),
        "allows_paid_api": True,
    },
    "reanalyze_from_asr": {
        "label_uz": "Saqlangan ASR'dan qayta tahlil",
        "description_uz": "Saqlangan 02_asr/scribe.json va vocals.wav dan segmentlash, ijro tahlili, kasting, tarjima, TTS va miks qayta tekshiriladi.",
        "allowed_stages": ("segment", "translate", "cast", "tts", "mix", "qa"),
        "allows_paid_api": True,
    },
    "full_fresh": {
        "label_uz": "To'liq yangi tahlil",
        "description_uz": "Barcha bosqichlar (vokal ajratish, ASR, segmentlash, tarjima, kasting, TTS, miks) noldan qayta hisoblanadi.",
        "allowed_stages": STAGE_ORDER,
        "allows_paid_api": True,
    },
}


class OfflineModeError(RuntimeError):
    """Oflayn/0-kredit rejimida tashqi yoki pullik API chaqiruviga urinish."""


def is_offline_mode() -> bool:
    return str(os.environ.get("DUB_OFFLINE", "")).strip().lower() in ("1", "true", "yes", "on")


def guard_network_call(service_name: str, allow_paid: bool = False) -> None:
    """Oflayn rejimda har qanday tashqi/pullik API chaqiruvini qat'iy bloklaydi."""
    if is_offline_mode():
        raise OfflineModeError(
            f"Oflayn rejim (DUB_OFFLINE=1) faol: '{service_name}' tashqi servis chaqiruvi bloklandi."
        )
    if not allow_paid and service_name.lower() in ("elevenlabs", "gemini", "anthropic", "openai"):
        raise OfflineModeError(
            f"Pullik servis '{service_name}' uchun ruxsat (--allow-paid) berilmagan."
        )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(raw)


def file_fingerprint(path: Path | None, full_hash_max_bytes: int = 8_000_000) -> str:
    """Fayl mazmuni izi (faqat mtime emas!). Katta media uchun bosh+o'rta+oxir+hajm SHA-256."""
    if path is None or not path.exists() or not path.is_file():
        return "missing"
    st = path.stat()
    size = st.st_size
    h = hashlib.sha256()
    h.update(str(size).encode("ascii"))
    if size <= full_hash_max_bytes:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    else:
        sample = 262_144
        with open(path, "rb") as f:
            h.update(f.read(sample))
            f.seek(max(0, size // 2 - sample // 2))
            h.update(f.read(sample))
            f.seek(max(0, size - sample))
            h.update(f.read(sample))
    return h.hexdigest()[:16]


@contextlib.contextmanager
def project_lock(work_dir: Path, timeout_s: float = 30.0) -> Iterator[None]:
    """Bir loyihaga parallel so'rovlar manifest/state faylini buzmasligi uchun fayl qulfi."""
    work_dir.mkdir(parents=True, exist_ok=True)
    lock_path = work_dir / ".pipeline.lock"
    f = open(lock_path, "a+", encoding="utf-8")
    t0 = time.monotonic()
    acquired = False
    try:
        while True:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except BlockingIOError:
                if time.monotonic() - t0 >= timeout_s:
                    raise TimeoutError(f"Loyiha qulfi band ({timeout_s}s): {lock_path}")
                time.sleep(0.05)
        yield
    finally:
        if acquired:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
        f.close()


def atomic_write_json(path: Path, data: Any) -> None:
    """Qisman yozuvda oxirgi ishlaydigan versiya buzilmasligi uchun atomik JSON yozuv."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tf:
            tf.write(payload)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def stable_line_uid(line: dict[str, Any]) -> str:
    """Qator raqami (id) o'zgarganda seed va kesh buzilmasligi uchun barqaror replika identifikatori."""
    existing = str(line.get("line_uid") or "").strip()
    if existing:
        return existing
    orig_st = round(float(line.get("orig_start") if line.get("orig_start") is not None else line.get("start", 0.0)), 2)
    orig_en = round(float(line.get("orig_end") if line.get("orig_end") is not None else line.get("end", orig_st)), 2)
    src = re.sub(r"\s+", " ", str(line.get("src") or line.get("en") or line.get("ru") or line.get("uz") or "").strip().lower())
    spk = str(line.get("orig_speaker") or line.get("speaker") or "").strip()
    key = f"{spk}|{orig_st:.2f}|{orig_en:.2f}|{src[:80]}"
    return "lu_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def ensure_line_uids(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Har bir qatorda unikal barqaror line_uid bo'lishini kafolatlaydi (mavjudini saqlaydi)."""
    seen: dict[str, int] = {}
    for l in lines:
        uid = stable_line_uid(l)
        if uid in seen:
            seen[uid] += 1
            uid = f"{uid}_{seen[uid]}"
        else:
            seen[uid] = 0
        l["line_uid"] = uid
    return lines


def match_segment_lineage(
    old_lines: list[dict[str, Any]],
    new_lines: list[dict[str, Any]],
    manual_wav_uids: set[str] | None = None,
) -> dict[str, Any]:
    """Eski va yangi segmentlar mosligini hisoblaydi.
    Qo'lda tarjima qilingan matn yoki qo'lda yozilgan WAV'ni avtomatik boshqa gapga bog'lamaydi —
    ziddiyat (split/merge/mismatch) bo'lsa `conflicts` ro'yxatiga chiqaradi."""
    manual_wavs = manual_wav_uids or set()
    mappings: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []

    def _norm(s: str) -> str:
        return re.sub(r"[^\w' ]+", " ", str(s or "").lower()).strip()

    for nl in new_lines:
        n_uid = stable_line_uid(nl)
        nst, nen = float(nl.get("start", 0.0)), float(nl.get("end", 0.0))
        ntxt = _norm(nl.get("src") or nl.get("text") or "")
        overlaps: list[tuple[float, dict[str, Any]]] = []
        for ol in old_lines:
            ost, oen = float(ol.get("start", 0.0)), float(ol.get("end", 0.0))
            inter = max(0.0, min(nen, oen) - max(nst, ost))
            union = max(0.05, max(nen, oen) - min(nst, ost))
            iou = inter / union
            if iou >= 0.25 or (abs(ost - nst) <= 0.15 and abs(oen - nen) <= 0.15):
                overlaps.append((iou, ol))
        overlaps.sort(key=lambda x: x[0], reverse=True)

        if not overlaps:
            mappings.append({"new_uid": n_uid, "old_uids": [], "relation": "new", "preserve_manual": False})
            continue

        old_uids = [stable_line_uid(ol) for _, ol in overlaps]
        has_manual = any(
            bool(ol.get("manual_translation") or ol.get("locked") or stable_line_uid(ol) in manual_wavs)
            for _, ol in overlaps
        )

        if len(overlaps) == 1:
            iou, ol = overlaps[0]
            otxt = _norm(ol.get("src") or ol.get("text") or "")
            same_text = bool(ntxt and ntxt == otxt and ol.get("speaker")==nl.get("speaker"))
            if iou >= 0.65 and same_text:
                mappings.append({
                    "new_uid": n_uid,
                    "old_uids": old_uids,
                    "relation": "exact",
                    "preserve_manual": True,
                })
            else:
                mappings.append({
                    "new_uid": n_uid,
                    "old_uids": old_uids,
                    "relation": "shifted_or_edited",
                    "preserve_manual": False,
                })
                if has_manual:
                    conflicts.append({
                        "type": "manual_edit_boundary_changed",
                        "new_uid": n_uid,
                        "old_uids": old_uids,
                        "detail": f"Qo'lda tahrirlangan/yozilgan qator chegarasi yoki matni o'zgargan (IoU={iou:.2f}). Avtomatik bog'lanmadi.",
                    })
        else:
            mappings.append({
                "new_uid": n_uid,
                "old_uids": old_uids,
                "relation": "merged",
                "preserve_manual": False,
            })
            if has_manual:
                conflicts.append({
                    "type": "manual_edit_merged",
                    "new_uid": n_uid,
                    "old_uids": old_uids,
                    "detail": f"{len(old_uids)} ta eski qator bittaga birlashdi, ichida qo'lda tahrirlangan qator bor. Tasdiqlash kerak.",
                })

    return {"mappings": mappings, "conflicts": conflicts}


def load_pipeline_state(work_dir: Path) -> dict[str, Any]:
    p = work_dir / "pipeline_state.json"
    if not p.exists():
        return {"schema_version": 2, "status": "unknown", "stages": {}}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("stages"), dict):
            return data
    except Exception:
        pass
    return {"schema_version": 2, "status": "unknown", "stages": {}}


def record_stage_state(
    work_dir: Path,
    stage: str,
    inputs: dict[str, str],
    settings: dict[str, Any],
    outputs: dict[str, str],
    status: str = "ok",
    rule_version: str | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Bosqich natijasi va uning izlarini atomik va qulflangan holda saqlaydi."""
    with project_lock(work_dir):
        state = load_pipeline_state(work_dir)
        state["schema_version"] = 2
        state["status"] = "tracked"
        state.setdefault("stages", {})[stage] = {
            "stage": stage,
            "status": status,
            "rule_version": rule_version or STAGE_RULE_VERSIONS.get(stage, "v1"),
            "deps": list(STAGE_DEPS.get(stage, ())),
            "inputs": inputs,
            "settings_hash": sha256_json(settings),
            "settings": settings,
            "outputs": outputs,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "notes": notes,
        }
        atomic_write_json(work_dir / "pipeline_state.json", state)
        return state


def line_slug(line):
    i = str(line["id"])
    num = "".join(c for c in i if c.isdigit())
    suf = "".join(c for c in i if not c.isdigit())
    return f"L{int(num):02d}{suf}_{line['speaker']}" if num else f"L{i}_{line['speaker']}"


def override_path(work, engine, line):
    directory = work / "tts" / engine / "override"
    slug = line.get("manual_audio_slug") or line_slug(line)
    if Path(slug).name != slug:
        raise ValueError("Invalid override slug")
    current = directory / (slug + ".wav")
    lid = str(line["id"])
    if not current.exists() and lid.isdigit() and not line.get("manual_audio_slug"):
        old = directory / f"{int(lid):03d}_{line['speaker']}.wav"
        if old.is_file() and old.parent == directory:
            return old
    return current


def override_fingerprint(work, engine):
    folder = work / "tts" / engine / "override"
    return sha256_json({p.name:file_fingerprint(p) for p in folder.glob("*.wav") if p.is_file()})


def wav_path(work, engine, ref, root):
    if not ref:
        return work / "missing.wav"
    path = Path(ref)
    if path.is_absolute():
        return path
    local = work / "tts" / engine / "cache" / path.name
    return local if local.is_file() else root / path


def final_job(builder, engine, voices, lines, idx):
    line = lines[idx]
    job = builder(engine, voices, line)
    if engine != "elevenlabs" or not voices[engine].get("use_context", True):
        return job
    from delivery_engine import LOUD_TAGS, _extract_tags
    if LOUD_TAGS.intersection(_extract_tags(job["text"])):
        return job
    for delta, key in ((-1,"previous_text"), (1,"next_text")):
        if not 0 <= idx+delta < len(lines) or key in job:
            continue
        other = lines[idx+delta]
        if other["speaker"] != line["speaker"]:
            continue
        prev, nxt = (other, line) if delta < 0 else (line, other)
        if nxt["start"] - prev["end"] > 6 or other.get("scene_id") != line.get("scene_id"):
            continue
        text = ((other.get("overrides") or {}).get(engine,{}).get("tts_text")
                or other.get("tts_text") or other.get("uz") or "").strip()
        if text:
            job[key] = text
    return job


def verify_manifest_integrity(
    work_dir: Path,
    script: dict[str, Any],
    voices: dict[str, Any],
    engine: str,
    job_builder,
    job_hasher,
    root_dir: Path,
    use_context: bool = False,
) -> dict[str, Any]:
    """Miksdan oldin manifest.json va haqiqiy WAV fayllar mosligini tekshiradi.
    Eski ovoz, eski matn, eski teg yoki yo'qolgan WAV ni aniq aniqlaydi."""
    base = work_dir / "tts" / engine
    man_p = base / "manifest.json"
    manifest: dict[str, Any] = {}
    if man_p.exists():
        try:
            manifest = json.loads(man_p.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    lines = script.get("lines", [])
    stale_lines: list[dict[str, Any]] = []
    missing_lines: list[dict[str, Any]] = []
    ok_lines: list[str] = []
    override_lines: list[str] = []

    for idx, l in enumerate(lines):
        if not (l.get("tts_text") or l.get("uz")):
            continue
        lid = str(l["id"])
        spk = str(l.get("speaker", ""))
        ov_p = override_path(work_dir, engine, l)
        if ov_p.exists() and ov_p.stat().st_size > 100:
            override_lines.append(lid)
            ok_lines.append(lid)
            continue

        m = manifest.get(lid)
        if not isinstance(m, dict):
            missing_lines.append({"id": lid, "reason": "manifestda yozuv yo'q", "speaker": spk})
            continue

        wav_rel = str(m.get("wav") or "")
        wav_p = wav_path(work_dir, engine, wav_rel, root_dir)
        if not wav_p.is_file() or wav_p.stat().st_size <= 44:
            missing_lines.append({"id": lid, "reason": "WAV topilmadi", "speaker": spk})
            continue
        try:
            job = final_job(job_builder, engine, voices, lines, idx)
        except Exception as exc:
            raise ValueError(f"TTS reja #{lid}: {exc}") from exc
        expected_hash = job_hasher(job)
        recorded_hash = str(m.get("hash") or "")
        reasons = []
        if m.get("line_uid") and m.get("line_uid")!=l.get("line_uid"):
            reasons.append("Replika identifikatori o‘zgargan")
        if m.get("wav_fingerprint") and m["wav_fingerprint"] != file_fingerprint(wav_p):
            reasons.append("WAV o‘zgargan")
        if recorded_hash != expected_hash:
            reasons.append(f"hash mos emas ({recorded_hash} != {expected_hash})")
        if m.get("voice_id") and job.get("voice_id") and str(m["voice_id"]) != str(job["voice_id"]):
            reasons.append(f"ovoz o'zgargan ({m['voice_id']} -> {job['voice_id']})")
        if m.get("text") and job.get("text") and str(m["text"]).strip() != str(job["text"]).strip():
            reasons.append("matn yoki teg o'zgargan")

        if reasons:
            stale_lines.append({
                "id": lid,
                "speaker": spk,
                "reasons": reasons,
                "expected_hash": expected_hash,
                "recorded_hash": recorded_hash,
                "chars": len(str(job.get("text") or "")),
            })
        else:
            ok_lines.append(lid)

    return {
        "ok": len(stale_lines) == 0 and len(missing_lines) == 0,
        "total_lines": len(lines),
        "ok_count": len(ok_lines),
        "override_count": len(override_lines),
        "stale_count": len(stale_lines),
        "missing_count": len(missing_lines),
        "stale_lines": stale_lines,
        "missing_lines": missing_lines,
        "safe_options": [
            "Faqat eskirgan/yetishmagan qatorlarni qayta sintez qilish (voice_swap)",
            "Mavjud WAV bilan majburiy miks qilish (--allow-stale-audio, faqat qo'lda tasdiqlanganda)",
        ] if (stale_lines or missing_lines) else [],
    }


def plan_pipeline_run(
    work_dir: Path,
    mode: str = "mix_only",
    engine: str = "elevenlabs",
    job_builder=None,
    job_hasher=None,
    root_dir: Path | None = None,
    extra_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Studio va CLI uchun umumiy dry-run rejalashtiruvchi. Hech qachon fayl o'zgartirmaydi!"""
    if mode not in PLAN_MODES:
        raise ValueError(f"Noma'lum rejim: {mode}. Mavjudlari: {list(PLAN_MODES)}")

    mode_cfg = PLAN_MODES[mode]
    opts = extra_settings or {}
    state = load_pipeline_state(work_dir)
    is_legacy = state.get("status") == "unknown" or not state.get("stages")

    voc_p = work_dir / "01_separate" / "vocals.wav"
    bg_p = work_dir / "01_separate" / "no_vocals.wav"
    asr_p = work_dir / "02_asr" / "scribe.json"
    if not asr_p.exists():
        asr_p = work_dir / "02_asr/segments.json"
    sc_p = Path(opts.get("script",work_dir / "script.json"))
    v_p = Path(opts.get("voices",work_dir / "voices.json"))
    man_p = work_dir / "tts" / engine / "manifest.json"
    mix_p = work_dir / "mix" / engine / "fit.json"

    exists_map = {
        "separate": voc_p.exists() and bg_p.exists(),
        "asr": asr_p.exists(),
        "segment": sc_p.exists(),
        "translate": sc_p.exists(),
        "cast": v_p.exists(),
        "tts": man_p.exists(),
        "mix": mix_p.exists(),
        "qa": (work_dir / "qa_report.json").exists(),
    }

    stage_statuses: dict[str, dict[str, Any]] = {}
    for stg in STAGE_ORDER:
        rec = (state.get("stages") or {}).get(stg)
        if not exists_map[stg]:
            st_label = "missing"
        elif is_legacy or not rec:
            st_label = "unknown"
        elif rec.get("rule_version") != STAGE_RULE_VERSIONS.get(stg):
            st_label = "stale_rule_version"
        else:
            files = dict(script=sc_p, voices=v_p, manifest=man_p, fit_json=mix_p,
                         mix_wav=mix_p.with_name("mix.wav"), vocals=voc_p, background=bg_p,
                         asr=asr_p, reactions=work_dir/"reaction_edits.json")
            changes = {k:val for k,val in opts.get("settings",{}).get(stg,{}).items()
                       if rec.get("settings",{}).get(k) != val}
            st_label = "fresh"
            if rec.get("status") != "ok" or changes or rec.get("settings_hash") != sha256_json(rec.get("settings",{})):
                st_label = "stale_settings"
            for key, expected in {**rec.get("inputs",{}), **rec.get("outputs",{})}.items():
                actual = (override_fingerprint(work_dir,engine) if key == "overrides"
                          else file_fingerprint(files[key]) if key in files else None)
                if actual != expected:
                    st_label = "stale_artifact"
                    break
        stage_statuses[stg] = {
            "artifact_exists": exists_map[stg],
            "state": st_label,
            "recorded_version": rec.get("rule_version") if isinstance(rec, dict) else None,
            "current_version": STAGE_RULE_VERSIONS.get(stg),
        }

    # Manifest/TTS tahlili (dry-run, 0 API)
    tts_lines_to_regen = 0
    est_chars = 0
    manifest_check: dict[str, Any] | None = None
    if sc_p.exists() and v_p.exists() and job_builder and job_hasher:
        try:
            sc = json.loads(sc_p.read_text(encoding="utf-8"))
            vv = json.loads(v_p.read_text(encoding="utf-8"))
            manifest_check = verify_manifest_integrity(
                work_dir, sc, vv, engine, job_builder, job_hasher, root_dir or work_dir.parent.parent)
        except Exception as exc:
            raise ValueError(f"Hisoblash amalga oshmadi: {exc}") from exc

    warnings = []
    if is_legacy:
        warnings.append("Eski loyiha. Avvalgi bosqichlar versiyasi noma’lum.")
    regen = []
    if manifest_check and not manifest_check["ok"]:
        warnings.append("Eskirgan yoki yetishmagan WAV mavjud. Miksdan oldin tekshiring.")
        stage_statuses["tts"]["state"] = "stale_audio"
        if mode == "voice_swap":
            affected = {x["id"] for k in ("stale_lines","missing_lines") for x in manifest_check[k]}
            for i,line in enumerate(sc["lines"]):
                if str(line["id"]) in affected:
                    job = final_job(job_builder,engine,vv,sc["lines"],i)
                    cache = man_p.parent / "cache" / (job_hasher(job)+".wav")
                    invalid=any(r["id"]==str(line["id"]) and "WAV o‘zgargan" in r.get("reasons",[]) for r in manifest_check["stale_lines"])
                    regen.append({"id":str(line["id"]), "chars":len(job["text"]),
                                  "cached":cache.is_file() and cache.stat().st_size>44 and not invalid})
    will_run = {
        "mix_only":["mix","check"],
        "voice_swap":(["tts"] if regen else []) + ["mix","check"],
        "reanalyze_from_asr":["reanalyze","tts","mix","check"],
        "full_fresh":["separate","asr","script","tts","mix","check"],
    }[mode]
    pending = mode in ("reanalyze_from_asr","full_fresh") or (mode=="voice_swap" and not manifest_check)
    if pending:
        warnings.append("Yangi ssenariy va kasting tasdiqlangach TTS xarajati qayta hisoblanadi.")
    tts_lines_to_regen = None if pending else sum(not x["cached"] for x in regen)
    est_chars = None if pending else sum(x["chars"] for x in regen if not x["cached"])
    if mode=="mix_only" and (not manifest_check or not manifest_check.get("ok")):
        warnings.append("Audio tekshiruvi o‘tmadi. Miks bloklanadi.")
    if mode=="voice_swap" and not manifest_check:
        warnings.append("TTS uchun ssenariy yoki ovoz xaritasi yetishmaydi.")
    est_credits = 0 if est_chars == 0 else None
    will_reuse = [s for s in exists_map if exists_map[s] and s not in mode_cfg["allowed_stages"]]
    if mode=="voice_swap":
        will_reuse.append("cast")
    return {
        "affected_lines":regen,
        "mode": mode,
        "label_uz": mode_cfg["label_uz"],
        "description_uz": mode_cfg["description_uz"],
        "dry_run": True,
        "is_legacy_unknown": is_legacy,
        "offline_mode": is_offline_mode(),
        "allows_paid_api": mode_cfg["allows_paid_api"] and not is_offline_mode(),
        "stages": stage_statuses,
        "will_reuse": will_reuse,
        "will_run": will_run,
        "tts_lines_to_regen": tts_lines_to_regen,
        "estimated_chars": est_chars,
        "estimated_credits": est_credits,
        "manifest_check": manifest_check,
        "warnings": warnings,
    }


def activate_offline():
    """Block external Python network connections, also in child interpreters."""
    import sys
    import ipaddress
    os.environ.update(DUB_OFFLINE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    guard_dir = str(Path(__file__).resolve().parent / "offline")
    paths = os.environ.get("PYTHONPATH","").split(os.pathsep)
    if guard_dir not in paths:
        os.environ["PYTHONPATH"] = os.pathsep.join([guard_dir]+[p for p in paths if p])
    if getattr(sys,"_dub_offline",False):
        return
    def restrict(event, args):
        if event in ("socket.connect","socket.getaddrinfo","socket.sendto"):
            dest = args[0] if event=="socket.getaddrinfo" else args[1]
            if event != "socket.getaddrinfo":
                if not isinstance(dest, tuple):
                    return
                dest = dest[0]
            if dest in (None,"localhost","::1","127.0.0.1"):
                return
            try:
                if ipaddress.ip_address(dest).is_loopback:
                    return
            except ValueError:
                pass
            raise OfflineModeError("DUB_OFFLINE: tashqi tarmoq bloklangan")
    sys.addaudithook(restrict)
    sys._dub_offline = True
