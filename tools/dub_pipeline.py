"""CLI scene translation -> independent review -> cast-aware timing, before paid TTS."""
from pathlib import Path
import re
import pipeline_state as ps
from scene_editor import compute_scene_line_budgets, estimate_tts_duration_nnls, _is_protected_line
from uz_reviewer import review_batch
from voice_timing import factor, learn_profiles


def block(line, reason):
    line.update(needs_review=True, review_blocking=True)
    line["review_reason"] = " · ".join(filter(None, [line.get("review_reason"), reason]))


def review_and_fit(work, script, voices, primary, *, cap=1.25, profiles=None, reviewer=review_batch):
    import dub
    work = Path(work)
    lines = script["lines"]
    budgets = compute_scene_line_budgets(lines, max_total_speed=cap)
    groups, selectable = [], {}
    for i, line in enumerate(lines):
        k = str(line["id"])
        if _is_protected_line(line) or ps.override_path(work, "elevenlabs", line).exists():
            continue
        if line.get("review_blocking"):
            continue
        candidates = []
        for c in line.get("dub_options", []):
            if not c.get("valid"):
                continue
            if (c["uz"], c["tts_text"]) == (line["uz"], line["tts_text"]):
                c = dict(c, label=line.get("selected_candidate", c["label"]))
            candidates.append(c)
        if not candidates:
            block(line, "Tarjima variantlari yo‘q")
            continue
        if not any((c["uz"], c["tts_text"]) == (line["uz"], line["tts_text"]) for c in candidates):
            candidates.insert(0, dict(uz=line["uz"], tts_text=line["tts_text"], label="guarded",
                                      estimated_sec=line.get("estimated_sec_nnls"), fits_max_clean=True))
        selectable[k] = (line, candidates)
        groups.append(dict(id=k, src=line["src"], speaker=line["speaker"],
            context=dict(nearby=[(x["speaker"],x.get("src","")) for x in lines[max(0,i-2):i+3]],
                         register=line.get("address_style"), signal=line.get("scene_signal"),
                         available_s=budgets[k]["safe_window_s"]),
            candidates=[dict(uz=c["uz"], tts_text=c["tts_text"], est_s=c["estimated_sec"],
                             fit=c["fits_max_clean"]) for c in candidates]))
    if profiles is None:
        profiles = learn_profiles(work.parent, exclude_work=work)
    decisions = {}
    for start in range(0,len(groups),20):
        batch=groups[start:start+20]
        try:
            answers=reviewer(batch,primary,work/"05_review_cache")
        except Exception as exc:
            for row in batch:
                line=selectable[row["id"]][0]
                block(line,"Ikkinchi tekshiruv bajarilmadi ("+type(exc).__name__+")")
                decisions[row["id"]]={"status":"unavailable","error":str(exc)[:180]}
            continue
        for row in batch:
            k=row["id"]
            line,opts=selectable[k]
            answer=answers[k]
            line["uz_review"]=answer
            info=decisions[k]={"review":answer,"status":"needs_review"}
            if answer["reject"]:
                block(line,answer["reason"] or "Tarjima rad etildi")
                continue
            cfg=voices["elevenlabs"].get(line["speaker"]) or {}
            if not cfg.get("voice_id"):
                block(line,"Ovoz tanlanmagan")
                continue
            b=budgets[k]
            end=b["safe_end"]
            if line.get("scene_signal",{}).get("cut_after") or line["src"].rstrip().endswith(("-", "—","…")):
                end=min(end,line["end"]+.17)
            else:
                end=min(end,line["end"]+.35)
            if b.get("next_diff_protected_limit") is not None and not b["intentional_source_overlap"]:
                end=min(end,b["next_diff_protected_limit"])
            line["max_end"]=round(max(line["start"]+.05,end),3)
            scores=[]
            for opt in opts:
                trial=dict(line, uz=opt["uz"],tts_text=opt["tts_text"])
                job=dub.job_for("elevenlabs",voices,trial)
                speed=float(job.get("speed",1.0))
                tags=" ".join(re.findall(r"\[[^\]]+\]",job["text"]))
                ratio=factor(profiles,job["voice_id"],tags)
                sec=estimate_tts_duration_nnls(re.sub(r"\[[^\]]+\]","",job["text"]).strip(),
                    planned_tts_speed=speed, el_tags=tags,delivery_plan=line.get("delivery_plan"))*ratio
                window=line["max_end"]-line["start"]+b["pre_shift_avail_s"]
                limit=window*max(1,cap/max(1,speed))
                scores.append(dict(label=opt["label"],estimate=round(sec,3),factor=ratio,
                                   speed=speed,limit=round(limit,3),fit=sec<=limit and speed<=cap))
            info["timing"]=scores
            idx=answer["pick"]
            pick=opts[idx]
            chosen=scores[idx]
            line["voice_timing"]=chosen
            line.update(uz=pick["uz"],tts_text=pick["tts_text"],selected_candidate=pick["label"],
                        estimated_sec_nnls=chosen["estimate"],max_budget_s=chosen["limit"])
            if not chosen["fit"]:
                block(line,"Tanlangan variant ovoz vaqtiga sig‘maydi")
                continue
            info["status"]="accepted"
    summary={"primary":primary,"lines":decisions,"profiles":len(profiles),
             "blocked":[str(l["id"]) for l in lines if l.get("review_blocking")]}
    ps.atomic_write_json(work/"06_voice_timing.json",summary)
    return summary
