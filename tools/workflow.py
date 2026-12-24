"""Shared batch, reanalysis and casting decisions. No remote calls."""
import json
from collections import Counter
import pipeline_state as ps
from asr_dialogue import normalize_uz_display_and_tts, estimate_uz_duration_sec
from casting_policy import (
    assign_voices_scene_aware,
    evaluate_voice_age_fit,
    fuse_audio_and_vision_evidence,
    infer_speaker_age_evidence,
    resolve_final_scene_collisions,
)
from delivery_engine import analyze_dialogue_delivery, resolve_delivery_plan


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def enrich(line, u):
    line.update({k:u[k] for k in ('delivery_plan','orig_rel_db','timing_confidence','timing_source',
        'search_interval','review_reason','vad_candidates','asr_fixed_from','asr_reanchored_from','asr_expanded_from','needs_review',
        'simultaneous_crowd','crowd_group_size') if k in u})
    raw=u.get("asr_reanchored_from") or u.get("asr_expanded_from") or u.get("asr_fixed_from")
    if raw:
        line["asr_raw_interval"]=raw
    if not line.get("manual_translation"):
        line.update(normalize_uz_display_and_tts(line.get("uz",""),line.get("tts_text") or line.get("uz","")))
    line["estimated_sec"]=estimate_uz_duration_sec(line.get("tts_text",""),u.get("delivery","NATURAL"))
    line["length_review"]=line["estimated_sec"] > 1.2*max(.15,line.get("max_end",line["end"])-line["start"])
    return line


def apply_delivery(lines,voc):
    plans=analyze_dialogue_delivery(voc,lines)
    for line in lines:
        plan=plans.get(str(line["id"]))
        if not plan:
            continue
        line.update(delivery_plan=plan,orig_rel_db=plan["orig_rel_db"])
        if not line.get("manual_delivery_override"):
            emo=line.setdefault("emotion",{})
            line.setdefault("suggested_tags",emo.get("el_tags",""))
            emo["el_tags"]=resolve_delivery_plan(line)["el_tags"]


def resegment(work, old, utts, alternatives, engine):
    # Reuse existing IDs only for unambiguous same-speaker and same-text matches.
    import copy
    previous=copy.deepcopy(old["lines"])
    for prior_line in previous:
        if not prior_line.get("line_uid"):
            prior_line["legacy_seed_id"]=prior_line["id"]
    ps.ensure_line_uids(previous)
    prior={l["line_uid"]:l for l in previous}
    manual={uid for uid,l in prior.items() if ps.override_path(work,engine,l).exists()
            or l.get("manual_translation") or l.get("manual_delivery_override") or l.get("overrides") or l.get("locked")}
    lines=[dict(speaker=u["speaker"],src=u["text"],start=u["start"],end=u["end"],
                orig_start=u["start"],orig_end=u["end"]) for u in utts]
    ps.ensure_line_uids(lines)
    lineage=ps.match_segment_lineage(previous, lines, manual)
    counts=Counter(uid for m in lineage['mappings'] for uid in m['old_uids'])
    reused=set()
    next_id=max([int(l['id']) for l in previous if str(l['id']).isdigit()]+[0])+1
    for i,(l,u,m) in enumerate(zip(lines,utts,lineage["mappings"])):
        match=prior.get(m['old_uids'][0]) if m['relation']=='exact' else None
        if match and counts[match["line_uid"]]==1 and match.get("src","").strip()==l["src"].strip():
            uid=match["line_uid"]
            reused.add(uid)
            if uid in manual:
                l.clear()
                l.update(match)
                continue
            retained={**match,**l,"line_uid":uid}
            l.update(retained)
        else:
            l.update(id=str(next_id),uz="",tts_text="",needs_review=True,
                     review_reason="Tarjima va vaqtni tekshiring",emotion={"el_tags":"[casual]"})
            next_id+=1
        nxt=utts[i+1]["start"] if i+1<len(utts) else l['end']+1
        l["max_end"]=max(l["end"],nxt-.06)
        enrich(l,u)
    apply_delivery([x for x in lines if x["line_uid"] not in manual],work/"01_separate/vocals.wav")
    for uid in sorted(manual-reused):
        lineage["conflicts"].append(dict(type="manual_requires_review",old_uids=[uid]))
    return {**old,"lines":lines,"crowd_review":alternatives,"lineage":lineage}


def cast(script,voices,report, *, assign=False,av_data=None,resolve_batch_collisions=False,available_voice_ids=None):
    import auto_cast as ac
    cfg=voices.setdefault("elevenlabs",{})
    info=report.get("casting",{}).get("speakers",{})
    groups={}
    for l in script["lines"]:
        groups.setdefault(l["speaker"],[]).append(l)
    names=Counter(x.get("character_name","").casefold() for x in info.values() if x.get("character_name"))
    bank=ac.load_voice_bank()
    spk_names_meta=(script.get("meta") or {}).get("speaker_names") or {}
    chars_meta=script.get("characters") or {}
    meta=[]
    for spk,rows in groups.items():
        cur=cfg.get(spk,{}) if isinstance(cfg.get(spk),dict) else {}
        c=info.get(spk,{})
        ch_m=chars_meta.get(spk,{}) if isinstance(chars_meta.get(spk),dict) else {}
        arch=c.get("archetype") or cur.get("archetype") or ch_m.get("archetype") or "male_mid"
        visual=c.get("cast_source")=="gemini_vision"
        ac_gender=c.get("acoustic_gender") or (c.get("gender") if not visual else "unknown")
        vis_gender=c.get("gender") if visual else None
        fused=fuse_audio_and_vision_evidence(
            ac_gender,float(c.get("f0_med_hz") or 0),float(c.get("voiced_sec") or 0),
            vis_gender,c.get("visual_confidence"),c.get("vision_context"))
        char_name=str(c.get("character_name") or spk_names_meta.get(spk) or ch_m.get("name") or "").strip()
        name=char_name.casefold()
        av_rows=(av_data or {}).get("rows",{})
        evidence=[av_rows[str(l["id"])] for l in rows if str(l["id"]) in av_rows]
        conflict_set={q["reason"] for x in evidence for q in x.get("links",[]) if q.get("reason")}
        asd_disagree_lines=[str(x.get("id","")) for x in evidence if "ASD_DISAGREE" in (x.get("flags") or [])]
        if asd_disagree_lines:
            conflict_set.add("ASD_DISAGREE")
        conflicts=sorted(conflict_set)
        if not av_rows:
            av_status="verified" if c.get("active_speaker_verified") else "av_not_run"
        elif conflicts:
            av_status="conflict"
        elif len(evidence)==len(rows) and all(x.get("active") for x in evidence):
            av_status="verified"
        else:
            av_status="unverified"
        unverified=av_status!="verified"
        spk_gender=str(c.get("gender") or ch_m.get("gender") or ac.archetype_gender(arch))
        age_ev=infer_speaker_age_evidence(
            rows,
            character_name=char_name,
            role_hint=str(c.get("visual_role_hint") or ""),
            vision_age_band=str(c.get("visual_age_band") or ""),
            vision_reason=str(c.get("visual_reason") or ""),
            vision_confidence=str(c.get("visual_confidence") or ""),
            cast_source=str(c.get("cast_source") or ""),
            av_status=av_status,
            f0_med_hz=float(c.get("f0_med_hz") or ch_m.get("f0_med_hz") or 0),
            f0_p25_hz=float(c.get("f0_p25_hz") or ch_m.get("f0_p25_hz") or 0),
            voiced_sec=float(c.get("voiced_sec") or 0),
            gender=spk_gender,
        )
        want_age=age_ev["age_band"]
        has_line_override=any(bool(((r.get("overrides") or {}).get("elevenlabs") or {}).get("voice_id")) for r in rows)
        locked=bool(cur.get("locked") or cur.get("confirmed") or cur.get("manual")
                    or spk.startswith("bank_") or str(cur.get("voice_name") or "").startswith("Tmp_")
                    or has_line_override)
        # Bir xil jins ichida kuchli yosh/rol dalili F0 xatosini tuzatadi (qulflangan tanlovga tegmaydi!)
        if not locked and not fused.get("conflict") and not age_ev["conflict"] and age_ev["evidence_level"] in ("high","medium"):
            if spk_gender=="female" and want_age in ("mature_adult","adult") and arch=="female_young":
                arch="female_mid"
            elif spk_gender=="male" and want_age=="mature_adult" and arch=="male_young":
                arch="male_mid"
        uncertain=(fused["needs_review"] or not c or bool(c.get("outlier_line_ids"))
                   or (unverified and (len(rows)<=2 or (names[name]>1 and c.get("voiced_sec",0)<3))))
        uncertain=uncertain or bool(conflicts) or bool(age_ev["conflict"])
        # Jins dalillari zid bo'lsa avtomatik boshqa jinsga o'tkazmaymiz (`arch` saqlanadi, reviewga chiqariladi)
        meta.append(dict(speaker_id=spk,character_id=cur.get("character_id") or spk,
            explicit_character_id=str(cur.get("character_id") or "").strip(),
            locked=locked,confirmed=bool(cur.get("confirmed")),manual=bool(cur.get("manual")),
            voice_id=cur.get("voice_id"),voice_name=cur.get("voice_name"),archetype=arch,
            age_band=want_age,age_evidence=age_ev,av_status=av_status,
            is_crowd=c.get("is_crowd",False),total_dur=sum(max(0,x["end"]-x["start"]) for x in rows),
            is_lead=c.get("is_lead",False),evidence=fused,gender_conflict=bool(fused.get("conflict")),
            acoustic_gender=str(ac_gender or ""),vision_gender=str(vis_gender or ""),
            acoustic_archetype=str(c.get("acoustic_archetype") or ""),
            vision_archetype=str(c.get("archetype") or ""),
            character_name=char_name,
            line_ids=[str(x["id"]) for x in rows],
            needs_review=(uncertain or bool(fused.get("conflict"))) and not locked,
            first_time=rows[0]["start"],active_speaker_verified=not unverified,
            av_conflicts=conflicts,asd_disagree_line_ids=asd_disagree_lines))
    assigned=assign_voices_scene_aware(meta,script["lines"],bank,ac.iter_archetype_voices,ac.archetype_gender)
    pending={}
    for item in meta:
        spk=item["speaker_id"]
        choice=assigned[spk]
        cur=cfg.get(spk,{}) if isinstance(cfg.get(spk),dict) else {}
        cur_vid=str(cur.get("voice_id") or "").strip()
        cur_vname=str(cur.get("voice_name") or "").strip()
        cur_arch=str(cur.get("archetype") or item["archetype"] or "")
        cur_is_retired=bool(cur_vid and ac.is_retired_voice(cur_vid,cur_vname,bank_cfg=bank))
        cur_age_band=ac.get_voice_age_band(cur_vid,cur_vname,cur_arch,bank_cfg=bank) if cur_vid else "unknown"
        pre_age_fit=evaluate_voice_age_fit(
            item["age_band"],cur_age_band,want_arch=item["archetype"],cand_arch=cur_arch,
            voice_id=cur_vid,voice_name=cur_vname,locked=item["locked"],av_status=item["av_status"],
            age_evidence=item["age_evidence"],bank_cfg=bank,
        ) if cur_vid else {}
        cur_is_incompatible=bool(cur_vid and pre_age_fit.get("compatible") is False)
        choice_age_fit=choice.get("age_fit") or {}
        choice_compat=bool(choice.get("voice_id") and choice_age_fit.get("compatible",True))
        review=item["needs_review"] or cur_is_retired or cur_is_incompatible or (not item["locked"] and
                (choice.get("scene_collision") or not choice.get("voice_id") or choice.get("fallback_used")
                 or bool(choice_age_fit.get("needs_review"))))
        choice_avail=(available_voice_ids is None or choice.get("voice_id") in available_voice_ids)
        replaced_incompat=False
        if (assign and not item["locked"] and not item["gender_conflict"]
                and choice_compat and not ac.is_retired_voice(choice.get("voice_id",""),choice.get("voice_name",""),bank_cfg=bank)
                and choice_avail and (not review or not cur.get("voice_id") or cur_is_retired or cur_is_incompatible)):
            cur=cfg.setdefault(spk,{})
            cur.update({key:choice[key] for key in ("voice_id","voice_name","archetype","character_id")})
            replaced_incompat=cur_is_incompatible
        unresolved_incompat=bool(assign and not item["locked"] and cur_is_incompatible and not replaced_incompat)
        pending[spk]=(item,choice,bool(review or unresolved_incompat),unresolved_incompat)

    audit=resolve_final_scene_collisions(
        meta,cfg,script["lines"],bank,ac.iter_archetype_voices,ac.archetype_gender,
        available_voice_ids=available_voice_ids,
        apply_changes=bool(assign and resolve_batch_collisions),
        blocked_speculative_merges=(report.get("casting_guard") or {}).get("blocked_speculative_merges"),
    )
    report["scene_collision_audit"]=audit

    resolved_by_spk={r["speaker"]:r for r in audit.get("resolved",[])}
    unresolved_by_spk={}
    for u in audit.get("unresolved",[]):
        unresolved_by_spk.setdefault(u["speaker_a"],[]).append(u)
        unresolved_by_spk.setdefault(u["speaker_b"],[]).append(u)
    gc_by_spk={g["speaker"]:g for g in audit.get("gender_conflicts",[])}

    result={}
    for spk,(item,choice,review,unresolved_incompat) in pending.items():
        cur=cfg.get(spk,{}) if isinstance(cfg.get(spk),dict) else {}
        cur_vid=str(cur.get("voice_id") or "").strip()
        cur_vname=str(cur.get("voice_name") or "").strip()
        cur_arch=str(cur.get("archetype") or item["archetype"] or "")
        cur_age_band=ac.get_voice_age_band(cur_vid,cur_vname,cur_arch,bank_cfg=bank) if cur_vid else "unknown"
        cur_age_fit=evaluate_voice_age_fit(
            item["age_band"],cur_age_band,want_arch=item["archetype"],cand_arch=cur_arch,
            voice_id=cur_vid,voice_name=cur_vname,locked=item["locked"],av_status=item["av_status"],
            age_evidence=item["age_evidence"],bank_cfg=bank,
        ) if cur_vid else (choice.get("age_fit") or {})
        retired_flag=bool(cur_vid and ac.is_retired_voice(cur_vid,cur_vname,bank_cfg=bank))
        retired_hint=ac.retired_voice_reassignment_hint(cur_vid,cur_vname,bank_cfg=bank) if retired_flag else None
        locked_warning=str(cur_age_fit.get("warning") or "") if item["locked"] and cur_age_fit.get("status") in ("locked_age_mismatch_warning","retired_voice") else ""
        unres=unresolved_by_spk.get(spk,[])
        gc_info=gc_by_spk.get(spk)
        age_fit_review=bool(cur_age_fit.get("status") in ("retired_voice","age_mismatch_blocked","adult_backup_for_mature","youthful_backup_review","no_compatible_voice"))
        final_review=bool(review or retired_flag or (age_fit_review and not item["locked"]) or (unres and not item["locked"]) or (gc_info and not item["locked"]))
        reasons=[]
        if retired_hint:
            reasons.append(retired_hint["message"])
        if locked_warning and not retired_hint:
            reasons.append(locked_warning)
        if final_review:
            if "ASD_DISAGREE" in item["av_conflicts"]:
                lids=", ".join(f"#{i}" for i in item["asd_disagree_line_ids"][:6])
                reasons.append(f"LR-ASD va LASER bahosi zid (ASD_DISAGREE: {lids})" if lids else "LR-ASD va LASER bahosi zid (ASD_DISAGREE)")
            other_av=[x for x in item["av_conflicts"] if x!="ASD_DISAGREE"]
            if other_av:
                reasons.append("Yuz va ovoz bog‘lanishini tekshiring")
            if item["av_status"]=="av_not_run":
                reasons.append("AV_NOT_RUN — kadrda faol gapiruvchi tekshirilmagan")
            elif not item["active_speaker_verified"]:
                reasons.append("Kadrda aynan kim gapirayotgani tasdiqlanmagan")
            if item["age_evidence"]["age_band"]=="unknown":
                reasons.append("Yosh noma'lum (UNKNOWN_AGE) — qo'lda tekshiring")
            elif item["age_evidence"]["conflict"]:
                reasons.append(f"Yosh dalillari zid: {item['age_evidence']['reason']}")
            if cur_age_fit.get("warning") and cur_age_fit.get("warning") not in reasons:
                reasons.append(cur_age_fit["warning"])
            if item["evidence"]["needs_review"]:
                reasons.append(item["evidence"]["reason"])
            if gc_info:
                lids=", ".join(f"#{i}" for i in gc_info["line_ids"][:8])
                rec_g=gc_info.get("recommended_gender") or ""
                rec_opts=gc_info.get("recommended_options") or []
                opt_txt=", ".join(o["voice_name"] for o in rec_opts[:2])
                if lids:
                    reasons.append(f"Qatorlar: {lids}")
                if opt_txt:
                    reasons.append(f"Mos variant ({rec_g}): {opt_txt}")
            if unres:
                partners=", ".join(sorted({u["speaker_b"] if u["speaker_a"]==spk else u["speaker_a"] for u in unres}))
                reasons.append(f"Bir sahnada ovoz to'qnashuvi qoldi ({partners})")
            elif choice.get("scene_collision") and spk not in resolved_by_spk:
                reasons.append("Bir sahnada ovoz takrorlanishi mumkin")
            if (choice.get("fallback_used") or not choice.get("voice_id") or unresolved_incompat) and not gc_info and not cur_age_fit.get("warning"):
                reasons.append("Mos ovoz yetishmaydi")
        entry={**item,"needs_review":final_review,"suggestion":choice,
               "age_fit":cur_age_fit,"retired_voice":retired_flag,
               "locked_warning":locked_warning,
               "review_reason":". ".join(reasons) or item["evidence"]["reason"],
               "voice_id":cur_vid,"voice_name":cur_vname,
               "current":cur_vname,"current_id":cur_vid}
        if unresolved_incompat:
            entry["unresolved_age_mismatch"]=True
        if retired_hint:
            entry["retired_reassignment"]=retired_hint
        if spk in resolved_by_spk:
            entry["collision_resolved"]=resolved_by_spk[spk]
        if unres:
            entry["unresolved_collisions"]=unres
        if gc_info:
            entry["candidate_options"]=gc_info["candidate_options"]
            entry["recommended_gender"]=gc_info["recommended_gender"]
            entry["review_status"]=gc_info["review_status"]
        result[spk]=entry
    report["scene_review"]=result
    return result

