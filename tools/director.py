"""Read-only cast evidence and real WAV checks. Writes reports, never invokes TTS."""
import argparse, json, sys
from pathlib import Path
from collections import Counter
import pipeline_state as ps
from voice_direction import PROFILE,read,measure,directed,compare,VERSION
from delivery_engine import analyze_dialogue_delivery,_extract_tags
import active_cast as av

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
HARD={'SILENT','CLIPPED','BROKEN_WAV','OVERRUN'}
LISTEN={'SHOUT_RISK','WHISPER_RISK','WHISPER_LOST','CALL_TOO_QUIET','EXPRESSION_CHECK','DISTANT_SOFT',
        'BREATH_ONLY_REPLY','NO_VOCAL_CONTENT'}
CAST={'SAME_FACE_CHECK','SAME_FACE_VOICE','POSSIBLE_FACE_CONFLICT','FACE_CONFLICT','VOICE_CONFLICT','SAME_VOICE_CHECK','ASD_DISAGREE'}
LABELS={
 'SHOUT_RISK':'Baqiriqni tekshiring','WHISPER_RISK':'Ortiqcha pichirlash ehtimoli',
 'WHISPER_LOST':'Pichirlash yo‘qolgan bo‘lishi mumkin','CALL_TOO_QUIET':'Chaqiriq juda past',
 'EXPRESSION_CHECK':'Hissiyot yoki pauza kuchli','DISTANT_SOFT':'Uzoq gapda yumshoq teg',
 'SILENT':'Nutq topilmadi','CLIPPED':'Ovoz cho‘qqisi kesilgan','OVERRUN':'Vaqtga sig‘masligi mumkin',
 'BREATH_ONLY_REPLY':'Qisqa javob faqat nafas (hhh) chiqqan — matn/tegni tekshiring',
 'NO_VOCAL_CONTENT':'Audioda unli/vokal nutq topilmadi — relizdan oldin tekshiring',
 'BROKEN_WAV':'Audio faylni o‘qib bo‘lmadi','SOURCE_UNCERTAIN':'Asl gap uchun dalil kam',
 'SAME_FACE_CHECK':'Bir yuz boshqa rollarga tushgan bo‘lishi mumkin',
 'SAME_FACE_VOICE':'Yuz va ovoz o‘xshash, rollar boshqa',
 'POSSIBLE_FACE_CONFLICT':'Bir rolga ikki yuz tushgan bo‘lishi mumkin',
 'FACE_CONFLICT':'Gapiruvchi yuzlari farqli','VOICE_CONFLICT':'Asl ovozlar farqli',
 'SAME_VOICE_CHECK':'Turli rollarda asl ovoz o‘xshash','WEAK_CANDIDATE':'Yuz taxminiy',
 'ASD_DISAGREE':'LR-ASD va LASER qarori zid — kadrni tekshiring',
 'NO_VISUAL_CONFIRMATION':'Gapiruvchi kadrda tasdiqlanmadi',
 'VOICE_ONLY':'Faqat ovoz bo‘yicha tekshiruv','AV_NOT_RUN':'Video tahlili yo‘q yoki eskirgan',
 'STALE':'Yozuv sozlamalari mos emas','MISSING':'WAV mavjud emas',
 'MANUAL':'Qo‘lda biriktirilgan yozuv','CHECK_TIMING':'Vaqtni tekshiring'}


def wav(work,line,entry):
    ov=ps.override_path(work,'elevenlabs',line)
    if ov.is_file():return ov,True
    return ps.wav_path(work,'elevenlabs',entry.get('wav',''),ROOT),False


def bind(work,script,voices,video,manifest):
    files={k:ps.file_fingerprint(p) for k,p in
           [('video',video),('vocals',work/'01_separate/vocals.wav'),('profile',PROFILE),
            ('av',work/'av_review.json')]}
    return ps.sha256_json([VERSION,av.VERSION,script,voices,manifest,files,
                           ps.override_fingerprint(work,'elevenlabs')])


def av_for(work,lines,video):
    report=read(work/'av_review.json')
    if (report.get('version')!=av.VERSION or report.get('source')!=av.signature(lines)
            or report.get('vocals')!=ps.file_fingerprint(work/'01_separate/vocals.wav')
            or report.get('video')!=ps.file_fingerprint(video)):
        return {}
    return report


def analyze(work,video=None,script_path=None,voices_path=None):
    import dub
    work=Path(work)
    video=video or work/'source.mp4'
    script=read(script_path or work/'script.json')
    lines=script['lines']
    voices=read(voices_path or work/'voices.json')
    cfg=voices.get('elevenlabs',{})
    manifest=read(work/'tts/elevenlabs/manifest.json')
    profiles=read(PROFILE).get('profiles',{})
    av_data=av_for(work,lines,video)
    signature=bind(work,script,voices,video,manifest)
    src=analyze_dialogue_delivery(work/'01_separate/vocals.wav',lines)
    rows=[]
    retry=[]
    for i,line in enumerate(lines):
        k=str(line['id'])
        entry=manifest.get(k,{})
        voice=cfg.get(line['speaker'],{})
        overrides=(line.get('overrides') or {}).get('elevenlabs',{})
        vid=overrides.get('voice_id',voice.get('voice_id'))
        profile=profiles.get(vid,{})
        path,manual=wav(work,line,entry)
        evidence=av_data.get('rows',{}).get(k,{})
        flags=list(evidence.get('flags',['AV_NOT_RUN']))
        if av_data.get('mode')=='audio':
            flags=['VOICE_ONLY' if x=='NO_VISUAL_CONFIRMATION' else x for x in flags]
        protected=bool(manual or line.get('locked') or overrides or line.get('manual_delivery_override')
                       or line.get('manual_translation') or voice.get('locked'))
        if manual:flags.append('MANUAL')
        if line.get('timing_confidence')=='low' or line['end']-line['start']<.16:
            flags.append('CHECK_TIMING')
        features={}
        locked=protected or voice.get('confirmed')
        source=src[k]
        proposal=directed(dict(line,delivery_plan=source),voice,dict(cfg,use_voice_profiles=True),profile)
        expected=None
        if path.is_file():
            try:expected=dub.job_hash(ps.final_job(dub.job_for,'elevenlabs',voices,lines,i))
            except (KeyError,ValueError,TypeError):pass
            stale=not manual and (not expected or expected!=entry.get('hash') or
                (entry.get('wav_fingerprint') and entry['wav_fingerprint']!=ps.file_fingerprint(path)) or
                (entry.get('line_uid') and entry['line_uid']!=line.get('line_uid')))
            if stale:flags.append('STALE')
            try:
                features=measure(path)
                # Only compare a take with its actual voice profile when known.
                actual_profile=profiles.get(entry.get('voice_id'),{}) if not manual else {}
                flags+=compare(line,source,features,actual_profile,
                    set(_extract_tags(entry.get('text',''))) if not manual else set())
            except (ValueError,RuntimeError,OSError):flags.append('BROKEN_WAV')
        else:
            flags.append('MISSING')
        issues=set(flags)
        action='none'
        if issues&CAST:action='cast'
        elif 'CHECK_TIMING' in issues:action='timing'
        elif 'MISSING' in issues:action='missing'
        elif 'STALE' in issues:action='stale'
        elif issues&HARD:action='technical'
        elif issues&LISTEN:action='listen'
        elif 'SOURCE_UNCERTAIN' in issues:action='check'
        # A style or identity suspicion alone never spends credits.
        if not protected and action=='technical' and not (issues&{'SOURCE_UNCERTAIN','OVERRUN'}):
            retry.append(k)
        rows.append(dict(id=k,speaker=line['speaker'],start=line['start'],end=line['end'],
              text=line.get('uz') or line.get('src',''),flags=flags,reasons=[LABELS[x] for x in flags],
              active=evidence.get('active',False),possible=evidence.get('possible',False),
              audio=evidence.get('has_audio',False),candidates=evidence.get('candidates',[])[:3],
              links=sorted(evidence.get('links',[]),key=lambda l:abs(av_data['rows'][l['id']]['start']-line['start']))[:8],
              action=action,protected=bool(locked),voice=profile.get('name',voice.get('voice_name','')),
              calibration=profile.get('calibration','unknown'),original=source['delivery_style'],
              source_db=source['orig_rel_db'],proposed=proposal['el_tags'],stability=proposal['stability'],
              profile_changed='voice_profile' in proposal['adjustments'],take=features,
              fingerprint=ps.file_fingerprint(path),recorded_tags=_extract_tags(entry.get('text',''))))
    summary=dict(lines=len(rows),wav=sum(bool(r['take']) for r in rows),av=av_data.get('mode','missing'),
                 asd_mode=av_data.get('asd_mode','none'),cascade=av_data.get('cascade',{}),
                 active=sum(r['active'] for r in rows),possible=sum(r['possible'] and not r['active'] for r in rows),
                 audio=sum(r['audio'] for r in rows),actions=dict(Counter(r['action'] for r in rows)),
                 by_flag=dict(Counter(x for r in rows for x in r['flags'])))
    result=dict(signature=signature,summary=summary,rows=rows,retry_candidates=retry,
                paid_requests=0,automatic_retry=False)
    ps.atomic_write_json(work/'director_review.json',result)
    return result


def current(work,video,script,voices):
    data=read(work/'director_review.json')
    if not data:return {}
    man=read(work/'tts/elevenlabs/manifest.json')
    if bind(work,script,voices,video,man)!=data.get('signature'):return {}
    lines={str(r['id']):r for r in script['lines']}
    for r in data['rows']:
        k=r['id']
        if k not in lines or r['fingerprint']!=ps.file_fingerprint(wav(work,lines[k],man.get(k,{}))[0]):return {}
    return data


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('work',type=Path)
    ap.add_argument('--video',type=Path)
    ap.add_argument('--mode',choices=('live','audio','reuse'),default='reuse')
    ap.add_argument('--asd',choices=('cascade','lr','laser'),default='cascade')
    args=ap.parse_args()
    ps.activate_offline()
    video=args.video or args.work/'source.mp4'
    if args.mode!='reuse':
        lines=read(args.work/'script.json')['lines']
        av.analyze(video,args.work,lines,args.mode,args.work/'av_review.json',asd_mode=args.asd)
    print(json.dumps(analyze(args.work,video)['summary'],ensure_ascii=False))

