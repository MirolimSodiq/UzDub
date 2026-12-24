"""Local UzBank calibration from dry WAVs. Speech generation is deliberately absent."""
from collections import defaultdict,Counter
from pathlib import Path
import json,re
import numpy as np
import soundfile as sf
from delivery_engine import (
    LOUD_TAGS,
    _extract_tags,
    detect_missing_vocal_content,
    extract_segment_acoustic_features as features,
)
import pipeline_state as ps

ROOT=Path(__file__).resolve().parents[1]
PROFILE=ROOT/'voice_profiles.json'
VERSION='voice-2.2.1'
INTENSE={'dramatic','panicked','surprised','excited','angry','urgent','shouting','screaming'}
SOFT={'whispering','whispers','softly','whisper'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}


def measure(path):
    x,s=sf.read(path,dtype='float32',always_2d=True)
    if not len(x) or not np.isfinite(x).all():raise ValueError('WAV bo‘sh yoki buzilgan')
    x=x.mean(axis=1)
    f=features(x,s)
    size=max(1,int(.01*s))
    volume=np.max(np.abs(np.pad(x,(0,(-len(x))%size)).reshape(-1,size)),axis=1)
    hits=np.flatnonzero(volume>max(.0005,volume.max()*.016))
    f['spoken_sec']=round((int(hits[-1]-hits[0])+1)*.01,3) if hits.size else 0
    f['pause_sec']=round(float(np.diff(hits).max()-1)*.01,3) if hits.size>1 else 0
    f['clipped']=bool(np.mean(abs(x)>.999)>.002)
    vc=detect_missing_vocal_content(x,s)
    f['voiced_sec']=vc.get('metrics',{}).get('voiced_sec',0.0)
    f['spectral_flatness']=vc.get('metrics',{}).get('spectral_flatness',0.0)
    f['aspiration_ratio']=vc.get('metrics',{}).get('aspiration_ratio',0.0)
    if not vc['ok'] and vc.get('code') in ('BREATH_ONLY_REPLY','NO_VOCAL_CONTENT'):
        f['vocal_code']=vc['code']
    return f


def train(audit,work_dirs):
    import auto_cast
    names={name:vid for arch,cfg in auto_cast.load_voice_bank()['archetypes'].items()
           for vid,name in auto_cast.iter_archetype_voices(arch,cfg)}
    data=defaultdict(list)
    seen=set()
    for w in work_dirs:
        base=w/'tts/elevenlabs'
        for m in read(base/'manifest.json').values():
            vid=m.get('voice_id')
            if not vid or vid not in names.values():continue
            p=base/'cache'/Path(m['wav']).name
            if not p.is_file():continue
            key=(vid,ps.file_fingerprint(p))
            if key in seen:continue
            seen.add(key)
            f=measure(p)
            if f['evidence_quality']=='low' or not f['spoken_sec']:continue
            t=set(_extract_tags(m.get('text','')))
            data[vid].append((f,'strong' if INTENSE&t else 'soft' if SOFT&t else 'ordinary'))
    result={}
    for sample in audit['samples']:
        name=sample.get('voice_name')
        vid=names.get(name)
        if not vid or vid!=sample.get('voice_id') or not sample.get('exists'):continue
        items=data[vid]
        normal=[f for f,g in items if g=='ordinary']
        strong=[f for f,g in items if g=='strong']
        def median(items,field):
            vals=[x[field] for x in items if x[field]!=0]
            return round(float(np.median(vals)),3) if vals else None
        trusted=len(normal)>=4
        base=median(normal,'active_rms_db') if trusted else None
        delta=round(median(strong,'active_rms_db')-base,2) if base and len(strong)>=3 and median(strong,'active_rms_db') is not None else None
        # No tag is inferred solely from the tone of the training file.
        variable=sample.get('timbre_stability')=='variable' or sample.get('suspect_spots_count',0)>=10
        result[vid]=dict(name=name,source=sample.get('source_type'),counts=dict(Counter(g for f,g in items)),
            source_pitch=sample.get('f0_med_hz'),sample_variable=variable,
            normal_db=base,normal_f0=median(normal,'f0_med') if trusted else None,
            strong_delta_db=delta,normal_breath=median(normal,'breathiness') if trusted else None,
            normal_voiced=median(normal,'voiced_ratio') if trusted else None,
            cautious=bool((delta is not None and delta>4) or variable),
            calibration='observed' if trusted else 'sample_only')
    return dict(version=VERSION,profiles=result,usable_takes=sum(len(v) for v in data.values()))


def profile_plan(plan,line,profile):
    """Apply only to opt-in jobs with original evidence. Manual delivery is authoritative."""
    if (not profile or plan.get('manual_override') or line.get('manual_delivery_override')
            or line.get('locked') or line.get('manual_translation') or (line.get('overrides') or {}).get('elevenlabs')):
        return plan
    evidence=line.get('delivery_plan') or {}
    style=evidence.get('delivery_style')
    rel=evidence.get('orig_rel_db')
    if style not in ('normal','calm','projecting') or rel is None or evidence.get('evidence_quality')=='low':
        return plan
    tags=_extract_tags(plan['el_tags'])
    strong=set(tags)&INTENSE
    if not strong or float(rel)>4.5:return plan
    adjusted=list(tags)
    if profile.get('cautious') and style in ('normal','calm'):
        soften={'shouting':'serious','screaming':'serious','angry':'annoyed','dramatic':'serious',
                'panicked':'concerned','surprised':'curious' if line.get('src','').endswith('?') else 'conversational'}
        adjusted=[soften.get(t,t) for t in tags]
        if len(adjusted)>1 and not any(t in ('sarcastic','threatening') for t in adjusted):
            adjusted=adjusted[:1]
    delta=profile.get('strong_delta_db')
    increment=.04 if profile.get('cautious') else .02 if delta is not None and delta>2 else 0
    if not increment:return plan
    out=dict(plan,el_tags=' '.join('['+t+']' for t in dict.fromkeys(adjusted)),
             stability=round(min(1.,float(plan['stability'])+increment),2),
             adjustments=[*plan.get('adjustments',[]),'voice_profile'])
    if not (set(adjusted)&LOUD_TAGS):
        out.update(shout_boost=False,delivery_style=style)
    return out


def directed(line,voice,settings,profile=None):
    from delivery_engine import resolve_delivery_plan
    initial=resolve_delivery_plan(line,base_stability=float(voice.get('stability',.48)))
    if voice.get('locked') or not settings.get('use_voice_profiles'):return initial
    if profile is None:
        profile=read(PROFILE).get('profiles',{}).get(voice.get('voice_id'))
    return profile_plan(initial,line,profile)


def compare(line,source,take,profile,tags):
    flags=[]
    dur=float(line['end'])-line['start']
    available=float(line.get('max_end') or line['end'])-line['start']
    if not take['spoken_sec'] or take['active_rms_db']<-62:return ['SILENT']
    if take['clipped']:flags.append('CLIPPED')
    if available>0 and take['spoken_sec']>available*1.15+.045:flags.append('OVERRUN')
    vcode=take.get('vocal_code')
    src_style=(source or {}).get('delivery_style','normal')
    if vcode=='NO_VOCAL_CONTENT':
        flags.append('NO_VOCAL_CONTENT')
    elif vcode=='BREATH_ONLY_REPLY' and src_style!='whisper':
        flags.append('BREATH_ONLY_REPLY')
    if dur<.18 or not source or source.get('evidence_quality')=='low':
        return flags+['SOURCE_UNCERTAIN']
    style=source['delivery_style']
    delta=source.get('orig_rel_db',0)
    pitch=profile.get('normal_f0')
    baseline=profile.get('normal_db')
    strong=bool(tags&LOUD_TAGS)
    breath=take['breathiness']>=max(.34,(profile.get('normal_breath') or .14)+.17) and take['voiced_ratio']<.36
    quiet=baseline is not None and take['active_rms_db']<baseline-7
    loud=baseline is not None and take['active_rms_db']>baseline+5
    raised=pitch and take['f0_med']>pitch*1.48 and take['voiced_ratio']>.42
    if style not in ('whisper','shouting') and delta<5 and (strong or (loud and raised)):
        flags.append('SHOUT_RISK')
    if style not in ('whisper','calm') and (breath or (quiet and tags&SOFT)):
        flags.append('WHISPER_RISK')
    if style=='whisper' and take['voiced_ratio']>.72 and take['breathiness']<.18:
        flags.append('WHISPER_LOST')
    if style=='shouting' and quiet:flags.append('CALL_TOO_QUIET')
    if style in ('normal','calm') and profile.get('cautious') and tags&INTENSE and delta<3:
        if (take['pause_sec']>.28 or raised or
              (profile['calibration']=='sample_only' and profile.get('source_pitch')
               and take['f0_med']>1.4*profile['source_pitch'])):
            flags.append('EXPRESSION_CHECK')
    if line.get('fx') in ('cinema_far','open_air') and (tags&SOFT) and style!='whisper':
        flags.append('DISTANT_SOFT')
    return flags


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--samples',required=True,type=Path)
    parser.add_argument('--history',required=True,type=Path)
    parser.add_argument('--out',default=PROFILE,type=Path)
    args=parser.parse_args()
    ps.activate_offline()
    output=train(read(args.samples),sorted(x for x in args.history.iterdir() if x.is_dir()))
    ps.atomic_write_json(args.out,output)
    print('profiles',len(output['profiles']),'takes',output['usable_takes'])

