"""Local active speaker inference (2-stage LR-ASD + LASER cascade). No global face database."""
from pathlib import Path
import json, subprocess, sys, tempfile, hashlib
import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.fft import dct
from scipy.signal import resample_poly
from math import gcd
import pipeline_state as ps
import laser_runner

ROOT=Path(__file__).resolve().parents[1]
WEIGHTS=ROOT/'models'
VERSION='av-2.3.0'

# 2-bosqichli kaskad chegaralari (4 ta real film benchmarki asosida umumiy qoidalar):
# - Chegaraviy LR-ASD [-1.0, 2.0] oralig'i
# - Ko'p yuzli sahnalarda eng yuqori 2 nomzod (agar kamida 1 yuz >= -2.0 bo'lsa)
# - Qisqa replikalar (<= 1.2 s) va lr >= -1.2
CASCADE_LR_LO = -1.0
CASCADE_LR_HI = 2.0
CASCADE_SHORT_SEC = 1.2
CASCADE_SHORT_LR_MIN = -1.2
CASCADE_MULTI_TOPK = 2
CASCADE_MULTI_ALIVE_MIN = -2.0
CASCADE_W_LR = 0.35
CASCADE_W_LASER = 0.65
CASCADE_DISAGREE_MARGIN = 0.25


def select_laser_indices(stage1_items, dur_sec, asd_mode='cascade'):
    """Qaysi yuz treklariga 2-bosqich LASER yuritish kerakligini aniqlaydi."""
    if not stage1_items or asd_mode == 'lr':
        return set()
    if asd_mode == 'laser':
        return set(range(len(stage1_items)))
    ranked_idx = sorted(range(len(stage1_items)), key=lambda i: -stage1_items[i]['lr_score'])
    is_multi = len(stage1_items) > 1
    any_alive = stage1_items[ranked_idx[0]]['lr_score'] >= CASCADE_MULTI_ALIVE_MIN
    top_multi = set(ranked_idx[:CASCADE_MULTI_TOPK]) if (is_multi and any_alive) else set()
    is_short = dur_sec <= CASCADE_SHORT_SEC
    chosen = set()
    for i, item in enumerate(stage1_items):
        lr_s = item['lr_score']
        if (
            (CASCADE_LR_LO <= lr_s <= CASCADE_LR_HI)
            or (i in top_multi)
            or (is_short and lr_s >= CASCADE_SHORT_LR_MIN)
        ):
            chosen.add(i)
    return chosen


def fuse_cascade_track(lr_scores, laser_scores, asd_mode='cascade'):
    """LR-ASD va LASER kadr ballarini birlashtiradi va keskin ziddiyatni (asd_disagree) aniqlaydi."""
    lr_mean = float(np.mean(lr_scores))
    lr_frac = float((lr_scores > 0).mean())
    if laser_scores is None:
        return dict(
            score=round(lr_mean, 3),
            speaking_fraction=round(lr_frac, 2),
            lr_score=round(lr_mean, 3),
            laser_score=None,
            cascade_stage='lr_only',
            asd_disagree=False,
        )
    la_mean = float(np.mean(laser_scores))
    la_frac = float((laser_scores > 0).mean())
    if asd_mode == 'laser':
        fused_s, fused_f = la_mean, la_frac
    else:
        fused_s = CASCADE_W_LR * lr_mean + CASCADE_W_LASER * la_mean
        fused_f = CASCADE_W_LR * lr_frac + CASCADE_W_LASER * la_frac
    disagree = (
        (lr_mean > CASCADE_DISAGREE_MARGIN and la_mean < -CASCADE_DISAGREE_MARGIN)
        or (la_mean > CASCADE_DISAGREE_MARGIN and lr_mean < -CASCADE_DISAGREE_MARGIN)
    )
    return dict(
        score=round(fused_s, 3),
        speaking_fraction=round(fused_f, 2),
        lr_score=round(lr_mean, 3),
        laser_score=round(la_mean, 3),
        cascade_stage='lr+laser' if asd_mode != 'laser' else 'laser_only',
        asd_disagree=bool(disagree),
    )


def unit(x):
    return x / (np.linalg.norm(x)+1e-9)


def mfcc(x,n):
    # 25 ms rectangular window, 10 ms step, 26 triangular filters, log energy.
    x=x.astype(float)*32768
    y=np.r_[x[:1],x[1:]-.97*x[:-1]]
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(y,(0,400)),400)[::160][:n]
    power=np.abs(np.fft.rfft(frames,n=512))**2/512
    cuts=np.floor(513*700*((1+8000/700)**np.linspace(0,1,28)-1)/16000).astype(int)
    bank=np.zeros((26,257))
    for i,(a,b,c) in enumerate(zip(cuts,cuts[1:],cuts[2:])):
        bank[i,a:b]=np.arange(b-a)/(b-a)
        bank[i,b:c]=np.arange(c-b,0,-1)/(c-b)
    feats=dct(np.log(np.maximum(power@bank.T,2.22e-16)),norm='ortho',axis=-1)[:,:13]
    feats*=1+11*np.sin(np.pi*np.arange(13)/22)
    feats[:,0]=np.log(np.maximum(power.sum(1),2.22e-16))
    return feats.astype('float32')


def iou(a,b):
    x,y,w,h=a[:4]
    l,t,u,v=b[:4]
    inter=max(0,min(x+w,l+u)-max(x,l))*max(0,min(y+h,t+v)-max(y,t))
    return float(inter/(w*h+u*v-inter+1e-8))


def window(line):
    return float(line['start']),float(line['end'])


class Active:
    def __init__(self, asd_mode='cascade'):
        sys.path.insert(0,str(ROOT/'.runtime'))
        import cv2,torch
        from lr_asd.Model import ASD_Model
        cv2.setNumThreads(1)
        torch.set_num_threads(3)
        self.cv=cv2
        self.torch=torch
        self.asd_mode=asd_mode
        self._laser=None
        self.laser_enabled=(asd_mode in ('cascade','laser')) and laser_runner.available()
        self.laser_tracks_run=0
        self.total_tracks_run=0
        self.det=cv2.FaceDetectorYN.create(str(WEIGHTS/'opencv/yunet.onnx'),'',(640,360),.77,.3,200)
        self.rec=cv2.FaceRecognizerSF.create(str(WEIGHTS/'opencv/sface.onnx'),'')
        ckpt=WEIGHTS/'lr_asd/ava.model'
        if hashlib.sha256(ckpt.read_bytes()).hexdigest()!='85e6c77fc981595234790d1e128ebb60352d37726b2445e0ef8891e2512fe9e3':
            raise ValueError('LR-ASD fayli o‘zgargan')
        weights=torch.load(ckpt,map_location='cpu',weights_only=True)
        self.model=ASD_Model().eval()
        self.model.load_state_dict({k[6:]:v for k,v in weights.items() if k.startswith('model.')})
        self.classifier=torch.nn.Linear(128,2).eval()
        self.classifier.load_state_dict({k[10:]:v for k,v in weights.items() if k.startswith('lossAV.FC.')})

    def _get_laser(self):
        if self._laser is None:
            self._laser = laser_runner.LaserScorer()
        return self._laser

    def tracks(self,frames):
        cv=self.cv
        tracks=[]
        prev=None
        cut=0
        for i,f in enumerate(frames):
            small=cv.resize(f,(40,24)).astype(float)
            if prev is not None and abs(small-prev).mean()>33:
                cut=i
            prev=small
            if i%2 and i!=cut:continue
            _,found=self.det.detect(f)
            if found is None:continue
            for det in sorted(found,key=lambda x:-x[2]*x[3])[:6]:
                if min(det[2:4])<23:continue
                pairs=[(iou(det,t[-1][1]),j) for j,t in enumerate(tracks)
                       if cut<=t[-1][0]<i and i-t[-1][0]<=4]
                sim,j=max(pairs,default=(0,-1))
                if sim>=.39:tracks[j].append((i,det))
                else:tracks.append([(i,det)])
        return tracks

    def analyze(self,video,voc,line):
        cv=self.cv
        st,en=window(line)
        if st<0 or en-st<.18:return []
        left=max(0,st-.4)
        right=min(en,st+3.6)
        n=round((right-left+.4)*25)
        cmd=['ffmpeg','-nostdin','-v','error','-ss',str(left),'-i',str(video),'-an',
             '-vf','fps=25,scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2',
             '-frames:v',str(n),'-pix_fmt','bgr24','-f','rawvideo','pipe:1']
        frames=np.frombuffer(subprocess.check_output(cmd,timeout=50),dtype='uint8').reshape(-1,360,640,3)
        if len(frames)<7:return []
        rate=voc.samplerate
        voc.seek(min(len(voc),round(left*rate)))
        y=voc.read(round(n*rate/25),always_2d=True,dtype='float32').mean(axis=1)
        if len(y)<.2*rate or np.max(abs(y))<.001:return []
        g=gcd(16000,rate)
        y=resample_poly(y,16000//g,rate//g)
        mf=mfcc(np.pad(y,(0,max(0,640*n-len(y)))),n*4)
        stage1=[]
        for tr in self.tracks(frames):
            if len(tr)<4:continue
            indices,boxes=zip(*tr)
            ids=np.arange(indices[0],indices[-1]+1)
            mask=(left+(ids+.5)/25>=st)&(left+(ids+.5)/25<right)
            if mask.sum()<max(5,round((right-st)*25*.21)):continue
            b=np.asarray(boxes)
            coords=np.array([np.interp(ids,indices,q) for q in b[:,:4].T]).T
            smooth=median_filter(coords,(7,1),mode='nearest')
            crops=[]
            for j,(x,y0,w,h) in zip(ids,smooth):
                size=max(w,h)
                # Central half of the 1.4x context crop in the reference code.
                cx,cy=x+w/2,y0+h/2+.2*size
                scale=112/(.7*size)
                mat=np.array([[scale,0,56-scale*cx],[0,scale,56-scale*cy]])
                face=cv.warpAffine(frames[j],mat,(112,112),borderValue=(110,110,110))
                crops.append(cv.cvtColor(face,cv.COLOR_BGR2GRAY))
            crops_arr=np.array(crops)
            a=mf[4*ids[0]:4*(ids[-1]+1)]
            with self.torch.inference_mode():
                features,_=self.model(self.torch.from_numpy(a[None]),self.torch.tensor(crops_arr[None],dtype=self.torch.float32))
                logits=self.classifier(features).numpy()
            lr_scores=(logits[:,1]-logits[:,0])[mask]
            j=int(np.argmax(b[:,-1]-.05*abs(np.array(indices)-ids[mask].mean())/len(ids)))
            idx=indices[j]
            vec=unit(self.rec.feature(self.rec.alignCrop(frames[idx],b[j])).flatten().copy())
            stage1.append(dict(
                a=a, ids=ids, smooth=smooth, mask=mask, lr_scores=lr_scores, lr_score=float(np.mean(lr_scores)),
                coverage=round(float(mask.sum()/((right-st)*25)),2), frames=int(mask.sum()),
                at=round(left+idx/25,3), box=[int(round(v)) for v in b[j,:4]], vector=vec,
            ))

        self.total_tracks_run += len(stage1)
        laser_idxs = select_laser_indices(stage1, en - st, self.asd_mode) if self.laser_enabled else set()
        evidence=[]
        for idx_t, item in enumerate(stage1):
            la_scores=None
            if idx_t in laser_idxs:
                # LASER (TalkNet) expects full face bounding box warped to 112x112 (different from LR-ASD's 0.7x crop).
                laser_crops=[]
                for j,(x,y0,w,h) in zip(item['ids'],item['smooth']):
                    w_safe,h_safe=max(float(w),1.0),max(float(h),1.0)
                    rect=np.array([[112.0/w_safe,0.0,-112.0*x/w_safe],[0.0,112.0/h_safe,-112.0*y0/h_safe]])
                    face_l=cv.warpAffine(frames[j],rect,(112,112),borderMode=cv.BORDER_REPLICATE)
                    laser_crops.append(cv.cvtColor(face_l,cv.COLOR_BGR2GRAY))
                la_scores = self._get_laser().predict(item['a'], np.array(laser_crops))[item['mask']]
                self.laser_tracks_run += 1
            fused = fuse_cascade_track(item['lr_scores'], la_scores, self.asd_mode)
            evidence.append(dict(
                **fused,
                coverage=item['coverage'],
                frames=item['frames'],
                at=item['at'],
                box=item['box'],
                vector=item['vector'],
            ))
        return sorted(evidence,key=lambda x:-x['score'])


def choose(tracks):
    if not tracks:return None
    top=tracks[0]
    if top.get('asd_disagree'):return None
    if top['score']<1.2 or top['speaking_fraction']<.62 or top['coverage']<.3:return None
    if len(tracks)>1 and top['score']-tracks[1]['score']<1.0:return None
    return top


def possible(tracks):
    # Weaker tracks may raise a review flag, never authorize recasting.
    if not tracks:return None
    best=tracks[0]
    if best['score']<-.48 or best['speaking_fraction']<.55 or best['coverage']<.30:return None
    if len(tracks)>1 and best['score']-tracks[1]['score']<.45:return None
    return best


def analyze(video,work,lines,mode='live',out=None,asd_mode='cascade'):
    import auto_cast
    work=Path(work)
    voc=work/'01_separate/vocals.wav'
    with tempfile.TemporaryDirectory() as td:
        audio=auto_cast.extract_campplus_embeddings(voc,[dict(x,orig_start=x['start'],orig_end=x['end']) for x in lines],Path(td),.35)
    detector=Active(asd_mode=asd_mode) if mode=='live' else None
    rows={}
    faces={}
    with sf.SoundFile(voc) as f:
        for i,l in enumerate(lines):
            k=str(l['id'])
            tracks=detector.analyze(video,f,l) if detector else []
            top=choose(tracks)
            candidate=top or possible(tracks)
            if candidate:faces[k]=candidate['vector']
            rows[k]=dict(id=k,speaker=l['speaker'],start=l['start'],end=l['end'],
                active=bool(top),possible=bool(candidate),has_audio=k in audio,
                candidates=[{n:v for n,v in t.items() if n!='vector'} for t in tracks],
                flags=[],links=[])
            if i%20==0:print('AV',i+1,'/',len(lines),'audio',len(audio),'faces',len(faces),flush=True)
    fuse(rows,faces,audio)
    cascade_stats=dict(
        asd_mode=asd_mode if mode=='live' else 'none',
        laser_enabled=bool(detector and detector.laser_enabled),
        total_tracks=detector.total_tracks_run if detector else 0,
        laser_verified_tracks=detector.laser_tracks_run if detector else 0,
        disagree_lines=sum('ASD_DISAGREE' in r['flags'] for r in rows.values()),
    )
    result=dict(version=VERSION,mode=mode,asd_mode=cascade_stats['asd_mode'],cascade=cascade_stats,
                rows=rows,video=ps.file_fingerprint(video),
                vocals=ps.file_fingerprint(voc),source=signature(lines))
    if out:ps.atomic_write_json(out,result)
    return result


def signature(lines):
    return ps.sha256_json([[str(r['id']),r['speaker'],*window(r)] for r in lines])


def fuse(rows,faces,audio):
    # Evidence only. A missing face is never a reason to replace an offscreen voice.
    for k,row in rows.items():
        if not row['active']:
            row['flags'].append('WEAK_CANDIDATE' if k in faces else 'NO_VISUAL_CONFIRMATION')
        cands=row.get('candidates') or []
        if cands and cands[0].get('asd_disagree') and 'ASD_DISAGREE' not in row['flags']:
            row['flags'].append('ASD_DISAGREE')
        for j,other in rows.items():
            if k==j:continue
            fs=float(faces[k]@faces[j]) if k in faces and j in faces else None
            vs=float(audio[k]@audio[j]) if k in audio and j in audio else None
            same=row['speaker']==other['speaker']
            reason=None
            if fs is not None and fs>=.5 and not same:
                reason='SAME_FACE_CHECK' if not (row['active'] and other['active']) or vs is None or vs<.36 else 'SAME_FACE_VOICE'
            elif same and fs is not None and abs(row['start']-other['start'])<6 and fs<.30 and (vs is None or vs<.36):
                reason='POSSIBLE_FACE_CONFLICT'
            elif same and fs is not None and fs<.16 and (vs is None or vs<.31):
                reason='FACE_CONFLICT'
            elif same and vs is not None and vs<.05 and min(row['end']-row['start'],other['end']-other['start'])>.85:
                reason='VOICE_CONFLICT'
            elif vs is not None and vs>.66 and not same:
                reason='SAME_VOICE_CHECK'
            if reason:
                if reason=='FACE_CONFLICT' and not (row['active'] and other['active']):
                    reason='POSSIBLE_FACE_CONFLICT'
                row['links'].append(dict(id=j,face=None if fs is None else round(fs,3),
                     voice=None if vs is None else round(vs,3),reason=reason))
                if reason not in row['flags']:row['flags'].append(reason)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('work',type=Path)
    parser.add_argument('--video',type=Path)
    parser.add_argument('--script',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--ids')
    parser.add_argument('--mode',choices=['live','audio'],default='live')
    parser.add_argument('--asd',choices=['cascade','lr','laser'],default='cascade')
    args=parser.parse_args()
    ps.activate_offline()
    lines=json.loads((args.script or args.work/'script.json').read_text())['lines']
    if args.ids:lines=[l for l in lines if str(l['id']) in args.ids.split(',')]
    result=analyze(args.video or args.work/'source.mp4',args.work,lines,args.mode,args.out or args.work/'av_review.json',asd_mode=args.asd)
    print(len(lines),sum(r['active'] for r in result['rows'].values()),result.get('cascade',{}))

