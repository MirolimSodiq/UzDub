(() => {
  const el = id => document.getElementById('rv'+id);
  const dlg=el('Dialog'), audio=el('Audio');
  let base, report, changed=false;
  const fmt = n => Math.floor(n/60)+':'+(n%60).toFixed(2).padStart(5,'0');
  function buttons(parent, text, fn) {
    const b=document.createElement('button');
    b.textContent=text;
    b.onclick=async () => {
      b.disabled=true;
      try { await fn(); } catch(e) {el('Status').textContent=e.message;}
      finally {b.disabled=false;}
    };
    parent.append(b);
    return b;
  }
  async function request(path,body) {
    const res=await fetch(base+path,body ? {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)} : {});
    if (!res.ok) throw Error((await res.text()).slice(0,250));
    return res.json();
  }
  async function plan() {
    const p=await request('/plan?mode='+el('Mode').value);
    const ids=p.affected_lines.map(x=>x.id).join(', ');
    el('Plan').textContent=[p.offline_mode?'Oflayn':'Tarmoq rejimi',p.will_run.join(' → '),
      'Yangi sintez uchun '+(p.tts_lines_to_regen ?? 'noma’lum')+' qator · '+(p.estimated_chars ?? 'noma’lum')+' belgi',
      ids?'Ta’sirlangan qatorlar — '+ids:'',...p.warnings].filter(Boolean).join('\n');
  }
  async function save(body) {
    el('Status').textContent=body.action==='preview'?'Miks yaratilmoqda…':'Saqlanmoqda…';
    await request('/review',body);
    if(body.action==='confirm')changed=true;
    await refresh();
    el('Status').textContent=body.action==='preview'?'Yangi tinglov tayyor.':body.action==='confirm'?'Ovoz saqlandi. Ovoz almashishi uchun yangi sintez kerak.':'Saqlandi. B miksni yangilash uchun «Tinglov yaratish»ni bosing.';
  }
  function row(title,t,end) {
    const r=document.createElement('section'), titleNode=document.createElement('div');
    titleNode.textContent=fmt(t)+' · '+title;
    r.append(titleNode);
    for (const [track,label] of [['source','Original'],['vocals','Vokal'],['mix','A · eski'],['preview','B · tinglov']]) {
      if(!({source:report.hasoriginal,vocals:report.hasvocals,mix:report.hasmix,preview:report.preview})[track]) continue;
      buttons(r,label,async()=>{
        audio.src=base+'/review/listen?track='+track+'&time='+Math.max(0,t-.7)+'&length='+Math.min(60,Math.max(3,end-t+1.6));
        await audio.play();
      });
    }
    el('Rows').append(r);
    return r;
  }
  function showPair(parent, left, right) {
    const container=document.createElement('div');
    container.className='framePair';
    for(const x of [left,right]){
      const candidate=x.possible && x.candidates[0];
      const at=candidate?candidate.at:(x.start+x.end)/2;
      const figure=document.createElement('figure');
      const still=document.createElement('div');
      still.className='still';
      const frame=document.createElement('video');
      frame.muted=true; frame.playsInline=true; frame.preload='metadata';
      frame.onloadedmetadata=()=>{frame.currentTime=Math.max(0,Math.min(at,frame.duration-.04));};
      frame.src=base+'/media/orig_video';
      still.append(frame);
      if(candidate){
        const mark=document.createElement('span');
        const [a,b,w,h]=candidate.box;
        Object.assign(mark.style,{left:a/6.4+'%',top:b/3.6+'%',width:w/6.4+'%',height:h/3.6+'%'});
        still.append(mark);
      }
      const label=document.createElement('figcaption');
      label.textContent='#'+x.id+' · '+fmt(at)+' · '+(x.active?'kuchli dalil':candidate?'taxminiy yuz':'yuz tasdiqlanmadi');
      figure.append(still,label);
      container.append(figure);
    }
    parent.querySelector('.framePair')?.remove();
    parent.append(container);
  }
  function draw() {
    el('Rows').replaceChildren();
    const director=el('Tab').value==='director';
    el('AV').hidden=!director;
    el('Hint').hidden=director;
    preview.hidden=director||!report.hasstem;
    if (director) {
      const {summary:s,rows}=report.director || {};
      if (!s) {
        el('Summary').textContent='Joriy hisobot yo‘q. Rejimni tanlab, oflayn tekshiring.';
        return;
      }
      el('Summary').textContent=[s.lines+' replika',s.wav+' yozuv',s.audio+' asl ovoz namunasi',
        s.av==='audio'?'Faqat ovoz':s.av==='missing'?'Yuz va ovoz tahlili kerak':s.active+' kuchli va '+s.possible+' taxminiy yuz mosligi',
        'Qayta yozish uchun '+report.director.retry_candidates.length+' texnik nomzod',
        'Avtomatik qayta sintez o‘chiq'].join(' · ');
      const filter=el('Filter').value;
      const byId=new Map(rows.map(x=>[x.id,x]));
      for (const x of rows) {
        const take=x.take.spoken_sec!=null;
        if(filter==='takes'&&!take || filter==='cast'&&x.action!=='cast' ||
           filter==='style'&&!x.flags.some(f=>/^(SILENT|CLIPPED|BROKEN_WAV|OVERRUN|SHOUT_RISK|WHISPER_RISK|WHISPER_LOST|CALL_TOO_QUIET|EXPRESSION_CHECK|DISTANT_SOFT|CHECK_TIMING)$/.test(f)))continue;
        const r=row('#'+x.id+' · '+x.speaker+' · '+x.text,x.start,x.end);
        if(take)buttons(r,'Sintezni tinglash',async()=>{
          audio.src=base+'/review/listen?track=take&line='+encodeURIComponent(x.id);
          await audio.play();
        });
        const add=(value,color)=>{
          const d=document.createElement('div');
          d.textContent=value; d.style.marginTop='5px';
          if(color)d.style.color=color;
          r.append(d);
        };
        add([x.active?'Gapiruvchi yuz dalili kuchli':'',...x.reasons].filter(Boolean).join(' · '),
            ['cast','technical','timing','listen'].includes(x.action)?'#ffbe77':'');
        add([x.voice,x.calibration==='observed'?'Asosiy ijro o‘lchangan':'Ovoz profili uchun dalil kam',
          x.protected?'Qo‘lda tanlangan':'','Asl ijro '+x.original,
          take?'Nutq '+x.take.spoken_sec+' s / oyna '+(x.end-x.start).toFixed(2)+' s':'',
          x.recorded_tags.length?'Yozuv teglari '+x.recorded_tags.join(', '):'',
          x.proposed?'Tavsiya '+x.proposed:'',x.profile_changed?'Profil hisobga olindi':''].filter(Boolean).join(' · '));
        for (const link of x.links) {
          const other=byId.get(link.id);
          if(!other)continue;
          const note='#'+link.id+' · '+other.speaker+' · yuz '+(link.face??'—')+' · ovoz '+(link.voice??'—');
          buttons(r,note,async()=>{
            if(report.hasvideo)showPair(r,x,other);
            el('Status').textContent='Taqqoslash · '+fmt(other.start)+' · '+other.text;
            audio.src=base+'/review/listen?track=vocals&time='+Math.max(0,other.start-.2)+'&length='+Math.min(60,other.end-other.start+.5);
            await audio.play();
          });
        }
      }
      if(!el('Rows').childElementCount)el('Rows').textContent='Filtrga mos qator topilmadi.';
    } else if(el('Tab').value==='cast') {
      for(const [speaker,x] of Object.entries(report.cast).sort((a,b)=>Number(b[1].needs_review)-Number(a[1].needs_review))) {
        const r=row(speaker+' · '+x.current+' · '+(x.needs_review?'Tekshiring':'Biriktirilgan')+' · '+x.review_reason,x.first_time,x.first_time+3);
        const sel=document.createElement('select');
        sel.setAttribute('aria-label','Ovoz '+speaker);
        for(const [k,name] of Object.entries(report.bank)) sel.add(new Option(name,k,false,k===x.current_id));
        r.append(sel);
        buttons(r,'Ovozni tasdiqlash',()=>save({action:'confirm',speaker,voice_id:sel.value}));
      }
    } else if(el('Tab').value==='timing') {
      for (const x of [...report.alternatives,...report.timing]) {
        const [a,b]=x.search_interval||[x.start,x.end];
        row((x.text||x.src)+' · '+(x.review_reason||'Vaqtni tekshiring'),a,b);
      }
    } else {
      for (const x of report.candidates) {
        const key=x.start.toFixed(3)+'-'+x.end.toFixed(3), saved=report.edits[key];
        const r=row(x.decision+' · '+x.reason+(saved?(saved.mute?' · O‘chirilgan':' · Saqlangan'):' '),x.start,x.end);
        const gain=document.createElement('input');
        gain.type='number'; gain.min=-45; gain.max=3; gain.step=1; gain.value=saved?.gain_db??-4;
        gain.setAttribute('aria-label','Daraja dB');
        r.append(gain,' dB ');
        for(const [action,name] of [['keep','Saqlash'],['mute','O‘chirish'],['reset','Avtomatik']])
          buttons(r,name,()=>save({action,start:x.start,end:x.end,gain_db:Number(gain.value)}));
      }
    }
    if (!el('Rows').childElementCount) el('Rows').textContent='Qator yo‘q. Reaksiyalar uchun avval tinglov yarating.';
  }
  async function refresh(){
    const project=base;
    const data=await request('/review');
    if(project!==base)return;
    report=data;
    draw();
    await plan().catch(e=>el('Plan').textContent=e.message);
  }
  el('Open').onclick=async()=>{
    if(!currentProj)return;
    base='/api/projects/'+encodeURIComponent(currentProj.id);
    report=null; el('AV').hidden=true; el('Summary').textContent=''; preview.hidden=true;
    el('Filter').value='takes';
    el('AVMode').value='live';
    dlg.showModal(); el('Status').textContent='Yuklanmoqda…';
    el('Rows').replaceChildren();
    try {await refresh();if(report?.director?.summary?.av==='audio')el('AVMode').value='audio';el('Status').textContent='';}catch(e){el('Status').textContent=e.message;}
  };
  dlg.onclose=()=>{audio.pause();if(changed){changed=false;openProject(currentProj.id);}};
  el('Mode').onchange=()=>plan().catch(e=>el('Status').textContent=e.message);
  el('Tab').onchange=()=>{if(report)draw();};
  el('Filter').onchange=()=>{if(report)draw();};
  buttons(el('AV'),'Oflayn tekshirish',async()=>{
    const project=base;
    el('Status').textContent='Mahalliy tahlil ketmoqda. Sintez qilinmaydi.';
    await request('/review',{action:'analyze',mode:el('AVMode').value});
    if(project!==base)return;
    await refresh();
    el('Status').textContent='Tahlil tayyor. Yuz va ovoz o‘xshashligi foiz emas.';
  });
  const preview=buttons(el('Controls'),'Tinglov yaratish',()=>save({action:'preview'}));
})();
