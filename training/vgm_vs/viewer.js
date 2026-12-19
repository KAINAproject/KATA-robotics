// Bundled after the shared KAINA measured-robot overlay (see report.py).
const num=x=>x.toFixed(1);
let mode='dual';
function compareOn(){
  return !!episode?.variants && mode!=='before' && el('baseline').checked;
}
function setVariant(e){
  if(e.variants)Object.assign(e,e.variants[mode]);
  const r=metadata.clips.find(row=>row.key===e.clip);
  el('aggregate').textContent='この区間の平均 '+num(r.mean)+' mm　 P95 '+num(r.p95)+' mm';
  const paths={actual:e.current.map(xyz),pred:e.pred.map(xyz)};
  if(e.variants)paths.blank=e.variants.before.pred.map(xyz);
  for(const [k,points] of Object.entries(paths)){
    const seg=[];
    for(let i=1;i<points.length;i++)seg.push(e.timing[i].t-e.timing[i-1].t<=.15?points[i-1]:points[i],points[i]);
    setLine(tracks[k],seg);
  }
}
function charts(){
  if(!episode)return;
  const e=episode,goal=xyz(e.goal);
  const errors=[{color:C.pred,values:e.err}];
  if(compareOn())errors.push({color:C.blank,values:e.variants.before.err});
  if(el('distance').checked)errors.push({color:C.actual,values:e.remaining,dash:true});
  chart(el('errors'),errors,'mm');
  for(const [i,id] of ['x','y','z'].entries()){
    chart(el(id),[...(compareOn()?[{color:C.blank,values:e.variants.before.pred.map(m=>m[i][3])}]:[]),{color:C.actual,values:e.current.map(m=>m[i][3])},
        {color:C.goal,values:e.timing.map(()=>goal[i]),dash:true},
        {color:C.pred,values:e.pred.map(m=>m[i][3])}],'m');
  }
}
function displayMotion(base,pose){
  const m=matrix(base).invert().multiply(matrix(pose));
  const q=new T.Quaternion().setFromRotationMatrix(m).normalize();
  const r=Math.hypot(q.x,q.y,q.z);
  const scale=r>1e-12?(q.w<0?-1:1)*2*Math.atan2(r,Math.abs(q.w))*180/Math.PI/r:0;
  const xyz=m.elements.slice(12,15).map(x=>num(1000*x));
  const rot=[q.x,q.y,q.z].map(x=>num(x*scale));
  return '並進 ['+xyz.join(', ')+'] mm　回転 ['+rot.join(', ')+'] °';
}
function drawFrame(n){
  if(!episode)return;
  const e=episode;
  frame=Math.max(0,Math.min(n,e.n-1));
  const t=e.timing[frame],p=xyz(e.pred[frame]),g=xyz(e.goal);
  const poses=kin.positions(new Map(metadata.joint_names.map((name,i)=>[name,e.q[frame][i]])));
  for(const [link,body] of bodies){body.matrix.copy(poses.get(link));body.matrixWorldNeedsUpdate=true;}
  robot.visible=el('robot').checked;env.visible=el('env').checked;
  cloud.visible=el('cloud').checked&&!!depth[frame];
  if(depth[frame])cloud.geometry=depth[frame];
  for(const [kind,id,pose] of [['actual','measured',e.current[frame]],['pred','prediction',e.pred[frame]],['goal','target',e.goal]]){
    const dot=dots[kind];dot.matrix.copy(matrix(pose));dot.matrixWorldNeedsUpdate=true;dot.visible=el(id).checked;
    if(tracks[kind]){tracks[kind].visible=dot.visible;tracks[kind].geometry.setDrawRange(0,2*frame);}
  }
  dots.blank.visible=tracks.blank.visible=compareOn();
  if(compareOn()){
    dots.blank.matrix.copy(matrix(e.variants.before.pred[frame]));dots.blank.matrixWorldNeedsUpdate=true;
    tracks.blank.geometry.setDrawRange(0,2*frame);
    const before=e.variants.before.err[frame];
    el('baseErr').textContent='修正前 '+num(before)+' mm　差 '+(e.err[frame]>before?'+':'')+num(e.err[frame]-before)+' mm';
  }else el('baseErr').textContent='';
  trails.visible=el('trail').checked;arrow.visible=dots.goal.visible&&dots.pred.visible;setLine(arrow,[p,g]);
  el('frame').value=frame;el('clock').textContent=t.t.toFixed(2)+' s　'+(frame+1)+' / '+e.n;
  for(const [id,value] of [['err',e.err[frame]],['rot',e.rot[frame]],['remain',e.remaining[frame]]])el(id).textContent=num(value);
  const extra=metadata.options && mode!=='before' && mode!=='rgb';
  el('inputs').textContent='入力　'+el('refLabel').textContent+' の固定画像 ＋ 現在の手首RGB'+
    (extra?' ＋ 現在の実測掌姿勢':'')+(e.trainingClips?'　／　この参照での学習実演 '+e.trainingClips+' 本':'');
  el('prediction6').textContent='予測　'+displayMotion(e.current[frame],e.pred[frame]);
  el('teacher6').textContent='正解　'+displayMotion(e.current[frame],e.goal);
  el('vector').textContent='予測 − 正解 　XYZ  [ '+p.map((v,i)=>num((v-g[i])*1000)).join(', ')+' ] mm';
  el('wrist').src=photoURL(e.clip+'/'+frame+'.jpg');
  el('sync').textContent=t.ns+' ns　'+(t.depth?'深度同期差 '+num(t.depth_ms)+' ms':'同期点群なし')+(cal.table?'':'　机の配置未確定');
  stage.dataset.provenFrame=e.clip+'/'+frame;
  render();charts();
}
async function loadEpisode(key){
  stop();
  const own=++token,r=metadata.clips.find(c=>c.key===key)||metadata.clips[0];
  episode=null;el('msg').hidden=false;el('msg').textContent='読み込み中…';
  stage.dataset.provenFrame='';el('episode').value=r.key;
  document.querySelectorAll('#models button').forEach(b=>b.classList.toggle('active',b.dataset.group===r.group));
  document.querySelectorAll('tbody tr').forEach(tr=>tr.classList.toggle('selected',tr.dataset.key===r.key));
  const e=await get(r.key+'/replay.json');
  const buffers=await Promise.all(e.timing.map((t,i)=>t.depth?get(r.key+'/'+i+'.bin','bytes'):null));
  if(own!==token)return;
  for(const g of depth)g?.dispose();
  depth=buffers.map(b=>b?decode(b):null);
  env.clear();optics.clear();env.add(optics);cal=e.scene;
  await environment();
  if(own!==token)return;
  episode=e;
  setVariant(e);
  el('frame').max=e.n-1;
  el('ref').src=photoURL(r.key+'/ref.jpg');
  el('refLabel').textContent='参照元　'+r.ref;
  el('msg').hidden=true;
  const url=new URL(location.href);url.hash='ep='+r.key;history.replaceState(null,'',url);
  drawFrame(0);view();
}
async function start(){
  metadata=await get('index.json');
  el('intro').textContent='録画オープンループ　／　'+metadata.clips.length+' 区間　'+metadata.count.toLocaleString()+' 観測　／　各カードは平均位置誤差と95パーセンタイル。選択するとそのモデルの通し教示を開きます。';
  const open=key=>loadEpisode(key).catch(fail);
  function catalog(){
  el('models').replaceChildren();el('rows').replaceChildren();
  if(metadata.options){
    const stats=metadata.stats[mode].total;
    el('deltaStats').textContent='全件平均 '+num(stats.mean)+' mm　P95 '+num(stats.p95)+' mm　手前30 mmの平均 '+num(stats.near)+' mm';
    el('baseline').disabled=mode==='before';
    const diag=metadata.diagnostic;
    el('nearCompare').textContent='全区間の残り30 mm以内　平均誤差 '+num(stats.near)+' mm　その場で停止 '+num(stats.hold)+' mm　予測で改善 '+stats.wins+' / '+stats.nearCount+' 観測';
    el('fitCompare').textContent=diag?.train[mode]?'平均誤差　学習 '+diag.train[mode].mean_mm.toFixed(3)+' mm　開発 '+num(diag.dev[mode].mean_mm)+' mm　評価 '+num(diag.test[mode].mean_mm)+' mm　評価の画像だけを同じ区間内で並べ替えた場合 '+num(diag.test[mode+'_shuffled'].mean_mm)+' mm':'';
    for(const c of metadata.clips)Object.assign(c,c.variants[mode]);
    for(const [id,model] of Object.entries(metadata.models))Object.assign(model,metadata.stats[mode][id]);
  }
  for(const [id,model] of Object.entries(metadata.models)){
    const b=document.createElement('button');b.dataset.group=id;
    b.innerHTML=model.label+'<br><strong>'+num(model.mean)+'</strong> mm<br><span>P95 '+num(model.p95)+' mm ・ '+model.n+'件</span>';
    b.onclick=()=>open(metadata.clips.find(c=>c.group===id).key);el('models').append(b);
  }
  for(const c of metadata.clips){

    const tr=document.createElement('tr');tr.dataset.key=c.key;
    const points=c.errors.map((x,i)=>(i/(c.errors.length-1)*145)+','+(31-30*x/metadata.max)).join(' ');
    tr.innerHTML='<td>'+c.label+'</td><td>'+c.errors.length+'</td>'+[c.mean,c.p50,c.p95,c.maximum,c.last,c.deg].map(x=>'<td>'+num(x)+'</td>').join('')+
      '<td><svg width="146" height="33"><polyline points="'+points+'" fill="none" stroke="#ffab59" stroke-width="1.7"/></svg></td>';
    tr.onclick=()=>{window.scrollTo(0,0);open(c.key);};el('rows').append(tr);
  }
  }
  for(const c of metadata.clips)el('episode').add(new Option(c.label,c.key));
  if(metadata.options){
    el('comparePanel').hidden=false;
    for(const [key,label] of Object.entries(metadata.options))el('variant').add(new Option(label,key));
    el('variant').onchange=()=>{
      mode=el('variant').value;catalog();
      if(episode){
        setVariant(episode);
        document.querySelectorAll('#models button').forEach(b=>b.classList.toggle('active',b.dataset.group===metadata.clips.find(c=>c.key===episode.clip).group));
        document.querySelectorAll('tbody tr').forEach(tr=>tr.classList.toggle('selected',tr.dataset.key===episode.clip));
        drawFrame(frame);
      }
    };
  }
  catalog();
  if(window.recordedFiles)for(const a of document.querySelectorAll('a:not([href^="#"])')){
    const name=a.getAttribute('href');a.href=URL.createObjectURL(new Blob([await get(name,'bytes')]));a.download=name;
  }
  buildRobot(await get('robot.json'));
  // Check every frame against independently calculated native-v4 forward kinematics.
  let maxFK=0;
  for(const e of await Promise.all(metadata.clips.map(c=>get(c.key+'/replay.json')))){
    for(let i=0;i<e.n;i++){
      const transforms=kin.positions(new Map(metadata.joint_names.map((name,k)=>[name,e.q[i][k]])));
      const v=transforms.get(e.link).elements,u=matrix(e.current[i]).elements;
      maxFK=Math.max(maxFK,...v.map((x,j)=>Math.abs(x-u[j])));
    }
  }
  stage.dataset.maxFk=maxFK;
  if(maxFK>1e-6)throw Error('実測掌の座標照合に失敗 '+maxFK);
  try{
    renderer=new T.WebGLRenderer({antialias:true});renderer.setPixelRatio(Math.min(1.5,devicePixelRatio||1));stage.append(renderer.domElement);
    orbit=new OrbitControls(camera,renderer.domElement);orbit.addEventListener('change',render);
  }catch(error){
    orbit={target:new T.Vector3(),update(){}};
    stage.append('WebGLが利用できません。手首画像とグラフは再生できます。');
  }
  new ResizeObserver(()=>{camera.aspect=stage.clientWidth/stage.clientHeight;camera.updateProjectionMatrix();
    renderer?.setSize(stage.clientWidth,stage.clientHeight,false);render();charts();}).observe(stage);
  el('episode').onchange=()=>open(el('episode').value);
  for(const [id,inc] of [['prevClip',-1],['nextClip',1]]){
    el(id).onclick=()=>open(metadata.clips[(el('episode').selectedIndex+inc+metadata.clips.length)%metadata.clips.length].key);
  }
  el('play').onclick=play;
  el('frame').oninput=()=>{stop();drawFrame(+el('frame').value);};
  for(const [id,d] of [['back',-1],['next',1]])el(id).onclick=()=>{stop();drawFrame(frame+d);};
  el('worst').onclick=()=>{if(episode){stop();drawFrame(episode.err.indexOf(Math.max(...episode.err)));}};
  el('last').onclick=()=>{if(episode){stop();drawFrame(episode.n-1);}};
  el('view').onchange=el('reset').onclick=view;
  for(const elmt of document.querySelectorAll('input[type=checkbox]'))elmt.onchange=()=>drawFrame(frame);
  addEventListener('keydown',event=>{if(['INPUT','SELECT','BUTTON'].includes(event.target.tagName))return;
    if(event.key==='ArrowLeft'||event.key==='ArrowRight'){event.preventDefault();stop();drawFrame(frame+(event.key==='ArrowLeft'?-1:1));}});
  await loadEpisode(new URLSearchParams(location.hash.slice(1)).get('ep'));
}
start().catch(fail);
