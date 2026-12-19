import * as T from 'three'
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js'
import {Kinematics,originMatrix} from '../../foxglove/src/model.ts'
const $=id=>document.getElementById(id), stage=$('scene'), frame=$('tick')
const {robot,episodes,mount}=DATA, kin=new Kinematics(robot)
const scene=new T.Scene(), camera=new T.PerspectiveCamera(37,1,.003,5), renderer=new T.WebGLRenderer({antialias:true})
camera.up.set(0,0,1); renderer.setClearColor(0x162b39); stage.appendChild(renderer.domElement)
const controls=new OrbitControls(camera,renderer.domElement)
const render=()=>renderer.render(scene,camera)
controls.addEventListener('change',render)
scene.add(new T.HemisphereLight(0xffffff,0x9cbbcb,1.8))
const light=new T.DirectionalLight(0xffffff,1.75); light.position.set(.4,-.9,1);scene.add(light)
const cache={}
function makeLayer(color,alpha,wire){
 const group=new T.Group(), material=new T.MeshStandardMaterial({color,transparent:true,opacity:alpha,wireframe:wire,depthWrite:true,roughness:.68,polygonOffset:true,polygonOffsetFactor:wire?-1:0,polygonOffsetUnits:wire?-1:0})
 const links=robot.links.map(link=>{
   const root=new T.Group()
   for(const v of link.visuals){
     const mesh=robot.meshes[v.mesh]
     if(!cache[v.mesh]){
       const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(mesh.positions,3));g.setIndex(mesh.indices);g.computeVertexNormals();cache[v.mesh]=g
     }
     const body=new T.Mesh(cache[v.mesh],material);body.applyMatrix4(originMatrix(v));root.add(body)
   }
   root.matrixAutoUpdate=false;group.add(root);return root
 })
 const m=new T.MeshBasicMaterial({color,depthTest:false,transparent:true})
 const line=new T.Line(new T.BufferGeometry(),new T.LineBasicMaterial({color,depthTest:false,transparent:true}))
 const mark=new T.Mesh(new T.SphereGeometry(.0017),m)
 line.renderOrder=5;mark.renderOrder=6;group.add(line,mark);scene.add(group)
 return {group,links,line,mark}
}
const layers=[makeLayer(0x70d9ef,.52,false),makeLayer(0xffaa55,.55,false),makeLayer(0xba8df4,.48,false)]
const grid=new T.GridHelper(1.12,28,0x476275,0x355161);scene.add(grid)
const mountBox=new T.Mesh(new T.BoxGeometry(.09,.026,.025),new T.MeshStandardMaterial({color:0x8eacbd}))
mountBox.applyMatrix4(new T.Matrix4().set(...mount.flat()));scene.add(mountBox)
const points=new T.Points(new T.BufferGeometry(),new T.PointsMaterial({size:.0019,color:0xf4fffa}))
points.frustumCulled=false;scene.add(points)
const errorLine=new T.Line(new T.BufferGeometry(),new T.LineBasicMaterial({color:0xff6969,transparent:true,depthTest:false}));errorLine.renderOrder=7;scene.add(errorLine)
let d,method,timer,wide=false
function pose(layer,record,k){
 const tf=kin.positions(new Map(robot.jointNames.map((n,i)=>[n,record.q[k][i]])))
 robot.links.forEach((l,i)=>{const g=layer.links[i];g.visible=(wide&&layer===layers[0])||l.name.startsWith('R_')&&(wide||!/^R_(shoulder|elbow|upperarm)/.test(l.name));g.matrix.copy(tf.get(l.name)||new T.Matrix4());g.matrixWorldNeedsUpdate=true})
 const xyz=new T.Vector3(...kin.ee(tf)[0])
 if(xyz.distanceTo(new T.Vector3(...record.pos[k]))>.00005)throw Error('Foxglove FK differs from offline FK')
 layer.mark.position.copy(xyz)
 layer.line.geometry.dispose()
 layer.line.geometry=new T.BufferGeometry().setFromPoints(record.pos.map(p=>new T.Vector3(...p)))
 return xyz
}
function chart(canvas,title,ys,k){
 const ctx=canvas.getContext('2d'),w=canvas.width=840,h=canvas.height=190
 const lo=Math.min(0,...ys.flat()),hi=Math.max(.1,...ys.flat())
 const X=i=>89+719*i/16,Y=v=>162-108*(v-lo)/(hi-lo)
 ctx.font='24px system-ui';ctx.fillStyle='#e1eef5';ctx.fillText(title,8,28)
 ctx.font='20px system-ui';ctx.fillStyle='#98adbd'
 for(const y of [lo,hi]){ctx.fillText(y.toFixed(1),8,Y(y)+6);ctx.strokeStyle='#344c5c';ctx.beginPath();ctx.moveTo(89,Y(y));ctx.lineTo(808,Y(y));ctx.stroke()}
 ctx.strokeStyle='#7a91a4';ctx.beginPath();ctx.moveTo(X(k),43);ctx.lineTo(X(k),170);ctx.stroke()
 ys.forEach((row,i)=>{ctx.lineWidth=4;ctx.strokeStyle=ys.length===1?'#ffb46c':['#83dded','#ffb46c','#bf9df4'][i];ctx.beginPath();row.forEach((v,j)=>ctx.lineTo(X(j),Y(v)));ctx.stroke()})
}
function draw(){
 const k=+frame.value,p=d.paths[method],a=d.measured
 const loc=[a,p,d.fixed].map((r,i)=>{layers[i].group.visible=$(['obs','pred','fixed'][i]).checked;return pose(layers[i],r,k)})
 errorLine.geometry.dispose();errorLine.geometry=new T.BufferGeometry().setFromPoints(loc.slice(0,2));errorLine.visible=$('obs').checked&&$('pred').checked
 points.visible=$('cloud').checked
 $('score').textContent='右掌の位置差　'+p.err[k][0].toFixed(2)+' mm'
 $('delta').textContent='姿勢差 '+p.err[k][1].toFixed(1)+'°　 指の平均角度差 '+p.err[k][2].toFixed(1)+'°'
 $('time').textContent='進行 '+(100*k/16).toFixed(0)+' %　実測 '+(k*d.duration/16).toFixed(2)+' 秒'
 $('stamp').textContent=d.name+'　｜　'+k+' / 16'
 const g=document.querySelectorAll('aside canvas')
 chart(g[0],'右掌の位置差（mm）',[p.err.map(v=>v[0])],k)
 const overlay=$('fixed').checked?[a,p,d.fixed]:[a,p]
 chart(g[1],'親指 MPA（°）',overlay.map(r=>r.q.map(q=>q[16]*180/Math.PI)),k)
 chart(g[2],'人差し指 PIP（°）',overlay.map(r=>r.q.map(q=>q[14]*180/Math.PI)),k)
 const vec=p.vector[k].map(v=>v.toFixed(1)).join('　')
 $('info').textContent='物体座標での差（比較動作 − 実測）　X / Y / Z　'+vec+' mm　｜　'+p.label+'　｜　実測時刻 '+d.stamps[k]+' ns'
 render()
}
function view(){
 controls.target.set(...d.center).add(wide?new T.Vector3(-.13,0,.11):new T.Vector3(-.015,-.019,-.016))
 camera.position.copy(controls.target).add(wide?new T.Vector3(.83,-.82,.51):new T.Vector3(.235,.19,.128))
 $('view').textContent=wide?'手元表示':'全体表示'; controls.update();render()
}
function cloud(){
 points.geometry.dispose();points.geometry=new T.BufferGeometry()
 points.geometry.setAttribute('position',new T.Float32BufferAttribute(d.cloud[+$('moment').value].flat(),3))
 render()
}
function stop(){clearTimeout(timer);timer=null;$('play').textContent='再生'}
episodes.forEach((e,i)=>$('episode').add(new Option(e.name,i)))
$('episode').onchange=()=>{
 stop();d=episodes[+$('episode').value]
 $('method').replaceChildren();for(const [key,p] of Object.entries(d.paths))$('method').add(new Option(p.name,key))
 method=method in d.paths?method:'relative';$('method').value=method
 const rot=new T.Matrix4().set(...d.axes[0],0,...d.axes[1],0,...d.axes[2],0,0,0,0,1)
 grid.position.set(...d.center).add(new T.Vector3(0,0,d.floor).applyMatrix4(rot));grid.quaternion.setFromRotationMatrix(rot);grid.rotateX(Math.PI/2)
 $('note').textContent=d.note;cloud();view();draw()
}
$('method').onchange=()=>{method=$('method').value;draw()}
for(const key of ['obs','pred','fixed','cloud'])$(key).onchange=draw
$('moment').onchange=cloud
$('view').onclick=()=>{wide=!wide;view();draw()}
$('worst').onclick=()=>{stop();const a=d.paths[method].err.map(e=>e[0]);frame.value=a.indexOf(Math.max(...a));draw()}
frame.oninput=()=>{stop();draw()}
$('play').onclick=()=>{
 if(timer)return stop()
 if(frame.value==='16')frame.value=0
 $('play').textContent='停止'
 function tick(){draw();if(+frame.value===16)return stop();timer=setTimeout(()=>{frame.value=+frame.value+1;tick()},120)}
 tick()
}
window.onresize=()=>{camera.aspect=stage.clientWidth/stage.clientHeight;camera.updateProjectionMatrix();renderer.setSize(stage.clientWidth,stage.clientHeight);render()}
window.onresize();frame.value=12;$('episode').onchange()
