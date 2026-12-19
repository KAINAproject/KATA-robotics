import * as T from 'three'
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js'
import {Kinematics,originMatrix} from '../../foxglove/src/model.ts'
const $=id=>document.getElementById(id), stage=$('stage'), f=$('frame'), sel=$('episode'), epoch=$('epoch')
const scene=new T.Scene(),camera=new T.PerspectiveCamera(40,1,.005,6),renderer=new T.WebGLRenderer({antialias:true})
camera.up.set(0,0,1);renderer.setClearColor(0x132339);stage.appendChild(renderer.domElement)
const controls=new OrbitControls(camera,renderer.domElement),kin=new Kinematics(robot)
const render=()=>renderer.render(scene,camera)
controls.addEventListener('change',render)
scene.add(new T.HemisphereLight(0xffffff,0x6688bb,1.7))
const light=new T.DirectionalLight(0xffffff,1.8);light.position.set(.8,-1,2);scene.add(light)
const links=robot.links.map(l=>{
 const group=new T.Group()
 for(const v of l.visuals){
  const m=robot.meshes[v.mesh],g=new T.BufferGeometry()
  g.setAttribute('position',new T.Float32BufferAttribute(m.positions,3));g.setIndex(m.indices);g.computeVertexNormals()
  const mesh=new T.Mesh(g,new T.MeshStandardMaterial({color:0x7d96ad,transparent:true,opacity:.42,depthWrite:false}))
  mesh.applyMatrix4(originMatrix(v));group.add(mesh)
 }
 group.matrixAutoUpdate=false;scene.add(group);return group
})
const grid=new T.GridHelper(.9,18,0x385974,0x29435a);scene.add(grid)
const cam=new T.Mesh(new T.BoxGeometry(.09,.026,.025),new T.MeshNormalMaterial());cam.position.set(.09,.05,.15);scene.add(cam)
const cloud=new T.Points(new T.BufferGeometry(),new T.PointsMaterial({size:.002,color:0xffffff}))
cloud.frustumCulled=false;scene.add(cloud)
const lines=[0x65e2cb,0xffad74].map(color=>{
 const m=new T.MeshBasicMaterial({color,depthTest:false,transparent:true})
 const line=new T.Mesh(new T.BufferGeometry(),m),tip=new T.Mesh(new T.SphereGeometry(.004),m)
 line.renderOrder=tip.renderOrder=5;scene.add(line,tip);return {line,tip}
})
let d,pts,timer
function view(wide){
 const c=new T.Vector3(...d.c)
 controls.target.copy(c).add(wide?new T.Vector3(-.14,0,.12):new T.Vector3(-.04,d.hand?.02:-.04,d.hand?.115:0))
 camera.position.copy(controls.target).add(wide?new T.Vector3(.78,-.72,.48):new T.Vector3(.17,d.hand?.30:-.25,.21))
 controls.update()
}
function chart(canvas,values,label,i){
 const ctx=canvas.getContext('2d'),w=canvas.width=800,h=canvas.height=170
 const flat=values.flat(),lo=Math.min(...flat),hi=Math.max(...flat),x=j=>105+675*d.t[j]/d.t[d.q.length-1],y=v=>146-102*(v-lo)/(hi-lo||1)
 ctx.font='21px system-ui';ctx.fillStyle='#b4c9dc';ctx.fillText(label,8,25)
 for(const v of [lo,hi])ctx.fillText(v.toFixed(label==='mm'?1:3),8,y(v)+5)
 ctx.strokeStyle='#516a80';ctx.beginPath();ctx.moveTo(x(i),6);ctx.lineTo(x(i),160);ctx.stroke()
 values.forEach((a,k)=>{ctx.strokeStyle=k?'#65e2cb':'#ffad74';ctx.lineWidth=3;ctx.beginPath();a.forEach((v,j)=>ctx.lineTo(x(j),y(v)));ctx.stroke()})
}
function draw(){
 const i=+f.value,p=d.pred[epoch.value],n=Math.min(16,d.q.length-i)
 const tf=kin.positions(new Map(robot.jointNames.map((k,j)=>[k,d.q[i][j]])))
 robot.links.forEach((l,j)=>{links[j].matrix.copy(tf.get(l.name)||new T.Matrix4());links[j].matrixWorldNeedsUpdate=true})
 const pos=kin.ee(tf)[d.hand||0]
 if(new T.Vector3(...pos).distanceTo(new T.Vector3(...d.gt[i]))>.00005)throw Error('FK mismatch')
 const buf=new Float32Array(3072)
 for(let j=0;j<3072;j++)buf[j]=pts[i*3072+j]*.001
 cloud.geometry.setAttribute('position',new T.BufferAttribute(buf,3))
 ;[d.gt.slice(i+1,i+1+n),p.path[i].slice(0,n)].forEach((a,j)=>{
  const {line,tip}=lines[j];line.geometry.dispose()
  const v=[pos,...a].map(t=>new T.Vector3(...t))
  line.geometry=new T.TubeGeometry(new T.CatmullRomCurve3(v),Math.max(4,4*n),.0016,6,false);tip.position.copy(v[1])
 })
 $('error').textContent='次の1点　'+p.err[i][0].toFixed(1)+' mm　 /　'+p.deg[i][0].toFixed(1)+'°'
 $('time').textContent=d.t[i].toFixed(2)+' 秒　'+(i+1)+' / '+d.q.length
 const cs=document.querySelectorAll('aside canvas')
 chart(cs[0],[p.err.map(a=>a[0])],'mm',i)
 for(let j=0;j<3;j++)chart(cs[j+1],[p.path.map(a=>a[0][j]),d.gt.slice(1).map(a=>a[j])],'XYZ'[j]+' (m)',i)
 render()
}
function stop(){clearTimeout(timer);timer=null;$('play').textContent='再生'}
scenes.forEach((e,i)=>sel.add(new Option((e.split==='test'?'テスト':'検証')+'　EP '+e.ep,i)))
sel.onchange=()=>{
 stop();d=scenes[sel.value];pts=new Int16Array(Uint8Array.from(atob(d.pts),c=>c.charCodeAt(0)).buffer)
 const R=new T.Matrix4().set(...d.R[0],0,...d.R[1],0,...d.R[2],0,0,0,0,1)
 cloud.position.set(...d.c);cloud.quaternion.setFromRotationMatrix(R)
 grid.position.copy(cloud.position).add(new T.Vector3(0,0,d.floor).applyMatrix4(R));grid.quaternion.copy(cloud.quaternion);grid.rotateX(Math.PI/2)
 f.max=d.q.length-1;f.value=0;view(false);draw()
}
f.oninput=()=>{stop();draw()};epoch.onchange=draw;$('reset').onclick=()=>view(true);$('zoom').onclick=()=>view(false)
$('play').onclick=()=>{if(timer)return stop();if(f.value===f.max)f.value=0;$('play').textContent='停止';function tick(){draw();let i=+f.value;if(i>=+f.max)return stop();timer=setTimeout(()=>{f.value=i+1;tick()},1000*(d.t[i+1]-d.t[i]))}tick()}
window.onresize=()=>{camera.aspect=stage.clientWidth/stage.clientHeight;camera.updateProjectionMatrix();renderer.setSize(stage.clientWidth,stage.clientHeight);render()}
window.onresize();sel.onchange()
