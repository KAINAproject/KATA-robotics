import * as T from 'three'
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js'
import {Kinematics,originMatrix} from '../../foxglove/src/model.ts'
const $=id=>document.getElementById(id), stage=$('stage'), f=$('frame'), sel=$('episode'), method=$('method')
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
const colors=['#74afff','#5ce4c3','#ffad74','#d495ff']
const dots=colors.map((color,i)=>{
 const obj=new T.Mesh(new T.SphereGeometry(i===1?.004:.003,18,12),new T.MeshBasicMaterial({color,depthTest:false,transparent:true}))
 obj.renderOrder=i+5;scene.add(obj);return obj
})
let d,pts,timer
function view(wide){
 const center=new T.Vector3(...d.goal)
 controls.target.copy(center).add(wide?new T.Vector3(-.19,0,.15):new T.Vector3(.025,0,.015))
 camera.position.copy(controls.target).add(wide?new T.Vector3(.83,-.85,.5):new T.Vector3(.15,d.hand?.24:-.24,.19))
 controls.update()
}
function chart(canvas,values,label,i){
 const ctx=canvas.getContext('2d'),w=canvas.width=870,h=canvas.height=170
 const flat=values.flat(),lo=Math.min(...flat),hi=Math.max(...flat),x=j=>117+735*d.t[j]/d.t.at(-1),y=v=>148-93*(v-lo)/(hi-lo||1)
 ctx.font='21px system-ui';ctx.fillStyle='#b4c9dc';ctx.fillText(label,5,21)
 for(const v of [lo,hi])ctx.fillText(v.toFixed(label==='mm'?1:3),5,y(v)+5)
 ctx.strokeStyle='#56728c';ctx.beginPath();ctx.moveTo(x(i),6);ctx.lineTo(x(i),160);ctx.stroke()
 if(d.cut>=0){ctx.setLineDash([6,4]);ctx.strokeStyle='#5ce4c3';ctx.beginPath();ctx.moveTo(x(d.cut),8);ctx.lineTo(x(d.cut),155);ctx.stroke();ctx.setLineDash([])}
 values.forEach((a,k)=>{ctx.strokeStyle=colors[[2,3,1,0][k]];ctx.lineWidth=3;ctx.beginPath();a.forEach((v,j)=>ctx.lineTo(x(j),y(v)));ctx.stroke()})
}
function draw(){
 const i=+f.value,p=d[method.value],q=d.dp3_4
 const tf=kin.positions(new Map(robot.jointNames.map((k,j)=>[k,d.q[i][j]])))
 robot.links.forEach((l,j)=>{links[j].matrix.copy(tf.get(l.name)||new T.Matrix4());links[j].matrixWorldNeedsUpdate=true})
 const pos=kin.ee(tf)[d.hand]
 if(new T.Vector3(...pos).distanceTo(new T.Vector3(...d.hold[i]))>.00005)throw Error('FK mismatch')
 const buf=new Float32Array(3072)
 for(let j=0;j<3072;j++)buf[j]=pts[i*3072+j]*.001
 cloud.geometry.setAttribute('position',new T.BufferAttribute(buf,3))
 ;[pos,d.goal,p[i],q[i]].forEach((pt,k)=>dots[k].position.set(...pt))
 const error=arr=>arr.map(pt=>Math.hypot(...pt.map((v,k)=>v-d.goal[k]))*1000)
 const pe=error(p),qe=error(q)
 $('score').innerHTML='<b>選択 '+pe[i].toFixed(1)+' mm</b>　<span style="color:#d495ff">DP3 '+qe[i].toFixed(1)+' mm</span>'
 $('time').textContent=d.t[i].toFixed(2)+' 秒　'+(i+1)+' / '+d.q.length
 $('msg').textContent=d.name+'　'+(d.hand?'左手':'右手')+'　'+(d.cut<0?'切替なし':i<d.cut?'切替前':i===d.cut?'VS切替時':'切替後')+'　'+(d.img[i]?'':'手首画像なし')
 $('wrist').hidden=!d.img[i];if(d.img[i])$('wrist').src='data:image/jpeg;base64,'+d.img[i]
 const cs=document.querySelectorAll('aside canvas')
 chart(cs[0],[pe,qe],'mm',i)
 for(let j=0;j<3;j++)chart(cs[j+1],[p.map(a=>a[j]),q.map(a=>a[j]),p.map(()=>d.goal[j]),d.hold.map(a=>a[j])],'XYZ'[j]+' (m)',i)
 stage.dataset.shown=d.key+'/'+i
 render()
}
function stop(){clearTimeout(timer);timer=null;$('play').textContent='再生'}
scenes.forEach((e,i)=>sel.add(new Option((e.split==='test'?'テスト':'検証')+'　'+e.name+'　EP '+e.ep,i)))
sel.onchange=()=>{
 stop();d=scenes[sel.value];pts=new Int16Array(Uint8Array.from(atob(d.pts),c=>c.charCodeAt(0)).buffer)
 const R=new T.Matrix4().set(...d.R[0],0,...d.R[1],0,...d.R[2],0,0,0,0,1)
 cloud.position.set(...d.c);cloud.quaternion.setFromRotationMatrix(R)
 const mount=new T.Matrix4().set(...d.mount.flat())
 cam.position.setFromMatrixPosition(mount);cam.quaternion.setFromRotationMatrix(mount)
 grid.position.copy(cloud.position).add(new T.Vector3(0,0,d.floor).applyMatrix4(R));grid.quaternion.copy(cloud.quaternion);grid.rotateX(Math.PI/2)
 f.max=d.q.length-1;f.value=Math.max(0,d.cut);$('switch').disabled=d.cut<0;view(false);draw()
}
f.oninput=()=>{stop();draw()};method.onchange=draw;$('reset').onclick=()=>view(true);$('zoom').onclick=()=>view(false)
$('switch').onclick=()=>{stop();f.value=d.cut;draw()};$('last').onclick=()=>{stop();f.value=f.max;draw()}
$('play').onclick=()=>{if(timer)return stop();if(f.value===f.max)f.value=0;$('play').textContent='停止';function tick(){draw();let i=+f.value;if(i>=+f.max)return stop();timer=setTimeout(()=>{f.value=i+1;tick()},1000*(d.t[i+1]-d.t[i]))}tick()}
window.onresize=()=>{camera.aspect=stage.clientWidth/stage.clientHeight;camera.updateProjectionMatrix();renderer.setSize(stage.clientWidth,stage.clientHeight);render()}
window.onresize();sel.onchange()
