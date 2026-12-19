require("./register-ts");
const test = require("node:test");
const assert = require("node:assert/strict");
const { boxColor, boxTracker, kettleSurface, project } = require("../src/exhibition.ts");
const { targets } = require("../src/placement.json");

test("D435 projection matches all placement reference points", () => {
  for (const {xyz, center} of targets)
    assert.deepEqual(project(...xyz).map(x => +x.toFixed(2)), center);
});

const obj = {id:"kettle",label:"やかん",position_m:[.53,.26,-.36],
  bounds_m:[[.47,.19,-.43],[.59,.33,-.29]],orientation_xyzw:[0,0,0,1],orientation_constraint:"full"};
const table = [[1,0,0,0],[0,1,0,0],[0,0,1,-.445],[0,0,0,1]];

test("use the 3D orientation and position rules for exhibition colors", () => {
  assert.equal(boxColor(obj),"#44ef83");
  assert.equal(boxColor({...obj,orientation_constraint:"axis_only"}),"#ffd54a");
  assert.equal(boxColor({...obj,orientation_source:"last_seen"}),"#ffd54a");
  assert.equal(boxColor({...obj,position_recognized:false}),"#ff4848");
});

test("keep lost tabletop tools red while tracked and hide floating estimates", () => {
  const track = boxTracker();
  const lost = {...obj,position_source:"last_seen"};
  for (const stamp of ["1000000000","9000000000"]) {
    const [box] = track({timestamp_ns:stamp,objects:[lost]},undefined,table);
    assert.equal(box.color,"#ff4848");
    assert.equal(box.seen,false);
  }
  const high = {...lost,bounds_m:[[.47,.19,-.32],[.59,.33,-.18]]};
  assert.deepEqual(track({objects:[high]},undefined,table),[]);
  assert.deepEqual(track({objects:[]},undefined,table),[]);
});

test("kettle bounds reject disconnected reflections and sparse depth", () => {
  const pixels = new Uint8Array(160*90);
  pixels[100] = 1;
  for(let y=20;y<26;y++) pixels.fill(1,160*y+40,160*y+50);
  assert.deepEqual(kettleSurface(pixels),{left:315,top:155,right:397,bottom:205});
  assert.equal(kettleSurface(new Uint8Array(160*90)),undefined);
});

test("reuse the fitted kettle rectangle when the same kettle is lost", () => {
  const track = boxTracker(), timestamp_ns = "3000000000", points = [];
  for(let x=480;x<575;x+=4) for(let y=210;y<310;y+=4) points.push(x,y,-360);
  const depth = {timestamp_ns,cloud:{count:points.length/3,
    xyz_mm_le:Buffer.from(new Int16Array(points).buffer).toString("base64")}};
  const [seen] = track({timestamp_ns,objects:[obj]},depth,table);
  const [lost] = track({timestamp_ns,objects:[{...obj,position_recognized:false}]},undefined,table);
  assert.deepEqual(lost,{...seen,color:"#ff4848",seen:false});
  assert.notEqual(seen.w,boxTracker()({objects:[obj]})[0].w);
});
