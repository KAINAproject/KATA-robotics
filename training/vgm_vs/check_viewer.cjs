const path=require('path'),fs=require('fs'),assert=require('assert');
const {chromium}=require(path.resolve('../kaina-policy-platform/foxglove/inference-control-panel/node_modules/playwright'));
(async()=>{
const root=path.resolve(process.argv[2]),meta=JSON.parse(fs.readFileSync(root+'/site/index.json'));
const browser=await chromium.launch({headless:true,args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']});
try {
const page=await browser.newPage({viewport:{width:1312,height:950}});
const errors=[];
page.on('pageerror',e=>{console.log(e);errors.push(e.message)});
page.on('console',msg=>{if(msg.type()==='error'){console.log(msg.text());errors.push(msg.text())}});
await page.goto(process.argv[3]||'file://'+root+'/open_loop/open_loop.html',{timeout:90000});
await page.waitForFunction(()=>document.querySelector('#stage').dataset.provenFrame?.endsWith('/0')||document.querySelector('#msg').innerText.includes('エラー'),null,{timeout:90000});
console.log(await page.locator('#msg').textContent(),await page.locator('#stage').getAttribute('data-max-fk'));
await page.screenshot({path:root+'/check.png'});
assert.strictEqual(await page.locator('#stage canvas').count(),1);
assert.strictEqual(await page.locator('tbody tr').count(),meta.clips.length);
const wait=async(k,i)=>await page.waitForFunction(([k,i])=>document.querySelector('#stage').dataset.provenFrame===k+'/'+i,[k,i],{timeout:15000});
for(const c of meta.clips){
 await page.selectOption('#episode',c.key);await wait(c.key,0);
 await page.click('#worst');await wait(c.key,c.errors.indexOf(c.maximum));
 assert.strictEqual(await page.textContent('#err'),c.maximum.toFixed(1));
 await page.click('#last');await wait(c.key,c.errors.length-1);
 assert.strictEqual(await page.textContent('#err'),c.last.toFixed(1));
 await page.waitForFunction(()=>document.querySelector('#wrist').naturalWidth>0);
 console.log(c.key,'ok');
}
await page.click('[data-group="chasen"]');await wait('chasen-1100',0);
await page.selectOption('#view','all');await page.click('#play');
await page.waitForFunction(()=>document.querySelector('#frame').value>0);await page.click('#play');
await page.click('#last');await page.selectOption('#view','hand');
if(meta.options){
  const c=meta.clips.find(c=>c.key==='chasen-1100');
  for(const mode of ['before','rgb','fusion','adapted','dual']){
    await page.selectOption('#variant',mode);
    assert.strictEqual(await page.textContent('#err'),c.variants[mode].last.toFixed(1));
    assert.strictEqual(await page.inputValue('#frame'),String(c.errors.length-1));
  }
  assert.match(await page.textContent('#inputs'),/実測掌姿勢/);
  assert.match(await page.textContent('#teacher6'),/回転/);
  await page.click('#baseline');await page.click('#baseline');
  await page.click('#worst');await page.click('#last');
}
await page.screenshot({path:root+'/check-whisk.png'});
assert.deepEqual(errors,[]);
fs.writeFileSync(root+'/verification.json',JSON.stringify({webgl:true,file:process.argv[3]||'open_loop/open_loop.html',n:meta.clips.length,
 check:'all episodes: load first, worst and last; XYZ graph and playback, view switch, wrist RGB, measured FK vs Foxglove, no page errors',
 max_fk_abs:+await page.locator('#stage').getAttribute('data-max-fk'),errors},null,2));
} finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
