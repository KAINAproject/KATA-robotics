const path=require('path'),assert=require('assert')
const {chromium}=require(path.resolve('../../../kaina-policy-platform/foxglove/inference-control-panel/node_modules/playwright'))
;(async()=>{
 const browser=await chromium.launch({headless:true,args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']})
 try{
 const page=await browser.newPage({viewport:{width:1320,height:900}})
 const errors=[]
 page.on('pageerror',e=>{console.error(e.message);errors.push(e.message)})
 await page.goto('file://'+path.resolve('viewer.html'),{timeout:90000})
 await page.waitForFunction(()=>document.querySelector('#stage').dataset.shown,null,{timeout:25000})
 await page.screenshot({path:'viewer.png'})
 assert.equal(await page.locator('#episode option').count(),40)
 for(let i=0;i<40;i++){
   await page.selectOption('#episode',String(i))
   await page.evaluate(()=>document.querySelector('#last').click())
   const [shown,max]=await page.evaluate(()=>[document.querySelector('#stage').dataset.shown,document.querySelector('#frame').max])
   assert(shown.endsWith('/'+max))
   console.log(i,shown)
 }
 for(let k of ['memory','guided4','hold','vs'])await page.selectOption('#method',k)
 await page.click('#reset');await page.click('#play')
 await page.waitForFunction(()=>Number(document.querySelector('#frame').value)>0)
 assert.deepEqual(errors,[])
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)})
