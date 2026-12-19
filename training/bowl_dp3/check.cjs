const {chromium}=require(require('path').resolve(__dirname,'../../../kaina-policy-platform/foxglove/inference-control-panel/node_modules/playwright'))
;(async()=>{
 const b=await chromium.launch({executablePath:process.env.CHROME || process.env.HOME+'/.cache/ms-playwright/chromium_headless_shell-1194/chrome-linux/headless_shell',args:['--no-sandbox','--enable-unsafe-swiftshader','--use-angle=swiftshader']})
 try{
 const p=await b.newPage({viewport:{width:1360,height:960}}),errors=[]
 p.on('pageerror',e=>errors.push(e.message))
 await p.goto('file://'+process.cwd()+'/open_loop/viewer.html')
 const result=await p.evaluate(()=>{
   const s=document.querySelector('#episode'),f=document.querySelector('#frame')
   let frames=0
   for(let i=0;i<s.options.length;i++){
     s.value=i;s.onchange()
     for(const k of [0,Math.max(0,+f.max-3),+f.max]){
       f.value=k;f.oninput()
       if(!document.querySelector('#error').textContent.includes('mm'))throw Error('missing error panel')
       frames++
     }
   }
   const model=document.querySelector('#epoch')
   if(model.querySelector('[value=shared]')){
     model.value='shared';model.onchange()
     model.selectedIndex=0;model.onchange()
   }
   s.value=0;s.onchange();f.value=+f.max-3;f.oninput()
   return {episodes:s.options.length,frames}
 })
 if(errors.length||result.episodes!==Number(process.argv[2]||42))throw Error(JSON.stringify({errors,result}))
 await p.screenshot({path:'open_loop/preview.png',fullPage:true})
 console.log(result)
 }finally{await b.close()}
})()
