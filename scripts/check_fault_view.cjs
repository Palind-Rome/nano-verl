const {chromium}=require("playwright"), assert=require('node:assert/strict');
(async()=>{
const b=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||process.env.HOME+'/.cache/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-linux64/chrome-headless-shell'});
try{
 const p=await b.newPage({viewport:{width:1220,height:840},deviceScaleFactor:1.5});
 p.setDefaultTimeout(6000);
 const errors=[];p.on('pageerror',e=>errors.push(e.message));
 const l=x=>p.locator(x);
 const shot=async(id,name)=>l(id).screenshot({path:process.argv[3]+'/'+name+'.png'});
 await p.goto(process.argv[2]);
 const open=async name=>{await l('#runs-body tr').filter({hasText:name}).getByRole('button').click();await l('#tab-results').click()};
 await open('cpu-baseline');
 await l('#diagnosis button').first().waitFor();
 await shot('#diagnosis','diagnosis');
 await l('#diagnosis button').first().click();
 await l('tr.rejected:focus').waitFor();
 assert.equal(await l('#trace-step').inputValue(),'7');
 assert.equal(await l('#samples-body tr').count(),6);
 assert.equal(await l('#include-uncommitted').isChecked(),true);
 const t=await l('tr.rejected').innerText();console.log(t);
 assert.match(t,/ack_rejected/);assert.match(t,/1 \/ —/);
 await shot('.event-panel','events');
 await l('tr.rejected button').click();
 await l('#samples-body tr').first().waitFor();
 await p.setViewportSize({width:390,height:800});
 await shot('#diagnosis','mobile');
 await l('#tab-list').click();await open('gsm42');
 await l('#samples-body tr').first().waitFor();
 assert.equal(await l('#diagnosis').isVisible(),false);
 assert.deepEqual(errors,[]);console.log('PASS');
}finally{await b.close()}
})()
