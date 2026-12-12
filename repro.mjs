import { createServer } from './server/index.js';
const { app } = await createServer({ seed: false });
const srv = app.listen(0);
await new Promise(r => srv.once('listening', r));
const base = `http://127.0.0.1:${srv.address().port}`;
const login = await fetch(base + '/api/auth/login', {method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({email:'adjuster@insureclaim.io',pin:'4242'})});
const cookie = login.headers.get('set-cookie').split(';')[0];
const c = await (await fetch(base + '/api/claims', {method:'POST',headers:{'content-type':'application/json',cookie},body:JSON.stringify({policyholder:'X',policyNumber:'P1',vehicle:{make:'A',model:'B',year:2020},incidentAt:new Date().toISOString(),view:'front'})})).json();
const width=240,height=160;const data=new Uint8Array(width*height*4);
for(let y=0;y<height;y++)for(let x=0;x<width;x++){const i=(y*width+x)*4;data[i]=40+Math.round((y/height)*25);data[i+1]=70+Math.round((y/height)*30);data[i+2]=120+Math.round((y/height)*40);data[i+3]=255;}
for(let y=72;y<115;y++)for(let x=28;x<81;x++){const i=(y*width+x)*4;const s=((x*7+y*13)%2)*120;data[i]=Math.min(255,150+s);data[i+1]=Math.min(255,145+s);data[i+2]=Math.min(255,140+s);}
const res = await fetch(`${base}/api/claims/${c.claim.id}/assess`, {method:'POST',headers:{'content-type':'application/json',cookie},body:JSON.stringify({image:{width,height,data:Buffer.from(data).toString('base64')},view:'front'})});
console.log('STATUS', res.status, (await res.text()).slice(0,300));
srv.close();
