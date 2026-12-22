// Minimal viewer page: decodes the Sea3D stream (same packets as the USB link) into a canvas.
#pragma once
static const char PAGE[] = R"HTML(<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Sea3D-RP2040</title></head>
<body style="margin:0;background:#111;color:#bbb;font:13px monospace;text-align:center">
<canvas id="c" width="160" height="120" style="width:min(96vw,640px);image-rendering:pixelated;margin-top:10px;cursor:grab"></canvas>
<div id="s">connecting...</div><div>drag to orbit, W/S zoom, A/D turn, keys 0-4 = number of point lights</div>
<script>
const c=document.getElementById('c'),g=c.getContext('2d'),S=document.getElementById('s');
let img=null,keys=0,dx=0,dy=0,frames=0,bytes=0,t0=performance.now(),st={};
const KB={w:0,a:1,s:2,d:3,q:4,e:5,ArrowUp:6,ArrowDown:7,ArrowLeft:8,ArrowRight:9,Shift:10};
onkeydown=e=>{if(e.key in KB)keys|=1<<KB[e.key];else if(e.key.length==1)fetch('/key?c='+encodeURIComponent(e.key));};
onkeyup=e=>{if(e.key in KB)keys&=~(1<<KB[e.key]);};
let drag=false;c.onmousedown=()=>drag=true;onmouseup=()=>drag=false;onmousemove=e=>{if(drag){dx+=e.movementX;dy+=e.movementY;}};
let last='';setInterval(()=>{const q='k='+keys+'&x='+dx+'&y='+dy;if(q!=last||dx||dy){fetch('/in?'+q);last=q;dx=dy=0;}},70);
function rle(b,p,n,u){const o=new Uint8Array(n*u);let k=0;while(k<o.length){if(p>=b.length)return null;const h=b[p++];
 if(h<128){const m=(h+1)*u;if(p+m>b.length)return null;o.set(b.subarray(p,p+m),k);p+=m;k+=m;}
 else{if(p+u>b.length)return null;for(let r=h-125;r>0;r--){for(let j=0;j<u;j++)o[k+j]=b[p+j];k+=u;}p+=u;}}return[o,p];}
function band(f,y0,rows,w,h,px){if(!img||img.width!=w||img.height!=h){c.width=w;c.height=h;img=g.createImageData(w,h);}
 const d=img.data;let q=y0*w*4;const cf=f&15;
 for(let i=0;i<rows*w;i++,q+=4){let r,gg,b;if(cf==0){const v=px[2*i]|px[2*i+1]<<8;r=v>>8&248;gg=v>>3&252;b=v<<3&248;}
  else{const v=px[i];if(cf==1){r=v&224;gg=v<<3&224;b=v<<6&192;}else if(cf==2){r=(v>>4&3)*85;gg=(v>>2&3)*85;b=(v&3)*85;}else r=gg=b=v;}
  d[q]=r;d[q+1]=gg;d[q+2]=b;d[q+3]=255;}}
async function run(){const rd=(await fetch('/stream')).body.getReader();let buf=new Uint8Array(0);
 for(;;){const{value,done}=await rd.read();if(done)break;bytes+=value.length;
  const nb=new Uint8Array(buf.length+value.length);nb.set(buf);nb.set(value,buf.length);buf=nb;let p=0;
  for(;;){while(p+1<buf.length&&!(buf[p]==83&&buf[p+1]==51))p++;if(p+20>buf.length)break;
   const v=new DataView(buf.buffer,buf.byteOffset+p),t=buf[p+2],f=buf[p+3],y0=v.getUint16(6,1),rows=v.getUint16(8,1),
   w=v.getUint16(10,1),h=v.getUint16(12,1),fl=v.getUint16(14,1),len=v.getUint32(16,1);
   if(t==2){if(p+20+len>buf.length)break;try{st=JSON.parse(new TextDecoder().decode(buf.subarray(p+20,p+20+len)));}catch(e){}p+=20+len;continue;}
   if(t!=1){p+=2;continue;}const u=(f&15)==0?2:1;let px,end;
   if(f>>4){const r=rle(buf,p+20,rows*w,u);if(!r)break;[px,end]=r;}else{if(p+20+len>buf.length)break;px=buf.subarray(p+20,p+20+len);end=p+20+len;}
   band(f,y0,rows,w,h,px);p=end;if(fl&1){g.putImageData(img,0,0);frames++;}}
  buf=buf.slice(p);
  const n=performance.now();if(n-t0>1000){S.textContent=(frames*1000/(n-t0)).toFixed(1)+' fps  '+(bytes/1.024/(n-t0)).toFixed(0)+' KB/s  render '+
   ((st.r0||0)/1000).toFixed(1)+' ms  tris '+(st.drawn||0)+'  '+(st.mhz||'')+' MHz';frames=0;bytes=0;t0=n;}}
 S.textContent='stream closed';}
run();
</script></body></html>)HTML";
