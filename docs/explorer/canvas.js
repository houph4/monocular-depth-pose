'use strict';
const $ = id => document.getElementById(id);
const load = async url => {const img=new Image(); img.src=url; await img.decode(); return img};
function surface(w,h){
  const canvas=document.createElement('canvas');
  canvas.width=w; canvas.height=h;
  return canvas.getContext('2d',{willReadFrequently:true});
}
function path(ctx,points,close=false){
  ctx.beginPath();
  points.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));
  if(close)ctx.closePath();
  ctx.stroke();
}
function point(ctx,x,y,r,color){
  ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);ctx.fill();
}
const clamp=(x,min=0,max=1)=>Math.min(max,Math.max(min,x));
const night='#172028',mint='#17dfbf',gold='#ffb51b',empty='#f2f3f4';
function dragCanvas(canvas,change){
  const update=e=>{
    const b=canvas.getBoundingClientRect();
    change(clamp((e.clientX-b.x)/b.width),clamp((e.clientY-b.y)/b.height));
  };
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);update(e)};
  canvas.onpointermove=e=>{if(canvas.hasPointerCapture(e.pointerId))update(e)};
}

const poseAxes=[[127.587,80.71],[170.99,80.986],[127.964,76.061],[127.075,39.049]];
