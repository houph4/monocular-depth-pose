'use strict';
const datasets={lmo:'LM-O',tudl:'TUD-L',ycbv:'YCB-V'};
const inputs={target16:'16 samples',matched25:'Dispersed'};
const names={measured:'Measured only',ours:'Ours · MoGe-3-L',ours_dp:'Ours · Depth Pro 2-L',
  any2full:'Any2Full-L',spatial:'Spatial interpolation',promptda:'PromptDA + NN',
  priorda:'PriorDA · DA2-L',priorda_shared:'PriorDA · MoGe-3-L',ldcm:'LDCM'};
let colors=palettes.viridis;
const errors=palettes.magma, diverge=palettes.RdBu_r;
function rgb(x,palette=colors){
  return palette[Math.round(clamp(x)*255)];
}
function gradient(palette){
  return 'linear-gradient(to right,'+palette.map(c=>'rgb('+c.join(',')+')').join(',')+')';
}
function applyPalette(){
  colors=palettes[$('colormap').value];
  const style=document.documentElement.style;
  style.setProperty('--map',gradient(colors));
  style.setProperty('--error',gradient(errors));
  style.setProperty('--signed',gradient(diverge));
}
applyPalette();
function modes(id,options,current,callback){
  const root=$(id);root.replaceChildren();
  for(let [key,name] of Object.entries(options)){
    const b=document.createElement('button');
    b.textContent=name;b.dataset.key=key;
    b.setAttribute('aria-pressed',key===current);
    b.onclick=()=>{
      for(const btn of root.children) btn.setAttribute('aria-pressed',b===btn);
      callback(key)
    };
    root.append(b);
  }
}
function axes(ctx,a){
  for(let i=1;i<=3;i++){
    ctx.strokeStyle=['','#ff5537','#4ef655','#3f86ff'][i];path(ctx,[a[0],a[i]]);
  }
}
function text(g,s,x,y,c,font,align='left'){
  g.font=font;g.fillStyle=c;g.textAlign=align;g.fillText(s,x,y)
}
const W=300,H=171, maps={};
for(const [key,str] of Object.entries(dragon.fields)){
  maps[key]=new Uint16Array(Uint8Array.from(atob(str),c=>c.charCodeAt(0)).buffer);
}
maps.inc=Int32Array.from(maps.completed,(d,i)=>d-maps.base[i]);
let px=93,py=105,field='completed',photo;
const mapValues={frame:'RGB',raw:'Raw prior',aligned:'Aligned prior',base:'Interpolation',inc:'Shape increment',completed:'Completed depth'};
const inspector={};
async function prepareMaps(){
  photo=await load(dragon.frame);
  inspector.frame=photo;
  colorFields();
}
function colorFields(){
  for(const [key,values] of Object.entries(maps)){
    const c=surface(W,H),arr=c.createImageData(W,H),d=arr.data;
    for(let i=0;i<values.length;i++)if(maps.completed[i]){
      const value=values[i]/10000, v=key==='inc'?(value+.25)/.5:(value-.75)/.5;
      d.set(rgb(v,key==='inc'?diverge:colors),i*4);d[i*4+3]=255;
    }
    c.putImageData(arr,0,0);
    inspector[key]=c.canvas;
  }
  drawOverview();
  showPixel(px,py)
}
function drawOverview(){
  for(const id of ['anchors','completed','estimate']){
    const c=$(id).getContext('2d');
    c.save();c.scale(3,3);c.fillStyle=empty;c.fillRect(0,0,W,H);
    c.drawImage(id==='completed'?inspector.completed:photo,0,0);
    if(id==='anchors'){
      for(const [x,y] of dragon.anchors){
        point(c,x+.5,y+.5,3.6,night);point(c,x+.5,y+.5,2.65,gold);
      }
    }else if(id==='estimate'){
      c.lineJoin='round';c.lineWidth=3.4;c.strokeStyle='#0b162a99';
      dragon.pose.forEach(p=>path(c,p,true));
      c.strokeStyle=mint;c.lineWidth=1.9;
      dragon.pose.forEach(p=>path(c,p,true));
      c.lineWidth=2.5;axes(c,poseAxes);
    }
    c.restore();
  }
}
$('colormap').onchange=()=>{
  applyPalette();
  if(photo)colorFields();
  if(window.exampleReady)recolorExamples();
};
function showPixel(x,y){
  if(!photo)return;
  px=clamp(Math.floor(x),0,W-1);py=clamp(Math.floor(y),0,H-1);
  if(!maps.completed[py*W+px]){
    let d=Infinity,nearest;
    maps.completed.forEach((v,i)=>{
      if(!v)return;
      const dist=(px-i%W)**2+(py-Math.floor(i/W))**2;
      if(dist<d){d=dist;nearest=i}
    });
    px=nearest%W;py=Math.floor(nearest/W)
  }
  const i=py*W+px, c=$('probe').getContext('2d');
  c.save();c.scale(3,3);c.fillStyle=empty;c.fillRect(0,0,W,H);
  c.drawImage(inspector[field],0,0);
  c.strokeStyle='#7e88928c';c.lineWidth=.46;dragon.mask.forEach(p=>path(c,p,true));
  c.strokeStyle='#0b1e2888';c.lineWidth=1.5;path(c,[[0,py+.5],[W,py+.5]]);
  c.strokeStyle='white';c.lineWidth=.7;c.setLineDash([3,2]);path(c,[[0,py+.5],[W,py+.5]]);
  for(const [x,y] of dragon.anchors){
    point(c,x+.5,y+.5,2.55,night);point(c,x+.5,y+.5,1.87,gold);
  }
  c.setLineDash([]);c.lineWidth=3;c.strokeStyle=night;c.beginPath();c.arc(px+.5,py+.5,4.1,0,2*Math.PI);c.stroke();
  c.lineWidth=1.45;c.strokeStyle='white';c.stroke();point(c,px+.5,py+.5,1.3,'#ff512a');
  c.restore();
  $('sample').textContent=field==='frame'?'TUD-L  /  Scene 01  /  Frame 1166':mapValues[field]+'   '+(maps[field][i]/10000).toFixed(4)+' m';
  $('xy').textContent='x '+(px+304)+'  /  y '+(py+176);
  $('ramp').style.background=field==='frame'?'transparent':field==='inc'?'var(--signed)':'var(--map)';
  $('low').textContent=field==='frame'?'RGB':field==='inc'?'−250 mm':'0.75 m';
  $('high').textContent=field==='frame'?'':field==='inc'?'+250 mm':'1.25 m';
  $('base').textContent=(maps.base[i]/10000).toFixed(4)+' m';
  $('delta').textContent=(Math.abs(maps.inc[i])/10000).toFixed(4)+' m';
  $('sign').textContent=maps.inc[i]<0?'−':'+';
  $('value').textContent=(maps.completed[i]/10000).toFixed(4)+' m';
  const measured=dragon.anchors.some(([a,b])=>a===px&&b===py);
  $('why').textContent=measured?'This is a measured pixel. The adapter retains its sensor depth.':maps.inc[i]===0?'The two depths agree at display precision.':
    'At this pixel, the monocular shape term places the surface '+(Math.abs(maps.inc[i])/10).toFixed(1)+' mm '+(maps.inc[i]<0?'closer to':'farther from')+' the camera than interpolation alone.';
  drawProfile()
}
function drawProfile(){
  const c=$('profile').getContext('2d'),X=x=>74+x*2.8,Y=z=>clamp(36+(z-7750)*.082,36,385);
  c.fillStyle='#fff';c.fillRect(0,0,940,460);
  for(let z=8000;z<=12000;z+=1000){
    c.strokeStyle='#dbe1de';c.lineWidth=2;path(c,[[74,Y(z)],[914,Y(z)]]);
    text(c,(z/10000).toFixed(1),60,Y(z)+8,'#49676a','25px Consolas','right')
  }
  text(c,'m',34,26,'#49676a','24px Consolas');
  for(let x=320;x<600;x+=50)text(c,String(x),X(x-304),421,'#49676a','24px Consolas','center');
  text(c,'x  (px)',490,457,'#49676a','23px Consolas','center');
  c.save();c.beginPath();c.rect(74,36,840,349);c.clip();
  const series=[['base','#c46724'],['completed','#2362a2']];
  for(const [key,color] of series){
    c.strokeStyle=color;c.lineWidth=4;c.lineJoin='round';let run=[];
    for(let x=0;x<=W;x++){
      const d=maps[key][W*py+x];
      if(!d||x===W){if(run.length)path(c,run);run=[]}else run.push([X(x),Y(d)])
    }
  }
  c.restore();c.strokeStyle='#152f36';c.lineWidth=2;c.setLineDash([5,6]);path(c,[[X(px),28],[X(px),385]]);c.setLineDash([]);
  for(const [key,color] of series){
    const v=maps[key][W*py+px],y=Y(v);point(c,X(px),y,10,'white');point(c,X(px),y,7,color);
    if(y===36||y===385)text(c,y===36?'↑':'↓',X(px)+12,y+5,color,'bold 25px Arial')
  }
}
modes('fields',mapValues,field,key=>{field=key;showPixel(px,py)});
dragCanvas($('probe'),(x,y)=>showPixel(W*x,H*y));
$('probe').onkeydown=e=>{
  const dir={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
  if(dir){e.preventDefault();showPixel(px+dir[0],py+dir[1])}
};
$('reset').onclick=()=>showPixel(93,105);

// Two estimates on the same observation, paired with their own depth maps.
let ds='tudl',kind='target16',example,layer='depth',pictures={},generation=0;
const sides=['first','second'];
const imageColor=(img,palette)=>{
  const c=surface(img.width,img.height);c.drawImage(img,0,0);
  const frame=c.getImageData(0,0,img.width,img.height), data=frame.data;
  const table=Array.from({length:256},(_,i)=>i?rgb((i-1)/254,palette):[242,243,244]);
  for(let i=0;i<data.length;i+=4)data.set(table[data[i]],i);
  c.putImageData(frame,0,0);return c.canvas
};
function paintFrame(canvas,img,bbox){
  canvas.width=img.width;canvas.height=img.height;
  const ctx=canvas.getContext('2d');ctx.drawImage(img,0,0);
  const [x,y,w,h]=bbox;
  ctx.lineWidth=6;ctx.strokeStyle='#091124b0';ctx.strokeRect(x,y,w,h);
  ctx.lineWidth=3;ctx.strokeStyle=gold;ctx.strokeRect(x,y,w,h)
}
async function selectExample(){
  const stamp=++generation;
  example=cases.find(x=>x.ds===ds&&x.kind===kind);
  const item=example,pics={};
  window.exampleReady=false;
  pics.raw={};
  const requests=[load(item.photo).then(pic=>pics.photo=pic)];
  for(const [key,obj] of Object.entries(item.models)){
    for(const type of ['depth','error'])if(obj[type])
      requests.push(load(obj[type]).then(img=>pics.raw[key+type]=img));
  }
  const scene=item.scene;
  if(scene)requests.push(Promise.all([scene.rgb,...scene.maps].map(load)).then(all=>pics.scene=all));
  await Promise.all(requests);
  if(generation!==stamp)return;
  pictures=pics;
  $('scene').hidden=!scene;
  if(scene){
    $('near').textContent=scene.lo.toFixed(2)+' m';$('far').textContent=scene.hi.toFixed(2)+' m';
    $('frameid').textContent=datasets[ds]+'  /  '+item.id.split('_').slice(1,3).join(' · ');
  }
  $('targetid').textContent=item.id+'  ·  '+item.n.toLocaleString('en-US')+' samples';
  for(const [i,id] of sides.entries()){
    const opt=$(id);opt.replaceChildren();
    for(let key of Object.keys(names))if(item.models[key])opt.add(new Option(names[key],key));
    opt.value=i?'ours':scene?'priorda_shared':'measured';
    opt.onchange=renderExample
  }
  $('split').value=50;
  layer=scene?'depth':'error';
  modes('layers',scene?{depth:'Depth',error:'Absolute error',input:'Samples'}:{error:'Absolute error',input:'Samples'},layer,key=>{layer=key;renderExample()});
  recolorExamples();window.exampleReady=true;
}
function recolorExamples(){
  const src=pictures.scene;
  if(src) ['sceneRGB','sceneMG','sceneDP'].forEach((id,i)=>paintFrame($(id),i?imageColor(src[i],colors):src[0],example.scene.box));
  for(const [key,img] of Object.entries(pictures.raw)){
    pictures[key]=imageColor(img,key.endsWith('error')?errors:colors);
  }
  renderExample();
}
function drawPose(ctx,key,color){
  const m=example.models[key];
  ctx.save();ctx.scale(810/example.w,810/example.h);ctx.drawImage(pictures.photo,0,0);
  ctx.translate(.5,.5);
  const u=example.w/810;
  ctx.lineJoin='round';
  ctx.lineWidth=8*u;ctx.strokeStyle='#011424bb';m.p.forEach(p=>path(ctx,p,true));
  ctx.lineWidth=5*u;ctx.strokeStyle=color;m.p.forEach(p=>path(ctx,p,true));
  ctx.lineWidth=3.8*u;ctx.setLineDash([13*u,9*u]);ctx.strokeStyle='white';
  ctx.shadowBlur=4;ctx.shadowColor='#000';example.truth.forEach(p=>path(ctx,p,true));
  ctx.setLineDash([]);ctx.shadowBlur=0;ctx.lineWidth=6*u;axes(ctx,m.a);
  ctx.restore()
}
function drawSplit(){
  const c=$('wipe').getContext('2d'), f=Number($('split').value)*8.1;
  c.clearRect(0,0,810,810);
  drawPose(c,$('second').value,mint);
  c.save();c.beginPath();c.rect(0,0,f,810);c.clip();drawPose(c,$('first').value,gold);c.restore();
  if(f>1&&f<809){
    c.strokeStyle='white';c.lineWidth=3;path(c,[[f,0],[f,810]]);
    point(c,f,405,28,'white');c.strokeStyle=night;c.lineWidth=3;
    path(c,[[f-6,396],[f-15,405],[f-6,414]]);path(c,[[f+6,396],[f+15,405],[f+6,414]]);
  }
}
function renderExample(){
  drawSplit();
  let sparse=false;
  sides.forEach((id,i)=>{
    const key=$(id).value, m=example.models[key], c=$('depth'+i).getContext('2d');
    c.fillStyle=empty;c.fillRect(0,0,450,450);
    if(layer==='input'||key==='measured'){
      sparse=true;c.drawImage(pictures.photo,0,0,450,450);
      c.fillStyle='#0b1e284f';c.fillRect(0,0,450,450);
      for(const [x,y] of example.input)point(c,(x+.5)*450/example.w,(y+.5)*450/example.h,example.n>20?1.65:4.5,gold);
    }else c.drawImage(pictures[key+layer],0,0,450,450);
    const desc=m.mae===undefined?'Measured':m.mae.toFixed(1)+' mm MAE';
    $('stats'+i).innerHTML='<b>'+m.ar.toFixed(1)+'% AR</b><span>'+desc+'</span>';
    $('depth'+i).setAttribute('aria-label',names[key]+' '+(key==='measured'?'sample locations':layer));
  });
  $('palette').parentElement.style.display=layer==='input'?'none':'flex';
  $('palette').style.background=layer==='depth'?'var(--map)':'var(--error)';
  $('scale0').textContent=layer==='depth'?example.scale[0].toFixed(2)+' m':'0 mm';
  $('scale1').textContent=layer==='depth'?example.scale[1].toFixed(2)+' m':'50 mm';
  $('support').textContent=(sparse?'Gold points mark the retained measurements. ':'')+(layer==='input'?'Both methods use the same samples.':layer==='depth'?'Both depth maps use the sensor’s target range.':'Errors use held-out sensor pixels. Light gray marks unscored pixels.');
  const a=example.models[$('first').value],b=example.models[$('second').value];
  const delta=b.ar-a.ar;
  const notes=example.scene?'Native WAPR inference.':'75% gap with pose refinement on retained depth.';
  $('caption').textContent=notes+' '+(Math.abs(delta)<.05?'The two poses have the same recall at displayed precision.':(delta>0?names[$('second').value]:names[$('first').value])+' scores '+Math.abs(delta).toFixed(1)+' percentage points higher on this target.')+' The full-list evaluation covers '+summary.paired[ds].n.toLocaleString('en-US')+' targets on '+datasets[ds]+'.'
}
$('swap').onclick=()=>{
  const a=$('first'),b=$('second');[a.value,b.value]=[b.value,a.value];renderExample()
};
$('split').oninput=drawSplit;
modes('datasets',datasets,ds,v=>{ds=v;selectExample()});
modes('layouts',{...inputs,gain:'Gap · gain',loss:'Gap · loss'},kind,v=>{kind=v;selectExample()});

// Ranking uses the printed table. Layout effects use the paired score records.
let test='tudl',layout='target16',order='ar_percent';
const signed=v=>(v>0?'+':'')+v.toFixed(2);
function rankings(){
  const rows=summary.table.filter(x=>x.dataset===test&&x.condition===layout);
  const rank=$('rank');
  const sorted=rows.slice().sort((a,b)=>order==='ar_percent'?b.ar_percent-a.ar_percent:(a.mae_mm||Infinity)-(b.mae_mm||Infinity));
  rank.innerHTML='<div class="rankrow"><b>Method</b><button data-sort="mae_mm">MAE (mm) ↓</button><button data-sort="ar_percent">Pose AR (%) ↑</button></div>';
  rank.querySelectorAll('button').forEach(b=>{
    b.className=b.dataset.sort===order?'active':'';
    b.setAttribute('aria-pressed',b.dataset.sort===order);
    b.onclick=()=>{order=b.dataset.sort;rankings();rank.querySelector('.active').focus({preventScroll:true})}
  });
  plotPairs(test,layout);
  const top=Math.max(...rows.map(r=>+r.mae_mm));
  for(let row of sorted){
    const el=document.createElement('div');
    el.className='rankrow'+(row.method==='Ours'?' highlight':'');
    const meter=(v,max)=>'<div class="meter"><div><i style="width:'+(v/max*100)+'%"></i></div>'+(v||'—')+'</div>';
    el.innerHTML='<div><b>'+row.method+'</b><span>'+row.prior+'</span></div>'+meter(row.mae_mm,top)+meter(row.ar_percent,100);
    rank.append(el)
  }
  const get=method=>rows.find(r=>r.method===method&&r.prior==='MoGe-3-L');
  const a=get('PriorDA'),b=get('Ours');
  $('comparison').textContent=datasets[test]+' · '+summary.paired[test].n.toLocaleString('en-US')+' targets. With the same fast MoGe-3-L predictions, the adapter changes MAE by '+signed(b.mae_mm-a.mae_mm)+' mm and pose AR by '+signed(b.ar_percent-a.ar_percent)+' points relative to PriorDA. Differences use the displayed values.'
}
function plotEffects(){
  Object.entries(summary.paired).forEach(([key,s])=>{
    const f=document.createElement('figure');
    f.innerHTML='<span>Δ AR (pp)</span><b>'+datasets[key]+'</b><canvas width="640" height="324"></canvas>';
    $('effect').append(f);
    const c=f.querySelector('canvas').getContext('2d'),x=v=>415+v*35;
    c.strokeStyle='#91aaa9';c.lineWidth=2;path(c,[[415,17],[415,267]]);
    for(const t of [-10,-5,0,5])text(c,String(t),x(t),304,'#476164','25px Consolas','center');
    s.ci.slice(2,4).forEach(([v,l,h],j)=>{
      const y=102+123*j,color=v>0?'#2362a2':'#ac4e2b';
      text(c,j?'Contiguous gap':'Dispersed',17,y-43,'#132f35','29px Arial');
      text(c,signed(v),615,y-43,color,'bold 30px Consolas','right');
      c.strokeStyle=color;c.lineWidth=5;path(c,[[x(l),y],[x(h),y]]);
      for(const t of [l,h])path(c,[[x(t),y-11],[x(t),y+11]]);
      point(c,x(v),y,10,color)
    });
    f.querySelector('canvas').setAttribute('aria-label',s.ci.slice(2,4).map(([v,l,h],j)=>(j?'Gap':'Dispersed')+' '+signed(v)+' ['+signed(l)+', '+signed(h)+']').join('. '));
  })
}
modes('benchsets',datasets,test,key=>{test=key;rankings()});
modes('benchlayouts',inputs,layout,key=>{layout=key;rankings()});
$('copy').onclick=async()=>{
  try{await navigator.clipboard.writeText($('commands').textContent);$('copy').textContent='Copied'}
  catch{const range=document.createRange();range.selectNodeContents($('commands'));getSelection().removeAllRanges();getSelection().addRange(range);$('copy').textContent='Press Ctrl+C'}
  setTimeout(()=>$('copy').textContent='Copy',2500)
};
document.querySelectorAll('[data-enlarge]').forEach(b=>b.onclick=()=>{
  const origin=$(b.dataset.enlarge),dest=$('large');
  dest.width=origin.width;dest.height=origin.height;
  dest.getContext('2d').drawImage(origin,0,0);
  $('enlarged').textContent=b.nextElementSibling.textContent+' · '+example.id;
  $('lightbox').showModal();
});
$('close').onclick=()=>$('lightbox').close();
$('lightbox').onclick=e=>{if(e.target===$('lightbox'))$('lightbox').close()};
rankings();plotEffects();
Promise.all([prepareMaps(),selectExample()]).then(()=>window.loaded=true)
