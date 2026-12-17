/* README illustrations use the offline viewer's data and color maps. */
const ink='#22262b', gray='#53606a';
function sheet(w,h){
  const ctx=surface(w,h);
  ctx.fillStyle='white';
  ctx.fillRect(0,0,w,h);
  return ctx;
}
function label(ctx,value,x,y,size=27,color=ink,bold=false){
  text(ctx,value,x,y,color,(bold?'600 ':'')+size+'px Arial','center')
}
function bar(g,palette,x,y,w){
  palette.forEach((c,i)=>{
    g.fillStyle='rgb('+c.join(',')+')';
    g.fillRect(x+w*i/256,y,Math.ceil(w/256),12)
  });
}
function cover(){
  const c=sheet(1536,360);
  const cols=[['anchors','RGB + 16 measurements'],['completed','Completed depth'],['estimate','Estimated 6D pose']];
  cols.forEach(([key,title],i)=>{
    const x=518*i;
    c.drawImage($(key),x,8,500,285);
    label(c,title,x+250,335,28);
  });
  return c.canvas
}
function relief(){
  const c=sheet(1536,423);
  const cols=[['base','Interpolation'],['inc','Shape increment'],['completed','Completed depth']];
  cols.forEach(([key,title],i)=>{
    const x=520*i,w=496,y=4;
    const value=maps[key][105*300+93];
    c.save();c.translate(x,y);c.scale(w/300,w/300);
    c.fillStyle=empty;c.fillRect(0,0,300,171);
    c.drawImage(inspector[key],0,0);
    for(const [a,b] of dragon.anchors){
      point(c,a+.5,b+.5,2.6,night);point(c,a+.5,b+.5,1.95,gold)
    }
    point(c,93.5,105.5,6,night);point(c,93.5,105.5,4.6,'white');point(c,93.5,105.5,3,'#e5371a');
    c.restore();
    const signed=key==='inc';
    bar(c,signed?diverge:colors,x+112,309,272);
    label(c,signed?'−0.25':'0.75',x+62,323,22,gray);
    label(c,signed?'+0.25 m':'1.25 m',x+442,323,22,gray);
    label(c,title,x+248,363,27);
    label(c,(value/10000).toFixed(4).replace('-','−')+' m',x+248,403,28,ink,true);
    if(i<2)label(c,i?'=':'+',x+508,390,38);
  });
  return c.canvas
}
function swipe(phase){
  const c=sheet(1440,515);
  $('split').value=Math.round(50+48*Math.sin(phase*2*Math.PI));
  drawSplit();
  const panels=[['wipe','WAPR pose','Dashed white contour = ground truth'],
    ['depth0','PriorDA','priorda_shared'],['depth1','Our adapter','ours']];
  for(const [i,[id,name,stat]] of panels.entries()){
    const x=i*486;
    if(i===0){
      c.drawImage($(id),18,0,432,432);
    }else{
      c.drawImage($(id),x+41,0,386,386);
      bar(c,colors,x+146,402,176);
      label(c,example.scale[0].toFixed(2)+' m',x+85,416,22,gray);
      label(c,example.scale[1].toFixed(2)+' m',x+380,416,22,gray)
    }
    label(c,name,x+234,464,27,ink,true);
    const d=example.models[stat];
    label(c,d?d.ar.toFixed(1)+'% AR    ·    '+d.mae.toFixed(1)+' mm MAE':stat,x+234,499,23,gray);
  }
  return c.canvas
}
function disagreement(){
  const c=sheet(1460,528);
  drawPair(false);
  c.drawImage($('points'),0,0,850,524);
  drawPair();
  const a=panelData.filter(p=>p.ar>1e-9&&p.d>0).length;
  const b=panelData.filter(p=>p.ar< -1e-9&&p.d<0).length;
  const n=panelData.length;
  const lines=[
    ['TUD-L · 16 measurements',110,29,ink],
    ['Our adapter minus PriorDA',156,26,gray],
    ['Opposite rankings on '+(a+b)+' of '+n+' targets',239,27,ink],
    [a+'   Higher AR for our adapter',305,26,'#00746b'],
    [b+'   Higher AR for PriorDA',355,26,'#b55727']
  ];
  for(const [line,y,size,color] of lines)text(c,line,903,y,color,size+'px Arial');
  return c.canvas
}
async function portfolio(mode){
  const items=cases.filter(item=>item.kind===mode),gap=!items[0].scene;
  const methods=gap?['measured','ours']:['priorda_shared','any2full','ours'];
  const columns=gap?['Samples','Absolute error','Measured only','Our adapter']:['Samples','PriorDA','Any2Full-L','Our adapter'];
  const c=sheet(1460,1200);
  columns.forEach((col,i)=>label(c,col,322+324*i,39,27,ink,true));
  const saved=[example,pictures];
  for(const [i,item] of items.entries()){
    const y=i*377+62,photo=await load(item.photo);
    example=item;pictures={photo};
    label(c,datasets[item.ds],74,y+141,27,ink,true);
    label(c,'Frame '+Number(item.id.split('_')[2]),74,y+179,21,gray);
    const a=surface(810,810);
    a.drawImage(photo,0,0,810,810);
    for(const [x,v] of item.input)point(a,(x+.5)*810/item.w,(v+.5)*810/item.h,item.n>50?3:8,gold);
    c.drawImage(a.canvas,168,y,308,308);
    label(c,item.n.toLocaleString('en-US')+' samples',322,y+342,24,gray);
    if(gap){
      c.drawImage(imageColor(await load(item.models.ours.error),errors),492,y,308,308);
      bar(c,errors,546,y+330,172);
      label(c,'0',519,y+344,21,gray);
      label(c,'50 mm',762,y+344,21,gray);
    }
    methods.forEach((k,j)=>{
      drawPose(a,k,k==='ours'?mint:gold);
      const x=168+(4-methods.length+j)*324;
      c.drawImage(a.canvas,x,y,308,308);
      label(c,item.models[k].ar.toFixed(1)+'% AR',x+154,y+342,24,ink)
    });
  }
  [example,pictures]=saved;
  return c.canvas
}
