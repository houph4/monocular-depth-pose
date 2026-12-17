/* Per-target paired changes. Names from scan.js and app.js resolve on invocation. */
let project;
let subset='full',panelData=[],selected=0;
function plotPairs(dataset,condition){
  const raw=pairs[dataset+'_'+condition];
  const rows=raw.filter(r=>subset==='all'||r[5]);
  modes('subsets',{full:'Full coverage',all:'All valid pairs'},subset,key=>{
    subset=key;plotPairs(dataset,condition)
  });
  const label=datasets[dataset]+' · '+inputs[condition];
  $('pairsCount').textContent=label+' · '+rows.length.toLocaleString('en-US')+' targets';
  const xs=rows.map(r=>r[3]-r[1]),extent=Math.max(...xs.map(Math.abs));
  const max=Math.ceil(Math.log10(1+extent)*2)/2;
  project=val=>664+560*Math.sign(val)*Math.log10(1+Math.abs(val))/max;
  panelData=rows.map((r,i)=>{
    const ar=(r[4]-r[2])*100;
    return {x:project(xs[i]),y:354-ar*3.11,d:xs[i],ar:ar,r:r};
  });
  const upper=panelData.filter(p=>p.d>0&&p.ar>1e-9).length;
  const lower=panelData.filter(p=>p.d<0&&p.ar< -1e-9).length;
  const share=(100*(upper+lower)/rows.length).toFixed(1);
  $('share').textContent='On '+label+', the metrics favor different methods on '+(upper+lower).toLocaleString('en-US')+' of '+rows.length.toLocaleString('en-US')+' paired targets ('+share+'%). Higher MAE coincides with higher AR for our adapter on '+upper+' targets and for PriorDA on '+lower+'.';
  const near=(x,y)=>{
    let best=Infinity;
    panelData.forEach((p,i)=>{
      const d=(p.x-x)**2+(p.y-y)**2;
      if(d<best){best=d;selected=i}
    });
    drawPair();
  };
  const graph=$('points');
  const choose=e=>{
    const b=graph.getBoundingClientRect();
    near((e.clientX-b.x)/b.width*1260,(e.clientY-b.y)/b.height*776)
  };
  graph.onpointerdown=choose;
  graph.onpointermove=e=>{if(e.pointerType==='mouse')choose(e)};
  graph.onkeydown=e=>{
    if(e.key==='ArrowRight'||e.key==='ArrowLeft'){
      e.preventDefault();selected=(selected+(e.key==='ArrowRight'?1:-1)+rows.length)%rows.length;drawPair()
    }
  };
  near(920,190)
}
function drawPair(showSelection=true){
  const c=$('points').getContext('2d');
  c.fillStyle='#ffffff';c.fillRect(0,0,1260,776);
  c.fillStyle='#dbece5';c.fillRect(664,43,560,311);
  c.fillStyle='#f4e5d8';c.fillRect(104,354,560,311);
  const tick=(s,x,y,align='center')=>text(c,String(s),x,y,'#314e53','25px Consolas',align);
  for(let y of [-100,-50,0,50,100]){
    const v=354-y*3.11;
    c.lineWidth=2;c.strokeStyle=y===0?'#819897':'#c8d7d2';path(c,[[104,v],[1224,v]]);
    tick(y,90,v+9,'right')
  }
  c.strokeStyle='#819897';path(c,[[664,43],[664,665]]);
  tick('Δ AR (pp)',105,29,'left');tick('Δ MAE (mm)',664,763);
  tick(0,664,705);
  for(let x of [1,10,100,1000]){
    const v=project(x);
    if(v<=1234){tick(x,v,705);tick('−'+x,1328-v,705)}
  }
  for(const p of panelData){
    point(c,p.x,p.y,5.5,p.ar>1e-9?'#00746b96':p.ar< -1e-9?'#bc552ca8':'#68767d80')
  }
  const p=panelData[selected],r=p.r;
  if(showSelection){point(c,p.x,p.y,14,'#172b30');point(c,p.x,p.y,10,'#fff');point(c,p.x,p.y,6,'#132f35');}
  const line=(a,b,d)=>'<div><span>'+a+'</span><span>'+b+'</span><span>'+d+'</span></div>';
  $('picked').innerHTML='<b>Paired observation</b><p>Scene '+r[0][0]+' · Frame '+r[0][1]+' · Object '+r[0][2]+'</p>'+
    line('MoGe-3-L','MAE (mm)','AR (%)')+line('PriorDA',r[1].toFixed(2),(100*r[2]).toFixed(2))+
    line('Adapter',r[3].toFixed(2),(100*r[4]).toFixed(2))+line('Change',signed(p.d),signed(p.ar))
}
