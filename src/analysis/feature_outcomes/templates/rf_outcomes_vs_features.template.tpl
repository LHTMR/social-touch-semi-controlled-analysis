<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title>
<style>
body{font-family:Arial,sans-serif;margin:8px;color:#111;max-width:100%;overflow-x:hidden}
#head{background:#f3f3f3;border:1px solid #ccc;padding:6px 10px;font-size:13px;max-width:1250px;margin-bottom:8px}#head p{margin:4px 0}#head ul{margin:2px 0 2px 18px;padding:0}
h3{margin:14px 0 4px}
.box{border:1px solid #ccc;padding:6px 10px;margin:8px 0;max-width:1250px;font-size:13px}.box p{margin:4px 0}
.real{display:inline-block;background:#e3f1e5;border:1px solid #7bb585;color:#1c4d25;font-size:11px;font-weight:bold;padding:0 5px;margin-right:6px}
table{border-collapse:collapse;font-size:11px}td,th{border:1px solid #fff;text-align:center;padding:0}
th.col{height:150px;vertical-align:bottom}th.col div{writing-mode:vertical-rl;transform:rotate(180deg);white-space:nowrap;margin:0 auto;font-weight:normal;padding:2px}
#mt{table-layout:fixed;width:100%}td.c{height:34px;font-size:13px;cursor:pointer;line-height:1.2}tr.blk td{background:#222;color:#fff;font-weight:bold;text-align:left;padding:1px 6px;font-size:12px}td.rl{text-align:right;padding:0 4px;font-weight:bold;white-space:nowrap;font-size:12px}
tr.grp td{background:#e8e8e8;font-weight:bold;text-align:left;padding:1px 6px;color:#222}
td.sel{outline:3px solid #000;outline-offset:-3px}
#tblwrap{max-width:100%}#tbl h3{margin:6px 0 4px}
#legend{font-size:12px;margin:6px 0}#legend span.sw{display:inline-block;width:14px;height:12px;vertical-align:middle;margin:0 3px 0 10px;border:1px solid #888}
#bar{display:flex;flex-wrap:wrap;align-items:center;gap:4px 14px;padding:5px 8px;background:#f3f3f3;border:1px solid #ccc;margin:8px 0;max-width:1250px}
#split{display:flex;gap:12px;align-items:flex-start;max-width:100%}
#left{flex:0 0 50%;width:50%;min-width:0;overflow-x:auto}
#right{flex:0 0 calc(50% - 12px);width:calc(50% - 12px);min-width:0;position:sticky;top:0;max-height:100vh;overflow-y:auto;background:#fff}

#grid{display:flex;flex-direction:column;gap:2px}.gcol{display:flex;flex-direction:row;gap:2px}.gcol>.pbox{flex:1 1 33.33%;min-width:0}.rowlab{font-size:12px;font-weight:bold;background:#e8e8e8;padding:1px 6px;margin-top:2px}
.pbox{min-width:0}.pbox .cap{font-size:11px;font-weight:bold;margin:2px 0}.pbox .plot{width:100%;height:max(150px,calc((100vh - 290px)/2))}
#bar{max-width:none;margin:0 0 4px 0;font-size:12px}#right .box{max-width:none;font-size:12px}
@media (max-width:1100px){.gcol{flex-direction:column}#split{flex-direction:column}#left,#right{flex:0 0 auto;width:100%}#right{position:static;max-height:none}.pbox .plot{height:300px}}
#err{color:#c00;font-weight:bold;font-size:16px}
.src{font-size:10px;color:#444;margin:2px 0 8px;max-width:1250px}
</style>
<script>__PLOTLY__</script></head><body>
<div id="err"></div>
<div id="head">
__HEAD__
</div>

<div id="split">
<div id="left">
<h3>Overview: which outcomes move with which feature, per neuron × contact type</h3>
<div class="box"><p>Each square shows the quantity chosen in the dropdown above the plots, by default the <b>fit score</b>: how well the chosen equation predicts RFs it has not seen (held-out R², with the whole choice of shapes redone inside each fold; 1 = perfect, 0 = no better than that neuron × contact type's own average, negative = worse; italic squares are neuron × contact types with fewer than 20 RFs, where only the best single-input score is given as a description). The other options show the equation minus a straight line, the flexible reference curve (Gaussian process) minus the equation, or the plain rank correlation with one feature (blue = falls as the feature rises, red = rises, white = none; only a pointer to where to look). Click a square and the graphs on the right show its raw datapoints. The number under the value is the count of RFs with a value; the number after each row label is that neuron × contact type's total RFs. Rows are grouped by neuron type, each type with its own colour. Stroke and tap are two separate tables; every row is its own analysis, nothing is pooled.</p></div>
<div class="box" id="counter" style="font-size:12px"></div>
<div id="legend"></div>
<div id="tblwrap"><div id="tbl"></div></div>
</div>
<div id="right">
<div id="bar">
<label>neuron × contact type <select id="su"></select></label>
<label>outcome <select id="so"></select></label>
<label>table shows <select id="tf"></select></label>
<label><input type="checkbox" id="y0" checked> vertical axis starts at 0 (upper limit stays global)</label>
<label>minimum held-out R² to show a fit (<i>minimum effect only, not evidence</i>) <input type="range" id="thr" min="-0.5" max="1" step="0.01" value="0.10" style="vertical-align:middle;width:170px"> <b id="thrv" style="display:inline-block;min-width:38px">0.10</b></label>
<b id="sel" style="font-size:14px"></b>
<div style="flex-basis:100%;font-size:11px;color:#333">Held-out R² = how well the equation predicts receptive fields it never saw (1 = perfect, 0 = no better than the neuron × contact type's own average, below 0 = worse). Fits below the minimum are hidden in the plots and dimmed in the table. The slider is an exploration aid: whether a fit beats chance is the separate chance test (95th percentile of __NSHUF__ runs with the outcome shuffled among the neuron × contact type's RFs).</div>
</div>
<div class="box" style="margin:4px 0"><p id="miss"></p></div>
<div class="src"><b>Axes shared by all __NUNITS__ neuron × contact types</b>; switching neuron × contact type or outcome does not rescale them. Top row: one feature at a time. Bottom row: two features at once, colour = outcome (RFs without a value are not drawn).</div>
<div id="grid"><div class="rowlab">One feature: the outcome against velocity, depth and area</div><div class="gcol" id="r1"></div><div class="rowlab">Two features: velocity × depth, velocity × area, depth × area, colour = outcome</div><div class="gcol" id="r2"></div></div>
<div class="src" id="src1"></div>
<div class="src" id="src2"></div>
<div class="box" id="fitline" style="margin:4px 0;font-size:12px"></div>
</div>
</div>

<script>
const PAY=__PAYLOAD__;
const FITS=PAY.fits;
function fitOf(){return FITS[sel.unit+'||'+sel.outcome]}
function THR(){return parseFloat($('thr').value)}
function scoreOf(label,key){const F=FITS[label+'||'+key];if(!F)return null;
 if(F.tier==='A'){const s=F.singles_cv.filter((v,i)=>F.single[i]!==null);return s.length?Math.max(...s):null}
 return (F.cv_nested===undefined||F.cv_nested===null)?null:F.cv_nested}
function hmsgLine(s){return 'fit hidden: held-out R² '+s.toFixed(2)+' &lt; threshold '+THR().toFixed(2)}
function hmsg(s){return 'fit hidden:<br>held-out R² '+s.toFixed(2)+'<br>&lt; threshold '+THR().toFixed(2)}
function hiddenMsg(j){const F=fitOf();if(!F)return null;const s=F.tier==='A'?F.singles_cv[j]:F.cv_nested;
 if(s===null||s===undefined)return null;return s<THR()?hmsg(s):null}
function jointHiddenMsg(){const F=fitOf();if(!F||F.tier==='A')return null;const s=F.cv_nested;return(s!==null&&s!==undefined&&s<THR())?hmsg(s):null}
function counterHtml(){let tot=0,pass=0,ps=0,pt=0,ns=0,nt=0;const by={},nf={};
 PAY.outcomes.forEach(o=>{by[o.key]=0;nf[o.key]=0});
 PAY.units.forEach(u=>PAY.outcomes.forEach(o=>{if(!FITS[u.label+'||'+o.key])return;tot++;nf[o.key]++;if(u.contact==='stroke')ns++;else nt++;const s=scoreOf(u.label,o.key);if(s!==null&&s>=THR()){pass++;by[o.key]++;if(u.contact==='stroke')ps++;else pt++}}));
 const nfit=PAY.notFitted.reduce((a,x)=>a+x.n,0);
 if(tot+nfit!==PAY.units.length*PAY.outcomes.length)fail('fits made '+tot+' plus not fitted '+nfit+' differ from neuron × contact types × outcomes');
 const nfText=nfit?'<br>not fitted ('+nfit+'): '+PAY.notFitted.map(x=>x.n+' outcomes of '+x.label+' ('+x.reason+')').join('; '):'';
 return '<b>fits passing (held-out R² ≥ '+THR().toFixed(2)+'): '+pass+' of '+tot+' fits made</b> (stroke '+ps+' of '+ns+', tap '+pt+' of '+nt+')'+nfText+'<br>by outcome: '+
  PAY.outcomes.map(o=>o.name+' <b>'+by[o.key]+'</b>/'+nf[o.key]).join(' · ')+chanceLine()}
function chanceLine(){let np=0,nd=0,nt=0;PAY.units.forEach(u=>PAY.outcomes.forEach(o=>{const F=FITS[u.label+'||'+o.key];if(F&&F.tier!=='A'){nt++;if(F.perm_pass!==null&&F.perm_pass!==undefined){nd++;if(F.perm_pass)np++}}}));return '<br><b>chance test (20 or more RFs): '+np+' of '+nd+' finished fits pass</b>'+(nd<nt?' ('+(nt-nd)+' not finished)':'')+' - independent of the slider'}
function note(text){return [{xref:'paper',yref:'paper',x:0.5,y:0.97,text:text,showarrow:false,font:{size:10,color:'#333'},bgcolor:'rgba(255,255,255,0.85)',bordercolor:'#999',borderwidth:1,borderpad:2}]}
function note1(j){const F=fitOf();if(!F)return [];
 if(F.tier==='A'&&F.single[j]===null)return note('no curve: '+FN[j]+' effect<br>not estimable ('+F.n+' RFs,<br>held-out R² '+F.singles_cv[j].toFixed(2)+')');
 {const hm=hiddenMsg(j);if(hm)return note(hm)}
 if(F.flat_plot&&F.flat_plot[j])return note('flat: no effect of '+FN[j]);return []}
function note2(k){const F=fitOf();if(!F)return [];const P=[[0,1],[0,2],[1,2]][k];
 if(F.tier==='A')return note('fewer than 20 RFs:<br>no joint equation,<br>no contours');
 {const hm=jointHiddenMsg();if(hm)return note(hm)}
 if(F.flat_plot&&F.flat_plot[P[0]]&&F.flat_plot[P[1]])return note('equation constant over this pair<br>('+FN[P[0]]+' and '+FN[P[1]]+' flat)');return []}
function addLine1(j,tr){const F=fitOf();if(!F||!F.single[j])return tr;if(hiddenMsg(j))return tr;
 if(F.flat_plot&&F.flat_plot[j]){tr.push({x:F.single[j].x,y:F.single[j].mu,mode:'lines',type:'scatter',line:{color:'#888',width:2,dash:'dash'},hoverinfo:'skip'});return tr}
 tr.push({x:F.single[j].x,y:F.single[j].mu,mode:'lines',type:'scatter',line:{color:'#d62728',width:2.2,dash:F.tier==='A'?'dash':'solid'},hoverinfo:'skip'});return tr}
function addContour(k,tr){const F=fitOf();if(!F||!F.pairs.length||F.tier==='A')return tr;if(jointHiddenMsg())return tr;const P=F.pairs[k],na=P.xa.length,nb=P.xb.length,z=[];
 for(let ib=0;ib<nb;ib++){const row=[];for(let ia=0;ia<na;ia++)row.push(P.mu[ia*nb+ib]);z.push(row)}
 const cb={type:'contour',x:P.xa,y:P.xb,z:z,ncontours:7,showscale:false,hoverinfo:'skip'};
 tr.unshift(Object.assign({},cb,{contours:{coloring:'none',showlabels:false},line:{color:'#ffffff',width:1.6}}));
 tr.unshift(Object.assign({},cb,{contours:{coloring:'none',showlabels:true,labelfont:{size:10,color:'#ffffff',shadow:'1px 1px 2px #000, -1px -1px 2px #000, 1px -1px 2px #000, -1px 1px 2px #000'}},line:{color:'#111',width:3.6}}));return tr}
function fitText(){const F=fitOf();const s=F?scoreOf(sel.unit,sel.outcome):null;const inner=fitText0();
 if(F&&s!==null&&s<THR())return '<div style="color:#999">'+inner+'</div><b style="color:#a00">'+hmsgLine(s)+'</b>';return inner}
function chanceText(F){if(F.tier==='A')return '';if(F.null_p95===null||F.null_p95===undefined)return '<b>Chance test: PENDING (the permutation runs are not finished yet; this is not a fail).</b> ';
 return '<b>Chance test: threshold (95th percentile of __NSHUF__ runs with the outcome shuffled) '+F.null_p95.toFixed(2)+'; real score '+F.cv_nested.toFixed(2)+' - '+(F.perm_pass?'PASSES':'does not pass')+' (permutation p = '+F.perm_p.toFixed(2)+').</b> '}
function fitText0(){const F=fitOf();if(!F)return 'no fit';
 if(F.tier==='A')return '<b>Fit (n='+F.n+', fewer than 20 RFs):</b> '+F.equation+'. Red dashed curves: each input on its own (two parameters), other inputs ignored; no contours because no joint equation is fitted. Leave-one-out R² per input (velocity, depth, area): '+F.singles_cv.map(v=>v.toFixed(2)).join(', ')+'.';
 const f=v=>(v===null||v===undefined)?'n/a':v.toFixed(2);
 return '<b>Fit (n='+F.n+'):</b> <code>'+F.equation+'</code>. <b>Held-out R² (selection redone in each fold, same outer folds for all three): equation '+f(F.cv_nested)+'</b>; all-linear '+f(F.cv_linear_nested)+'; flexible reference (Gaussian process, same folds; explained at the top of the page): on the log outcome '+f(F.cv_gp_log_nested)+', on the raw outcome '+(F.cv_gp_raw_nested===null||F.cv_gp_raw_nested===undefined?'n/a (it predicted non-positive means in some folds, where a Gamma deviance is undefined)':f(F.cv_gp_raw_nested))+'; the better of the two is the reference (the table squares use it). '+chanceText(F)+' Equation score with its shapes picked on all RFs (optimistic, shown only for reference): '+f(F.cv_equation)+'; pair term chosen (an extra term letting two features act together, explained at the top of the page): '+F.interaction+'. z = input in standard deviations from this neuron × contact type\'s mean, u = input rescaled to run from 1 to 10 over its range in this neuron × contact type (both explained at the top of the page). Red curves: the equation with the other inputs at this neuron × contact type\'s median; contours: the equation with the third input at its median.'}
const $=id=>document.getElementById(id);
function fail(m){$('err').textContent=m;throw new Error(m)}
if(!window.Plotly)fail('Plotly missing');
const U={};PAY.units.forEach(u=>U[u.label]=u);
const OUT={};PAY.outcomes.forEach(o=>OUT[o.key]=o);
const FE=PAY.feats,FN=FE.map(f=>f.name);
const FL={velocity:'velocity (mm/s)',depth:'depth (mm)',area:'area (mm²), log scale'};
const MODES={fit:'fit score: held-out R², selection redone in each fold',gain:'equation − straight line (held-out R² difference)',gp:'Gaussian process − equation (held-out R² difference)',pass:'passes chance test (real held-out R² above all 19 shuffled-outcome runs)'};
for(const k of Object.keys(MODES))$('tf').add(new Option(MODES[k],'m:'+k));
FE.forEach(f=>$('tf').add(new Option('rank correlation with '+f.name,f.name)));
for(const c of ['stroke','tap'])for(const t of PAY.typeOrder){const us=PAY.units.filter(u=>u.contact===c&&u.type===t);if(!us.length)continue;
 const g=document.createElement('optgroup');g.label=(c==='stroke'?'Stroke':'Tap')+' · '+t;us.forEach(u=>g.appendChild(new Option(u.label,u.label)));$('su').appendChild(g)}
PAY.outcomes.forEach(o=>$('so').add(new Option(o.name+' ('+o.unit+')',o.key)));
let sel={unit:PAY.units[0].label,outcome:PAY.outcomes[0].key};
if(location.hash.length>1){const q=new URLSearchParams(location.hash.slice(1));
 for(const k of q.keys())if(!['unit','outcome','feat','thr'].includes(k))fail('Bad hash key '+k);
 if(q.has('unit')){if(!U[q.get('unit')])fail('Unknown neuron × contact type '+q.get('unit'));sel.unit=q.get('unit')}
 if(q.has('outcome')){if(!OUT[q.get('outcome')])fail('Bad outcome '+q.get('outcome'));sel.outcome=q.get('outcome')}
 if(q.has('thr')){const v=parseFloat(q.get('thr'));if(!(v>=-0.5&&v<=1))fail('Bad thr');$('thr').value=v;$('thrv').textContent=v.toFixed(2)}
 if(q.has('feat')){if(!FN.includes(q.get('feat'))&&!q.get('feat').startsWith('m:'))fail('Bad feat');$('tf').value=q.get('feat')}}
// global limits over all RFs of all units
const GX={},GY={};
FN.forEach(f=>{let lo=Infinity,hi=-Infinity;PAY.units.forEach(u=>u.x[f].forEach(v=>{if(v<lo)lo=v;if(v>hi)hi=v}));
 if(!isFinite(lo)||!isFinite(hi))fail('no range for '+f);
 if(f==='area'){const a=Math.log10(lo),b=Math.log10(hi),p=(b-a)*0.04;GX[f]=[a-p,b+p]}else{const p=(hi-lo)*0.04;GX[f]=[lo-p,hi+p]}});
PAY.outcomes.forEach(o=>{let lo=Infinity,hi=-Infinity;PAY.units.forEach(u=>u.y[o.key].forEach(v=>{if(v!==null){if(v<lo)lo=v;if(v>hi)hi=v}}));
 if(!isFinite(lo))fail('no range for '+o.key);GY[o.key]={lo,hi,pad:(hi-lo)*0.04}});
const INFERNO=[[0,'#000004'],[0.1,'#160b39'],[0.2,'#420a68'],[0.3,'#6a176e'],[0.4,'#932667'],[0.5,'#bc3754'],[0.6,'#dd513a'],[0.7,'#f37819'],[0.8,'#fca50a'],[0.9,'#f6d746'],[1,'#fcffa4']];
function pct(sorted,p){const x=(sorted.length-1)*p/100,i=Math.floor(x),f=x-i;return i+1<sorted.length?sorted[i]*(1-f)+sorted[i+1]*f:sorted[i]}
const GC={};PAY.outcomes.forEach(o=>{const a=[];const LGEO=o.group==='geometry';PAY.units.forEach(u=>u.y[o.key].forEach(v=>{if(v!==null){if(LGEO&&!(v>0))fail('non-positive area value');a.push(LGEO?Math.log10(v):v)}}));a.sort((x,y)=>x-y);
 if(!a.length)fail('no values for '+o.key);GC[o.key]={lo:pct(a,1),hi:pct(a,99.5)}});
function colour(r){if(r===null)return '#bdbdbd';const t=Math.min(1,Math.abs(r));const c=r>=0?[178,24,43]:[33,102,172];
 return 'rgb('+c.map(v=>Math.round(255+(v-255)*t)).join(',')+')'}
function colourMode(v,mode){if(v===null)return '#bdbdbd';const t=Math.min(1,Math.abs(v));
 const pos=mode==='fit'?[27,120,55]:(mode==='gain'?[0,128,128]:[217,95,2]),neg=mode==='fit'?[118,42,131]:(mode==='gain'?[217,95,2]:[0,128,128]);
 const c=v>=0?pos:neg;return 'rgb('+c.map(x=>Math.round(255+(x-255)*t)).join(',')+')'}
function passCell(u,o){const F=FITS[u.label+'||'+o.key];if(!F)return {v:null,txt:'-',tip:'no fit'};
 if(F.tier==='A')return {v:null,txt:'-',tip:'fewer than 20 RFs: no equation, no chance test'};
 if(F.perm_pass===null||F.perm_pass===undefined)return {v:null,txt:'pending',tip:'chance test pending (permutation runs not finished), not a fail'};
 return {v:F.perm_pass?1:0,txt:F.perm_pass?'pass':'fail',tip:'real held-out R² '+F.cv_nested.toFixed(3)+' vs chance threshold (95th percentile of __NSHUF__ shuffles) '+F.null_p95.toFixed(3)+'; permutation p = '+F.perm_p.toFixed(2)}}
function modeCell(u,o,mode){const F=FITS[u.label+'||'+o.key];if(!F)return {v:null,tip:'no fit'};
 const A=F.tier==='A';
 if(mode==='fit'){if(A){const s=F.singles_cv.filter((v,i)=>F.single[i]!==null);const v=s.length?Math.max(...s):null;return {v:v,italic:true,tip:'fewer than 20 RFs, description only: best single-input leave-one-out R²'}}
  return {v:F.cv_nested===undefined?null:F.cv_nested,tip:'equation, held-out, selection redone in each fold'+((F.null_p95===null||F.null_p95===undefined)?'; chance test PENDING (not a fail)':'; chance threshold (95th percentile of __NSHUF__ shuffles) '+F.null_p95.toFixed(3)+(F.perm_pass?', PASSES':', does not pass'))}}
 if(A)return {v:null,tip:'fewer than 20 RFs: no joint equation'};
 if(mode==='gain')return {v:(F.cv_nested===null||F.cv_linear_nested===null)?null:F.cv_nested-F.cv_linear_nested,tip:'nested equation R² minus all-linear R² (same folds)'};
 return {v:(F.cv_gp_nested===null||F.cv_nested===null)?null:F.cv_gp_nested-F.cv_nested,tip:'Gaussian process R² minus nested equation R² (same folds)'}}
function buildLegend(){const f0=$('tf').value;if(f0==='m:pass'){$('legend').innerHTML='passes chance test: <span class="sw" style="background:#2e8b57"></span>pass <span class="sw" style="background:#f0d9d9"></span>fail <span class="sw" style="background:#bdbdbd"></span>no equation (fewer than 20 RFs) or chance test pending<br>Pass = the real held-out R² (selection redone in each fold) is above all __NSHUF__ runs in which this neuron × contact type\'s outcome was shuffled among its RFs and the whole pipeline was repeated; with __NSHUF__ shuffles the smallest possible permutation p is __PMIN__. A pass says the score is unlikely to be chance; it does not say the equation is right.<br><b>Neuron type (row label colour):</b>'+PAY.typesPresent.map(t=>'<span class="sw" style="background:'+PAY.palette[t]+'"></span>'+t).join('');return}
 if(f0.startsWith('m:')){const m=f0.slice(2);const sc=m==='fit'?[-1,-0.5,0,0.5,1]:[-0.5,-0.25,0,0.25,0.5];
 let h=MODES[m]+': ';for(const r of sc)h+='<span class="sw" style="background:'+colourMode(m==='fit'?r:2*r,m)+'"></span>'+r;
 h+='<span class="sw" style="background:#bdbdbd"></span>not available (fewer than 20 RFs have no joint equation, or no value)<br>'+
  (m==='fit'?'R² = 1 minus the held-out deviance of the equation over that of the neuron × contact type\'s own average: 1 = perfect, 0 = no better than the average, negative = worse (colour clipped at −1, true value in the tooltip). Italic squares = fewer than 20 RFs: description only, the best single-input leave-one-out score.'
  :m==='gain'?'Positive (green-teal) = the chosen equation predicts better than a straight line in all three inputs; negative (orange) = worse. Colour clipped at ±0.5; true value in the tooltip.'
  :'Positive (orange) = the flexible reference curve (Gaussian process) predicts better than the equation, i.e. structure the equation misses; negative (teal) = the equation is better. Colour clipped at ±0.5; true value in the tooltip.');
 $('legend').innerHTML=h+'<br><b>Neuron type (row label colour):</b>'+PAY.typesPresent.map(t=>'<span class="sw" style="background:'+PAY.palette[t]+'"></span>'+t).join('');return}
 let h='correlation: ';for(const r of [-1,-0.5,0,0.5,1])h+='<span class="sw" style="background:'+colour(r)+'"></span>'+r;
 h+='<span class="sw" style="background:#bdbdbd"></span>too few RFs or no variation (fewer than 5 values); italics = fewer than 20 RFs';$('legend').innerHTML=h+'<br><b>Neuron type (row label colour):</b>'+PAY.typesPresent.map(t=>'<span class="sw" style="background:'+PAY.palette[t]+'"></span>'+t).join('')}
function dimStyle(u,o){const s=scoreOf(u.label,o.key);return (s===null||s<THR())?';opacity:0.38;background-image:repeating-linear-gradient(45deg,transparent,transparent 3px,rgba(0,0,0,.18) 3px,rgba(0,0,0,.18) 4px)':''}
function F_n(u,o){return u.rho[o.key].velocity.n}
function rowsFor(contact,f){let h='';
 for(const t of PAY.typeOrder){const us=PAY.units.filter(u=>u.contact===contact&&u.type===t);if(!us.length)continue;
  h+='<tr class="grp"><td colspan="'+(PAY.outcomes.length+1)+'" style="border-left:8px solid '+PAY.palette[t]+'">'+t+'</td></tr>';
  us.forEach(u=>{h+='<tr><td class="rl" style="color:'+PAY.palette[t]+'">'+u.label+' <span style="font-weight:normal;color:#555">('+u.n+')</span></td>';
   PAY.outcomes.forEach(o=>{
    if(f==='m:pass'){const c=passCell(u,o),bg=c.v===null?'#bdbdbd':(c.v?'#2e8b57':'#f0d9d9');
     h+='<td class="c'+(u.label===sel.unit&&o.key===sel.outcome?' sel':'')+'" data-u="'+u.label+'" data-o="'+o.key+'" title="'+u.label+', '+o.name+': '+c.tip+'" style="background:'+bg+';color:'+(c.v?'#fff':'#111')+'">'+c.txt+'<br>'+F_n(u,o)+'</td>';return}
    if(f.startsWith('m:')){const m=f.slice(2),c=modeCell(u,o,m),v=c.v,bg=colourMode(v===null?null:Math.max(-1,v)*(m==='fit'?1:2),m);
     const Fp=FITS[u.label+'||'+o.key],shown=(v===null?'-':v.toFixed(2))+((m==='fit'&&Fp&&Fp.perm_pass)?' ✓':''),fg=v!==null&&Math.min(1,Math.abs(m==='fit'?v:2*v))>0.55?'#fff':'#111';
     h+='<td class="c'+(u.label===sel.unit&&o.key===sel.outcome?' sel':'')+'" data-u="'+u.label+'" data-o="'+o.key+'" title="'+u.label+', '+o.name+': '+(v===null?'n/a':v.toFixed(3))+' - '+c.tip+'" style="background:'+bg+';color:'+fg+(c.italic?';font-style:italic':'')+dimStyle(u,o)+'">'+shown+'<br>'+(F_n(u,o))+'</td>';return}
    const c=u.rho[o.key][f],r=c.r;
    const fg=r!==null&&Math.abs(r)>0.55?'#fff':'#111';
    h+='<td class="c'+(u.label===sel.unit&&o.key===sel.outcome?' sel':'')+'" data-u="'+u.label+'" data-o="'+o.key+'" title="'+u.label+', '+o.name+' ('+o.unit+')" style="background:'+colour(r)+';color:'+fg+(c.n<20?';font-style:italic':'')+'">'+(r===null?'-':r.toFixed(2))+'<br>'+c.n+'</td>'});
   h+='</tr>'})}
 return h}
function buildTable(){const f=$('tf').value;buildLegend();$('counter').innerHTML=counterHtml();
 const nS=PAY.units.filter(u=>u.contact==='stroke').length,nT=PAY.units.filter(u=>u.contact==='tap').length;
 if(nS+nT!==__NUNITS__)fail('expected __NUNITS__ neuron × contact types, got '+(nS+nT));
 const nc=PAY.outcomes.length+1;
 let h='<table id="mt"><colgroup><col style="width:175px">'+PAY.outcomes.map(()=>'<col>').join('')+'</colgroup><tr><th></th>';
 PAY.outcomes.forEach(o=>h+='<th class="col" title="'+o.name+' ('+o.unit+')"><div>'+o.name+' ('+o.unit+')</div></th>');h+='</tr>';
 h+='<tr class="blk"><td colspan="'+nc+'">Stroke: '+nS+' neurons</td></tr>'+rowsFor('stroke',f);
 h+='<tr class="blk"><td colspan="'+nc+'">Tap: '+nT+' neurons (same columns as above)</td></tr>'+rowsFor('tap',f);
 $('tbl').innerHTML=h+'</table>';
 $('tbl').querySelectorAll('td.c').forEach(td=>td.onclick=()=>{sel={unit:td.dataset.u,outcome:td.dataset.o};draw()})}
const LAY0={margin:{l:50,r:6,t:4,b:38},paper_bgcolor:'#fff',plot_bgcolor:'#fff',font:{size:11,color:'#222'}};
function AX(name,log,rng){const a={title:{text:name,font:{size:11,color:'#000'},standoff:2},gridcolor:'#e6e6e6',zeroline:false,showline:true,linecolor:'#888',mirror:true};
 if(log)a.type='log';if(rng)a.range=rng;return a}
function mkdiv(parent,i,cap){const d=document.createElement('div');d.className='pbox';d.innerHTML='<div class="cap">'+cap+'</div><div class="plot" id="'+parent+i+'"></div>';$(parent==='p1_'?'r1':'r2').appendChild(d)}
function draw(){
 $('su').value=sel.unit;$('so').value=sel.outcome;
 const u=U[sel.unit],o=OUT[sel.outcome],y=u.y[sel.outcome];
 const idx=[];y.forEach((v,i)=>{if(v!==null)idx.push(i)});
 const nmiss=u.n-idx.length;
 $('sel').textContent=u.label+' · '+o.name;
 $('miss').innerHTML='<b>'+u.label+'</b>: '+u.n+' RFs in all; <b>'+idx.length+'</b> have a value for <b>'+o.name+'</b>, <b>'+nmiss+'</b> '+(nmiss===1?'lacks':'lack')+' one'+(nmiss?' (no single touch of '+(nmiss===1?'that RF':'those RFs')+' pressed into that zone) and '+(nmiss===1?'is':'are')+' not plotted':'')+'.'+(idx.length<20?' <b>Fewer than 20 plotted RFs: too few to see a pattern.</b>':'');
 if(!idx.length){$('r1').innerHTML='';$('r2').innerHTML='';buildTable();return}
 const yv=idx.map(i=>y[i]),zero=$('y0').checked;
 const G=GY[sel.outcome],yr=[zero?Math.min(0,G.lo):G.lo-G.pad,G.hi+G.pad];
 const ytitle=o.name+' ('+o.unit+')';
 $('r1').innerHTML='';
 FN.forEach((f,j)=>mkdiv('p1_',j,o.name+' vs '+f));
 FN.forEach((f,j)=>{const x=idx.map(i=>u.x[f][i]);
  Plotly.react('p1_'+j,addLine1(j,[{x,y:yv,mode:'markers',type:'scatter',marker:{size:6,color:'#1f4e9c',opacity:0.65,line:{width:0.5,color:'#fff'}},
    hovertemplate:f+' %{x:.3g}<br>'+o.name+' %{y:.4g} '+o.unit+'<extra></extra>'}]),
   Object.assign({},LAY0,{xaxis:AX(FL[f],f==='area',GX[f]),yaxis:AX(ytitle,false,yr),showlegend:false,annotations:note1(j)}),{displaylogo:false,responsive:true})});
 $('src1').innerHTML='<span class="real">real data</span>'+u.label+', '+idx.length+' of '+u.n+' RFs plotted (one point = one RF at its mean features). Axes shared by all __NUNITS__ neuron × contact types (limits = min and max over all __NRF__ RFs, plus a small pad). Source: __SRC__/groups.csv + group_outcomes.csv.';
 $('r2').innerHTML='';
 const pairs=[[0,1],[0,2],[1,2]];
 pairs.forEach((p,k)=>mkdiv('p2_',k,'colour = '+o.name+', '+FN[p[0]]+' × '+FN[p[1]]));
 const CL=GC[sel.outcome],cmin=CL.lo,cmax=CL.hi,LG=o.group==='geometry',cv=LG?yv.map(v=>Math.log10(v)):yv;
 const tv=[],tt=[];if(LG)for(let e=Math.ceil(cmin);e<=Math.floor(cmax);e++){tv.push(e);tt.push(String(Math.pow(10,e)))}
 pairs.forEach((p,k)=>{const a=FN[p[0]],b=FN[p[1]];
  Plotly.react('p2_'+k,addContour(k,[{x:idx.map(i=>u.x[a][i]),y:idx.map(i=>u.x[b][i]),mode:'markers',type:'scatter',
    marker:{size:7,color:cv,colorscale:INFERNO,cmin:cmin,cmax:cmax,line:{width:0.7,color:'#222'},colorbar:Object.assign({title:{text:o.unit+(LG?'<br>colour on log scale':'')+'<br>1st-99.5th pct;<br>beyond = end colour',side:'right'},thickness:8,len:0.9,tickfont:{size:9}},LG?{tickvals:tv,ticktext:tt}:{})},customdata:yv,
    hovertemplate:a+' %{x:.3g}<br>'+b+' %{y:.3g}<br>'+o.name+' %{customdata:.4g} '+o.unit+'<extra></extra>'}]),
   Object.assign({},LAY0,{xaxis:AX(FL[a],a==='area',GX[a]),yaxis:AX(FL[b],b==='area',GX[b]),showlegend:false,plot_bgcolor:'#f3ecdf',annotations:note2(k)}),{displaylogo:false,responsive:true})});
 $('src2').innerHTML='<span class="real">real data</span>'+u.label+', '+idx.length+' of '+u.n+' RFs coloured by '+o.name+' ('+o.unit+'); '+nmiss+' without a value not drawn. Axes and colour scale shared by all __NUNITS__ neuron × contact types. Source: same tables.';
 $('fitline').innerHTML=fitText();
 buildTable();
 try{history.replaceState(null,'','#'+new URLSearchParams({unit:sel.unit,outcome:sel.outcome,feat:$('tf').value,thr:$('thr').value}))}catch(e){}
}
$('su').onchange=()=>{sel.unit=$('su').value;draw()};
$('so').onchange=()=>{sel.outcome=$('so').value;draw()};
$('thr').oninput=()=>{$('thrv').textContent=parseFloat($('thr').value).toFixed(2);draw()};
$('tf').onchange=buildTable;$('y0').onchange=draw;
buildLegend();draw();window.addEventListener('resize',()=>{document.querySelectorAll('.plot').forEach(d=>Plotly.Plots.resize(d))});
</script></body></html>
