"""Build the optional local, offline comparison for sections 222 and 226."""
import argparse
import json
from pathlib import Path

from . import stock_extension as ext
from .record import read,require,rows,digest


def draw(source,output,selection):
    rec = ext.validate(read(source/'audit.json'))
    base = ext.st.validate(read(selection))
    require(rec['selection']==digest(selection,True) and all(v['passed'] for v in rec['cases']),
            'Only complete suites can use this comparison')
    panel = rows(source/'comparisons.csv',rec['local_sha256']['comparisons.csv'])
    data = [[int(d['s']),int(d['t']),int(d['path']),float(d['pi']),float(d['partial_ib_pq']),
             float(d['pq']),float(d['q_lag'])] for d in panel]
    require(len(data)==240 and len({tuple(r[:3]) for r in data})==240 and
            all(d['failed']=='False' for d in panel),'Unmatched or invalid cases')
    observed = base['observations']['full']
    limits = [[observed['minimum'][i],observed['maximum'][i]] for i in [1,6]]
    require(not output.exists() and output.suffix=='.html','Use a fresh html output path')
    with output.open('x',encoding='utf8') as h:
        h.write(PAGE.replace('@DATA@',json.dumps([data,limits],allow_nan=False)))


PAGE = r"""<!doctype html><html lang="zh-Hans"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>碳酸锂 · 调库成本对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f8;font:15px/1.55 "Microsoft YaHei",sans-serif;color:#122d44}
main{max-width:1280px;margin:auto;padding:32px 40px}header,.controls,.legend{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px}
small,footer{font-size:13px;color:#50657a}header{font-size:13px;color:#466074;font-weight:600;letter-spacing:1px}
h1{font-size:30px;line-height:1.4;margin:16px 0 6px}p{margin:6px 0 14px}section{background:white;border:1px solid #dbe2eb;border-radius:10px;padding:18px 21px}
.grid{display:grid;grid-template-columns:1.44fr 1fr;gap:16px;margin:14px 0}
h2{font-size:18px;margin:0 0 10px}svg{display:block;width:100%}.legend{justify-content:flex-start;gap:18px;font-size:14px}.legend b:before{content:"";display:inline-block;height:10px;width:10px;margin-right:6px;background:currentColor;border-radius:100%}
select,button{font:inherit;color:inherit;border:1px solid #c9d4df;border-radius:6px;background:white;padding:5px 12px;cursor:pointer}
button.active{color:white;background:#183952;border-color:#183952}table{margin:8px 0;width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}
th,td{padding:9px 3px;border-bottom:1px solid #e6ebf1}th{font-size:13px;color:#526b7c}th:first-child,td:first-child{text-align:left}
#note{border-left:4px solid #176857;padding:10px 14px;background:#eff8f4;margin:22px 0;font-size:16px}
footer{line-height:1.8}circle{cursor:pointer}circle:hover{stroke:black;stroke-width:2}label{white-space:nowrap}
@media(max-width:900px){.grid{grid-template-columns:1fr}main{padding:20px}h1{font-size:24px}}
</style><main>
<header><span>碳酸锂期现价格形成机制研究　 /　 库存决策</span><span>2026.12.24　·　独立长路径</span></header>
<h1>调库更灵活后，库存与价格的关系改善了吗？</h1>
<p>同一组随机冲击，三套分别求解的政策。图中每个点代表一个窗口，越靠近绿色区域，两项关系越接近实测。</p>
<div class="controls"><div id="toggle"><button class="active">全程</button> <button>前 60 个月</button> <button>后 60 个月</button></div>
<label>配对窗口　<select id="pair"></select></label></div>
<div class="grid"><section>
<div class="legend"><b style="color:#b05914">原设 4</b><b style="color:#7753ad">系数 1</b><b style="color:#15629e">系数 0</b><span style="color:#15705c">▧ 实测范围交集</span></div>
<svg viewBox="0 0 650 465" id="plot" role="img" aria-label="库存与价格的相关和库存与升贴水的偏相关散点图"></svg>
<small>点击散点可追踪相同冲击历史，连线顺序为 4 → 1 → 0。选择“全部窗口”恢复全图。</small>
</section><section>
<h2 id="caption"></h2>
<table><thead><tr><th>系数</th><th>价量</th><th>价库</th><th>库存与升贴水</th></tr></thead><tbody id="summary"></tbody></table>
<small>价量与价库为相关系数，库存与升贴水为控制当月价量后的偏相关。</small>
<div id="note"></div>
<h2>同时进入实测区间的窗口数</h2>
<table><thead><tr><th>系数</th><th>价库</th><th>库存与升贴水</th><th>两项均符合</th></tr></thead><tbody id="coverage"></tbody></table>
<small>区间取两家调查及各报价口径的最小值和最大值。绿色矩形容许指标取自不同口径，判据较宽。</small></section></div>
<footer>市场对照为 2024 年 6 月至 2025 年 8 月的 15 次变化。每条模拟路径 120 个月，按 t = 20、36、60、76、92 取 16 个水平。各窗口共用历史。<br>
三档均从各自确定性锚出发，每档 16 条路径通过原方程检验。合成参数只用于机制对照。数据与方法见研究记录第 222、226 节。</footer>
</main><script>
const [D,B]=@DATA@, colors={4:'#b05914',1:'#7753ad',0:'#15629e'}, order=[4,1,0];
const $=id=>document.getElementById(id),pair=$('pair'),fmt=x=>(x>=0?'+':'−')+Math.abs(x).toFixed(3);
const x=a=>75+274*(1+a),y=a=>41+184*(1-a),key=r=>r[1]+'-'+r[2];
const tr=a=>'<tr>'+a.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
const dist=(r,j)=>Math.max(0,B[j][0]-r[3+j],r[3+j]-B[j][1]);
function med(a){a.sort((a,b)=>a-b);return (a[Math.floor(a.length/2)]+a[Math.floor((a.length-1)/2)])/2}
let rows;
function filter(i){
 [...$('toggle').children].forEach((b,j)=>b.classList.toggle('active',i==j));
 rows=D.filter(r=>i==0||(i==1?r[1]<60:r[1]>=60));
 pair.replaceChildren(new Option('全部窗口',''));
 for(const r of rows.filter(d=>d[0]==4))pair.add(new Option('路径 '+r[2]+' · t = '+r[1],key(r)));
 render()
}
function render(){
 let a=pair.value,points=rows.filter(r=>!a||key(r)==a),N=rows.length/3;
 const text=(u,v,s,align='middle',col='#486173')=>'<text x="'+u+'" y="'+v+'" text-anchor="'+align+'" font-size="14" fill="'+col+'">'+s+'</text>';
 let z=text(75,20,'库存与升贴水偏相关','start')+text(349,456,'现货实际涨幅与厂库增速的相关系数');
 for(const t of [-1,-.5,0,.5,1]){
  z+='<path d="M75 '+y(t)+' H623 M'+x(t)+' 41 V409" stroke="'+(t==0?'#8799aa':'#dbe3eb')+'"/>';
  z+=text(63,y(t)+5,t,'end')+text(x(t),431,t)
 }
 z+='<rect fill="#ceede0" stroke="#298269" x="'+x(B[0][0])+'" y="'+y(B[1][1])+'" width="'+(x(B[0][1])-x(B[0][0]))+'" height="'+(y(B[1][0])-y(B[1][1]))+'"/>';
 z+=text(x(med([...B[0]])),y(B[1][1])+25,'实测','middle','#166855');
 if(a)z+='<polyline fill="none" stroke="#34526d" stroke-width="2" points="'+points.map(r=>x(r[3])+','+y(r[4])).join(' ')+'"/>';
 for(const r of rows){
   const hit=key(r)==a;
   z+='<circle data-pair="'+key(r)+'" cx="'+x(r[3])+'" cy="'+y(r[4])+'" r="'+(hit?7:4.2)+'" fill="'+colors[r[0]]+'" fill-opacity="'+(hit?1:a ? .08 : .72)+'"><title>路径 '+r[2]+' · t = '+r[1]+' · 系数 '+r[0]+'　价库 '+fmt(r[3])+'　库存与升贴水 '+fmt(r[4])+'</title></circle>'
 }
 $('plot').innerHTML=z;
 $('caption').textContent=a?'所选窗口的三套政策':N+' 个窗口的中位数';
 $('summary').innerHTML=order.map(s=>tr([s,...[5,3,4].map(j=>fmt(med(points.filter(r=>r[0]==s).map(r=>r[j]))))])).join('');
 $('coverage').innerHTML=order.map(s=>{let p=rows.filter(r=>r[0]==s);return tr([s,...[0,1].map(j=>p.filter(r=>dist(r,j)==0).length),p.filter(r=>!dist(r,0)&&!dist(r,1)).length+' / '+N])}).join('');
 let t=points.filter(r=>r[0]==0),q=t.filter(r=>{let b=points.find(u=>u[0]==4&&key(u)==key(r));return dist(r,1)<dist(b,1)&&dist(r,0)>dist(b,0)}).length;
 $('note').textContent='调库系数从 4 降至 0 后，'+(a?(q?'所选窗口':'未命中'):q+' / '+N+' 个配对窗口')+'的库存与升贴水关系更接近实测，价库关系同时偏离得更远。';
}
$('plot').onclick=e=>{if(e.target.dataset.pair){pair.value=e.target.dataset.pair;render()}};
[...$('toggle').children].forEach((b,j)=>b.onclick=()=>filter(j));pair.onchange=render;filter(0);
</script></html>"""


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('source','output','selection'):
        parser.add_argument('--'+name,required=True,type=Path)
    a = parser.parse_args()
    draw(a.source,a.output,a.selection)
