"""Build the standalone Chinese lookup table from the audited source averages."""
import json

from .decision_audit import ROOT, read

TEMPLATE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BioWM-Bench · 测量选择</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f7;color:#163149;font:15px/1.65 system-ui,sans-serif}
main{max-width:1160px;margin:auto;padding:25px 18px}
header{background:#0d2137;padding:28px 32px;color:#fff;border-radius:18px}
small{color:#74e5cc;font-weight:700;letter-spacing:2px}h1{font-size:clamp(23px,4vw,34px);margin:6px 0 12px}
header p{color:#c4deee;margin:0}.tools{display:flex;flex-wrap:wrap;gap:13px;margin:18px 0}
label{font-size:13px;font-weight:650}select{display:block;margin-top:4px;padding:9px 16px;border-radius:8px;background:#fff;border:1px solid #b4c8d3;font:inherit;color:inherit}
#overview{font-weight:650;font-size:17px}.scroll{border-radius:12px;background:white;overflow:auto;border:1px solid #dae2e9}
table{border-spacing:0;width:100%;white-space:nowrap;text-align:right;font:14px/1.7 system-ui,sans-serif;font-variant-numeric:tabular-nums}
th,td{padding:8px 11px}th{background:#e3eef1;font-size:13px}td{border-top:1px solid #eef2f5}
tr:hover{background:#f2faf8}th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
.up{color:#006b59;font-weight:700}.down{color:#a04120;font-weight:700}tr.sep td{border-top:2px solid #aac6d2}
footer{font-size:14px;color:#485f74}b{color:#006b59}
</style>
<main><header><small>BIOWM-BENCH　 /　 MEASUREMENT SELECTION</small>
<h1>先补测哪个位置，能让下一次预测更准？</h1>
<p>3 个来源　·　8 种预测器　·　2 档预算　·　单轮与多轮　·　96 个配置</p>
<p>H100 双份权重复核　 /　 24 次采集　 /　 482 轮有效决策</p></header>
<div class="tools">
<label>历史信息<select id="mode"><option value="multi">多轮 · 保留测量历史</option><option value="single">单轮 · 恢复历史</option></select></label>
<label>每轮补测<select id="budget"><option value="one">一个位置</option><option value="half">一半位置</option></select></label>
<label>选择规则<select id="policy"><option value="disagreement">三模型分歧</option><option value="own">单模型预测变化</option></select></label>
<label>比较对象<select id="ref"><option value="random">随机选择</option><option value="recent">最近两帧的变化</option><option value="fixed">首轮固定分歧排序</option><option value="blind">排序时忽略上轮补测</option><option value="other">另一种模型规则</option></select></label>
<label>评分范围<select id="later"><option value="0">全部轮次</option><option value="1">排除首轮</option></select></label>
<label>来源<select id="source"><option value="">全部</option><option>S05</option><option>S06</option><option>S07</option></select></label>
</div>
<p id="overview" aria-live="polite"></p>
<section class="scroll"><table><thead><tr><th>来源</th><th>最终预测器</th><th>策略误差</th><th>参照误差</th><th>相对降幅</th><th>配对差值 ± 折间 SD</th><th>胜出折</th></tr></thead><tbody id="body"></tbody></table></section>
<footer><p><b>正值表示误差降低。</b> 以参照误差减策略误差，再除以参照误差。每个来源的分数按留出折等权平均。分母为 2 或 4 个折，共用同一来源的模型不构成独立实验。数值按未取整的分数比较。</p>
<p>每四帧内有三帧常规观测及一帧可选测量。单轮恢复完整的历史，多轮只保留实际选中的额外读数。分歧依据 GRU、TCN 和 Transformer 的预测差异。单模型规则依据最终预测器预测的变化幅度。全表为离线回放，不含另列的两项 Tahoe 实验。</p></footer></main>
<script>
const DATA=__DATA__;
const methods=['ARX','LGSSM','GRU','TCN','Transformer','Latent ODE','Neural CDE','Latent SDE'];
const el=id=>document.getElementById(id);
const val=id=>el(id).value;
const signed=(x,d)=>(x>0?'+':'')+x.toFixed(d);
function render(){
 const single=val('mode')==='single';
 el('ref').options[3].disabled=single;
 if(single && val('ref')==='blind') el('ref').value='random';
 const pol=val('policy'), isOwn=pol==='own';
 let ref=val('ref');
 if(ref==='blind' && isOwn) ref='own_blind';
 if(ref==='other') ref=isOwn?'disagreement':'own';
 const rows=DATA[+val('later')].filter(r=>r.mode===val('mode') && r.budget===val('budget') && (!val('source')||r.source===val('source')));
 let win=0,loss=0,html='';
 for(const row of rows){
  const a=row[pol],b=row[ref],dif=b.map((x,i)=>x-a[i]);
  const avg=a=>a.reduce((x,y)=>x+y,0)/a.length;
  const mean=avg(dif),pct=mean*100/avg(b);
  const sd=Math.sqrt(dif.reduce((x,y)=>x+(y-mean)**2,0)/(dif.length-1));
  const pos=mean>1e-12,neg=mean< -1e-12;
  win+=+pos;loss+=+neg;
  html+='<tr class="'+(row.model==='B01'?'sep':'')+'"><td>'+row.source+'</td><td>'+methods[+row.model.slice(1)-1]+'</td><td>'+avg(a).toFixed(6)+'</td><td>'+avg(b).toFixed(6)+'</td><td class="'+(pos?'up':neg?'down':'')+'">'+signed(pct,4)+'%</td><td>'+signed(mean,6)+' ± '+sd.toFixed(6)+'</td><td>'+dif.filter(x=>x>1e-12).length+' / '+dif.length+'</td></tr>';
 }
 el('body').innerHTML=html;
 el('overview').textContent='所选 '+rows.length+' 个组合中，'+win+' 个误差降低，'+loss+' 个升高，'+(rows.length-win-loss)+' 个持平。';
}
document.querySelectorAll('select').forEach(e=>e.addEventListener('change',render));render();
</script></html>"""

def build(prefix):
    groups={}
    for r in read(ROOT/(prefix+"folds.csv")):
        key = tuple(r[k] for k in ("source","model","mode","budget"))
        row=groups.setdefault(key,{k:r[k] for k in ("source","model","mode","budget")})
        for s in ("random","own","disagreement","fixed","recent","blind","own_blind"):
            row.setdefault(s,[]).append(float(r[s]))
    assert len(groups)==96
    return [groups[k] for k in sorted(groups)]


if __name__=="__main__":
    data=json.dumps([build(""),build("later_")],separators=(",",":"))
    (ROOT/"results.html").write_text(TEMPLATE.replace("__DATA__",data))
