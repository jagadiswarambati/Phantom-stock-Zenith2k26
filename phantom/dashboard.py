"""Standalone HTML screen: no server, no internet."""
import json
import numpy as np

PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Shelf checks</title>
<style>body{font:15px system-ui,sans-serif;margin:16px;color:#17202a;background:#fff}select{font:inherit;margin-right:12px;padding:4px}
.w{overflow-x:auto}table{border-collapse:collapse;width:100%;margin-top:12px}td,th{border-bottom:1px solid #ddd;padding:6px 8px;text-align:left}
tbody tr{cursor:pointer}tbody tr.on{background:#e7f0fb}svg{width:100%;max-width:900px;height:auto}</style>
<h2>Shelf checks for this morning</h2>
<p>Score is a ranking signal, not a calibrated probability. Data up to the previous day. Scores below 0.5 are weak evidence, listed only to fill the 20 checks.</p>
<label>Store <select id="s"></select></label><label>Date <select id="d"></select></label>
<div id="c"></div><div class="w"><table><thead><tr><th>#</th><th>SKU</th><th>Score</th><th>Why</th><th>N for 0.5</th></tr></thead><tbody></tbody></table></div>
<script>
const D=__DATA__;
const el=id=>document.getElementById(id), tb=document.querySelector('tbody');
const fill=(s,v)=>v.forEach(x=>s.add(new Option(x,x)));
fill(el('s'),[...new Set(D.rows.map(r=>r.store_id))]); fill(el('d'),[...new Set(D.rows.map(r=>r.date))].reverse());
function chart(r){
 const h=D.series[r.store_id+'|'+r.sku_id], end=D.dates.indexOf(r.date), from=Math.max(0,end-60);
 const u=h.units.slice(from,end), k=h.stock.slice(from,end), W=900,H=240,n=u.length;
 const mu=Math.max(1,...u.map(v=>v||0)), mk=Math.max(1,...k.map(v=>v||0)), x=i=>40+i*(W-80)/n;
 let g=u.map((v,i)=>v==null?'':`<rect x="${x(i)}" y="${200-170*v/mu}" width="${(W-80)/n-2}" height="${170*v/mu}" fill="#2f6db5"><title>${D.dates[from+i]}: ${v} sold</title></rect>`).join('');
 let path='',pen=false; k.forEach((v,i)=>{if(v==null){pen=false;return}path+=(pen?'L':'M')+(x(i)+4)+' '+(200-170*v/mk);pen=true});
 el('c').innerHTML=`<h3>${r.sku_id}: last ${n} days</h3><svg viewBox="0 0 ${W} ${H}">${g}<path d="${path}" fill="none" stroke="#d1495b" stroke-width="2"/>
 <line x1="40" y1="200" x2="860" y2="200" stroke="#999"/><text x="40" y="218">${D.dates[from]}</text><text x="780" y="218">${D.dates[end-1]}</text>
 <text x="40" y="18" fill="#2f6db5">Bars: units sold (max ${mu})</text><text x="560" y="18" fill="#d1495b">Line: system stock (max ${mk})</text></svg>`;
}
function draw(){
 const rows=D.rows.filter(r=>r.store_id===el('s').value&&r.date===el('d').value);
 tb.innerHTML=''; el('c').innerHTML=rows.length?'':'<p>No items to check.</p>';
 rows.forEach((r,i)=>{const tr=tb.insertRow(); [r.rank,r.sku_id,r.score.toFixed(2),r.reason,r.implied_n].forEach(v=>tr.insertCell().textContent=v);
  tr.onclick=()=>{[...tb.rows].forEach(x=>x.className='');tr.className='on';chart(r)}; if(!i)tr.onclick();});
}
el('s').onchange=el('d').onchange=draw; draw();
</script>"""


def write(path, panel, alerts):
    si = {v: i for i, v in enumerate(panel.stores)}
    ki = {v: i for i, v in enumerate(panel.skus)}
    clean = lambda a: [None if np.isnan(v) else int(v) for v in a]
    series = {f"{s}|{k}": {"units": clean(panel.units[si[s], ki[k]]), "stock": clean(panel.stock[si[s], ki[k]])}
              for s, k in alerts[["store_id", "sku_id"]].drop_duplicates().itertuples(index=False)}
    data = {"dates": [d.date().isoformat() for d in panel.dates], "rows": alerts.to_dict("records"), "series": series}
    blob = json.dumps(data, default=str).replace("</", "<\\/")
    with open(path, "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__DATA__", blob))
