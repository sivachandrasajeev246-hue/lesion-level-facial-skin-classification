"""Step 20: offline review page for the cleanlab-flagged training lesions (problem 2: label noise).

Writes <repository>/flagged_photos/review.html (open it in a browser; works without internet). It uses the
crops and original photos s16 already copied there. Decisions are saved in the browser as you go and exported as
flagged_photos/review_decisions.csv (button "Export CSV"), which the next training round reads:
  roi_index, photo, given_label, suggested_label, p_given, decision (keep|relabel|drop), final_label
Lesions not reviewed stay as they are (given label). Only training lesions were flagged; test labels are never touched.

  python s20_review_page.py
"""
import json

import cv2
import pandas as pd

from common import CLASSES
from s16_export_flagged import DST


def main():
    df = pd.read_csv(DST / "flagged_lesions.csv").sort_values(["p_given", "roi_index"])
    sizes = {}
    for p in df.photo.unique():
        h, w = cv2.imread(str(DST / "original_photos" / p)).shape[:2]
        sizes[p] = (w, h)
    rows = [{"roi": int(r.roi_index), "photo": r.photo, "box": [int(r.x1), int(r.y1), int(r.x2), int(r.y2)],
             "wh": sizes[r.photo], "given": r.given_label, "sugg": r.suggested_label,
             "p": round(float(r.p_given), 3), "crop": r.crop_file} for r in df.itertuples()]
    html = TEMPLATE.replace("__DATA__", json.dumps(rows)).replace("__CLASSES__", json.dumps(CLASSES))
    (DST / "review.html").write_text(html, encoding="utf-8")
    print(f"{len(rows)} flagged lesions -> {DST / 'review.html'}")


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Label Review</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#ddddd8;--acc:#2f6fdb;--ok:#2e8b57;--warn:#c27c0e;--bad:#c0392b}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#21211f;--ink:#ecece8;--mute:#9a9a94;--line:#3a3a37;--acc:#6b9cf0}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,Segoe UI,sans-serif}
header{display:flex;flex-wrap:wrap;gap:12px;align-items:center;padding:12px 16px;border-bottom:1px solid var(--line);background:var(--card)}
h1{font-size:16px;margin:0 8px 0 0}.bar{flex:1;min-width:160px;height:8px;background:var(--line);border-radius:4px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--ok)}select,button{font:inherit;color:inherit;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:6px 10px;cursor:pointer}
button:hover{border-color:var(--acc)}main{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.3fr);gap:16px;padding:16px;max-width:1300px;margin:auto}
@media (max-width:820px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.crop{width:100%;max-width:360px;aspect-ratio:1;object-fit:contain;background:#000;border-radius:6px;display:block;margin:auto}
.photo{position:relative;width:100%}.photo img{width:100%;display:block;border-radius:6px}
.photo b{position:absolute;border:2px solid #ffde00;box-shadow:0 0 0 2px #000a}
.meta{display:grid;grid-template-columns:auto 1fr;gap:4px 12px;margin:12px 0}.meta span:nth-child(odd){color:var(--mute)}
.lab{font-weight:600}.acts{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}.acts button{flex:1 1 140px}
.k{color:var(--mute);font-size:12px}.state{font-weight:600}.keep{color:var(--ok)}.relabel{color:var(--warn)}.drop{color:var(--bad)}
.nav{display:flex;gap:8px;justify-content:space-between;margin-top:12px}.help{color:var(--mute);font-size:12px;margin-top:10px}
</style></head><body>
<header><h1>Flagged lesion review</h1>
<label>Class <select id="f"><option value="">all</option></select></label>
<label><input type="checkbox" id="todo"> only unreviewed</label>
<div class="bar"><i id="pb"></i></div><span id="pt"></span>
<button id="exp">Export CSV</button><button id="imp">Import CSV</button><input type="file" id="file" accept=".csv" hidden>
</header>
<main>
<section class="card">
 <img class="crop" id="crop" alt="lesion crop">
 <div class="meta"><span>Given label</span><span class="lab" id="given"></span>
 <span>Model suggests</span><span class="lab" id="sugg"></span>
 <span>P(given label)</span><span id="p"></span><span>Decision</span><span class="state" id="st"></span>
 <span>Lesion</span><span id="pos"></span></div>
 <div class="acts"><button id="bk">Keep given <span class="k">K</span></button>
 <button id="bs">Use suggested <span class="k">S</span></button><button id="bd">Drop / unsure <span class="k">D</span></button></div>
 <div class="acts" id="cls"></div>
 <div class="nav"><button id="prev">&larr; Prev</button><button id="next">Next &rarr;</button></div>
 <p class="help">Keys: K keep, S suggested, D drop, 1-6 set class, arrows move. Ordered from most-likely-wrong first.
 Progress is saved in this browser; use Export CSV and save it as <b>review_decisions.csv</b> in this folder.</p>
</section>
<section class="card"><div class="photo" id="ph"><img id="img" alt="full photo"><b id="box"></b></div></section>
</main>
<script>
const D=__DATA__, C=__CLASSES__, KEY="flagged_review_v1";
let dec={}; try{dec=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
const $=id=>document.getElementById(id); let view=[], i=0;
C.forEach((c,k)=>{$("f").add(new Option(c,c));const b=document.createElement("button");b.textContent=`${k+1} ${c}`;b.onclick=()=>set(c);$("cls").append(b)});
function save(){try{localStorage.setItem(KEY,JSON.stringify(dec))}catch(e){}}
function filt(){const f=$("f").value,t=$("todo").checked;view=D.filter(r=>(!f||r.given===f)&&(!t||!dec[r.roi]));i=Math.min(i,Math.max(view.length-1,0));show()}
function show(){const n=Object.keys(dec).length;$("pb").style.width=(100*n/D.length)+"%";$("pt").textContent=`${n} / ${D.length} reviewed`;
 const r=view[i]; if(!r){$("pos").textContent="nothing to show";return}
 $("crop").src=r.crop; $("img").src="original_photos/"+r.photo; $("given").textContent=r.given; $("sugg").textContent=r.sugg; $("p").textContent=r.p;
 const [x1,y1,x2,y2]=r.box,[w,h]=r.wh,b=$("box").style; b.left=100*x1/w+"%"; b.top=100*y1/h+"%"; b.width=100*(x2-x1)/w+"%"; b.height=100*(y2-y1)/h+"%";
 const d=dec[r.roi]; $("st").className="state "+(d?d.decision:""); $("st").textContent=d?(d.decision==="relabel"?"relabel -> "+d.label:d.decision):"not reviewed";
 $("pos").textContent=`${i+1} of ${view.length} (roi ${r.roi}, ${r.photo})`}
function set(label){const r=view[i]; if(!r)return; dec[r.roi]=label===null?{decision:"drop",label:""}:{decision:label===r.given?"keep":"relabel",label}; save();
 if($("todo").checked){filt()}else{i=Math.min(i+1,view.length-1);show()}}
$("bk").onclick=()=>set(view[i].given); $("bs").onclick=()=>set(view[i].sugg); $("bd").onclick=()=>set(null);
$("prev").onclick=()=>{i=Math.max(i-1,0);show()}; $("next").onclick=()=>{i=Math.min(i+1,view.length-1);show()};
$("f").onchange=filt; $("todo").onchange=filt;
document.onkeydown=e=>{if(e.target.tagName==="SELECT")return;const k=e.key.toLowerCase();
 if(k==="k")$("bk").click();else if(k==="s")$("bs").click();else if(k==="d")$("bd").click();
 else if(k>="1"&&k<=String(C.length))set(C[+k-1]);else if(e.key==="ArrowRight")$("next").click();else if(e.key==="ArrowLeft")$("prev").click()};
$("exp").onclick=()=>{const rows=[["roi_index","photo","given_label","suggested_label","p_given","decision","final_label"]];
 D.forEach(r=>{const d=dec[r.roi];if(d)rows.push([r.roi,r.photo,r.given,r.sugg,r.p,d.decision,d.decision==="drop"?"":d.label])});
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([rows.map(x=>x.join(",")).join("\n")+"\n"],{type:"text/csv"}));a.download="review_decisions.csv";a.click()};
$("imp").onclick=()=>$("file").click();
$("file").onchange=e=>{const fr=new FileReader();fr.onload=()=>{fr.result.trim().split(/\r?\n/).slice(1).forEach(l=>{const x=l.split(",");dec[x[0]]={decision:x[5],label:x[6]||""}});save();filt()};fr.readAsText(e.target.files[0])};
filt();
</script></body></html>
"""

if __name__ == "__main__":
    main()
