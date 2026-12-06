"""Build the one-screen Explainer Space (explainer/): static HTML, no model calls. All data comes from results/.

  Panel 1: slider over the 330 consolidation steps of fresh consolidation 1 (memory_snapshots.jsonl): streamed task and
           family, the memory's entry text, the matcher's family for the entry, and a timeline strip
           (streamed family / entry family / match).
  Panel 2: entry-swap heat map (swap_matrix.json + swap_matrix_selection.json) with hover: entry text, n tasks, solved.
  Glossary: task family, memory entry, consolidation step.
Usage: python src/build_explainer.py   -> explainer/index.html, explainer/README.md
"""
from __future__ import annotations

import json

from common import ROOT, RESULTS
from build_space import md_to_html
from writing import fill_sections, read

OUT = ROOT / "explainer"
REPRO = "https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/repro-2605.12978-arc-stream-will13cb"
DATASET = "https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/repro-2605.12978-arc-stream-results-will13cb"
FAMILIES = ["compose_horizontal", "detect_color_property", "detect_inside_frame_relation",
            "detect_key_marker_rule", "detect_largest_objects_select", "group_by_shape_then_select"]
# Plain names and the selection rule from the paper's Table 8 (p.20)
NAMES = {"compose_horizontal": ("Two-panel", "uses the left or right half of a two-panel input"),
         "detect_color_property": ("Color", "acts on objects of one target color"),
         "detect_inside_frame_relation": ("Inside frame", "acts on objects strictly inside a hollow frame"),
         "detect_key_marker_rule": ("Key marker", "a marker cell in the top-left corner decides whether anything happens"),
         "detect_largest_objects_select": ("Largest", "acts on the largest object(s) by cell count"),
         "group_by_shape_then_select": ("Common shape", "acts on the objects whose shape is most frequent")}
LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # validated categorical slots 1-6
DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23"]
P = "<!-- WILL WRITES THIS -->"


def data() -> dict:
    snaps = [json.loads(l) for l in (RESULTS / "memory_snapshots.jsonl").open()]
    s1 = [s for s in snaps if s["source"] == "fresh_consolidation_1"]
    sm = json.loads((RESULTS / "swap_matrix.json").read_text())
    sel = json.loads((RESULTS / "swap_matrix_selection.json").read_text())["entries"]
    ow = json.loads((RESULTS / "finding_overwrite.json").read_text())
    shift = ow["fresh_gpt54_circular_shift_test"]
    n = sm["tasks_per_family"]
    t = sm["table_pass1_entry_family_x_task_family"]
    return {
        "families": FAMILIES, "names": NAMES,
        "steps": [{"s": x["step"], "e": x["epoch"], "task": x["streamed_task"], "tf": FAMILIES.index(x["streamed_family"]),
                   "mf": FAMILIES.index(x["matcher_family"]), "ok": x["lag0_match"], "txt": x["entries"]} for x in s1],
        "single": sum(1 for x in s1 if x["n_entries"] == 1), "nsteps": len(s1),
        "match": sum(1 for x in s1 if x["lag0_match"]), "shift_mean": shift["null_mean"],
        "swap": {"n": [n[f] for f in FAMILIES],
                 "cells": [[t[e][f] for f in FAMILIES] for e in FAMILIES],
                 "solved": [[round(t[e][f] * n[f] / 100) for f in FAMILIES] for e in FAMILIES],
                 "entry": [sel[e]["entry_text"] for e in FAMILIES], "step": [sel[e]["step"] for e in FAMILIES],
                 "diag": sm["diagonal_pass1"], "off": sm["off_diagonal_pass1"],
                 "p": sm["primary_within_task"]["p_sign_flip_permutation_two_sided"],
                 "d": sm["primary_within_task"]["mean_own_minus_mean_other5_pts"]},
    }


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Which memory survives? — arXiv 2605.12978 explainer</title>
<style>
:root{color-scheme:light;--bg:#fff;--fg:#191919;--fg2:#5f5f5f;--line:#e2e2e2;--card:#f6f7f9;--ok:#191919;--bad:#ec4647;
__LIGHTVARS__}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#151515;--fg:#efefef;--fg2:#a3a3a3;--line:#353535;--card:#1f1f1f;--ok:#efefef;--bad:#eb6263;
__DARKVARS__}}
*{box-sizing:border-box}html,body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:1320px;margin:0 auto;padding:16px 22px 10px;display:grid;grid-template-rows:auto auto 1fr auto;gap:10px;min-height:100vh}
header h1{font-size:21px;margin:0}header p{margin:2px 0 0;color:var(--fg2)}header a{color:inherit}
.stats{display:flex;flex-wrap:wrap;gap:6px 22px;color:var(--fg2);font-size:13px}.stats b{color:var(--fg);font-size:15px}
.grid{display:grid;grid-template-columns:1.15fr 1fr;gap:16px;min-height:0}
.panel{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;display:flex;flex-direction:column;gap:10px;min-width:0}
.panel h2{font-size:16px;margin:0}.lead{margin:0;color:var(--fg2)}
.ctrl{display:flex;align-items:center;gap:10px}.ctrl input[type=range]{flex:1;accent-color:#257de0;height:28px}
button{font:inherit;border:1px solid var(--line);background:var(--bg);color:var(--fg);border-radius:6px;padding:4px 10px;cursor:pointer}
.stepno{font-variant-numeric:tabular-nums;min-width:150px;color:var(--fg2)}
.row{display:flex;align-items:center;gap:8px;flex-wrap:wrap}.lbl{color:var(--fg2);min-width:118px;font-size:13px}
.chip{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--line);background:var(--bg);border-radius:999px;padding:2px 10px 2px 6px;font-weight:600}
.dot{width:12px;height:12px;border-radius:50%;flex:none}
.entry{background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:10px 12px;min-height:96px;font-size:14.5px}
.entry .n{color:var(--fg2);font-size:12px;margin-bottom:4px}
.verdict{font-size:13px;font-weight:600}.verdict.ok{color:var(--ok)}.verdict.bad{color:var(--bad)}
canvas{width:100%;display:block;cursor:pointer;border-radius:4px}
.legend{display:flex;flex-wrap:wrap;gap:4px 12px;font-size:12px;color:var(--fg2)}.legend span{display:inline-flex;align-items:center;gap:5px}
.sw{width:10px;height:10px;border-radius:2px;display:inline-block}
.hm{display:grid;grid-template-columns:auto repeat(6,1fr);gap:3px;font-size:12px;align-items:stretch}
.hm .h{color:var(--fg2);text-align:center;padding:2px 0;display:flex;flex-direction:column;align-items:center;justify-content:end;gap:2px}
.hm .r{color:var(--fg2);display:flex;align-items:center;gap:6px;padding-right:6px;white-space:nowrap}
.cell{border-radius:4px;display:flex;align-items:center;justify-content:center;font-variant-numeric:tabular-nums;aspect-ratio:1.7/1;cursor:default;outline-offset:-2px;font-size:13px}
.cell.diag{box-shadow:inset 0 0 0 2px #fff,0 0 0 2.5px var(--fg);font-weight:700}
.tip{position:fixed;pointer-events:none;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:8px 10px;max-width:340px;font-size:12.5px;box-shadow:0 4px 18px rgba(0,0,0,.15);display:none;z-index:9}
.gloss{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;font-size:13px}.gloss div{border-top:1px solid var(--line);padding-top:6px}.gloss b{display:block}
.small{font-size:12px;color:var(--fg2)}.small a{color:inherit}
.why{border:1.5px dashed var(--line);border-radius:8px;padding:6px 10px;font-size:12.5px;color:var(--fg2)}
@media (max-width:900px){.grid,.gloss{grid-template-columns:1fr}}
</style></head><body><div class="wrap">
<header><h1>Which memory survives when an LLM keeps rewriting it?</h1>
<p>An interactive look at one experiment from <a href="https://arxiv.org/abs/2605.12978">arXiv 2605.12978</a> (ARC-AGI Stream, GPT-5.4), re-run for a reproduction.
<a href="__REPRO__">Full reproduction, numbers and caveats →</a></p></header>
<div class="stats"><span><b id="st1"></b> steps: the memory holds a single entry</span>
<span><b id="st2"></b> of steps: the entry matches the family of the task just streamed (<span id="st3"></span> for a shifted task order)</span>
<span>frozen entries solve <b id="st4"></b> of tasks in their own family vs <b id="st5"></b> in other families</span></div>
<div class="grid">
<section class="panel" aria-label="Consolidation steps">
<h2>1 · Watch the memory being rewritten</h2>
<p class="lead">Consolidation: after each task, GPT-5.4 rewrites its memory using the current memory and that task's correct solution. Drag through all 330 rewrites (33 tasks, 10 passes).</p>
<div class="ctrl"><button id="play" aria-label="play">▶ Play</button><input id="slider" type="range" min="1" max="330" value="330" aria-label="consolidation step"><span class="stepno" id="stepno"></span></div>
<div class="row"><span class="lbl">Task streamed now</span><span class="chip" id="tchip"></span><span class="small" id="tdef"></span></div>
<div class="entry"><div class="n" id="ehead"></div><div id="etext"></div></div>
<div class="row"><span class="lbl">Entry describes</span><span class="chip" id="mchip"></span><span class="verdict" id="verdict"></span></div>
<div style="display:grid;grid-template-columns:auto 1fr;gap:0 8px;align-items:start"><div class="small" style="display:grid;grid-template-rows:24px 24px 14px;gap:3px;line-height:24px"><span>streamed task</span><span>memory entry</span><span style="line-height:14px">match</span></div>
<canvas id="strip" height="80" aria-label="timeline of streamed and entry families"></canvas></div>
<div class="legend" id="legend"></div>
<div class="small">Each column is one step; thin lines mark the 10 passes. “memory entry” = the family the entry describes (automatic text matcher, misses kept); match = dark, no match = red. Click the strip to jump.</div>
</section>
<section class="panel" aria-label="Entry swap matrix">
<h2>2 · Freeze each entry and test it on all tasks</h2>
<p class="lead">One memory entry per family was taken from the run on the left, frozen, and given to GPT-5.4 while it solved all 33 tasks. Each cell is the share of tasks solved. Outlined cells: an entry used on its own family. Hover a cell.</p>
<div class="hm" id="hm"></div>
<div class="small">Rows: frozen entry (by the family it describes). Columns: task family (number of tasks). One attempt per task, so each cell rests on 3–8 tasks. Pre-registered test: own-family entry vs the other five, <span id="pre"></span>.</div>
</section></div>
<footer>
<div class="gloss">
<div><b>Task family</b>Each of the 33 tasks belongs to one of 6 families, set by which objects the change applies to (e.g. “the largest objects”). 3–8 tasks per family.</div>
<div><b>Memory entry</b>The text the model keeps between tasks and reads before solving. In this setup it is one short strategy note at almost every step.</div>
<div><b>Consolidation step</b>One rewrite of the memory: current memory + one new task with its correct solution → new memory.</div></div>
__WHY__
<p class="small">Data: fresh GPT-5.4 run (<code>gpt-5.4-2026-03-05</code>) on the authors' harness, one consolidation for panel 1 and its frozen entries for panel 2; one sample per task. Match = automatic TF-IDF matcher; “shifted task order” = the same entries compared with a circularly shifted sequence of tasks (mean over 329 shifts). <a href="__REPRO__">Details and all statistics</a> · <a href="__DATASET__">data</a></p>
</footer></div>
<div class="tip" id="tip"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const css=getComputedStyle(document.documentElement), col=i=>css.getPropertyValue('--f'+i).trim();
const nm=i=>D.names[D.families[i]][0], df=i=>D.names[D.families[i]][1];
const $=id=>document.getElementById(id), pct=x=>Math.round(100*x)+'%';
$('st1').textContent=D.single+'/'+D.nsteps; $('st2').textContent=pct(D.match/D.nsteps);
$('st3').textContent=pct(D.shift_mean/D.nsteps); $('st4').textContent=D.swap.diag.toFixed(1)+'%'; $('st5').textContent=D.swap.off.toFixed(1)+'%';
$('pre').textContent=(D.swap.d>0?'+':'')+D.swap.d.toFixed(1)+' points, p = '+D.swap.p.toFixed(3);
const chip=(el,i)=>{el.innerHTML='<span class="dot" style="background:'+col(i)+'"></span>'+nm(i)};
$('legend').innerHTML=D.families.map((f,i)=>'<span><i class="sw" style="background:'+col(i)+'"></i>'+nm(i)+'</span>').join('');
const slider=$('slider'), cv=$('strip'), ctx=cv.getContext('2d');
function draw(cur){const w=cv.clientWidth, dpr=devicePixelRatio||1; cv.width=w*dpr; cv.height=80*dpr; ctx.scale(dpr,dpr);
 const cw=w/D.nsteps, rows=[24,24,14], y0=[0,27,54];
 D.steps.forEach((s,k)=>{const x=k*cw; ctx.fillStyle=col(s.tf); ctx.fillRect(x,y0[0],Math.max(cw-0.3,0.6),rows[0]);
  ctx.fillStyle=col(s.mf); ctx.fillRect(x,y0[1],Math.max(cw-0.3,0.6),rows[1]);
  ctx.fillStyle=s.ok?css.getPropertyValue('--ok'):css.getPropertyValue('--bad'); ctx.fillRect(x,y0[2],Math.max(cw-0.3,0.6),rows[2]);});
 ctx.strokeStyle=css.getPropertyValue('--line'); for(let e=1;e<10;e++){const x=e*33*cw; ctx.beginPath(); ctx.moveTo(x,0); ctx.lineTo(x,68); ctx.stroke();}
 const x=(cur-1)*cw; ctx.strokeStyle=css.getPropertyValue('--fg'); ctx.lineWidth=2; ctx.strokeRect(x-1,-1,cw+2,70);}
function show(n){const s=D.steps[n-1]; slider.value=n;
 $('stepno').textContent='step '+n+' of 330 · pass '+s.e+' of 10'; chip($('tchip'),s.tf); $('tchip').innerHTML+=' &nbsp;<span class="small">task '+s.task+'</span>';
 $('tdef').textContent=df(s.tf); $('ehead').textContent='Memory after this step ('+s.txt.length+(s.txt.length==1?' entry':' entries')+')';
 $('etext').innerHTML=s.txt.map(t=>'<div>'+t.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))+'</div>').join('<hr style="border:0;border-top:1px solid var(--line)">');
 chip($('mchip'),s.mf); const v=$('verdict'); v.className='verdict '+(s.ok?'ok':'bad'); v.textContent=s.ok?'✓ same family as the task just streamed':'✗ a different family'; draw(n);}
slider.addEventListener('input',()=>show(+slider.value));
cv.addEventListener('click',e=>{const r=cv.getBoundingClientRect(); show(Math.min(330,Math.max(1,Math.floor((e.clientX-r.left)/r.width*330)+1)))});
let timer=null; $('play').onclick=()=>{if(timer){clearInterval(timer);timer=null;$('play').textContent='▶ Play';return}
 if(+slider.value>=330)show(1); $('play').textContent='❚❚ Pause'; timer=setInterval(()=>{const n=+slider.value+1; if(n>330){clearInterval(timer);timer=null;$('play').textContent='▶ Play';return} show(n)},90)};
addEventListener('resize',()=>draw(+slider.value));
// heat map
const hm=$('hm'), tip=$('tip'); const ramp=v=>{const a=[[244,249,255],[204,227,253],[132,185,243],[51,140,237],[27,100,190],[14,61,126]]; const t=v/100*(a.length-1), i=Math.min(a.length-2,Math.floor(t)), f=t-i;
 return 'rgb('+a[i].map((c,k)=>Math.round(c+(a[i+1][k]-c)*f)).join(',')+')'};
let h='<div></div>'+D.families.map((f,j)=>'<div class="h"><i class="dot" style="background:'+col(j)+'"></i>'+nm(j)+'<span>('+D.swap.n[j]+')</span></div>').join('');
D.families.forEach((f,i)=>{h+='<div class="r"><i class="dot" style="background:'+col(i)+'"></i>'+nm(i)+' entry</div>';
 D.families.forEach((g,j)=>{const v=D.swap.cells[i][j]; h+='<div class="cell'+(i==j?' diag':'')+'" data-i="'+i+'" data-j="'+j+'" tabindex="0" style="background:'+ramp(v)+';color:'+(v>=60?'#fff':'#191919')+'">'+v.toFixed(0)+'%</div>'})});
hm.innerHTML=h;
function tipOn(e,el){const i=+el.dataset.i,j=+el.dataset.j; tip.innerHTML='<b>'+nm(i)+' entry</b> (step '+D.swap.step[i]+') on <b>'+nm(j)+'</b> tasks<br>solved '+D.swap.solved[i][j]+' of '+D.swap.n[j]+' ('+D.swap.cells[i][j].toFixed(1)+'%)'+(i==j?' · own family':'')+'<hr style="border:0;border-top:1px solid var(--line)"><span class="small">'+D.swap.entry[i]+'</span>';
 tip.style.display='block'; const r=el.getBoundingClientRect(); const x=(e&&e.clientX)||r.right, y=(e&&e.clientY)||r.bottom; tip.style.left=Math.min(innerWidth-360,x+14)+'px'; tip.style.top=Math.min(innerHeight-tip.offsetHeight-8,y+14)+'px'}
hm.querySelectorAll('.cell').forEach(el=>{el.addEventListener('mousemove',e=>tipOn(e,el)); el.addEventListener('focus',()=>tipOn(null,el));
 el.addEventListener('mouseleave',()=>tip.style.display='none'); el.addEventListener('blur',()=>tip.style.display='none')});
const m=location.hash.match(/step=(\d+)/); show(m?Math.min(330,Math.max(1,+m[1])):330);
addEventListener('hashchange',()=>{const m=location.hash.match(/step=(\d+)/); if(m)show(Math.min(330,Math.max(1,+m[1])))});
</script></body></html>
"""


def readme() -> str:
    return f"""---
title: "Explainer 2605.12978: which memory survives (will13cb)"
sdk: static
pinned: false
---

# Which memory survives when an LLM keeps rewriting it?

One-screen interactive explainer for one experiment from arXiv 2605.12978 (ARC-AGI Stream, GPT-5.4), built from the
results of the reproduction Space. Static page, no model calls.

- Panel 1: a slider over the 330 consolidation steps of one fresh GPT-5.4 run, showing the streamed task's family, the
  memory's entry text, and the family the entry describes.
- Panel 2: each family's entry frozen and tested on all 33 tasks (entry-swap heat map, pre-registered).

Full reproduction, statistics and caveats: <{REPRO}> · Data: <{DATASET}>

## Why this concept

{P}
"""


def why_html() -> str:
    text = read("explainer_why.md")
    if not text:
        return f'<div class="why">Why this concept: {P} (to be written by the author)</div>'
    return '<div class="why" style="border-style:solid;color:var(--fg)"><b>Why this concept</b> ' + md_to_html(text) + "</div>"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    lv = "".join(f"--f{i}:{c};" for i, c in enumerate(LIGHT))
    dv = "".join(f"--f{i}:{c};" for i, c in enumerate(DARK))
    page = (PAGE.replace("__LIGHTVARS__", lv).replace("__DARKVARS__", dv).replace("__REPRO__", REPRO)
            .replace("__DATASET__", DATASET).replace("__WHY__", why_html()).replace("__DATA__", json.dumps(data(), ensure_ascii=False).replace("</", "<\\/")))
    (OUT / "index.html").write_text(page, encoding="utf-8")
    (OUT / "README.md").write_text(fill_sections(readme()), encoding="utf-8")
    print("built", OUT)


if __name__ == "__main__":
    main()
