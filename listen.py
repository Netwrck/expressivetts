"""Make a standalone, locally scored blind listening panel for matched WAV files."""

import argparse
import base64
import json
from pathlib import Path

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>ExpressiveTTS | Blind audition</title>
<style>
body{background:#10151e;color:#eeeae0;font:17px/1.45 system-ui;margin:5vh auto;padding:0 6vw;max-width:850px}
h1{font:44px Georgia;margin:.35em 0}small,output{color:#70dbc0}p{color:#c3c9d5}
section{border-top:1px solid #384254;padding:16px 0}blockquote{font:26px/1.3 Georgia;margin:12px 0}
article{display:flex;align-items:center;gap:10px;margin:8px 0}audio{width:100%;min-width:0}
button{padding:12px 16px;border:1px solid #68bcab;border-radius:20px;background:transparent;color:inherit;font-size:15px;cursor:pointer}
button[aria-pressed=true]{background:#70dbc0;color:#10151e}button:disabled{opacity:.45}
footer{position:sticky;bottom:0;background:#10151ef7;padding:16px 0}output{display:block;margin-top:8px}
</style>
<small>NETWRCK / EXPRESSIVE TTS</small><h1>Which take tells it best?</h1>
<p>Compare the same synthetic voice, line and seed. Listen for timing, natural emotion and lost words. Pick one per scene or tie. Order is randomized; nothing is uploaded. Reload to start over.</p>
<main></main><footer><button id=reveal disabled>Reveal results</button><output></output></footer>
<script>
const rows=DATA, main=document.querySelector('main'), vote=new Map(), reveal=document.querySelector('#reveal');
function el(parent,tag,text=''){let e=document.createElement(tag);e.textContent=text;parent.append(e);return e}
for(const [i,row] of rows.entries()){
 let s=el(main,'section');el(s,'small',String(i+1)+' / '+row.voice+' / '+row.style);el(s,'blockquote',row.input);
 let options=[];
 function choose(b,key){options.push(b);b.onclick=()=>{vote.set(i,key);for(let x of options)x.setAttribute('aria-pressed',String(x===b));reveal.disabled=vote.size!==rows.length}}
 for(let j=row.takes.length-1;j>0;j--){const k=Math.floor(Math.random()*(j+1));[row.takes[j],row.takes[k]]=[row.takes[k],row.takes[j]]}
 for(const [j,[key,url]] of row.takes.entries()){
  let a=el(s,'article'), letter=String.fromCharCode(65+j),p=el(a,'audio');p.controls=true;p.preload='none';p.src=url;p.setAttribute('aria-label','Take '+letter);
  p.onplay=()=>{for(let o of document.querySelectorAll('audio'))if(o!==p)o.pause()};
  choose(el(a,'button',letter),key)
 }
 choose(el(s,'button','Tie'),'Tie')
}
reveal.onclick=()=>{
 const totals=new Map();for(const v of vote.values())totals.set(v,(totals.get(v)||0)+1);
 document.querySelector('output').textContent=Array.from(totals,([k,v])=>k+': '+v).join(' / ');
 document.querySelectorAll('section').forEach((s,i)=>el(s,'p',rows[i].takes.map(([k],j)=>String.fromCharCode(65+j)+' = '+k).join('  /  ')));
 document.querySelectorAll('button').forEach(b=>b.disabled=true)
}
</script></html>"""

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("jobs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    a = p.parse_args()
    if not 2 <= len(a.folders) <= 6 or len({d.name for d in a.folders}) != len(
        a.folders
    ):
        raise ValueError("need two to six distinct folders")
    rows = []
    for i, job in enumerate(json.loads(a.jobs.read_text())):
        row = {k: job["request"][k] for k in ("voice", "style", "input")}
        row["takes"] = [
            [
                d.name,
                "data:audio/wav;base64,"
                + base64.b64encode((d / f"{i}.wav").read_bytes()).decode(),
            ]
            for d in a.folders
        ]
        rows.append(row)
    a.output.write_text(
        PAGE.replace("=DATA,", "=" + json.dumps(rows).replace("<", "\\u003c") + ",")
    )
