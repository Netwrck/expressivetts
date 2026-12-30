"""Offline reference-matched, blinded, two-candidate listening sessions."""

import argparse
import base64
import json
import subprocess
from pathlib import Path

from paired import DIRECTIONS

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Netwrck | Listening room</title>
<style>
body{margin:5vh auto;padding:0 5vw 4em;max-width:740px;background:#101621;color:#f6eee0;font:16px/1.5 system-ui}
header{display:flex;justify-content:space-between;color:#93e4d5;font-size:13px;letter-spacing:.08em}
h1{font:36px Georgia;margin:24px 0 6px}p{color:#c6ccda}section{padding:1rem;background:#202b3e;border-radius:16px;margin:12px 0}
audio{width:100%;height:42px}label{display:block}strong{color:#93e4d5}fieldset{border:0;padding:0;margin:1em 0}
button{background:#1b2436;border:1px solid #64748b;color:inherit;padding:12px 18px;margin:5px;border-radius:16px;font:inherit}
button:enabled{cursor:pointer}button:disabled{opacity:.4}button[aria-pressed=true],#next:enabled{background:#93e4d5;color:#101621}
</style><header><b>NETWRCK / LISTENING ROOM</b><span id=progress></span></header>
<main></main><script>
const trials=DATA,main=document.querySelector("main"),votes=[];
function shuffle(arr){for(let i=arr.length-1;i>0;i--){let j=Math.floor(Math.random()*(i+1));[arr[i],arr[j]]=[arr[j],arr[i]]}}
function add(parent,tag,t){const e=document.createElement(tag);e.textContent=t||"";parent.append(e);return e}
shuffle(trials);
function show(){
 main.replaceChildren();window.scrollTo(0,0);
 const i=votes.length;
 document.querySelector("#progress").textContent=i+" / "+trials.length;
 if(i===trials.length){
  add(main,"h1","Listening report");
  for(const k of ["delivery","quality"]){
   const totals={};for(const v of votes)totals[v[k]]=(totals[v[k]]||0)+1;
   add(main,"p",k+": "+JSON.stringify(totals));
  }
  const a=add(main,"a");a.download="listening.json";a.href=URL.createObjectURL(new Blob([JSON.stringify(votes,null,2)],{type:"application/json"}));add(a,"button","Save ratings");return
 }
 const r=trials[i];shuffle(r.variants);
 add(main,"h1",r.style.toUpperCase()+" / "+r.actor);
 add(main,"p",r.input+"  ·  Listen to all three. Judge delivery separately from voice identity. No uploads.");
 const box=add(main,"section"), played=new Set(),answer={actor:r.actor,style:r.style,order:r.variants.map(v=>v[0])};
 function ready(){next.disabled=played.size!==3||!answer.delivery||!answer.quality}
 for(const [name,url] of [["Qwen reference",r.ref],["A",r.variants[0][1]],["B",r.variants[1][1]]]){
  const l=add(box,"label");add(l,"strong",name);const a=add(l,"audio");a.controls=true;a.preload="none";a.src=url;a.setAttribute("aria-label",name);
  a.onplay=()=>{for(const o of main.querySelectorAll("audio"))if(a!==o)o.pause()};
  a.onended=()=>{played.add(name);ready()}
 }
 for(const [k,q] of [["delivery","Which is closer in emotion, rhythm and emphasis?"],["quality","Which is clearer and more natural, ignoring the reference?"]]){
  const f=add(main,"fieldset");add(f,"legend",q);
  for(const [j,l] of ["A","B","Tie","Neither"].entries()){
   const b=add(f,"button",l);b.onclick=()=>{answer[k]=j<2?r.variants[j][0]:l;for(const x of f.querySelectorAll("button"))x.setAttribute("aria-pressed",String(x===b));ready()}
  }
 }
 const next=add(main,"button",i===trials.length-1?"Reveal results":"Next pair");next.id="next";next.disabled=true;
 next.onclick=()=>{votes.push(answer);show()};
}
show();
</script></html>"""


def uri(path):
    blob = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(path),
            "-af",
            "loudnorm=I=-20:TP=-2:LRA=7",
            "-ar",
            "44100",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            "-",
        ],
        timeout=15,
    )
    # FFmpeg pipes use sentinel lengths; provide seekable RIFF data to browsers.
    pos = blob.index(b"data") + 4
    blob = (
        blob[:4]
        + (len(blob) - 8).to_bytes(4, "little")
        + blob[8:pos]
        + (len(blob) - pos - 4).to_bytes(4, "little")
        + blob[pos + 4 :]
    )
    return "data:audio/wav;base64," + base64.b64encode(blob).decode()


def make(root: Path, modes: list[str], output: Path):
    from ear import check, manifest

    if len(set(modes)) != 2 or any(
        Path(m).name != m or m in ("", ".", "..") for m in modes
    ):
        raise ValueError("two distinct candidate folder names required")
    trials = []
    pairs = check(root)
    manifest(root, pairs, modes)
    for r in pairs:
        if r["split"] != "holdout":
            continue
        i = list(DIRECTIONS).index(r["style"])
        trials.append(
            {
                "actor": r["actor"],
                "style": r["style"],
                "input": r["input"],
                "ref": uri(root / r["audio"]),
                "variants": [
                    [m, uri(root / m / r["actor"] / f"{i}.wav")] for m in modes
                ],
            }
        )
    output.write_text(
        PAGE.replace("=DATA,", "=" + json.dumps(trials).replace("<", "\\u003c") + ",")
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("modes", nargs=2)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    make(a.root, a.modes, a.output)
