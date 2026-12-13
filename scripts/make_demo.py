"""Build a self-contained HTML demo of the model's decisions from saved test predictions.

Two views, both read from the predictions_test.jsonl files that scripts/evaluate.py writes (no GPU):
  * Decisions: a few test questions per source (image, state, question, the probability of every
    option for each model, the gold answer). Picked by a fixed rule, shown on each card:
    "base wrong, LoRA right" (or "confident and right" with one model), then the most confident mistake.
  * Episode: one test episode stepped through decision point by decision point, with each model's
    next_action distribution next to the action the robot executed.

Presentation mode (button or key P): larger type, one card per row, and only the options that matter
(the gold answer, each model's answer and the last model's top 3). The episode has a confidence
threshold: the last model acts when its top probability reaches it and asks again otherwise, and the
strip and counters show how often acting would have been right.

Probabilities are calibrated with the temperatures in each folder's metrics.json. Options are not
shuffled at evaluation, so logit i belongs to option i of the record.

Usage (models in display order; the last one is the model the selection is about; a label given
twice merges folders, e.g. the own test and ERQA):
    .venv-train/bin/python scripts/make_demo.py configs/train_qwen3.5-4b_v2.yaml \
        --model "4B base=runs/qwen3.5-4b-lora_v2/eval" --model "4B base=runs/qwen3.5-4b-lora_v2/eval_erqa" \
        --model "4B + LoRA=runs/qwen3.5-4b-lora_v2/best/eval" \
        --model "4B + LoRA=runs/qwen3.5-4b-lora_v2/best/eval_erqa" \
        --data-config configs/eval_erqa.yaml --out demo/index.html
Closed-loop episodes rendered by scripts/render_s1arena_episode.py are added with --loop "label=<out>/episode.json".
"""
import argparse
import base64
import collections
import html
import io
import json
import re
import shutil
import sys
from pathlib import Path

import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.calibration import softmax  # noqa: E402
from src.training.config import load_config  # noqa: E402
from src.training.data import load_splits  # noqa: E402

GENERIC_KEY = re.compile(r"^([A-Z]|(step|object|option|level)_\d+|\d+)$")
CHOICE_FIRST = ("next_action", "next_step", "next_target", "answer", "correct_answer")
COLORS = ("#8A93A6", "#C8561B", "#2B5FA8", "#2E8B57")


def parse_models(specs):
    """[(label, [folder, ...])] in first-seen order from "label=folder" strings."""
    models = collections.OrderedDict()
    for spec in specs:
        if "=" not in spec:
            sys.exit(f"--model needs label=folder, got {spec!r}")
        label, folder = spec.split("=", 1)
        models.setdefault(label.strip(), []).append(Path(folder))
    return list(models.items())


def load_predictions(folders):
    """{question id: calibrated probabilities} over the given evaluation folders."""
    out = {}
    for folder in folders:
        with open(folder / "metrics.json") as f:
            temps = json.load(f).get("temperatures", {})
        with open(folder / "predictions_test.jsonl") as f:
            for line in f:
                r = json.loads(line)
                out[r["id"]] = softmax(r["logits"], temps.get(r["qtype"], 1.0)).tolist()
    return out


def option_label(key, text):
    if key in ("yes", "no"):
        return key
    if GENERIC_KEY.match(key):
        return text
    return key.replace("_", " ")


def group_of(rec):
    return "ERQA" if rec["source"].startswith("ERQA") else rec["source"]


def gold_index(rec):
    return rec["option_keys"].index(rec["answer"])


def argmax(p):
    return max(range(len(p)), key=p.__getitem__)


def select_examples(records, preds, per_source, forced_ids=()):
    """[(record, tag)] per source group: an improvement (or confident hit), then the worst mistake."""
    last, first = preds[-1], preds[0]
    by_group = collections.defaultdict(list)
    for rec in records:
        if rec.get("_image_paths"):
            by_group[group_of(rec)].append(rec)
    chosen = [(r, "chosen by hand") for r in records if r["id"] in set(forced_ids)]
    for group in sorted(by_group, key=lambda g: (g == "ERQA", g)):  # robot sources first, ERQA last
        recs = by_group[group]
        main = [r for r in recs if r["question_name"].rstrip("_0123456789") in CHOICE_FIRST] or recs
        g = {r["id"]: gold_index(r) for r in main}
        right = [r for r in main if argmax(last[r["id"]]) == g[r["id"]]]
        wrong = [r for r in main if argmax(last[r["id"]]) != g[r["id"]]]
        right.sort(key=lambda r: (-last[r["id"]][g[r["id"]]], r["id"]))
        wrong.sort(key=lambda r: (-max(last[r["id"]]), r["id"]))
        picks = []
        if len(preds) > 1:
            fixed = [r for r in right if argmax(first[r["id"]]) != g[r["id"]]]
            picks += [(r, "base wrong, LoRA right") for r in fixed[:1]]
        if not picks:
            picks += [(r, "confident and right") for r in right[:1]]
        picks += [(r, "most confident mistake") for r in wrong[:1]]
        seen = {r["id"] for r, _ in picks}
        picks += [(r, "confident and right") for r in right if r["id"] not in seen][: max(0, per_source - len(picks))]
        chosen += picks[:per_source]
    return chosen


def pick_episode(records, preds, source, episode=None):
    """(episode id, [next_action records by step]) for one episode of `source`."""
    eps = collections.defaultdict(list)
    for r in records:
        if r["source"] == source and r["question_name"] == "next_action" and r.get("episode") \
                and r.get("_image_paths") and all(r["id"] in p for p in preds):
            eps[r["episode"]].append(r)
    if not eps:
        return None, []
    if episode is None:  # the episode with the most decision points, ties by id
        episode = min(eps, key=lambda e: (-len(eps[e]), e))
    if episode not in eps:
        sys.exit(f"episode {episode!r} has no next_action predictions for every model")
    return episode, sorted(eps[episode], key=lambda r: r.get("step") or 0)


def image_uri(path, size):
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def kept_options(rec, preds, top=3):
    """Option indices shown in presentation mode: gold, every model's answer, the last model's top `top`."""
    keep = {gold_index(rec)} | {argmax(p[rec["id"]]) for p in preds}
    last = preds[-1][rec["id"]]
    keep |= set(sorted(range(len(last)), key=lambda i: -last[i])[:top])
    return keep


def bars(rec, labels, preds):
    g = gold_index(rec)
    keep = kept_options(rec, preds)
    rows = []
    for i, (key, text) in enumerate(zip(rec["option_keys"], rec["options"])):
        name = html.escape(option_label(key, text))
        mark = ' <b class="gold">✓ correct</b>' if i == g else ""
        cells = []
        for m, (label, p) in enumerate(zip(labels, preds)):
            pi = p[rec["id"]][i]
            top = " top" if argmax(p[rec["id"]]) == i else ""
            cells.append(f'<div class="bar{top}" title="{html.escape(label)}"><span style="width:{pi * 100:.1f}%;'
                         f'background:{COLORS[m % len(COLORS)]}"></span><em>{pi * 100:.0f} %</em></div>')
        minor = "" if i in keep else " minor"
        rows.append(f'<div class="opt{minor}"><div class="oname" title="{html.escape(text)}">{name}{mark}</div>'
                    f'{"".join(cells)}</div>')
    hidden = len(rec["options"]) - len(keep)
    if hidden:
        rows.append(f'<p class="more">+{hidden} unlikely option{"s" if hidden > 1 else ""} hidden</p>')
    return "".join(rows)


def state_html(rec):
    fields = rec.get("state_fields") or {}
    return "".join(f"<p><b>{html.escape(k.replace('_', ' ').capitalize())}:</b> {html.escape(str(v))}</p>"
                   for k, v in fields.items() if k in ("task", "instruction", "gripper"))


def card(rec, tag, labels, preds, size):
    paths = rec["_image_paths"]
    multi = " multi" if len(paths) > 1 else ""
    imgs = "".join(f'<img src="{image_uri(p, size)}" alt="camera image {i + 1}">' for i, p in enumerate(paths[:4]))
    if len(paths) > 4:
        imgs += f'<p class="src">+{len(paths) - 4} more images</p>'
    q = html.escape(rec["question"])
    state = state_html(rec)
    # Without a task in the state (ERQA, RoboVQA) the question itself is what the reader needs to see.
    shown = state or f'<p class="qv">{q}</p>'
    return (f'<article class="card"><div class="imgs{multi}">{imgs}</div><div class="body">'
            f'<p class="src">{html.escape(rec["source"])} · {html.escape(rec["question_name"])} · '
            f'<span class="tag">{html.escape(tag)}</span></p>{shown}'
            f'<details><summary>Question as the model sees it</summary><p class="q">{q}</p></details>'
            f'{bars(rec, labels, preds)}</div></article>')


def episode_data(steps, labels, preds, size):
    out = []
    for r in steps:
        g = gold_index(r)
        out.append({"img": image_uri(r["_image_paths"][0], size), "step": r.get("step"),
                    "gold": html.escape(option_label(r["answer"], r["options"][g])),
                    "options": [html.escape(option_label(k, t)) for k, t in zip(r["option_keys"], r["options"])],
                    "goldIndex": g, "probs": [[round(x, 4) for x in p[r["id"]]] for p in preds],
                    "keep": sorted(kept_options(r, preds))})
    return out


PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>__TITLE__</title>
<meta name="claude:search" content="Demo page of a typed-decision vision-language model on robot test data. Cards show camera images, a question and probability bars per answer option for each model, with the correct answer marked; an episode player steps through a robot episode decision by decision. Also called a model prediction viewer or decision explorer.">
<style>
body{margin:0;font:16px/1.45 Inter,Arial,sans-serif;background:#F7F6F2;color:#14213D}
header,section{padding:28px max(4vw,16px)} h1{font-size:34px;margin:0 0 6px} h2{font-size:26px;margin:0 0 12px}
.note{color:#4A5568;max-width:900px;margin:4px 0}.legend span{display:inline-block;margin-right:18px}
.legend i{display:inline-block;width:14px;height:14px;border-radius:3px;margin-right:6px;vertical-align:-2px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,560px),1fr));gap:20px}
.card{background:#FBFAF7;border:1px solid #D9D5CA;border-radius:12px;display:flex;gap:16px;padding:16px}
.imgs{display:flex;flex-direction:column;gap:6px;flex:none}.imgs img{width:200px;border-radius:8px}
.imgs.multi{display:grid;grid-template-columns:repeat(2,97px);align-content:start}.imgs.multi img{width:97px}
.qv{font-size:14px;max-height:9.5em;overflow:auto;white-space:pre-wrap}
.body{flex:1;min-width:0}.body p{margin:2px 0}.src{font-size:13px;color:#4A5568}.tag{color:#C8561B;font-weight:600}
details{margin:6px 0;font-size:13px;color:#4A5568}.q{white-space:pre-wrap}
.opt{margin:8px 0}.oname{font-size:14px;margin-bottom:2px}.gold{color:#1F7A4D}
.bar{position:relative;height:16px;background:#ECEAE3;border-radius:4px;margin:2px 0;overflow:hidden}
.bar span{position:absolute;left:0;top:0;bottom:0}.bar em{position:absolute;right:6px;top:-1px;font-size:12px;font-style:normal}
.bar.top{outline:2px solid #14213D}
#ep,.ep2{display:flex;gap:24px;flex-wrap:wrap}#ep img,.ep2 img{width:min(100%,420px);border-radius:10px}
.ctrl{display:flex;gap:10px;align-items:center;margin:12px 0}button{font:inherit;padding:8px 14px;border-radius:8px;
border:1px solid #14213D;background:#FBFAF7;cursor:pointer}input[type=range]{width:min(100%,420px)}
.strip{display:flex;gap:4px;flex-wrap:wrap;margin-top:10px}.strip b{font-size:12px;padding:2px 6px;border-radius:4px;cursor:pointer;
background:#ECEAE3}.strip b.cur{outline:2px solid #14213D}
.more{display:none;font-size:13px;color:#4A5568}
#present{float:right}.thr{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:14px 0 4px}
.thr input{width:min(100%,260px)}.decide{display:inline-block;padding:4px 10px;border-radius:6px;font-weight:700;margin-left:8px}
.decide.act{background:#1F7A4D;color:#fff}.decide.ask{background:#8A93A6;color:#fff}
.taskb{display:inline-block;margin:6px 0 10px;padding:8px 14px;border-radius:8px;background:#14213D;color:#fff;font-size:18px}.taskb b{color:#F0A673;font-weight:700;margin-right:8px}.lopts{margin:8px 0}.lopt{display:flex;align-items:center;gap:8px;font-size:14px;margin:2px 0}.lopt span:first-child{width:150px}.lopt i{display:block;height:12px;border-radius:3px;background:#B8C2D6}.lopt.ch{font-weight:700}.lopt.ch i{background:#C8561B}.lopt.md i{background:#14213D}.lopt em{font-style:normal;width:44px;text-align:right}.lbar{flex:1;max-width:260px;background:#ECEAE3;border-radius:3px}
.strip b.ok{background:#CFE8DA}.strip b.bad{background:#F4D2C2}.strip b.ask{background:#ECEAE3;color:#8A93A6}
.counts p{margin:2px 0}
body.present{font-size:21px}body.present h1{font-size:44px}body.present h2{font-size:34px}
body.present .grid{grid-template-columns:1fr}body.present .imgs img{width:340px}
body.present .imgs.multi{grid-template-columns:repeat(2,167px)}body.present .imgs.multi img{width:167px}
body.present .minor,body.present details{display:none}body.present .more{display:block;font-size:16px}
body.present .oname{font-size:20px}body.present .src{font-size:16px}body.present .qv{font-size:19px}
body.present .bar{height:24px}body.present .bar em{font-size:16px;top:1px}
body.present #ep img,body.present .ep2 img{width:min(100%,640px)}body.present .strip b{font-size:16px;padding:4px 8px}body.present .taskb{font-size:24px}body.present .lopt{font-size:18px}
@media(max-width:600px){.card{flex-direction:column}.imgs img{width:100%}}
</style></head><body>
<header><button id="present" aria-pressed="false" title="Larger type, fewer options (key P)">Presentation mode</button><h1>__TITLE__</h1>
<p class="note">Test-split questions only (never trained on). Bars are each model’s calibrated probability per option;
the outlined bar is the model’s answer. Examples are picked by a fixed rule, named on each card.</p>
<p class="legend">__LEGEND__</p></header>
<section><h2>Single decisions</h2><div class="grid">__CARDS__</div></section>
__EPISODE__
__LOOPS__
<script>
{const E=__EPDATA__,L=__LABELS__,C=__COLORS__;
if(E.length){let k=0,timer=null;const $=id=>document.getElementById(id);const strip=$("strip"),M=E[0].probs.length-1;
const top=p=>p.indexOf(Math.max(...p));let thr=+$("thr").value;
function render(){strip.innerHTML=E.map((e,i)=>{const p=e.probs[M],ok=top(p)===e.goldIndex,act=Math.max(...p)>=thr;
return `<b data-i="${i}" class="${act?(ok?"ok":"bad"):"ask"}">${i+1} ${act?(ok?"✓":"✗"):"?"}</b>`}).join("");
$("thrv").textContent=Math.round(thr*100)+" %";
$("counts").innerHTML=L.map((l,m)=>{let a=0,r=0;for(const e of E){const p=e.probs[m];if(Math.max(...p)>=thr){a++;if(top(p)===e.goldIndex)r++}}
return `<p><b style="color:${C[m%C.length]}">${l}</b>: acts at ${a} of ${E.length} decision points, right at ${r} of ${a}; asks again at ${E.length-a}.</p>`}).join("");show(k)}
strip.onclick=ev=>{const i=ev.target.dataset.i;if(i!==undefined)show(+i)};
function show(i){k=(i+E.length)%E.length;const e=E[k];$("frame").src=e.img;$("slider").value=k;const p=e.probs[M],c=Math.max(...p),act=c>=thr;
$("info").innerHTML=`Decision point ${k+1} of ${E.length} (robot step ${e.step}). Executed action: <b>${e.gold}</b>.<br>${L[M]}: ${e.options[top(p)]} at ${Math.round(c*100)} % <span class="decide ${act?"act":"ask"}">${act?"ACT":"ASK AGAIN"}</span>`;
const hidden=e.options.length-e.keep.length;
$("dist").innerHTML=e.options.map((o,j)=>`<div class="opt${e.keep.includes(j)?"":" minor"}"><div class="oname">${o}${j===e.goldIndex?' <b class="gold">✓ executed</b>':""}</div>`+
e.probs.map((q,m)=>`<div class="bar${top(q)===j?" top":""}" title="${L[m]}"><span style="width:${(q[j]*100).toFixed(1)}%;background:${C[m%C.length]}"></span><em>${Math.round(q[j]*100)} %</em></div>`).join("")+"</div>").join("")+
(hidden?`<p class="more">+${hidden} unlikely option${hidden>1?"s":""} hidden</p>`:"");
for(const b of strip.children)b.classList.toggle("cur",+b.dataset.i===k)}
$("slider").max=E.length-1;$("slider").oninput=ev=>show(+ev.target.value);$("thr").oninput=ev=>{thr=+ev.target.value;render()};
$("prev").onclick=()=>show(k-1);$("next").onclick=()=>show(k+1);
$("play").onclick=()=>{if(timer){clearInterval(timer);timer=null;$("play").textContent="Play"}else{timer=setInterval(()=>show(k+1),1200);$("play").textContent="Pause"}};
document.addEventListener("keydown",ev=>{if(ev.target.tagName==="INPUT")return;if(ev.key==="ArrowLeft")show(k-1);if(ev.key==="ArrowRight")show(k+1)});render()}
const pb=document.getElementById("present");function present(on){document.body.classList.toggle("present",on);pb.setAttribute("aria-pressed",on);pb.textContent=on?"Normal view":"Presentation mode"}
pb.onclick=()=>present(!document.body.classList.contains("present"));
document.addEventListener("keydown",ev=>{if(ev.target.tagName!=="INPUT"&&(ev.key==="p"||ev.key==="P"))present(!document.body.classList.contains("present"))});
if(location.hash==="#present")present(true)}
</script></body></html>"""

LOOP = """<section class="loop"><h2>Closed loop: __LNAME__</h2><div class="taskb"><b>Task</b>__LTASK__</div><p class="note">__LNOTE__</p>
<div class="ep2"><div><img class="lframe" alt="simulator frame after the current decision">
<div class="ctrl"><button class="lprev">◀ Prev</button><button class="lplay">Play</button><button class="lnext">Next ▶</button></div>
<div class="strip lstrip"></div></div>
<div style="flex:1;min-width:280px"><p class="linfo"></p><div class="lopts"></div><p class="note">__LSIDE__</p></div></div>
<script type="application/json" class="ldata">__LDATA__</script></section>"""

LOOP_JS = """
for(const sec of document.querySelectorAll("section.loop")){if(!sec.querySelector(".ldata"))continue;const D=JSON.parse(sec.querySelector(".ldata").textContent),S=D.decisions;
let k=0,timer=null;const q=c=>sec.querySelector(c),strip=q(".lstrip");
strip.innerHTML=S.map((d,i)=>`<b data-i="${i}">${i+1}</b>`).join("");
function show(i){k=(i+S.length)%S.length;const d=S[k];q(".lframe").src=d.frame;
q(".linfo").innerHTML=`Decision ${k+1} of ${S.length}: <b>${d.choice}</b> at ${Math.round(d.confidence*100)} % confidence<br><span class="src">${d.result}</span>`+
(d.override?`<br><span class="src">A rule replaced the model's pick (<b>${d.override}</b>).</span>`:"")+(k===S.length-1?`<br><span class="decide ${D.success?"act":"ask"}">${D.success?"TASK DONE":"NOT DONE"}</span>`:"");
q(".lopts").innerHTML=d.options?Object.entries(d.options).sort((a,b)=>b[1]-a[1]).map(([o,v])=>`<div class="lopt${o===d.choice?" ch":o===d.override?" md":""}"><span>${o}</span><span class="lbar"><i style="width:${Math.round(v*100)}%"></i></span><em>${Math.round(v*100)} %</em></div>`).join(""):`<p class="src">Only the chosen option's probability is cached for this benchmark.</p>`;
for(const b of strip.children)b.classList.toggle("cur",+b.dataset.i===k)}
strip.onclick=ev=>{const i=ev.target.dataset.i;if(i!==undefined)show(+i)};
q(".lprev").onclick=()=>show(k-1);q(".lnext").onclick=()=>show(k+1);
q(".lplay").onclick=()=>{if(timer){clearInterval(timer);timer=null;q(".lplay").textContent="Play"}else{timer=setInterval(()=>{if(k===S.length-1){clearInterval(timer);timer=null;q(".lplay").textContent="Play"}else show(k+1)},600);q(".lplay").textContent="Pause"}};show(0)}
"""

EPISODE = """<section id="episode"><h2>Episode: __EPNAME__</h2><p class="note">__EPTASK__</p><p class="note">__EPSCORE__</p>
<div id="ep"><div><img id="frame" alt="camera frame of the current decision point">
<div class="ctrl"><button id="prev">◀ Prev</button><button id="play">Play</button><button id="next">Next ▶</button></div>
<input id="slider" type="range" min="0" value="0" aria-label="decision point"><div class="strip" id="strip"></div></div>
<div style="flex:1;min-width:280px"><p id="info"></p>
<div class="thr"><label for="thr">Act when confidence ≥ <b id="thrv"></b></label><input id="thr" type="range" min="0.3" max="0.99" step="0.01" value="0.6"></div>
<div class="counts" id="counts"></div><div id="dist"></div>
<p class="note">Strip: ✓ acts and is right, ✗ acts and is wrong, ? asks again (confidence below the threshold); all for the last model.</p></div></div></section>"""


ARENA_SIDE = """The model sees no image here: S1-Arena gives the gripper and object positions as numbers, and 14
options (1 or 5 cm along x, y or z, open, close). The frames are re-rendered from the cached seed and choices."""
LIBERO_SIDE = """The model drives the robot by itself: every 0.6 s it gets the camera image, the instruction, the gripper
state and the robot state, picks one of 7 primitives (move left/right/forward/backward/up/down, open or close the
gripper) and the simulator (MuJoCo) executes it for 12 steps. Same question as in training; no planner, no script."""


AXIS_WORDS = {"x+": "right", "x-": "left", "y+": "forward", "y-": "backward", "z+": "up", "z-": "down"}


def loop_action(key):
    """S1-Arena tabletop option id -> words, e.g. y+5cm -> forward 5 cm."""
    if key[:2] in AXIS_WORDS and key.endswith("cm"):
        return f"{AXIS_WORDS[key[:2]]} {key[2:-2]} cm"
    return key.replace("_", " ")


VIDEO = """<section class="loop"><h2>__VNAME__</h2>__VTASK__<p class="note">__VNOTE__</p>
<video src="__VSRC__" controls muted playsinline preload="metadata" style="width:100%;max-width:960px;border-radius:6px"></video>
<script type="application/octet-stream" class="vdata">__VB64__</script>
</section>"""

# Artifact viewers may block media loaded by relative path; play the embedded copy through a blob: URL instead
# (the file next to the page stays as a fallback for local viewing).
VIDEO_JS = """
for(const sec of document.querySelectorAll("section.loop")){const d=sec.querySelector(".vdata"),v=sec.querySelector("video");
if(!d||!v)continue;try{const b=atob(d.textContent.trim()),a=new Uint8Array(b.length);for(let i=0;i<b.length;i++)a[i]=b.charCodeAt(i);
v.src=URL.createObjectURL(new Blob([a],{type:"video/mp4"}));}catch(e){}}
"""


def videos_html(specs, out_dir):
    """Videos (e.g. from scripts/render_libero_overlay.py) copied next to the page and shown with a caption."""
    out = []
    for spec in specs:
        label, _, rest = spec.partition("=")
        path, _, caption = rest.partition("|")
        caption, _, task = caption.partition("|")
        if not path:
            sys.exit(f"--video needs label=video.mp4[|caption], got {spec!r}")
        src = Path(path)
        dest = out_dir / "videos" / f"{len(out):02d}_{src.name}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        vtask = f'<div class="taskb"><b>Task</b>{html.escape(task)}</div>' if task else ""
        out.append(VIDEO.replace("__VNAME__", html.escape(label)).replace("__VNOTE__", html.escape(caption))
                   .replace("__VTASK__", vtask)
                   .replace("__VSRC__", html.escape(dest.relative_to(out_dir).as_posix()))
                   .replace("__VB64__", base64.b64encode(src.read_bytes()).decode("ascii")))
    return "".join(out) + ("<script>" + VIDEO_JS + "</script>" if out else "")


def libero_trace(path, task, init_id):
    """Per-decision option probabilities from the libero_loop.py episodes.jsonl next to demo/ (None if absent)."""
    episodes = Path(path).resolve().parent.parent / "episodes.jsonl"
    if not episodes.exists():
        return None
    with open(episodes) as f:
        for line in f:
            e = json.loads(line)
            if e.get("task") == task and e.get("init_id") == init_id:
                return e.get("trace")
    return None


def loops_html(specs):
    out = []
    for spec in specs:
        label, _, path = spec.partition("=")
        if not path:
            sys.exit(f"--loop needs label=episode.json, got {spec!r}")
        with open(path) as f:
            d = json.load(f)
        task = d["env"].rsplit("/", 1)[-1].replace("_", " ")
        libero = d["env"].startswith("libero/")
        bench = "LIBERO" if libero else "Meta-World"
        start = "initial state" if libero else "seed"
        note = (f"{html.escape(label)} on {bench} {html.escape(task)}, {start} {d['seed']}: "
                f"{'task done' if d['success'] else 'task not done'} after {len(d['decisions'])} decisions.")
        if d.get("episodes_in_file") is None:
            # libero_loop.py leaves the counts empty; take them from <tag>/summary.json next to demo/
            summary = Path(path).resolve().parent.parent / "summary.json"
            if summary.exists():
                with open(summary) as f:
                    s = json.load(f)
                d["episodes_in_file"], d["successes_in_file"] = s.get("episodes"), s.get("successes")
        if d.get("episodes_in_file") is not None:
            note += f" It succeeded in {d['successes_in_file']} of {d['episodes_in_file']} episodes"
            note += f"; this one is {html.escape(d['rule'])}." if d.get("rule") else "."
        side = LIBERO_SIDE if libero else ARENA_SIDE
        trace = libero_trace(path, task, d["seed"]) if libero else None
        decisions = []
        for i, x in enumerate(d["decisions"]):
            row = {"choice": html.escape(loop_action(x["choice"])), "confidence": x["confidence"], "frame": x["frame"],
                   "result": html.escape(x.get("result", ""))}
            t = trace[i] if trace and i < len(trace) else None
            if t:
                row["options"] = {html.escape(loop_action(o)): round(v, 4) for o, v in t["options"].items()}
                if t.get("rule") and t.get("model_choice") and t["model_choice"] != t.get("choice"):
                    row["override"] = html.escape(loop_action(t["model_choice"]))
            decisions.append(row)
        data = json.dumps({"success": d["success"], "decisions": decisions}).replace("</", "<\\/")
        out.append(LOOP.replace("__LNAME__", html.escape(f"{label}, {task}")).replace("__LNOTE__", note)
                   .replace("__LSIDE__", side).replace("__LTASK__", html.escape(task))
                   .replace("__LDATA__", data))
    if not out:
        return ""
    return "".join(out) + "<script>" + LOOP_JS + "</script>"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--model", action="append", required=True, help='"label=evaluation folder", repeatable')
    parser.add_argument("--data-config", action="append", default=[], help="extra test data, e.g. configs/eval_erqa.yaml")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--per-source", type=int, default=2)
    parser.add_argument("--ids", nargs="*", default=[], help="question ids to show in addition")
    parser.add_argument("--episode", default=None, help="episode id (default: the one with most decision points)")
    parser.add_argument("--episode-source", default="S2/bridge")
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--loop", action="append", default=[], metavar="LABEL=EPISODE_JSON",
                        help="closed-loop episode from scripts/render_s1arena_episode.py or libero_loop.py, repeatable")
    parser.add_argument("--video", action="append", default=[], metavar="LABEL=VIDEO.mp4[|CAPTION]",
                        help="video shown before the closed-loop episodes (copied to <out dir>/videos/), repeatable")
    parser.add_argument("--title", default="Typed decisions on embodied test data")
    parser.add_argument("--out", type=Path, default=Path("demo/index.html"))
    args = parser.parse_args()

    models = parse_models(args.model)
    labels = [m for m, _ in models]
    preds = [load_predictions(folders) for _, folders in models]
    cfg = load_config(args.config, args.set)
    datas = [cfg["data"]]
    for path in args.data_config:
        with open(path) as f:
            datas.append(yaml.safe_load(f)["data"])
    records = []
    for data in datas:
        records += load_splits(data)[0]["test"]
    records = [r for r in records if all(r["id"] in p for p in preds)]
    if not records:
        sys.exit("no test question has predictions from every model: check the folders and configs")
    print(f"{len(records)} test questions with predictions from {len(models)} model(s)")

    chosen = select_examples(records, preds, args.per_source, args.ids)
    cards = "".join(card(r, tag, labels, preds, args.image_size) for r, tag in chosen)
    episode, steps = pick_episode(records, preds, args.episode_source, args.episode)
    ep_html = ""
    if steps:
        hits = [sum(argmax(p[r["id"]]) == gold_index(r) for r in steps) for p in preds]
        score = "; ".join(f"{label}: executed action ranked first at {h} of {len(steps)} decision points"
                          for label, h in zip(labels, hits))
        task = (steps[0].get("state_fields") or {}).get("task", "")
        ep_html = (EPISODE.replace("__EPNAME__", html.escape(episode)).replace("__EPTASK__", "Task: " + html.escape(task))
                   .replace("__EPSCORE__", html.escape(score) + ". Episode chosen by rule: the most decision points."
                            if args.episode is None else html.escape(score) + "."))
        print(f"episode {episode}: {len(steps)} decision points; {score}")
    legend = "".join(f'<span><i style="background:{COLORS[m % len(COLORS)]}"></i>{html.escape(label)}</span>'
                     for m, label in enumerate(labels))
    page = (PAGE.replace("__TITLE__", html.escape(args.title)).replace("__LEGEND__", legend)
            .replace("__CARDS__", cards).replace("__EPISODE__", ep_html).replace("__LOOPS__", videos_html(args.video, args.out.parent) + loops_html(args.loop))
            .replace("__EPDATA__", json.dumps(episode_data(steps, labels, preds, args.image_size)).replace("</", "<\\/"))
            .replace("__LABELS__", json.dumps([html.escape(x) for x in labels]).replace("</", "<\\/")).replace("__COLORS__", json.dumps(COLORS)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page)
    print(f"{len(chosen)} examples -> {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
