"""Builds docs/final_report.html from results/*.json (no dataset images)."""
import json, re, pathlib, html, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import report_sections as RS

ROOT = pathlib.Path(__file__).resolve().parents[1]
R = json.load(open(ROOT / "results/results.json"))
V = json.load(open(ROOT / "results/results_v2.json"))
RES = json.load(open(ROOT / "results/results_res.json"))
svg_model = (ROOT / "docs/final_model.svg").read_text()
svg_model = re.sub(r'width="1900" height="1040"', 'width="100%"', svg_model, count=1)

RUNS = ["b_unet", "b_ritnet", "b_segformer", "o_full", "b_segformer_recipe"]
NAME = {"b_unet": "U-Net (2015)", "b_ritnet": "RITnet (2019)", "b_segformer": "SegFormer (2021) — baseline",
        "o_full": "Ours", "b_segformer_recipe": "SegFormer trained our way"}

run = R["runs"]
rob = R["robustness"]


def robv(r, kind, lvl):
    # robustness stored as {run: {kind: [L0..L5]}} or list of rows; handle both
    x = rob.get(r) if isinstance(rob, dict) else None
    if isinstance(x, dict):
        return x[kind][lvl]
    raise KeyError


# robustness from csv (simplest, format known)
ROB = {}
for line in (ROOT / "results/robustness.csv").read_text().splitlines()[1:]:
    p = line.split(",")
    ROB.setdefault(p[0], {}).setdefault(p[1], {})[int(p[2])] = float(p[3])

# v2 table rows
V2 = {}
for line in (ROOT / "results/results_v2.md").read_text().splitlines():
    c = [s.strip() for s in line.strip("|").split("|")]
    if len(c) >= 4 and c[0] in ("mobius_full", "mobius_zoom30", "mobius_zoom45", "sbvpi_full", "sbvpi_zoom45"):
        V2[(c[0], c[1])] = float(c[3])
    if len(c) == 5 and c[0] == "faces":
        V2[("faces", c[1])] = float(c[4].rstrip("%"))


def g(k, r):
    return run[r][k]


# ---------------------------------------------------------------- grouped bar chart (baseline vs ours)
def bars(title, items, w=760, h=300, maxv=1.0):
    pad_l, pad_b, pad_t = 44, 56, 30
    cw = (w - pad_l - 10) / len(items)
    bw = cw * 0.32
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{html.escape(title)}">']
    for t in (0, .2, .4, .6, .8, 1.0):
        y = pad_t + (h - pad_t - pad_b) * (1 - t / maxv)
        out.append(f'<line x1="{pad_l}" x2="{w-10}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
                   f'<text x="{pad_l-6}" y="{y+4:.1f}" class="ax" text-anchor="end">{t:.1f}</text>')
    for i, (lab, b, o) in enumerate(items):
        x0 = pad_l + i * cw + cw / 2
        for j, (v, cls) in enumerate(((b, "bb"), (o, "ob"))):
            x = x0 - bw - 2 + j * (bw + 4)
            y = pad_t + (h - pad_t - pad_b) * (1 - v / maxv)
            out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{h-pad_b-y:.1f}" rx="3" class="{cls}"/>'
                       f'<text x="{x+bw/2:.1f}" y="{y-5:.1f}" class="val" text-anchor="middle">{v:.2f}</text>')
        for k, part in enumerate(lab.split("\n")):
            out.append(f'<text x="{x0:.1f}" y="{h-pad_b+18+k*15}" class="lab" text-anchor="middle">{part}</text>')
    out.append("</svg>")
    return "".join(out)


chart_main = bars("Baseline vs ours", [
    ("Normal\nphotos", g("mIoU", "b_segformer"), g("mIoU", "o_full")),
    ("Close-up\n(iris 30%)", V2[("mobius_zoom30", "b_segformer")], V2[("mobius_zoom30", "o_full")]),
    ("Very close\n(iris 45%)", V2[("mobius_zoom45", "b_segformer")], V2[("mobius_zoom45", "o_full")]),
    ("2nd dataset\n(SBVPI)", V2[("sbvpi_full", "b_segformer")], V2[("sbvpi_full", "o_full")]),
    ("SBVPI\nvery close", V2[("sbvpi_zoom45", "b_segformer")], V2[("sbvpi_zoom45", "o_full")]),
])
chart_rob = bars("Bad conditions, strongest level", [
    (k.capitalize(), ROB["b_segformer"][k][5], ROB["o_full"][k][5]) for k in ("blur", "shake", "dark", "glare", "haze")
], h=280)


# ---------------------------------------------------------------- resolution study
RES_ROWS = [  # (label, high-res run, low-res run, colour class, dashed = standard training)
    ("SegFormer, standard training", "b_segformer", "b_segformer_std_lowres", "bb", True),
    ("Ours, standard training", "o_base", "o_base_lowres", "ob", True),
    ("SegFormer + our technique", "b_segformer_recipe", "b_segformer_lowres", "bb", False),
    ("Ours + our technique", "o_full", "o_lowres", "ob", False),
]


def res_v(r, f):
    return RES["runs"][r]["by_factor"][str(f)]["mIoU"]


def res_chart(which=1, w=760, h=300, lo=0.79, hi=0.83):
    """which=1: models trained on sharp (512 px) photos; which=2: trained on low-detail (128 px) photos."""
    fs = RES["factors"]
    pl, pr, pt, pb = 50, 200, 20, 44
    X = lambda i: pl + i * (w - pl - pr) / (len(fs) - 1)  # noqa: E731
    Y = lambda v: pt + (h - pt - pb) * (hi - v) / (hi - lo)  # noqa: E731
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Score vs test photo detail">']
    t = lo
    while t <= hi + 1e-9:
        out.append(f'<line x1="{pl}" x2="{w-pr}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" class="grid"/>'
                   f'<text x="{pl-6}" y="{Y(t)+4:.1f}" class="ax" text-anchor="end">{t:.2f}</text>')
        t += 0.01
    for i, f in enumerate(fs):
        out.append(f'<text x="{X(i):.1f}" y="{h-pb+20}" class="lab" text-anchor="middle">{512/f:.0f} px</text>')
    out.append(f'<text x="{(pl+w-pr)/2:.0f}" y="{h-6}" class="ax" text-anchor="middle">test photo: sharp → blurrier</text>')
    for row in RES_ROWS:
        lab, r, cls, dash = row[0], row[which], row[3], row[4]
        col = "var(--base)" if cls == "bb" else "var(--ours)"
        pts = " ".join(f"{X(i):.1f},{Y(res_v(r, f)):.1f}" for i, f in enumerate(fs))
        da = ' stroke-dasharray="6 5"' if dash else ""
        out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.5"{da}/>')
        out += [f'<circle cx="{X(i):.1f}" cy="{Y(res_v(r, f)):.1f}" r="3.5" fill="{col}"/>' for i, f in enumerate(fs)]
    ys = sorted((Y(res_v(row[which], fs[-1])) + 4, row[0]) for row in RES_ROWS)
    for k in range(1, len(ys)):  # keep end labels at least 16 px apart
        if ys[k][0] - ys[k - 1][0] < 16:
            ys[k] = (ys[k - 1][0] + 16, ys[k][1])
    out += [f'<text x="{X(len(fs)-1)+10:.1f}" y="{y:.1f}" class="lab">{lab}</text>' for y, lab in ys]
    out.append("</svg>")
    return "".join(out)


def res_table():
    fs = RES["factors"]
    best = {f: max(res_v(r, f) for row in RES_ROWS for r in row[1:3]) for f in fs}
    rows = ""
    for lab, hr, lr, cls, _ in RES_ROWS:
        for r, tr in ((hr, "512 px"), (lr, "128 px")):
            cells = "".join(f"<td>{'<b>' if res_v(r, f) == best[f] else ''}{res_v(r, f):.3f}{'</b>' if res_v(r, f) == best[f] else ''}</td>" for f in fs)
            rows += f'<tr{" class=ours" if r == "o_lowres" else ""}><td>{lab}</td><td>{tr}</td>{cells}</tr>'
    head = "".join(f"<th>Test {512/f:.0f} px</th>" for f in fs)
    return f'<table><tr><th>Model</th><th>Trained at</th>{head}</tr>{rows}</table>'


def faces_chart():
    w, h = 760, 150
    rows = [("SegFormer (baseline)", V2[("faces", "b_segformer")], "bb"), ("Ours", V2[("faces", "o_full")], "ob")]
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Fake eyes on face photos">']
    for i, (n, v, c) in enumerate(rows):
        y = 20 + i * 60
        bw = (w - 260) * v / 100
        out.append(f'<text x="190" y="{y+26}" class="lab" text-anchor="end">{n}</text>'
                   f'<rect x="200" y="{y}" width="{w-260}" height="38" rx="4" class="track"/>'
                   f'<rect x="200" y="{y}" width="{max(bw,0):.1f}" height="38" rx="4" class="{c}"/>'
                   f'<text x="{200+max(bw,0)+8:.1f}" y="{y+25}" class="val big">{v:.0f}%</text>')
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------- tables
def f3(x):
    return f"{x:.3f}"


def best_row(vals, hi=True):
    m = max(vals) if hi else min(vals)
    return [v == m for v in vals]


main_cols = [
    ("Normal ↑", lambda r: g("mIoU", r), True, f3),
    ("Sclera Dice ↑", lambda r: g("Dice_sclera", r), True, f3),
    ("Iris Dice ↑", lambda r: g("Dice_iris", r), True, f3),
    ("Pupil Dice ↑", lambda r: g("Dice_pupil", r), True, f3),
    ("Edges (BF) ↑", lambda r: g("mBF", r), True, f3),
    ("Very close-up ↑", lambda r: V2[("mobius_zoom45", r)], True, f3),
    ("Strong glare ↑", lambda r: ROB[r]["glare"][5], True, f3),
    ("Fake eyes ↓", lambda r: V2[("faces", r)], False, lambda x: f"{x:.0f}%"),
]


def table(runs):
    head = "<tr><th>Model</th>" + "".join(f"<th>{c[0]}</th>" for c in main_cols) + "</tr>"
    cols = [[c[1](r) for r in runs] for c in main_cols]
    flags = [best_row(v, c[2]) if c[2] is not None else [False] * len(v) for v, c in zip(cols, main_cols)]
    body = ""
    for i, r in enumerate(runs):
        cls = ' class="ours"' if r == "o_full" else (' class="base"' if r == "b_segformer" else "")
        body += f"<tr{cls}><td>{NAME[r]}</td>" + "".join(
            f'<td{" class=best" if flags[j][i] else ""}>{main_cols[j][3](cols[j][i])}</td>' for j in range(len(main_cols))) + "</tr>"
    return f"<table>{head}{body}</table>"



b, o, sr = "b_segformer", "o_full", "b_segformer_recipe"
SAMPLES = ROOT / "runs/_samples"
WITH_PHOTOS = "--public" not in sys.argv  # public copy: no dataset photos (research-use-only data)
OUT = ROOT / ("docs/report.html" if not WITH_PHOTOS else "docs/final_report.html")
ms = lambda r: g("cpu_ms_seg", r)

CSS = """
:root{--fg:#1d1d1f;--mut:#6e6e73;--line:#d2d2d7;--soft:#f5f5f7;--base:#c7c7cc;--ours:#0071e3;--link:#0066cc}
*{box-sizing:border-box}html{background:#fff}
body{margin:0;background:#fff;color:var(--fg);font:17px/1.47 -apple-system,BlinkMacSystemFont,"SF Pro Text","Helvetica Neue",Helvetica,Arial,sans-serif;letter-spacing:-.022em;-webkit-font-smoothing:antialiased}
main{max-width:980px;margin:0 auto;padding:56px 22px 96px}
.eyebrow{font-size:14px;color:var(--mut);margin:0 0 8px;letter-spacing:-.01em}
h1{font:600 40px/1.1 -apple-system,BlinkMacSystemFont,"SF Pro Display","Helvetica Neue",sans-serif;letter-spacing:-.003em;margin:0 0 16px}
.subtitle{font-size:24px;line-height:1.25;color:var(--mut);margin:-8px 0 14px;font-weight:500}
.team{font-size:15px;color:var(--fg);margin:0 0 28px}
.abstract{font-size:21px;line-height:1.38;color:var(--fg);margin:0 0 36px;max-width:820px}
h2{font:600 28px/1.15 -apple-system,BlinkMacSystemFont,"SF Pro Display","Helvetica Neue",sans-serif;margin:56px 0 14px;padding-top:28px;border-top:1px solid var(--line)}
h3{font-size:19px;font-weight:600;margin:32px 0 8px}
p,li{max-width:820px}ul{padding-left:22px}li{margin:4px 0}.mut,small{color:var(--mut)}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));border-top:1px solid var(--line);border-bottom:1px solid var(--line);margin:0 0 8px}
.stat{padding:18px 16px 18px 0}.stat b{display:block;font:600 34px/1.1 -apple-system,BlinkMacSystemFont,"SF Pro Display",sans-serif;color:var(--fg)}
.stat span{font-size:14px;color:var(--mut)}
table{width:100%;border-collapse:collapse;font-size:14px;margin:12px 0;display:block;overflow-x:auto}
th,td{padding:10px 7px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{font-weight:600;font-size:12px;color:var(--mut);border-bottom:1px solid var(--fg)}
th:first-child,td:first-child{text-align:left;padding-left:0}
tr.ours td{font-weight:600;color:var(--ours)}tr.base td:first-child{font-weight:600}
table.lit th,table.lit td{text-align:left;white-space:normal}td.best{font-weight:700}
td.best::after{content:"";}
.fig{background:var(--soft);border-radius:18px;padding:24px;margin:16px 0 8px;overflow-x:auto}
.fig .note{font-size:14px;color:var(--mut);margin-top:10px}
.legend{font-size:14px;color:var(--mut);margin:0 0 8px}.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin:0 6px 0 16px}.legend i:first-child{margin-left:0}
svg .grid{stroke:#e5e5ea}svg .ax,svg .lab{fill:var(--mut);font-size:13px}svg .val{fill:var(--fg);font-size:12px;font-weight:600}
svg .val.big{font-size:17px}svg .bb{fill:var(--base)}svg .ob{fill:var(--ours)}svg .track{fill:#e5e5ea}
.model{background:#fff;border:1px solid var(--line)}
.zoom{overflow:hidden;touch-action:none;cursor:grab;border-radius:10px;aspect-ratio:1900/1040;position:relative;overscroll-behavior:contain}
.zoom.drag{cursor:grabbing}.zin{transform-origin:0 0;width:100%;will-change:transform}.zin svg{width:100%;height:auto;display:block}
.zbar{display:flex;align-items:center;gap:8px;margin-top:10px;font-size:13px}.zbar span{margin-right:auto}
.zbar button{font:500 14px -apple-system,sans-serif;color:var(--link);background:var(--soft);border:0;border-radius:980px;padding:6px 14px;cursor:pointer;min-width:36px}
dl{display:grid;grid-template-columns:max-content 1fr;gap:8px 24px}dt{font-weight:600}dd{margin:0;color:var(--mut)}
.conclusion{font-size:19px;line-height:1.42}
html,body{overflow-x:hidden}img,svg{max-width:100%}
@media (max-width:640px){
main{padding:32px 16px 64px}h1{font-size:32px}.subtitle{font-size:19px}.abstract{font-size:18px}h2{font-size:24px;margin-top:40px}
.stats{grid-template-columns:repeat(2,minmax(0,1fr))}.stat b{font-size:26px}
.fig{padding:14px;border-radius:14px}.zbar span{font-size:12px}
dl{grid-template-columns:minmax(0,1fr);gap:2px}dd{margin-bottom:10px}
table{font-size:13px}
}
"""
LEG = '<p class="legend"><i style="background:var(--base)"></i>SegFormer (baseline)<i style="background:var(--ours)"></i>Ours</p>'

page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Eye Surface Segmentation</title><style>{CSS}{RS.CSS}</style></head><body><main>
<p class="eyebrow">Deep Learning Course Project</p>
<h1>Eye Surface Segmentation</h1>
<p class="subtitle">Robust to close-ups, glare and frames with no eye in real-world phone photos</p>
<p class="team">Lakshya Gupta · Aditya Tomar · Apurv Bhushan · Aashana Baldi</p>

<p class="abstract">Our model beats the best published model (SegFormer) on normal photos,
and beats it by a lot on hard photos: close-ups, glare, and photos with no eye.</p>

<div class="stats">
<div class="stat"><b>{g('mIoU',o):.3f}</b><span>ours, normal photos (baseline {g('mIoU',b):.3f})</span></div>
<div class="stat"><b>{V2[('mobius_zoom45',o)]:.2f}</b><span>ours, very close-up (baseline {V2[('mobius_zoom45',b)]:.2f})</span></div>
<div class="stat"><b>{ROB[o]['glare'][5]:.2f}</b><span>ours, strong glare (baseline {ROB[b]['glare'][5]:.2f})</span></div>
<div class="stat"><b>{V2[('faces',o)]:.0f}%</b><span>fake eyes on face photos (baseline {V2[('faces',b)]:.0f}%)</span></div>
</div>

<h2>Task</h2>
<p>Give every pixel of an eye photo one label: <b>sclera</b> (white), <b>iris</b> (coloured ring), <b>pupil</b> (black centre) or <b>background</b>.</p>
<ul>
<li><b>Data:</b> MOBIUS, eye photos taken with phones, hand-labelled.</li>
<li><b>Test set:</b> {R['n_test']} photos of people the models never saw while training.</li>
</ul>

<h2>Baseline</h2>
<p>We reviewed published models for this task and trained the main ones on the same data.</p>
<table class="lit"><tr><th>Model</th><th>Paper</th><th>What it is</th><th>Why we picked it</th></tr>
<tr><td>U-Net</td><td>Ronneberger 2015</td><td style="text-align:left">Classic encoder–decoder CNN</td><td style="text-align:left">Standard starting point</td></tr>
<tr><td>RITnet</td><td>Chaudhary 2019</td><td style="text-align:left">Small DenseNet-style CNN</td><td style="text-align:left">Won the OpenEDS eye-segmentation challenge</td></tr>
<tr class="base"><td>SegFormer (mit-b3)</td><td>Xie 2021</td><td style="text-align:left">Transformer encoder + MLP decoder</td><td style="text-align:left">Best published result on MOBIUS → <b>our baseline</b></td></tr>
</table>

<h2>Our Model</h2>
<p><b>ConvNeXt-Tiny encoder + U-Net decoder.</b> The encoder (pretrained on ImageNet) finds features. The decoder
builds the mask back to full size, using skip connections so edges stay sharp. All layers are trained.</p>
<div class="fig model"><div class="zoom" id="zoom"><div class="zin" id="zin">{svg_model}</div></div><div class="zbar"><span class="mut">Pinch or scroll to zoom, drag to move</span><button data-z="1.4" aria-label="Zoom in">+</button><button data-z="0.7" aria-label="Zoom out">−</button><button data-z="0" aria-label="Reset">Reset</button></div></div>
{RS.diagram_steps()}
{RS.data_section(SAMPLES, WITH_PHOTOS)}

<h2>Fair Comparison</h2>
<ul>
<li>Same test photos, same loss (cross-entropy + Dice + boundary), same GPU, same evaluation code for every model.</li>
<li>Our model was also trained on <b>close-up crops</b>, a second eye dataset (<b>SBVPI</b>), <b>face photos with no eye</b>
(so it learns to say "no eye"), and photos with added blur, darkness and glare.</li>
<li><b>Fairness check:</b> we also trained SegFormer with this same data. That shows how much comes from the data and how much from the model.</li>
</ul>

<h2>Results</h2>
<h3>Baseline vs. ours</h3>
<div class="fig">{LEG}{chart_main}<div class="note">Score = mIoU (0 to 1, higher is better). Close-up = image zoomed so the iris fills 30% or 45% of the frame, like a phone held close.</div></div>

<h3>Bad photo conditions (strongest level)</h3>
<div class="fig">{LEG}{chart_rob}<div class="note">Same test photos with heavy blur, shake, darkness, glare or haze added. Higher is better.</div></div>

<h3>Photos with no eye</h3>
<div class="fig">{faces_chart()}<div class="note">{int(536)} face photos where the frame has no eye (hair, nose, cheek). Share of frames where the model wrongly paints an iris or pupil. Lower is better.</div></div>

{RS.examples_section(SAMPLES, WITH_PHOTOS)}
<h3>Training and testing at different resolutions</h3>
<p>Phone photos can be small or blurry. We trained each model twice: on full-detail photos (512 px) and on low-detail photos (shrunk to 128 px and stretched back).
Then we tested every model at 4 detail levels, from 512 px down to 64 px.</p>
<h4>Trained on sharp photos (512 px), tested on blurrier ones</h4>
<div class="fig">{res_chart(1)}<div class="note">Dashed = standard training, solid = our technique. Score = test mIoU, higher is better.</div></div>
<h4>Trained on blurry photos (128 px), tested on sharp and blurrier ones</h4>
<div class="fig">{res_chart(2)}<div class="note">Same models, trained only on low-detail photos. Dashed = standard training, solid = our technique.</div></div>
{res_table()}
<ul>
<li><b>Train sharp, test blurry:</b> little loss down to 128 px. At 64 px, standard training drops about 0.02.</li>
<li><b>Our technique keeps the score up:</b> at most 0.005 lost, even at 64 px. The blur and camera effects in training already teach the model to handle low detail.</li>
<li><b>Train blurry, test sharp:</b> no loss on sharp photos. Training on low detail costs nothing.</li>
<li><b>Best at every level:</b> ours with our technique, trained on low detail ({res_v('o_lowres', 1):.3f} at 512 px, {res_v('o_lowres', 8):.3f} at 64 px).</li>
</ul>

<h3>All models</h3>
{table(RUNS)}
<p class="mut" style="font-size:14px">Bold = best in the column. ↑ higher is better, ↓ lower is better.</p>

<h3>What made the difference</h3>
<table><tr><th>Model</th><th>Normal ↑</th><th>Very close-up ↑</th><th>Strong glare ↑</th><th>Fake eyes ↓</th><th>Size</th><th>CPU time / photo</th></tr>
<tr class="base"><td>SegFormer, standard training</td><td>{g('mIoU',b):.3f}</td><td>{V2[('mobius_zoom45',b)]:.3f}</td><td>{ROB[b]['glare'][5]:.3f}</td><td>{V2[('faces',b)]:.0f}%</td><td>{g('params_M',b):.0f} M</td><td>{ms(b):.0f} ms</td></tr>
<tr><td>SegFormer, trained our way</td><td>{g('mIoU',sr):.3f}</td><td>{V2[('mobius_zoom45',sr)]:.3f}</td><td>{ROB[sr]['glare'][5]:.3f}</td><td>{V2[('faces',sr)]:.0f}%</td><td>{g('params_M',sr):.0f} M</td><td>{ms(sr):.0f} ms</td></tr>
<tr class="ours"><td>Ours</td><td>{g('mIoU',o):.3f}</td><td>{V2[('mobius_zoom45',o)]:.3f}</td><td>{ROB[o]['glare'][5]:.3f}</td><td>{V2[('faces',o)]:.0f}%</td><td>{g('params_M',o):.0f} M</td><td>{ms(o):.0f} ms</td></tr>
</table>
<ul>
<li><b>Most of the gain comes from how we train</b> (close-ups, no-eye photos, bad-light examples). SegFormer trained our way also improves a lot.</li>
<li><b>Our model gets about the same scores with {g('params_M',b)/g('params_M',o):.1f}× fewer parameters and is {ms(b)/ms(o):.1f}× faster.</b></li>
</ul>

<h2>Metrics</h2>
<dl>
<dt>mIoU</dt><dd>Mean Intersection over Union. Overlap between predicted and true mask, averaged over the 4 classes. 1 = perfect. Main score.</dd>
<dt>Dice</dt><dd>Another overlap score (same as F1). Used by the SegFormer paper.</dd>
<dt>BF</dt><dd>Boundary F1: how many edge pixels are within 2 pixels of the true edge.</dd>
<dt>Close-up</dt><dd>Test photo zoomed in so the iris fills 30% or 45% of the frame.</dd>
<dt>Fake eye</dt><dd>On a photo with no eye, the model still marks an iris or pupil.</dd>
<dt>M params</dt><dd>Million learned numbers in the model (model size).</dd>
</dl>

<h2>Limitations</h2>
<ul>
<li>On normal photos the gap is small ({g('mIoU',o)-g('mIoU',b):+.3f}). The big wins are on hard photos.</li>
<li>On SBVPI full photos the baseline is slightly better ({V2[('sbvpi_full',b)]:.3f} vs {V2[('sbvpi_full',o)]:.3f}); this set has only 25 test photos.</li>
<li>Each model was trained once (one random seed), so small differences (under ~0.005) may be noise.</li>
<li>Published papers use different train/test splits, so we compare against models we retrained on our split, not against numbers copied from papers.</li>
</ul>

<h2>Conclusion</h2>
<p class="conclusion">Our ConvNeXt + U-Net model, trained with close-ups, no-eye photos and bad-light examples,
<b>beats the published baseline SegFormer</b>: slightly on normal photos, and by a large margin on close-ups (3×),
strong glare, and photos with no eye (0% vs 92% false alarms). It is also smaller and faster.</p>
<h2>Data Credits</h2>
<p class="mut" style="font-size:14px">Sample images are shown for non-commercial academic use.
MOBIUS: Vitek et al., "Exploring bias in sclera segmentation models", 2020 / MOBIUS dataset, University of Ljubljana.
SBVPI: Vitek et al., "A comprehensive investigation into sclera biometrics", 2020, University of Ljubljana.
FFHQ: Karras et al., "A Style-Based Generator Architecture for GANs", CVPR 2019, NVIDIA, CC BY-NC-SA 4.0.</p>
</main><script>
(()=>{{const box=document.getElementById('zoom'),inn=document.getElementById('zin');if(!box)return;
let s=1,x=0,y=0;const pts=new Map();let last=null;
const clamp=()=>{{const w=box.clientWidth,h=box.clientHeight;s=Math.min(6,Math.max(1,s));x=Math.min(0,Math.max(w-w*s,x));y=Math.min(0,Math.max(h-h*s,y));inn.style.transform=`translate(${{x}}px,${{y}}px) scale(${{s}})`;}};
const zoomAt=(f,cx,cy)=>{{const ns=Math.min(6,Math.max(1,s*f));x=cx-(cx-x)*ns/s;y=cy-(cy-y)*ns/s;s=ns;clamp();}};
const rel=e=>{{const r=box.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top];}};
box.addEventListener('wheel',e=>{{e.preventDefault();const [cx,cy]=rel(e);zoomAt(Math.exp(-e.deltaY*0.002),cx,cy);}},{{passive:false}});
box.addEventListener('pointerdown',e=>{{box.setPointerCapture(e.pointerId);pts.set(e.pointerId,rel(e));box.classList.add('drag');last=null;}});
box.addEventListener('pointermove',e=>{{if(!pts.has(e.pointerId))return;const prev=pts.get(e.pointerId),cur=rel(e);
 if(pts.size===1){{x+=cur[0]-prev[0];y+=cur[1]-prev[1];pts.set(e.pointerId,cur);clamp();return;}}
 pts.set(e.pointerId,cur);const [a,b]=[...pts.values()];const d=Math.hypot(a[0]-b[0],a[1]-b[1]),m=[(a[0]+b[0])/2,(a[1]+b[1])/2];
 if(last){{x+=m[0]-last.m[0];y+=m[1]-last.m[1];zoomAt(d/last.d,m[0],m[1]);}}last={{d,m}};}});
const up=e=>{{pts.delete(e.pointerId);last=null;if(!pts.size)box.classList.remove('drag');}};
box.addEventListener('pointerup',up);box.addEventListener('pointercancel',up);
box.addEventListener('dblclick',e=>{{const [cx,cy]=rel(e);s>1.01?(s=1,x=0,y=0,clamp()):zoomAt(2.5,cx,cy);}});
document.querySelectorAll('.zbar button').forEach(b=>b.onclick=()=>{{const f=+b.dataset.z;if(!f){{s=1;x=0;y=0;clamp();}}else zoomAt(f,box.clientWidth/2,box.clientHeight/2);}});
addEventListener('resize',clamp);}})();
</script></body></html>"""
OUT.write_text(page)
print("ok", len(page))
