"""Extra report sections: step-by-step guide to the model diagram, training data + training steps with real
sample pictures, and example predictions. Pictures come from runs/_samples (made by scripts/make_samples.py on
the HPC). They contain research-use-only dataset images, so they are embedded only when with_photos=True."""
import base64
import json
import pathlib

# ------------------------------------------------------------------ diagram, box by box
STEPS = [
    ("Input", "512 × 512 × 3",
     "The eye photo is resized to a 512 × 512 square. Each colour channel is shifted and scaled the same way as the ImageNet photos the encoder learned from.",
     "The pretrained encoder expects images that look like its training data, in size and in colour range."),
    ("Image stem", "512 × 512 × 16",
     "Two small 3×3 filters run over the full-size photo, before any shrinking.",
     "Shrinking loses fine detail. This keeps a sharp copy of edges (eyelid, iris rim) for the last decoder step."),
    ("Stage 1", "128 × 128 × 96",
     "A 4×4 filter with stride 4 cuts the image into small patches, then 3 ConvNeXt blocks learn simple patterns: edges, colours, texture.",
     "Working at 1/4 size makes the network fast enough while still seeing fine detail."),
    ("Stage 2", "64 × 64 × 192",
     "Halve the size, double the channels, 3 more ConvNeXt blocks.",
     "Each filter now covers a bigger part of the eye, so it can learn shapes like curves and circles."),
    ("Stage 3", "32 × 32 × 384",
     "Halve again, 9 ConvNeXt blocks. This is where most of the encoder's work happens.",
     "Learns parts of the eye: the round iris, the dark pupil, the white sclera between the eyelids."),
    ("Stage 4 (bottleneck)", "16 × 16 × 256",
     "Halve once more, 3 ConvNeXt blocks (768 channels), then a 1×1 filter cuts the channels to 256.",
     "Each position now sees almost the whole photo, so the model knows the overall layout: is there an eye, and where is it. The 1×1 filter makes the decoder smaller."),
    ("Decoder step 1", "32 × 32 × 160",
     "Double the size, stack it with Stage 3's output (skip connection), then two 3×3 filters mix them.",
     "The bottleneck knows <i>what</i> is where but is blurry. The skip brings back <i>where exactly</i> from Stage 3."),
    ("Decoder step 2", "64 × 64 × 96",
     "Double the size, stack with Stage 2, two 3×3 filters.",
     "Adds finer shape detail at a higher resolution."),
    ("Decoder step 3", "128 × 128 × 64",
     "Double the size, stack with Stage 1, two 3×3 filters.",
     "Adds edge and texture detail from the first stage."),
    ("Decoder step 4", "512 × 512 × 32",
     "Grow ×4 to full size, stack with the image stem, two 3×3 filters.",
     "Returns to the full photo size so every pixel gets its own answer; the stem makes the borders sharp."),
    ("Output", "512 × 512 × 4",
     "A 1×1 filter gives 4 scores per pixel. Softmax turns them into chances (background, sclera, iris, pupil). The highest chance wins.",
     "This is the final eye mask: one label for every pixel."),
    ("Skip connections (orange)", "",
     "Copies of encoder outputs sent straight across to the decoder.",
     "Without them the mask would be blurry and blocky. This is the key idea of U-Net."),
    ("ConvNeXt block (box, bottom left)", "",
     "7×7 filter on each channel → normalise → widen 4× → GELU → narrow back, then add the block's input.",
     "A modern CNN block. Adding the input back (residual) lets us stack many blocks and still train them."),
    ("Training (box, bottom left)", "",
     "All layers learn. Loss = cross-entropy (each pixel right?) + Dice (overlap right?) + boundary (edges in the right place?). The pretrained encoder learns 10× slower than the new decoder.",
     "The encoder already knows useful features from ImageNet; a slower rate keeps them while it adapts to eyes."),
]


def diagram_steps():
    rows = []
    for i, (name, shape, what, why) in enumerate(STEPS, 1):
        rows.append(f'<li><div class="sn">{i}</div><div><h4>{name}{f" <span>{shape}</span>" if shape else ""}</h4>'
                    f'<p>{what}</p><p class="why"><b>Why:</b> {why}</p></div></li>')
    return ('<h3>Reading the diagram, step by step</h3>'
            '<p class="mut">Follow the photo from the input (top left), down the purple encoder, across the bottom, '
            'and up the green decoder to the output (top right). Sizes are height × width × channels.</p>'
            f'<ol class="steps">{"".join(rows)}</ol>')


# ------------------------------------------------------------------ pictures
def _load(samples: pathlib.Path):
    m = samples / "manifest.json"
    if not m.exists():
        return None
    man = json.loads(m.read_text())
    for tiles in man.values():
        for t in tiles:
            t["src"] = "data:image/jpeg;base64," + base64.b64encode((samples / t["file"]).read_bytes()).decode()
    return man


def _fig(t, cls=""):
    return f'<figure class="tile {cls}"><img src="{t["src"]}" alt="{t["caption"]}"><figcaption>{t["caption"]}</figcaption></figure>'


def data_section(samples, with_photos):
    man = _load(samples) if with_photos else None
    counts = """<table class="lit"><tr><th>Source</th><th>What it is</th><th>Training photos</th><th>Why we use it</th></tr>
<tr><td>MOBIUS</td><td>Eye photos taken with 3 phones, every pixel labelled</td><td>2,603</td><td>Main data. Same type of photo as the test set.</td></tr>
<tr><td>SBVPI (full labels)</td><td>Very sharp, high-resolution eye photos, every pixel labelled</td><td>86</td><td>More variety in eyes and cameras.</td></tr>
<tr><td>SBVPI (sclera only)</td><td>Only the white of the eye is labelled</td><td>1,547</td><td>Extra sclera examples. The loss only checks the labelled part.</td></tr>
<tr><td>FFHQ faces</td><td>Face photos, no eye in the crop</td><td>565</td><td>Teaches the model to answer "no eye" instead of inventing one.</td></tr>
</table>
<p class="mut" style="font-size:14px">Total 4,801 training photos. Validation: 584. Test: 381 MOBIUS photos of people never seen in training.</p>"""
    loop = """<h3>The training loop</h3>
<ol class="plain">
<li><b>Pick 16 photos</b> at random (one batch) and apply the steps above to each.</li>
<li><b>Forward pass:</b> the model predicts a label for every pixel.</li>
<li><b>Loss:</b> compare with the true label: cross-entropy + Dice + 0.3 × boundary loss.</li>
<li><b>Backward pass:</b> work out how each weight should change to lower the loss.</li>
<li><b>Update:</b> AdamW moves every weight a small step (encoder 10× smaller steps than the decoder).</li>
<li>Repeat for all photos = <b>one epoch</b> (about 300 batches). We trained <b>20 epochs</b>.</li>
<li>After each epoch, score the <b>validation</b> photos. Keep the best version (epoch 13). The test photos are used only once, at the end.</li>
</ol>"""
    if not man:
        return ('<h2>Training Data</h2>' + counts +
                '<p class="mut">Sample pictures are left out of this copy because the datasets are for research use only. '
                'They are in the full report shared with course staff.</p>' + '<h2>Training</h2>' + loop)
    legend = ('<p class="mut" style="font-size:14px">Colours: <b style="color:#eb4034">red</b> sclera, '
              '<b style="color:#34a853">green</b> iris, <b style="color:#1a73e8">blue</b> pupil. '
              'Grey stripes = not labelled (not scored).</p>')
    grid = lambda key: '<div class="tiles">' + "".join(_fig(t) for t in man.get(key, [])) + "</div>"  # noqa: E731
    data = ('<h2>Training Data</h2>' + counts + legend +
            '<h3>MOBIUS</h3>' + grid("data_mobius") +
            '<h3>SBVPI</h3>' + grid("data_sbvpi") +
            '<h3>Face photos (no eye)</h3>' + grid("data_face"))
    steps = man.get("steps", [])
    expl = {
        "1_photo": "A training photo, straight from the dataset.",
        "2_label": "The answer we want the model to learn.",
        "3_crop": "Phone photos are often taken close up, so the iris can be big. We zoom in around the iris (6 in 10 photos) and rotate a little.",
        "4_flip": "Left and right eyes look like mirror images; lighting changes. This stops the model memorising one look.",
        "5_glare": "Real phone photos have reflections, blur and low light. Adding them teaches the model to cope.",
        "5_blur": "",
        "5_dark": "",
        "6_sdf": "For the boundary loss: how far each pixel is from the true iris edge (white = on the edge). Mistakes far from the edge cost more.",
        "7_pred": "After training, the model labels the glare photo from step 5 correctly.",
    }
    groups = []  # one row per step; the three step-5 variants share a row
    for t in steps:
        key = t["file"].split("steps_", 1)[1].rsplit(".", 1)[0]
        if key.startswith("5_") and groups and groups[-1][0].startswith("5_"):
            groups[-1][1].append(t)
        else:
            groups.append((key, [t]))
    seq = "".join(f'<div class="row"><div class="imgs">{"".join(_fig(t) for t in ts)}</div>'
                  f'<p>{expl.get(k, "")}</p></div>' for k, ts in groups)
    train = ('<h2>Training</h2><h3>What happens to one photo</h3>'
             '<p class="mut">Each time a photo is used, it goes through these steps. The steps are random, so the model never sees the exact same picture twice.</p>'
             f'<div class="seq">{seq}</div>' + loop)
    return data + train


def examples_section(samples, with_photos):
    man = _load(samples) if with_photos else None
    if not man:
        return ""
    rows = ""
    for key in ("pred_normal", "pred_close", "pred_glare", "pred_face"):
        rows += '<div class="tiles four">' + "".join(_fig(t) for t in man.get(key, [])) + "</div>"
    return ('<h3>Examples from the test set</h3>'
            '<p class="mut">Left to right: photo, true label, SegFormer, ours. Same colours as above.</p>' + rows)


CSS = """
.steps{list-style:none;padding:0;margin:16px 0}.steps li{display:flex;gap:16px;padding:14px 0;border-bottom:1px solid var(--line);max-width:none}
.steps .sn{flex:0 0 28px;height:28px;border-radius:50%;background:var(--soft);color:var(--fg);font:600 14px/28px -apple-system,sans-serif;text-align:center}
.steps h4{margin:2px 0 4px;font-size:17px}.steps h4 span{font-weight:400;color:var(--mut);font-size:14px;margin-left:8px;font-variant-numeric:tabular-nums}
.steps p{margin:2px 0}.steps .why{color:var(--mut)}
.plain li{margin:6px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:16px;margin:12px 0 20px;align-items:start}
.tiles.four{grid-template-columns:repeat(4,1fr)}
.tile{margin:0}.tile img{width:100%;border-radius:10px;display:block;background:var(--soft)}
.tile figcaption{font-size:13px;color:var(--mut);margin-top:6px}
.seq .row{display:grid;grid-template-columns:max-content minmax(0,1fr);gap:28px;align-items:center;padding:14px 0;border-bottom:1px solid var(--line)}
.seq .imgs{display:flex;gap:10px}.seq .imgs .tile{flex:none;width:200px}.seq .imgs .tile:not(:only-child){width:150px}.seq .row p{margin:0}
@media (max-width:640px){
.tiles{grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.tiles.four{grid-template-columns:repeat(2,minmax(0,1fr))}
.seq .row{grid-template-columns:minmax(0,1fr);gap:10px}
.seq .imgs .tile,.seq .imgs .tile:not(:only-child){flex:1 1 0;width:auto;min-width:0;max-width:240px}
.steps li{gap:12px}.steps h4 span{display:block;margin:2px 0 0}
}
"""
