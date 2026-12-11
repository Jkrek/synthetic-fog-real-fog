"""Build the project poster from the result files.

    python tools/make_poster.py

    poster/poster.html   the poster as one self-contained page
    poster/poster.png    6144 x 4096 image
    poster/poster.pdf    36 x 24 inch page for printing

Every number, chart and example image is read from runs/ and data/, so the poster cannot drift from the results.
Google Chrome turns the page into the PNG and the PDF (set CHROME to its path if it is not in /Applications).
"""
import base64
import contextlib
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from draw_examples import FOUND, MISSED, found_and_missed  # noqa: E402
from fogbench.corrupt import corrupt  # noqa: E402
from fogbench.data import load_ground_truth  # noqa: E402

REPO = "github.com/Jkrek/synthetic-fog-real-fog"
# Colour and marker stay with the detector, as in the report's charts.
DETECTORS = [("yolo11s", "YOLO11s", "#00b894", "square"), ("yolov8s", "YOLOv8s", "#257de0", "circle"),
             ("fasterrcnn", "Faster R-CNN", "#f2a600", "triangle"), ("retinanet", "RetinaNet", "#ec4647", "diamond")]
SYNTHETIC, REAL = "#6a4ce2", "#f47230"  # the two conditions in the bar chart; hues no detector uses
COCO_EXAMPLE, RTTS_EXAMPLE = 322163, 372  # the scenes tools/draw_examples.py picks for the report's figures
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def ap(run):
    return 100 * json.loads((ROOT / "runs" / run / "metrics.json").read_text())["AP"]


def marker(shape, x, y, color, r=4.2):
    ring = 'stroke="#fff" stroke-width="1.6"'
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" {ring}/>'
    if shape == "square":
        return (f'<rect x="{x - 0.9 * r:.1f}" y="{y - 0.9 * r:.1f}" width="{1.8 * r:.1f}" height="{1.8 * r:.1f}" '
                f'fill="{color}" {ring}/>')
    if shape == "triangle":
        points = [(x, y - 1.2 * r), (x + 1.15 * r, y + 0.85 * r), (x - 1.15 * r, y + 0.85 * r)]
    else:
        points = [(x, y - 1.25 * r), (x + 1.25 * r, y), (x, y + 1.25 * r), (x - 1.25 * r, y)]
    return f'<polygon points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in points)}" fill="{color}" {ring}/>'


def legend(items):
    """items: (svg mark drawn around the point 8,8 of a 16 x 16 box, label)."""
    return '<div class="legend">' + "".join(
        f'<span><svg viewBox="0 0 16 16" width="16" height="16">{mark}</svg>{label}</span>' for mark, label in items
    ) + "</div>"


def line_chart(scores):
    """scores[key] = AP on clean images, then under fog of severity 1 to 5."""
    W, H, left, right, top, bottom = 470, 190, 30, 128, 12, 40
    low, high = 28, 49

    def X(i):
        return left + i * (W - left - right) / 5

    def Y(v):
        return top + (high - v) * (H - top - bottom) / (high - low)

    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="AP of four detectors on clean images '
           f'and under synthetic fog of severity 1 to 5">']
    for t in (30, 35, 40, 45):
        out.append(f'<line x1="{left}" x2="{W - right + 10}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" class="grid"/>'
                   f'<text x="{left - 8}" y="{Y(t) + 4:.1f}" class="tick" text-anchor="end">{t}</text>')
    out.append(f'<text x="{left - 8}" y="{top + 3}" class="axis" text-anchor="end">AP</text>')
    for i, name in enumerate(["Clean", "1", "2", "3", "4", "5"]):
        out.append(f'<text x="{X(i):.1f}" y="{H - bottom + 17}" class="tick" text-anchor="middle">{name}</text>')
    out.append(f'<line x1="{X(1) - 8:.1f}" x2="{X(5) + 8:.1f}" y1="{H - bottom + 23}" y2="{H - bottom + 23}" '
               f'class="bracket"/><text x="{(X(1) + X(5)) / 2:.1f}" y="{H - 3}" class="axis" text-anchor="middle">'
               f'Synthetic fog severity</text>')
    for key, _, color, shape in DETECTORS:
        points = [(X(i), Y(v)) for i, v in enumerate(scores[key])]
        out.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in points)}" fill="none" '
                   f'stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
        out += [marker(shape, x, y, color) for x, y in points]
    # Labels at the line ends, pushed apart where two lines finish close together.
    ends = sorted([Y(scores[key][-1]), name, scores[key][-1]] for key, name, _, _ in DETECTORS)
    for upper, lower in zip(ends, ends[1:]):
        short = 14 - (lower[0] - upper[0])
        if short > 0:
            upper[0] -= short / 2
            lower[0] += short / 2
    for y, name, value in ends:
        out.append(f'<text x="{W - right + 18}" y="{y + 4:.1f}" class="value"><tspan class="strong">{name}</tspan>'
                   f' {value:.1f}</text>')
    return "".join(out) + "</svg>"


def bar_chart(rows):
    """rows: (detector name, % of clean AP kept under synthetic fog, % kept on real fog)."""
    W, left, right, top, bar, gap, group = 470, 98, 58, 4, 15, 2, 11
    plot = 4 * (2 * bar + gap) + 3 * group
    H = top + plot + 24

    def X(v):
        return left + v * (W - left - right) / 100

    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Share of clean AP each detector keeps '
           f'under synthetic fog and on real fog">']
    for t in (0, 25, 50, 75, 100):
        out.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top - 2}" y2="{top + plot + 4}" '
                   f'class="{"base" if t == 0 else "grid"}"/>'
                   f'<text x="{X(t):.1f}" y="{H - 4}" class="tick" text-anchor="middle">{t}%</text>')
    for g, (name, synthetic, real) in enumerate(rows):
        y = top + g * (2 * bar + gap + group)
        out.append(f'<text x="{left - 10}" y="{y + bar + gap / 2 + 4.5}" class="category" text-anchor="end">{name}</text>')
        for value, color in ((synthetic, SYNTHETIC), (real, REAL)):
            x = X(value)
            out.append(f'<path d="M{left},{y} H{x - 4:.1f} a4,4 0 0 1 4,4 V{y + bar - 4} a4,4 0 0 1 -4,4 H{left} Z" '
                       f'fill="{color}"/><text x="{x + 6:.1f}" y="{y + bar / 2 + 4.5}" class="value strong">'
                       f'{value:.1f}%</text>')
            y += bar + gap
    return "".join(out) + "</svg>"


def example(gt, images, run, image_id, aspect, fog=0):
    """One example image with the run's confident detections and the labelled objects it missed drawn on top."""
    info = gt.loadImgs([image_id])[0]
    truth = [a for a in gt.loadAnns(gt.getAnnIds(imgIds=[image_id])) if not a["iscrowd"]]
    with open(ROOT / "runs" / run / "detections.jsonl") as f:
        dets = next(rec["dets"] for rec in map(json.loads, f) if rec["image_id"] == image_id)
    confident, missed = found_and_missed(truth, dets, 0.5)
    pixels = np.array(Image.open(images / info["file_name"]).convert("RGB"))
    if fog:
        pixels = np.asarray(corrupt(pixels, "fog", fog, image_id)).astype(np.uint8)
    # Crop to the wanted shape, full width, centred on the labelled objects (all of them must stay visible).
    height = min(info["height"], round(info["width"] / aspect))
    first = min(a["bbox"][1] for a in truth)
    last = max(a["bbox"][1] + a["bbox"][3] for a in truth)
    assert last - first <= height, f"image {image_id}: labelled objects do not fit a {aspect}:1 crop"
    y0 = int(min(max(0, (first + last) / 2 - height / 2), info["height"] - height))
    buffer = io.BytesIO()
    Image.fromarray(pixels[y0:y0 + height]).save(buffer, "JPEG", quality=90)
    rects = []
    for box, color, dash in [(m["bbox"], MISSED, ' stroke-dasharray="5 3"') for m in missed] + \
                            [(d[:4], FOUND, "") for d in confident]:
        at = f'x="{box[0]:.1f}" y="{box[1] - y0:.1f}" width="{box[2]:.1f}" height="{box[3]:.1f}"'
        rects.append(f'<rect {at} class="halo"/><rect {at} stroke="{color}"{dash}/>')
    html = (f'<div class="shot" style="aspect-ratio:{info["width"]}/{height}">'
            f'<img src="data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode()}" alt="">'
            f'<svg viewBox="0 0 {info["width"]} {height}" preserveAspectRatio="none">{"".join(rects)}</svg></div>')
    return html, len(truth) - len(missed), len(truth)


def icon(name, size=24):
    paths = {
        "car": '<path d="M5 11.5l1.6-4a2 2 0 0 1 1.9-1.3h7a2 2 0 0 1 1.9 1.3l1.6 4"/><rect x="3" y="11.5" width="18" '
               'height="6" rx="1.6"/><path d="M6.5 17.5v2M17.5 17.5v2M6.6 14.5h1.4M16 14.5h1.4"/>',
        "data": '<ellipse cx="12" cy="5.5" rx="7.5" ry="2.8"/><path d="M4.5 5.5v6.5c0 1.5 3.4 2.8 7.5 2.8s7.5-1.3 7.5-2.8'
                'V5.5M4.5 12v6.5c0 1.5 3.4 2.8 7.5 2.8s7.5-1.3 7.5-2.8V12"/>',
        "layers": '<path d="M12 3.5l8.5 4.5-8.5 4.5L3.5 8z"/><path d="M3.5 12l8.5 4.5 8.5-4.5M3.5 16l8.5 4.5 8.5-4.5"/>',
        "detect": '<path d="M3.5 8V3.5H8M16 3.5h4.5V8M20.5 16v4.5H16M8 20.5H3.5V16"/><rect x="8" y="8" width="8" '
                  'height="8" rx="1.2"/>',
        "bars": '<path d="M5 20v-7M12 20V4.5M19 20v-11"/>',
        "target": '<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="4.5"/><circle cx="12" cy="12" r="0.8"/>',
        "check": '<circle cx="12" cy="12" r="8.5"/><path d="M8 12.4l2.8 2.8 5.2-6"/>',
        "warning": '<path d="M12 4L21 19.5H3z"/><path d="M12 10v4.5M12 17v.2"/>',
        "idea": '<path d="M9.5 18h5M10.5 21h3M12 3a6 6 0 0 0-3.6 10.8c.7.6 1.1 1.4 1.1 2.2h5c0-.8.4-1.6 1.1-2.2A6 6 0 0 0 12 3z"/>',
        "code": '<path d="M8.5 7.5L4 12l4.5 4.5M15.5 7.5L20 12l-4.5 4.5"/>',
    }
    return (f'<svg class="icon" viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="currentColor" '
            f'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">{paths[name]}</svg>')


def box(x, y, w, h, title, lines, kind=""):
    """A labelled box for the two diagrams; text is centred."""
    mid, start = x + w / 2, y + h / 2 - 6.5 * len(lines) + 5
    text = f'<text x="{mid}" y="{start}" class="node-title" text-anchor="middle">{title}</text>'
    for i, line in enumerate(lines):
        text += f'<text x="{mid}" y="{start + 14 + 13 * i}" class="node-text" text-anchor="middle">{line}</text>'
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" class="node {kind}"/>{text}'


def pipeline():
    names = "".join(f'<text x="290" y="{51 + 15 * i}" class="node-text">• {name}</text>'
                    for i, (_, name, _, _) in enumerate(DETECTORS))
    return (
        '<svg viewBox="0 0 484 122" class="diagram" role="img" aria-label="Pipeline: COCO images with and without '
        'synthetic fog, and RTTS real-fog images, go through four detectors and are scored with COCO AP">'
        + box(1, 5, 112, 46, "COCO", ["500 clean images"])
        + box(1, 71, 112, 46, "RTTS", ["433 real-fog images"])
        + box(141, 5, 110, 46, "Synthetic fog", ["none, or severity 1–5"], "mint")
        + '<rect x="277" y="5" width="100" height="112" rx="7" class="node"/>'
          '<text x="327" y="27" class="node-title" text-anchor="middle">Detectors</text>' + names
        + box(401, 30, 82, 62, "Evaluation", ["COCO AP on", "5 shared", "classes"], "mint")
        + "".join(f'<path d="{d}" class="arrow"/>' for d in ("M113 28H139", "M251 28H275", "M113 94H275", "M377 61H399"))
        + "</svg>")


def finetune_diagram():
    return (
        '<svg viewBox="0 0 474 92" class="diagram" role="img" aria-label="2,400 training images are used twice: '
        'as they are, and with half of them fogged">'
        + box(1, 16, 168, 60, "2,400 training images", ["from COCO val2017,", "not in the test set"])
        + box(224, 1, 249, 40, "Clean only (control)", ["2,400 clean images"], "blue")
        + box(224, 51, 249, 40, "With synthetic fog", ["1,200 clean + 1,200 fogged"], "mint")
        + '<path d="M169 46H196V21H222" class="arrow"/><path d="M196 46V71H222" class="arrow"/></svg>')


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Synthetic Fog, Real Fog: poster</title>
<style>
@page { size: 36in 24in; margin: 0 }
@media print { html { zoom: 2.25 } }
:root { --navy: #0d2a3e; --navy2: #15405a; --teal: #16525c; --green: #127a5c; --mint: #d9efe9; --mint2: #e9f5f1;
        --line: #c9ddd7; --page: #f1f6f4; --ink: #13232d; --soft: #47575f; --grid: #e6ebea; --blue: #e3effb; }
* { box-sizing: border-box; margin: 0; padding: 0 }
html, body { width: 1536px; height: 1024px }
body { font: 500 13.6px/1.38 "Avenir Next", "Helvetica Neue", Arial, sans-serif; color: var(--ink);
       -webkit-print-color-adjust: exact; print-color-adjust: exact }
.poster { width: 1536px; height: 1024px; display: grid; grid-template-rows: 108px 50px 1fr 76px;
          background: var(--page); overflow: hidden }
b, .strong { font-weight: 700 }
.icon { flex: none }

header { background: linear-gradient(90deg, var(--navy), var(--navy2)); color: #fff; padding: 0 40px;
         display: flex; align-items: center; justify-content: space-between }
h1 { font-size: 44px; font-weight: 700; line-height: 1; letter-spacing: -0.4px }
.subtitle { font-size: 21px; font-weight: 400; line-height: 1.2; margin-top: 7px; color: #e3eef3 }
.authors { font-size: 15px; line-height: 1.2; margin-top: 8px; color: #cddde6 }
.school { border-left: 2px solid rgba(255, 255, 255, 0.6); padding-left: 28px; line-height: 1.12 }
.school div:nth-child(1) { font-size: 22px; font-weight: 400 }
.school div:nth-child(2) { font-size: 31px; font-weight: 600; letter-spacing: 0.2px }
.school div:nth-child(3) { font-size: 13.5px; margin-top: 7px; color: #cddde6 }

.questions { background: var(--mint); display: grid; grid-template-columns: 1fr 1px 1fr; align-items: center;
             padding: 0 64px; font-size: 18.5px }
.questions > div { display: flex; align-items: center; justify-content: center }
.questions > i { background: var(--teal); height: 28px }
.pill { background: var(--green); color: #fff; font-weight: 700; padding: 2px 13px; border-radius: 8px;
        margin-right: 14px }

main { display: grid; grid-template-columns: 478fr 496fr 518fr; gap: 12px; padding: 12px 10px 10px; min-height: 0 }
.column { background: #fff; border: 1px solid var(--line); border-radius: 10px; display: flex;
          flex-direction: column; overflow: hidden; min-height: 0 }
h2 { background: var(--teal); color: #fff; font-size: 22px; font-weight: 700; padding: 6px 18px; line-height: 1.2 }
.content { flex: 1; padding: 9px 12px 10px; display: flex; flex-direction: column; justify-content: space-between;
           min-height: 0 }
h3 { background: var(--mint2); border-radius: 6px; font-size: 17.5px; font-weight: 700; padding: 2px 12px;
     color: var(--navy) }
.block { display: flex; flex-direction: column; gap: 7px }

.motivation { display: flex; gap: 14px; align-items: center; padding: 0 6px }
.tile { flex: none; width: 66px; height: 66px; border-radius: 14px; background: var(--mint2); color: var(--teal);
        display: flex; align-items: center; justify-content: center }
.motivation p { font-size: 14.2px }

svg.diagram, svg.chart { display: block; width: 100%; height: auto; font-family: inherit }
.node { fill: #fff; stroke: #8fb5ad; stroke-width: 1.2 }
.node.mint { fill: var(--mint2) }
.node.blue { fill: var(--blue); stroke: #8fb1d6 }
.node-title { font-size: 12.5px; font-weight: 700; fill: var(--ink) }
.node-text { font-size: 11.2px; font-weight: 500; fill: var(--soft) }
.arrow { fill: none; stroke: var(--teal); stroke-width: 1.6; marker-end: url(#arrowhead) }

.facts { display: grid; grid-template-columns: 1.15fr 1fr 0.9fr; gap: 10px; background: var(--mint2);
         border-radius: 8px; padding: 7px 12px }
.facts > div { display: flex; gap: 9px; align-items: center; color: var(--teal) }
.facts p { font-size: 11.6px; line-height: 1.3; color: var(--soft) }
.facts b { display: block; font-size: 13px; color: var(--ink) }

.shots { display: grid; gap: 8px }
.shots.three { grid-template-columns: repeat(3, minmax(0, 1fr)) }
.shots.two { grid-template-columns: repeat(2, minmax(0, 1fr)) }
.shots figure { display: flex; flex-direction: column; gap: 4px; align-items: center }
.shots figcaption { font-size: 12.2px; font-weight: 600; background: var(--mint2); border-radius: 9px;
                    padding: 0 8px; white-space: nowrap }
.shot { position: relative; width: 100%; border-radius: 3px; overflow: hidden }
.shot img, .shot svg { position: absolute; inset: 0; width: 100%; height: 100%; display: block }
.shot rect { fill: none; stroke-width: 1.5; vector-effect: non-scaling-stroke }
.shot rect.halo { stroke: #fff; stroke-width: 3.1; stroke-opacity: 0.9 }

.legend { display: flex; flex-wrap: wrap; gap: 3px 18px; justify-content: center; font-size: 12.3px;
          color: var(--soft) }
.legend span { display: flex; align-items: center; gap: 6px; white-space: nowrap }
.grid { stroke: var(--grid); stroke-width: 1 }
.base { stroke: #9aa8ad; stroke-width: 1 }
.bracket { stroke: #b4c0c4; stroke-width: 1 }
.tick, .axis { font-size: 11.5px; fill: var(--soft) }
.category { font-size: 13px; font-weight: 700; fill: var(--ink) }
.value { font-size: 12px; fill: var(--ink) }
.note { font-size: 11.6px; line-height: 1.32; color: var(--soft); padding: 0 4px }

.finding { background: var(--mint2); border: 1px solid var(--line); border-radius: 9px; padding: 8px 14px 10px }
.heading { display: flex; align-items: center; gap: 10px; font-size: 18px; font-weight: 700; color: var(--navy) }
.heading .icon { color: var(--green) }
.finding p { font-size: 14.3px; margin-top: 4px }

table { width: 100%; border-collapse: collapse; font-size: 14.3px; font-variant-numeric: tabular-nums }
th { background: var(--navy); color: #fff; font-weight: 700; padding: 5px 14px; text-align: right }
td { padding: 4.5px 14px; text-align: right; border-bottom: 1px solid var(--line) }
th:first-child, td:first-child { text-align: left; white-space: nowrap }
th:not(:first-child) { width: 118px; white-space: nowrap }
tr.best td { background: var(--mint); font-weight: 700; border-bottom: 0 }
.headline { display: grid; grid-template-columns: auto 1px 1fr; gap: 18px; align-items: center;
            background: var(--mint2); border-radius: 9px; padding: 8px 20px }
.headline strong { font-size: 32px; font-weight: 700; color: var(--green); white-space: nowrap; line-height: 1.1 }
.headline i { background: #9fc5bb; align-self: stretch }
.headline p { font-size: 14px; line-height: 1.32 }
.headline span { color: var(--soft); font-size: 12.4px }

ul { list-style: none; margin-top: 4px }
li { position: relative; padding-left: 16px; font-size: 14px; margin-top: 3px }
li::before { content: ""; position: absolute; left: 3px; top: 0.56em; width: 5px; height: 5px; border-radius: 50%;
             background: var(--teal) }
.pair { display: grid; grid-template-columns: 1fr 1fr; gap: 14px }
.pair > div { background: var(--mint2); border-radius: 9px; padding: 8px 12px 10px }
.pair li { font-size: 13.2px }
.plain { padding: 0 6px }

footer { background: linear-gradient(90deg, var(--navy), var(--navy2)); color: #fff; display: grid;
         grid-template-columns: 1fr 1px 1.25fr; align-items: center; padding: 0 70px; font-size: 16.5px }
footer > i { background: rgba(255, 255, 255, 0.6); height: 44px }
footer p { display: flex; align-items: center; gap: 12px; line-height: 1.55 }
footer .right { justify-content: center; font-size: 19px }
footer .link { text-decoration: underline; text-underline-offset: 3px; font-weight: 600 }
</style>
</head>
<body>
<svg width="0" height="0" style="position:absolute"><defs><marker id="arrowhead" viewBox="0 0 8 8" refX="7" refY="4"
 markerWidth="6.5" markerHeight="6.5" orient="auto"><path d="M0 0.5L8 4L0 7.5z" fill="#16525c"/></marker></defs></svg>
<div class="poster">

<header>
  <div>
    <h1>Synthetic Fog, Real Fog</h1>
    <div class="subtitle">Evaluating and Improving Deep Learning Object Detection Under Adverse Weather Conditions</div>
    <div class="authors">Group 1 &nbsp;/&nbsp; Jared Krekeler, Laila Hassan Elhadidy Nawara, Nour Mohamed, Moe Aidja</div>
  </div>
  <div class="school"><div>University of</div><div>Cincinnati</div><div>Deep Learning · CS 5173/6073</div></div>
</header>

<div class="questions">
  <div><span class="pill">RQ1</span>Can synthetic fog predict how object detectors perform in real fog?</div>
  <i></i>
  <div><span class="pill">RQ2</span>Can training with synthetic fog improve object detection in real fog?</div>
</div>

<main>
<section class="column">
  <h2>1. Motivation &amp; Methodology</h2>
  <div class="content">
    <div class="block">
      <h3>Motivation</h3>
      <div class="motivation">
        <div class="tile">@@ICON_CAR@@</div>
        <p>Object detection can degrade in foggy conditions, which is critical for real-world applications such as
        autonomous driving. We study whether <b>synthetic fog</b> can predict and improve <b>real-fog</b>
        performance.</p>
      </div>
    </div>
    <div class="block">
      <h3>Experimental Pipeline</h3>
      @@PIPELINE@@
      <div class="facts">
        <div>@@ICON_LAYERS@@<p><b>5 object classes</b>person, bicycle, car, motorcycle, bus</p></div>
        <div>@@ICON_DETECT@@<p><b>4 detectors</b>YOLO11s, YOLOv8s, Faster R-CNN, RetinaNet</p></div>
        <div>@@ICON_DATA@@<p><b>Datasets</b>500 COCO + 433 RTTS images</p></div>
      </div>
    </div>
    <div class="block">
      <h3>What the Detectors Saw</h3>
      <div class="shots three">@@COCO_SHOTS@@</div>
      <div class="shots two">@@RTTS_SHOTS@@</div>
      @@SHOT_LEGEND@@
    </div>
  </div>
</section>

<section class="column">
  <h2>2. Results: Detector Robustness</h2>
  <div class="content">
    <div class="block">
      <h3>Object Detection Performance vs. Fog Severity</h3>
      @@LINE_LEGEND@@
      @@LINE_CHART@@
    </div>
    <div class="block">
      <h3>Share of Clean AP Retained (%)</h3>
      @@BAR_LEGEND@@
      @@BAR_CHART@@
      <p class="note">The real-fog share compares two different image sets (RTTS and COCO), so it is meaningful for
      comparing detectors, not as the cost of fog alone.</p>
    </div>
    <div class="finding">
      <div class="heading">@@ICON_TARGET@@Key Finding (RQ1)</div>
      <p>Both synthetic and real fog preserve the same detector ranking by AP (@@RANKING@@), but synthetic fog gives
      a more optimistic picture of performance retention: @@SYN_RANGE@@ of clean AP is kept under synthetic fog and
      only @@REAL_RANGE@@ on real fog, where the gap between detectors disappears.</p>
    </div>
  </div>
</section>

<section class="column">
  <h2>3. Fine-Tuning &amp; Takeaways</h2>
  <div class="content">
    <div class="block">
      <h3>Fine-Tuning Experiment (YOLOv8s)</h3>
      @@FINETUNE@@
      <p class="note" style="text-align:center">Both runs start from the same pretrained weights and use the same
      settings and seed; only the fog differs.</p>
    </div>
    <div class="block">
      <h3>Results on Real Fog (RTTS)</h3>
      <table>
        <tr><th>YOLOv8s model</th><th>Clean AP</th><th>Real-fog AP</th></tr>
        @@TABLE_ROWS@@
      </table>
    </div>
    <div class="headline">
      <strong>@@GAIN@@ AP points</strong><i></i>
      <p>on real fog with fog training (RQ2)<br><span>against the clean fine-tune; 95% interval
      @@GAIN_INTERVAL@@</span></p>
    </div>
    <div class="plain">
      <div class="heading">@@ICON_CHECK@@Conclusions</div>
      <ul>
        <li>Synthetic fog is useful for training and improves real-fog detection.</li>
        <li>Detector rankings by AP are consistent across synthetic and real fog.</li>
        <li>Real-fog evaluation is still necessary because conditions differ and performance drops are larger.</li>
      </ul>
    </div>
    <div class="pair">
      <div>
        <div class="heading">@@ICON_WARNING@@Limitations</div>
        <ul>
          <li>Synthetic fog is not fully realistic.</li>
          <li>Different scene distributions (COCO vs. RTTS).</li>
          <li>Fine-tuning tested on one model (YOLOv8s) and one data size.</li>
        </ul>
      </div>
      <div>
        <div class="heading">@@ICON_IDEA@@Future Work</div>
        <ul>
          <li>Evaluate the full RTTS dataset.</li>
          <li>Test more weather conditions (e.g., rain, snow, low light).</li>
          <li>Extend fine-tuning to other detectors.</li>
        </ul>
      </div>
    </div>
  </div>
</section>
</main>

<footer>
  <div>
    <p>@@ICON_DATA@@<span><b>Datasets:</b> COCO val2017, RESIDE RTTS</span></p>
    <p>@@ICON_BARS@@<span><b>Metric:</b> COCO Average Precision (AP)</span></p>
  </div>
  <i></i>
  <p class="right">@@ICON_CODE@@<span><b>Code and trained weights:</b> <span class="link">https://@@REPO@@</span></span></p>
</footer>

</div>
</body>
</html>
"""


def build():
    scores = {key: [ap(f"{key}_clean")] + [ap(f"{key}_fog{s}") for s in range(1, 6)] for key, *_ in DETECTORS}
    real = {key: ap(f"rtts/{key}") for key, *_ in DETECTORS}
    kept = [(name, 100 * np.mean(scores[key][1:]) / scores[key][0], 100 * real[key] / scores[key][0])
            for key, name, _, _ in DETECTORS]
    orders = [sorted(DETECTORS, key=lambda d: -value(d[0])) for value in
              (lambda k: scores[k][0], lambda k: np.mean(scores[k][1:]), lambda k: real[k])]
    assert orders[0] == orders[1] == orders[2], "the detector ranking is no longer the same in all three conditions"

    table = [("Pretrained", "yolov8s_clean", "rtts/yolov8s"),
             ("Fine-tuned, clean only", "yolov8s_clean_clean", "rtts/yolov8s_clean"),
             ("Fine-tuned, with synthetic fog", "yolov8s_fogmix_clean", "rtts/yolov8s_fogmix")]
    rows = "".join(f'<tr{" class=best" if i == 2 else ""}><td>{label}</td><td>{ap(clean):.2f}</td>'
                   f'<td>{ap(fog):.2f}</td></tr>' for i, (label, clean, fog) in enumerate(table))
    with open(ROOT / "runs" / "bootstrap_rtts.csv") as f:
        resamples = list(csv.DictReader(f))
    low, high = np.percentile([float(r["yolov8s_fogmix"]) - float(r["yolov8s_clean"]) for r in resamples], [2.5, 97.5])

    with contextlib.redirect_stdout(io.StringIO()):  # the annotation loader prints progress
        coco = load_ground_truth(str(ROOT / "data" / "coco_mini" / "annotations.json"))
        rtts = load_ground_truth(str(ROOT / "data" / "rtts" / "annotations.json"))
    figures = []
    for gt, images, image_id, aspect, panels in [
        (coco, ROOT / "data" / "coco_mini" / "images", COCO_EXAMPLE, 1.5,
         [("yolov8s_clean", 0, "Clean"), ("yolov8s_fog3", 3, "Fog level 3"), ("yolov8s_fog5", 5, "Fog level 5")]),
        (rtts, ROOT / "data" / "rtts" / "images", RTTS_EXAMPLE, 2.4,
         [("rtts/yolov8s", 0, "Real fog, YOLOv8s"), ("rtts/yolo11s", 0, "Real fog, YOLO11s")]),
    ]:
        html = ""
        for run, fog, label in panels:
            shot, found, total = example(gt, images, run, image_id, aspect, fog)
            html += f"<figure><figcaption>{label}: found {found}/{total}</figcaption>{shot}</figure>"
        figures.append(html)

    def swatch(color):
        return f'<rect x="2" y="2" width="12" height="12" rx="2.5" fill="{color}"/>'

    def outline(color, dash=""):
        return f'<rect x="1.5" y="3.5" width="13" height="9" fill="none" stroke="{color}" stroke-width="1.6"{dash}/>'

    values = {
        "PIPELINE": pipeline(), "FINETUNE": finetune_diagram(), "TABLE_ROWS": rows, "REPO": REPO,
        "COCO_SHOTS": figures[0], "RTTS_SHOTS": figures[1],
        "SHOT_LEGEND": legend([(outline(FOUND), "Found: detection with confidence ≥ 0.5"),
                               (outline(MISSED, ' stroke-dasharray="3.5 2"'), "Missed: labelled object with no detection")]),
        "LINE_LEGEND": legend([(marker(shape, 8, 8, color, 4.6), name) for _, name, color, shape in DETECTORS]),
        "LINE_CHART": line_chart(scores),
        "BAR_LEGEND": legend([(swatch(SYNTHETIC), "Synthetic fog (mean of severities 1–5)"),
                              (swatch(REAL), "Real fog (RTTS)")]),
        "BAR_CHART": bar_chart(kept),
        "RANKING": " &gt; ".join(name for _, name, _, _ in orders[0]),
        "SYN_RANGE": f"{min(k[1] for k in kept):.0f}–{max(k[1] for k in kept):.0f}%",
        "REAL_RANGE": f"{min(k[2] for k in kept):.0f}–{max(k[2] for k in kept):.0f}%",
        "GAIN": f"{ap('rtts/yolov8s_fogmix') - ap('rtts/yolov8s_clean'):+.2f}",
        "GAIN_INTERVAL": f"{low:+.1f} to {high:+.1f}",
        "ICON_CAR": icon("car", 44),
    }
    for name in ("layers", "detect", "data", "bars", "target", "check", "warning", "idea", "code"):
        values[f"ICON_{name.upper()}"] = icon(name, 26)
    page = PAGE
    for key, value in values.items():
        page = page.replace(f"@@{key}@@", value)
    assert "@@" not in page, page[page.index("@@"):][:40]
    return page


def render(html, png, pdf):
    if not Path(CHROME).exists():
        sys.exit(f"wrote {html}, but Google Chrome was not found at {CHROME}; set CHROME to make the PNG and PDF")
    with tempfile.TemporaryDirectory() as profile:
        chrome = [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
                  f"--user-data-dir={profile}"]
        subprocess.run(chrome + ["--force-device-scale-factor=4", "--window-size=1536,1024",
                                 f"--screenshot={png}", html.as_uri()], check=True, capture_output=True)
        subprocess.run(chrome + ["--no-pdf-header-footer", f"--print-to-pdf={pdf}", html.as_uri()],
                       check=True, capture_output=True)


def main():
    out = ROOT / "poster"
    out.mkdir(exist_ok=True)
    (out / "poster.html").write_text(build())
    render(out / "poster.html", out / "poster.png", out / "poster.pdf")
    print(f"wrote {out / 'poster.html'}, poster.png {Image.open(out / 'poster.png').size} and poster.pdf")


if __name__ == "__main__":
    main()
