"""Draw what each run found and missed on the same images, side by side.

Rows are images, columns are runs. Synthetic fog is re-applied exactly as it was during evaluation.

    python tools/draw_examples.py --images data/coco_mini/images \\
        --runs runs/yolov8s_clean runs/yolov8s_fog3 runs/yolov8s_fog5 --out figures/yolov8s_fog.png

    python tools/draw_examples.py --images data/rtts/images \\
        --runs runs/rtts/yolov8s runs/rtts/fasterrcnn --out figures/rtts.png

Without --ids it picks the images where the runs disagree most, which are the ones worth showing.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as patheffects  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogbench.classes import COMMON_CLASSES  # noqa: E402
from fogbench.corrupt import corrupt  # noqa: E402
from fogbench.data import load_ground_truth  # noqa: E402

# Two marks only, told apart by line style as well as hue; the class is written on each box.
FOUND, MISSED = "#2a78d6", "#eb6834"
SURFACE, INK, INK_SOFT = "#fcfcfb", "#0b0b0b", "#52514e"
HALO = [patheffects.withStroke(linewidth=2.4, foreground="white")]
CELL_WIDTH = 3.3  # inches


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter) if inter else 0.0


def found_and_missed(truth, dets, score):
    """Confident detections, plus the ground-truth boxes none of them matched (same class, IoU >= 0.5)."""
    confident = sorted((d for d in dets if d[4] >= score), key=lambda d: -d[4])
    missed = list(truth)
    for d in confident:
        same = [t for t in missed if t["category_id"] == d[5] and iou(t["bbox"], d[:4]) >= 0.5]
        if same:
            missed.remove(max(same, key=lambda t: iou(t["bbox"], d[:4])))
    return confident, missed


def title_for(config):
    if config.get("corruption"):
        return f"{config['model']}: synthetic {config['corruption']}, severity {config['severity']}"
    return f"{config['model']}: original image"


def draw_box(ax, box, color, dashed=False):
    x, y, w, h = box
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=color, linewidth=1.2,
                           linestyle=(0, (3.5, 2)) if dashed else "solid", path_effects=HALO))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True, help="image folder of the dataset the runs were evaluated on")
    p.add_argument("--runs", required=True, nargs="+", help="run folders, one per column")
    p.add_argument("--out", required=True, help="output file (.png or .pdf)")
    p.add_argument("--n", type=int, default=3, help="number of images to pick")
    p.add_argument("--ids", nargs="+", help="image ids to draw instead of picking automatically")
    p.add_argument("--titles", nargs="+", help="column titles, one per run")
    p.add_argument("--score", type=float, default=0.5, help="draw detections at or above this confidence")
    args = p.parse_args()
    if args.titles and len(args.titles) != len(args.runs):
        p.error("--titles needs one title per run")

    configs = [json.loads((Path(r) / "config.json").read_text()) for r in args.runs]
    if len({c["ann"] for c in configs}) != 1:
        sys.exit("these runs were evaluated on different datasets; draw one dataset per figure")
    gt = load_ground_truth(configs[0]["ann"])
    dets = []
    for run in args.runs:
        with open(Path(run) / "detections.jsonl") as f:
            dets.append({rec["image_id"]: rec["dets"] for rec in map(json.loads, f)})

    def truth(image_id):
        return [a for a in gt.loadAnns(gt.getAnnIds(imgIds=[image_id])) if not a["iscrowd"]]

    def found_counts(image_id):
        t = truth(image_id)
        return [len(t) - len(found_and_missed(t, d[image_id], args.score)[1]) for d in dets]

    if args.ids:
        by_text = {str(i): i for i in gt.getImgIds()}
        unknown = [i for i in args.ids if i not in by_text]
        if unknown:
            sys.exit(f"image ids not in this dataset: {unknown}")
        chosen = [by_text[i] for i in args.ids]
    else:
        # Readable scenes (3 to 8 objects, not specks) where the runs differ most in how much they found.
        def readable(image_id):
            info, t = gt.loadImgs([image_id])[0], truth(image_id)
            if not 3 <= len(t) <= 8:
                return False
            return np.median([a["bbox"][2] * a["bbox"][3] for a in t]) >= 0.004 * info["width"] * info["height"]

        shared = [i for i in gt.getImgIds() if all(i in d for d in dets) and readable(i)]
        spread = {i: max(c) - min(c) if len(dets) > 1 else len(truth(i)) - c[0]
                  for i in shared for c in [found_counts(i)]}
        chosen = sorted(shared, key=lambda i: (-spread[i], -len(truth(i)), str(i)))[:args.n]
    if not chosen:
        sys.exit("no image fits; pass --ids to choose images yourself")

    infos = gt.loadImgs(chosen)
    heights = [CELL_WIDTH * im["height"] / im["width"] for im in infos]
    fig = plt.figure(figsize=(CELL_WIDTH * len(args.runs) + 0.2, sum(heights) + 0.3 * len(infos) + 0.75),
                     facecolor=SURFACE)
    grid = fig.add_gridspec(len(infos), len(args.runs), height_ratios=heights, wspace=0.04, hspace=0.0)
    for row, info in enumerate(infos):
        original = np.array(Image.open(Path(args.images) / info["file_name"]).convert("RGB"))
        t = truth(info["id"])
        for col, config in enumerate(configs):
            ax = fig.add_subplot(grid[row, col])
            shown = original
            if config.get("corruption"):
                shown = corrupt(original, config["corruption"], config["severity"], info["id"])
            ax.imshow(shown)
            confident, missed = found_and_missed(t, dets[col][info["id"]], args.score)
            for m in missed:
                draw_box(ax, m["bbox"], MISSED, dashed=True)
            for d in confident:
                draw_box(ax, d[:4], FOUND)
                inside = d[1] < 0.06 * info["height"]  # no room above the box: write the label inside it
                ax.text(d[0], d[1] + (2 if inside else -2), COMMON_CLASSES[int(d[5]) - 1], fontsize=5.5,
                        color="white", ha="left", va="top" if inside else "bottom", clip_on=True,
                        bbox={"facecolor": INK, "alpha": 0.78, "edgecolor": "none", "pad": 1.2})
            ax.set_xlim(0, info["width"])
            ax.set_ylim(info["height"], 0)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_xlabel(f"found {len(t) - len(missed)} of {len(t)} labelled objects", fontsize=7.5,
                          color=INK_SOFT, labelpad=3)
            if row == 0:
                ax.set_title(args.titles[col] if args.titles else title_for(config), fontsize=9, color=INK, pad=6)

    handles = [Line2D([], [], color=FOUND, linewidth=1.8, label=f"detection (confidence ≥ {args.score:g})"),
               Line2D([], [], color=MISSED, linewidth=1.8, linestyle=(0, (3.5, 2)), label="labelled object the detector missed")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8, labelcolor=INK,
               handlelength=3.2, bbox_to_anchor=(0.5, 0.0))
    top = 1 - 0.33 / fig.get_figheight()
    bottom = 0.62 / fig.get_figheight()
    fig.subplots_adjust(left=0.01, right=0.99, top=top, bottom=bottom, hspace=0.3 / (sum(heights) / len(heights)))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220, facecolor=SURFACE)
    print(f"wrote {args.out}: images {chosen}")


if __name__ == "__main__":
    main()
