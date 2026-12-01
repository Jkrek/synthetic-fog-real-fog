"""Run every detector on clean images and on one corruption at severities 1-5, then print the table.

Finished runs are skipped, so rerun the same command after an interruption, or just to see the table.

    python tools/sweep.py --images data/coco_mini/images --ann data/coco_mini/annotations.json

A fine-tuned model is one more row:

    python tools/sweep.py --images ... --ann ... --models yolov8s \
        --weights runs/train/fogmix/weights/best.pt --label-space common --tag yolov8s_fogmix
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogbench.evaluate import run, run_config  # noqa: E402
from fogbench.models import MODEL_NAMES, build  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--images", required=True)
p.add_argument("--ann", required=True)
p.add_argument("--runs", default="runs", help="folder holding one sub-folder per run")
p.add_argument("--models", nargs="+", default=["yolov8s", "yolo11s", "retinanet", "fasterrcnn"], choices=MODEL_NAMES)
p.add_argument("--corruption", default="fog")
p.add_argument("--severities", nargs="*", type=int, default=[1, 2, 3, 4, 5])
p.add_argument("--weights", help="fine-tuned checkpoint (use with a single --models entry)")
p.add_argument("--label-space", choices=("coco", "common"), default="coco")
p.add_argument("--tag", help="row name for a fine-tuned model; defaults to the model name")
p.add_argument("--batch-size", type=int, default=4)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = p.parse_args()
if (args.weights or args.tag) and len(args.models) != 1:
    p.error("--weights and --tag describe one model; pass exactly one --models entry")

runs = Path(args.runs)
conditions = [(None, None)] + [(args.corruption, s) for s in args.severities]
rows = []
for model in args.models:
    tag = args.tag or model
    detector = None
    scores = []
    for corruption, severity in conditions:
        out = runs / (f"{tag}_{corruption}{severity}" if corruption else f"{tag}_clean")
        metrics_path = out / "metrics.json"
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text())
        else:
            print(f"== {out.name}", flush=True)
            detector = detector or build(model, args.weights, args.label_space, args.device)
            config = run_config(model, args.ann, args.weights, args.label_space, corruption, severity,
                                batch_size=args.batch_size)
            metrics = run(detector, args.images, args.ann, out, corruption, severity,
                          batch_size=args.batch_size, config=config)
        scores.append(metrics["AP"] * 100)
    clean, corrupted = scores[0], scores[1:]
    mpc = sum(corrupted) / len(corrupted) if corrupted else float("nan")
    rows.append([tag, clean, *corrupted, mpc, 100 * mpc / clean if clean else float("nan")])

# mPC here averages over the severities of ONE corruption, not the benchmark's fifteen.
header = ["model", "clean"] + [f"{args.corruption}{s}" for s in args.severities] + ["mPC", "rPC%"]
print("\n" + "  ".join(f"{h:>10}" for h in header))
for row in rows:
    print("  ".join([f"{row[0]:>10}"] + [f"{v:10.1f}" for v in row[1:]]))
summary = runs / f"summary_{args.corruption}.csv"
existing = {}
if summary.exists():
    with open(summary) as f:
        existing = {r[0]: r for r in list(csv.reader(f))[1:]}
existing.update({r[0]: [r[0]] + [f"{v:.2f}" for v in r[1:]] for r in rows})
with open(summary, "w", newline="") as f:
    csv.writer(f).writerows([header] + list(existing.values()))
print(f"\nAP x100 on the five shared classes. Saved to {summary}")
