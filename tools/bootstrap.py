"""Bootstrap confidence intervals for AP, and for AP differences between runs on the same images.

    python tools/bootstrap.py --ann data/rtts/annotations.json --out runs/bootstrap_rtts.csv \
        --runs runs/rtts/yolov8s_clean runs/rtts/yolov8s_fogmix

Each resample draws the dataset's images with replacement and rescores every run on that same draw, so the
difference between two runs is paired: image-to-image difficulty cancels and only the gap between models is left.
"""
import argparse
import contextlib
import io
import json
import multiprocessing
import os
import sys
from pathlib import Path

# One thread per worker: the pool already uses every core, and nested threading makes it several times slower.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
from pycocotools.coco import COCO  # noqa: E402
from pycocotools.cocoeval import COCOeval  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogbench.data import load_ground_truth  # noqa: E402

STATE = {}


def load_detections(run):
    """image id -> detections, keeping the 100 highest-scoring per class (all that COCO scoring uses)."""
    dets = {}
    for line in (Path(run) / "detections.jsonl").read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:  # a torn final line from an interrupted run
            continue
        kept, seen = [], {}
        for d in sorted(row["dets"], key=lambda d: -d[4]):
            seen[d[5]] = seen.get(d[5], 0) + 1
            if seen[d[5]] <= 100:
                kept.append(d)
        dets[row["image_id"]] = kept
    return dets


def setup(ann, runs):
    gt = load_ground_truth(ann)
    STATE["images"] = {im["id"]: im for im in gt.dataset["images"]}
    STATE["anns"] = {i: [] for i in STATE["images"]}
    for a in gt.dataset["annotations"]:
        STATE["anns"][a["image_id"]].append(a)
    STATE["categories"] = gt.dataset["categories"]
    STATE["runs"] = [load_detections(r) for r in runs]


def ap(draw, dets_by_image):
    """AP on a resampled dataset. A repeated image becomes a new image with a new id."""
    images, anns, results = [], [], []
    for new_id, old_id in enumerate(draw, 1):
        images.append({**STATE["images"][old_id], "id": new_id})
        for a in STATE["anns"][old_id]:
            anns.append({**a, "id": len(anns) + 1, "image_id": new_id})
        results += [{"image_id": new_id, "bbox": d[:4], "score": d[4], "category_id": int(d[5])}
                    for d in dets_by_image.get(old_id, [])]
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = {"images": images, "annotations": anns, "categories": STATE["categories"]}
        gt.createIndex()
        ev = COCOeval(gt, gt.loadRes(results), "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return 100 * float(ev.stats[0])


def one_resample(seed):
    ids = sorted(STATE["images"])
    draw = ids if seed is None else np.random.default_rng(seed).choice(ids, size=len(ids), replace=True).tolist()
    return [ap(draw, dets) for dets in STATE["runs"]]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ann", required=True)
    p.add_argument("--runs", nargs="+", required=True, help="run folders that hold detections.jsonl")
    p.add_argument("--out", required=True, help="CSV of every resample's AP, one column per run")
    p.add_argument("--n", type=int, default=500, help="number of resamples")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    names = [Path(r).name for r in args.runs]
    with multiprocessing.Pool(initializer=setup, initargs=(args.ann, args.runs)) as pool:
        full = pool.apply(one_resample, (None,))
        rows = []
        for i, row in enumerate(pool.imap(one_resample, [args.seed + k for k in range(args.n)]), 1):
            rows.append(row)
            if i % 50 == 0:
                print(f"  {i}/{args.n}", flush=True)
    rows = np.array(rows)
    Path(args.out).write_text(",".join(names) + "\n" + "\n".join(",".join(f"{v:.3f}" for v in r) for r in rows) + "\n")

    print(f"\nAP with 95% interval ({args.n} resamples of {len(rows[0])} runs):")
    for k, name in enumerate(names):
        lo, hi = np.percentile(rows[:, k], [2.5, 97.5])
        print(f"  {name:20s} {full[k]:6.2f}   [{lo:.2f}, {hi:.2f}]")
    print(f"\ndifference from {names[0]} (paired):")
    for k, name in enumerate(names[1:], 1):
        diff = rows[:, k] - rows[:, 0]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        print(f"  {name:20s} {full[k] - full[0]:+6.2f}   [{lo:+.2f}, {hi:+.2f}]   "
              f"higher in {100 * (diff > 0).mean():.1f}% of resamples")
