"""Evaluate one detector on one dataset.

Resumable: detections are appended to disk after every batch, so rerunning the same
command after a Colab disconnect continues where it stopped.

    python -m fogbench.evaluate --model fasterrcnn --images data/coco_mini/images \
        --ann data/coco_mini/annotations.json --out runs/fasterrcnn_clean
"""
import argparse
import contextlib
import io
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools.cocoeval import COCOeval

from .classes import COMMON_CLASSES
from .corrupt import corrupt
from .data import load_ground_truth


def _read_done(det_path):
    """Detections already on disk, keyed by image id. Drops a half-written last line."""
    done = {}
    if not det_path.exists():
        return done
    with open(det_path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[rec["image_id"]] = rec["dets"]
    tmp = det_path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for image_id, dets in done.items():
            f.write(json.dumps({"image_id": image_id, "dets": dets}) + "\n")
    os.replace(tmp, det_path)
    return done


def _check_config(out_dir, config):
    """Refuse to resume into a folder that holds a different experiment."""
    path = out_dir / "config.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if previous != config:
            changed = sorted(k for k in set(previous) | set(config) if previous.get(k) != config.get(k))
            raise SystemExit(f"{out_dir} already holds a run with different settings ({changed}). "
                             "Use a new --out folder, or delete this one to start over.")
    path.write_text(json.dumps(config, indent=2))


def score(gt, image_ids, dets_by_image):
    """COCO box AP over the given images, on the common classes."""
    results = [{"image_id": i, "bbox": d[:4], "score": d[4], "category_id": int(d[5])}
               for i in image_ids for d in dets_by_image.get(i, [])]
    metrics = {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "per_class_AP": {n: None for n in COMMON_CLASSES}}
    if not results:
        return metrics
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(gt, gt.loadRes(results), "bbox")
        ev.params.imgIds = list(image_ids)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    metrics.update(AP=float(ev.stats[0]), AP50=float(ev.stats[1]), AP75=float(ev.stats[2]))
    precision = ev.eval["precision"]  # [iou, recall, class, area, max_dets]
    for k, cat_id in enumerate(ev.params.catIds):
        p = precision[:, :, k, 0, 2]
        p = p[p > -1]
        if p.size:  # a class with no ground truth stays None and is excluded from the mean
            metrics["per_class_AP"][COMMON_CLASSES[cat_id - 1]] = float(p.mean())
    return metrics


def run(detector, images_dir, ann_path, out_dir, corruption=None, severity=0, limit=None,
        batch_size=4, config=None):
    """Run `detector` over a dataset and write detections.jsonl and metrics.json to out_dir."""
    images_dir, out_dir = Path(images_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _check_config(out_dir, config or {})

    gt = load_ground_truth(ann_path)
    images = sorted(gt.dataset["images"], key=lambda im: str(im["id"]))
    if limit:
        images = images[:limit]

    det_path = out_dir / "detections.jsonl"
    done = _read_done(det_path)
    todo = [im for im in images if im["id"] not in done]
    if len(todo) < len(images):
        print(f"resuming: {len(images) - len(todo)} of {len(images)} images already done")

    start = time.time()
    with open(det_path, "a") as f:
        for i in range(0, len(todo), batch_size):
            batch = todo[i:i + batch_size]
            arrays = [np.array(Image.open(images_dir / im["file_name"]).convert("RGB")) for im in batch]
            if corruption:
                arrays = [corrupt(a, corruption, severity, im["id"]) for a, im in zip(arrays, batch)]
            for im, pred in zip(batch, detector.predict(arrays)):
                dets = [[round(float(x1), 2), round(float(y1), 2), round(float(x2 - x1), 2), round(float(y2 - y1), 2),
                         round(float(s), 5), int(l)]
                        for (x1, y1, x2, y2), s, l in zip(pred["boxes"], pred["scores"], pred["labels"])]
                done[im["id"]] = dets
                f.write(json.dumps({"image_id": im["id"], "dets": dets}) + "\n")
            f.flush()
            n = i + len(batch)
            if n % (batch_size * 25) == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} images, {n / (time.time() - start):.1f} img/s", flush=True)

    metrics = score(gt, [im["id"] for im in images], done)
    metrics.update(config or {}, images=len(images))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"AP {metrics['AP'] * 100:.1f}  AP50 {metrics['AP50'] * 100:.1f}  on {len(images)} images -> {out_dir / 'metrics.json'}")
    return metrics


def run_config(model, ann, weights=None, label_space="coco", corruption=None, severity=None,
               imgsz=640, score_thresh=0.001, batch_size=4):
    """The settings that identify a run; stored beside its results and checked on resume."""
    return {"model": model, "weights": weights, "label_space": label_space,
            "ann": str(Path(ann).resolve()), "corruption": corruption,
            "severity": severity if corruption else None,
            "imgsz": imgsz, "score_thresh": score_thresh,
            "batch_size": batch_size}  # torchvision pads batches, which shifts boxes slightly


def main():
    import torch

    from .models import MODEL_NAMES, build

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=MODEL_NAMES)
    p.add_argument("--images", required=True, help="folder containing the image files")
    p.add_argument("--ann", required=True, help="COCO-format annotation JSON")
    p.add_argument("--out", required=True, help="output folder for this run (one folder per run)")
    p.add_argument("--weights", help="fine-tuned checkpoint; omit for the COCO-pretrained model")
    p.add_argument("--label-space", choices=("coco", "common"), default="coco",
                   help="classes the model was trained on: 'coco', or 'common' for a head fine-tuned on the five shared classes")
    p.add_argument("--corruption", help="apply this imagecorruptions corruption before inference, e.g. fog")
    p.add_argument("--severity", type=int, default=3, choices=range(1, 6))
    p.add_argument("--limit", type=int, help="evaluate only the first N images (smoke tests)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--imgsz", type=int, default=640, help="YOLO inference size (ignored by torchvision models)")
    p.add_argument("--score-thresh", type=float, default=0.001)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    config = run_config(args.model, args.ann, args.weights, args.label_space, args.corruption,
                        args.severity, args.imgsz, args.score_thresh, args.batch_size)
    detector = build(args.model, args.weights, args.label_space, args.device, args.score_thresh, args.imgsz)
    run(detector, args.images, args.ann, args.out, args.corruption, args.severity, args.limit,
        args.batch_size, config)


if __name__ == "__main__":
    main()
