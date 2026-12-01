"""Turn fogbench datasets into what YOLO training needs, including a half-fogged training list.

Each dataset folder must hold `images/` and `annotations.json` (what make_coco_subset.py writes).

    python tools/make_yolo_dataset.py --train data/coco_train --val data/coco_mini --out data/yolo

Writes two training configs over the SAME images and the same number of steps:
    data/yolo/clean.yaml    every training image as-is               (the control)
    data/yolo/fogmix.yaml   a random half replaced by a fogged copy  (the intervention)

Labels use the pretrained detector's own 80 COCO class numbers (only the five shared classes are labelled), so
fine-tuning keeps the pretrained classification head instead of relearning it from 2,400 images.
"""
import argparse
import json
import multiprocessing
import random
import sys
from pathlib import Path

import numpy as np
import ultralytics
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogbench.classes import COCO80_TO_COMMON, to_common_id  # noqa: E402
from fogbench.corrupt import corrupt  # noqa: E402

COMMON_TO_COCO80 = {common: coco for coco, common in COCO80_TO_COMMON.items()}


def write_labels(dataset):
    """Write one YOLO label file per image (class cx cy w h, normalised). Returns the image entries."""
    raw = json.loads((dataset / "annotations.json").read_text())
    cat = {c["id"]: to_common_id(c["name"]) for c in raw["categories"]}
    lines = {im["id"]: [] for im in raw["images"]}
    size = {im["id"]: (im["width"], im["height"]) for im in raw["images"]}
    for ann in raw["annotations"]:
        common = cat.get(ann["category_id"])
        if common is None or ann.get("iscrowd", 0):  # YOLO labels cannot express "ignore this region"
            continue
        (x, y, w, h), (iw, ih) = ann["bbox"], size[ann["image_id"]]
        x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + w, iw), min(y + h, ih)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        lines[ann["image_id"]].append(f"{COMMON_TO_COCO80[common]} {(x1 + x2) / 2 / iw:.6f} {(y1 + y2) / 2 / ih:.6f} "
                                      f"{(x2 - x1) / iw:.6f} {(y2 - y1) / ih:.6f}")
    (dataset / "labels").mkdir(exist_ok=True)
    for im in raw["images"]:
        (dataset / "labels" / Path(im["file_name"]).with_suffix(".txt").name).write_text("\n".join(lines[im["id"]]))
    return raw["images"]


def fog_one(job):
    source, target, image_id, severity = job
    if not target.exists():
        fogged = corrupt(np.array(Image.open(source).convert("RGB")), "fog", severity, image_id)
        Image.fromarray(fogged).save(target, quality=95)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", required=True, help="training dataset folder")
    p.add_argument("--val", required=True, help="validation dataset folder")
    p.add_argument("--out", required=True, help="where to write the lists and YAML configs")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    train, val, out = Path(args.train).resolve(), Path(args.val).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    for stale in [*train.rglob("*.cache"), *val.rglob("*.cache"), *out.glob("*.cache")]:
        stale.unlink()  # YOLO's label cache does not notice a change of class numbers
    train_images, val_images = write_labels(train), write_labels(val)
    overlap = {im["file_name"] for im in train_images} & {im["file_name"] for im in val_images}
    if overlap:
        sys.exit(f"{len(overlap)} images are in both the training and validation sets, e.g. {sorted(overlap)[:3]}")

    # YOLO finds labels by swapping the last /images/ in a path for /labels/, hence fog/images + fog/labels.
    rng = random.Random(args.seed)
    fogged = set(rng.sample([im["id"] for im in train_images], len(train_images) // 2))
    (train / "fog" / "images").mkdir(parents=True, exist_ok=True)
    (train / "fog" / "labels").mkdir(parents=True, exist_ok=True)
    jobs, clean_list, fogmix_list = [], [], []
    for im in train_images:
        source = train / "images" / im["file_name"]
        clean_list.append(str(source))
        if im["id"] not in fogged:
            fogmix_list.append(str(source))
            continue
        target = train / "fog" / "images" / im["file_name"]
        label = Path(im["file_name"]).with_suffix(".txt").name
        (train / "fog" / "labels" / label).write_text((train / "labels" / label).read_text())
        jobs.append((source, target, im["id"], rng.randint(1, 5)))
        fogmix_list.append(str(target))

    print(f"fogging {len(jobs)} of {len(train_images)} training images")
    with multiprocessing.Pool() as pool:
        for i, _ in enumerate(pool.imap_unordered(fog_one, jobs), 1):
            if i % 200 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", flush=True)

    (out / "clean.txt").write_text("\n".join(clean_list))
    (out / "fogmix.txt").write_text("\n".join(fogmix_list))
    (out / "val.txt").write_text("\n".join(str(val / "images" / im["file_name"]) for im in val_images))
    coco = yaml.safe_load((Path(ultralytics.__file__).parent / "cfg/datasets/coco.yaml").read_text())["names"]
    names = "\n".join(f"  {i}: {coco[i]}" for i in range(80))
    for name in ("clean", "fogmix"):
        (out / f"{name}.yaml").write_text(f"path: {out}\ntrain: {name}.txt\nval: val.txt\nnames:\n{names}\n")
    print(f"wrote {out / 'clean.yaml'} and {out / 'fogmix.yaml'} "
          f"({len(train_images)} training images each, {len(val_images)} validation)")
