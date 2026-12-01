"""Ground-truth loading and the dataset contract check.

The contract: a folder of images plus one COCO-format JSON. Categories are matched by
NAME (see classes.py), so the ids a teammate picked do not matter.
"""
import contextlib
import io
import json
from collections import Counter
from pathlib import Path

from pycocotools.coco import COCO

from .classes import COMMON_CLASSES, COMMON_ID, to_common_id


def load_ground_truth(ann_path):
    """Load a COCO-format file as a pycocotools COCO restricted to the common classes."""
    with open(ann_path) as f:
        raw = json.load(f)
    cat_map = {c["id"]: to_common_id(c["name"]) for c in raw["categories"]}

    annotations = []
    for ann in raw.get("annotations", []):
        common = cat_map.get(ann["category_id"])
        if common is None:
            continue
        x, y, w, h = ann["bbox"]
        annotations.append({
            "id": len(annotations) + 1,
            "image_id": ann["image_id"],
            "category_id": common,
            "bbox": [x, y, w, h],
            "area": ann.get("area", w * h),
            "iscrowd": ann.get("iscrowd", 0),
        })

    coco = COCO()
    coco.dataset = {
        "images": raw["images"],
        "annotations": annotations,
        "categories": [{"id": COMMON_ID[n], "name": n} for n in COMMON_CLASSES],
    }
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
    return coco


def validate(ann_path, images_dir):
    """Check a dataset against the contract. Returns (errors, warnings, summary)."""
    errors, warnings = [], []
    try:
        with open(ann_path) as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        return [f"cannot read {ann_path}: {e}"], [], {}
    for key in ("images", "annotations", "categories"):
        if key not in raw:
            errors.append(f"missing top-level key '{key}'")
    if errors:
        return errors, warnings, {}

    images = {}
    for im in raw["images"]:
        missing = [k for k in ("id", "file_name", "width", "height") if k not in im]
        if missing:
            errors.append(f"image entry {im.get('id', '?')} lacks {missing}")
            continue
        if im["id"] in images:
            errors.append(f"duplicate image id {im['id']}")
        images[im["id"]] = im
    absent = [im["file_name"] for im in images.values()
              if not (Path(images_dir) / im["file_name"]).is_file()]
    if absent:
        errors.append(f"{len(absent)} image files not found under {images_dir}, e.g. {absent[:3]}")

    cat_names = {c["id"]: c["name"] for c in raw["categories"]}
    dropped = sorted(n for n in cat_names.values() if to_common_id(n) is None)
    if dropped:
        warnings.append(f"categories outside the common set are ignored: {dropped}")

    counts, bad_boxes, orphans = Counter(), 0, 0
    annotated = set()
    for ann in raw["annotations"]:
        im = images.get(ann.get("image_id"))
        if im is None:
            orphans += 1
            continue
        name = cat_names.get(ann.get("category_id"))
        if name is None:
            errors.append(f"annotation {ann.get('id', '?')} uses unknown category_id {ann.get('category_id')}")
            continue
        x, y, w, h = ann["bbox"]
        if w <= 0 or h <= 0 or x < -1 or y < -1 or x + w > im["width"] + 1 or y + h > im["height"] + 1:
            bad_boxes += 1
        common = to_common_id(name)
        if common is not None:
            counts[COMMON_CLASSES[common - 1]] += 1
            annotated.add(im["id"])
    if orphans:
        errors.append(f"{orphans} annotations point at image ids that do not exist")
    if bad_boxes:
        errors.append(f"{bad_boxes} boxes are empty or fall outside their image "
                      "(bbox must be [x, y, width, height] in pixels)")
    if not counts:
        errors.append("no annotations in the common classes " + str(COMMON_CLASSES))
    for name in COMMON_CLASSES:
        if counts and counts[name] == 0:
            warnings.append(f"class '{name}' has no annotations; its AP will be left out of the mean")

    summary = {"images": len(images), "images_with_common_objects": len(annotated),
               "boxes_per_class": {n: counts[n] for n in COMMON_CLASSES}}
    return errors, warnings, summary
