"""Build a small labelled test set from COCO val2017. Needs no registration and no teammate.

Downloads the official annotation archive once (241 MB, deleted after the one file we
need is extracted), then fetches only the sampled images.

    python tools/make_coco_subset.py --n 500 --out data/coco_mini

A training set that shares no image with the test set:

    python tools/make_coco_subset.py --n 2400 --out data/coco_train --seed 1 \
        --exclude data/coco_mini/annotations.json --ann-json data/coco_mini/instances_val2017.json
"""
import argparse
import json
import random
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogbench.classes import to_common_id  # noqa: E402
from fogbench.download import fetch, fetch_missing  # noqa: E402

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANN_MEMBER = "annotations/instances_val2017.json"


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--n", type=int, default=200, help="number of images to sample")
p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--ann-json", help="existing instances_val2017.json, to skip the download")
p.add_argument("--exclude", nargs="*", default=[], help="annotation files whose images must not be sampled")
args = p.parse_args()

out = Path(args.out)
(out / "images").mkdir(parents=True, exist_ok=True)

ann_json = Path(args.ann_json) if args.ann_json else out / "instances_val2017.json"
if not ann_json.exists():
    archive = out / "annotations_trainval2017.zip"
    print(f"downloading {ANN_URL} (241 MB)")
    fetch(ANN_URL, archive)
    with zipfile.ZipFile(archive) as z, open(ann_json, "wb") as f:
        f.write(z.read(ANN_MEMBER))
    archive.unlink()

coco = json.loads(ann_json.read_text())
common_cats = {c["id"] for c in coco["categories"] if to_common_id(c["name"]) is not None}
anns = [a for a in coco["annotations"] if a["category_id"] in common_cats]
taken = {im["id"] for path in args.exclude for im in json.loads(Path(path).read_text())["images"]}
candidates = sorted({a["image_id"] for a in anns} - taken)
chosen = set(random.Random(args.seed).sample(candidates, min(args.n, len(candidates))))

images = [im for im in coco["images"] if im["id"] in chosen]
fetch_missing([(im["coco_url"], out / "images" / im["file_name"]) for im in images])

subset = {"images": images,
          "annotations": [a for a in anns if a["image_id"] in chosen],
          "categories": [c for c in coco["categories"] if c["id"] in common_cats]}
(out / "annotations.json").write_text(json.dumps(subset))
print(f"wrote {len(images)} images and {len(subset['annotations'])} boxes to {out}")
