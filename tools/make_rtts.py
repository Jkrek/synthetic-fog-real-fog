"""Download RTTS, the real-fog detection set from the RESIDE benchmark (Li et al., IEEE TIP 2019).

4,322 photographs of real haze and fog, labelled with exactly our five classes. Fetched from the
fuhao7i/RTTS mirror on Hugging Face, which ships COCO-format annotations in two parts:
`test` (433 images) and `trainval` (3,889 images). That partition is the mirror's, not RESIDE's;
published results use all 4,322 images.

    python tools/make_rtts.py --out data/rtts                 # the 433-image part, a few minutes to evaluate
    python tools/make_rtts.py --out data/rtts_all --split all # all 4,322 images, about 1 GB
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogbench.download import fetch, fetch_missing  # noqa: E402

BASE = "https://huggingface.co/datasets/fuhao7i/RTTS/resolve/main"
PARTS = {"test": ["test"], "trainval": ["trainval"], "all": ["test", "trainval"]}

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--out", required=True)
p.add_argument("--split", choices=PARTS, default="test")
args = p.parse_args()

out = Path(args.out)
(out / "images").mkdir(parents=True, exist_ok=True)

images, annotations, categories = [], [], None
for part in PARTS[args.split]:
    source = out / f"instances_{part}2017.json"
    if not source.exists():
        fetch(f"{BASE}/coco/{source.name}", source)
    raw = json.loads(source.read_text())
    categories = raw["categories"]
    offset = len(images)  # both parts number their images from 1
    images += [{**im, "id": im["id"] + offset} for im in raw["images"]]
    annotations += [{"id": len(annotations) + i, "image_id": a["image_id"] + offset, "category_id": a["category_id"],
                     "bbox": a["bbox"], "area": a["area"], "iscrowd": a["iscrowd"]}
                    for i, a in enumerate(raw["annotations"], 1)]

fetch_missing([(f"{BASE}/VOCdevkit/VOC2007/JPEGImages/{im['file_name']}", out / "images" / im["file_name"])
               for im in images])
(out / "annotations.json").write_text(json.dumps({"images": images, "annotations": annotations, "categories": categories}))
print(f"wrote {len(images)} images and {len(annotations)} boxes to {out}")
