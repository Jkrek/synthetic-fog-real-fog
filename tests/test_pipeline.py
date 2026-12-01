"""Pipeline tests that need no model weights and no downloads: `python -m pytest tests`."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fogbench.data import load_ground_truth, validate
from fogbench.evaluate import run

ROOT = Path(__file__).resolve().parents[1]

# Dataset-side names on purpose: aliases (pedestrian, motorbike, rider) and one class outside the set (truck).
CATEGORIES = [{"id": 10, "name": "pedestrian"}, {"id": 20, "name": "Car"}, {"id": 30, "name": "motorbike"},
              {"id": 40, "name": "truck"}, {"id": 50, "name": "rider"}]
EXPECTED_COMMON = {10: 1, 20: 3, 30: 4, 50: 1}


def _key(array):
    return hashlib.md5(array.tobytes()).hexdigest()


class Oracle:
    """Returns the ground-truth boxes (optionally shifted), looked up by image content."""

    def __init__(self, truth, shift=0.0):
        self.truth, self.shift, self.calls = truth, shift, 0

    def predict(self, images):
        self.calls += len(images)
        out = []
        for im in images:
            boxes = np.array(self.truth[_key(im)]["boxes"], dtype=float).reshape(-1, 4) + self.shift
            out.append({"boxes": boxes, "scores": np.full(len(boxes), 0.9),
                        "labels": np.array(self.truth[_key(im)]["labels"], dtype=int)})
        return out


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(0)
    (tmp_path / "images").mkdir()
    images, annotations, truth = [], [], {}
    for i in range(1, 13):
        array = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
        name = f"{i:03d}.png"
        Image.fromarray(array).save(tmp_path / "images" / name)
        images.append({"id": i, "file_name": name, "width": 160, "height": 120})
        boxes, labels = [], []
        for j, cat in enumerate([10, 20, 30, 40, 50]):
            x, y, w, h = 5 + 30 * j, 10 + 3 * (i % 5), 24, 40 + j
            annotations.append({"id": len(annotations) + 1, "image_id": i, "category_id": cat, "bbox": [x, y, w, h]})
            if cat in EXPECTED_COMMON:
                boxes.append([x, y, x + w, y + h])
                labels.append(EXPECTED_COMMON[cat])
        truth[_key(array)] = {"boxes": boxes, "labels": labels}
    ann = tmp_path / "annotations.json"
    ann.write_text(json.dumps({"images": images, "annotations": annotations, "categories": CATEGORIES}))
    return tmp_path / "images", ann, truth


def test_categories_are_matched_by_name(dataset):
    _, ann, _ = dataset
    gt = load_ground_truth(ann)
    per_class = {c: len(gt.getAnnIds(catIds=[c])) for c in range(1, 6)}
    assert per_class == {1: 24, 2: 0, 3: 12, 4: 12, 5: 0}  # pedestrian+rider -> person, truck dropped


def test_perfect_detections_score_one(dataset, tmp_path):
    images, ann, truth = dataset
    metrics = run(Oracle(truth), images, ann, tmp_path / "run")
    assert metrics["AP"] == pytest.approx(1.0)
    assert metrics["per_class_AP"]["bicycle"] is None  # no ground truth: excluded, not zero
    assert metrics["per_class_AP"]["car"] == pytest.approx(1.0)


def test_shifted_detections_score_lower(dataset, tmp_path):
    images, ann, truth = dataset
    metrics = run(Oracle(truth, shift=3.0), images, ann, tmp_path / "run")
    assert 0.0 < metrics["AP"] < 0.9
    assert metrics["AP50"] > metrics["AP75"]


def test_resume_skips_finished_images_and_survives_a_torn_write(dataset, tmp_path):
    images, ann, truth = dataset
    out = tmp_path / "run"
    first = Oracle(truth)
    run(first, images, ann, out, limit=5, batch_size=2)
    assert first.calls == 5
    with open(out / "detections.jsonl", "a") as f:
        f.write('{"image_id": 6, "dets": [[1, 2')  # a run killed mid-write
    second = Oracle(truth)
    metrics = run(second, images, ann, out, batch_size=2)
    assert second.calls == 7
    assert metrics["AP"] == pytest.approx(1.0)
    assert len((out / "detections.jsonl").read_text().splitlines()) == 12


def test_changed_settings_refuse_to_reuse_a_folder(dataset, tmp_path):
    images, ann, truth = dataset
    run(Oracle(truth), images, ann, tmp_path / "run", config={"model": "a"})
    with pytest.raises(SystemExit):
        run(Oracle(truth), images, ann, tmp_path / "run", config={"model": "b"})


def test_validator_accepts_good_and_rejects_bad(dataset, tmp_path):
    images, ann, _ = dataset
    errors, warnings, summary = validate(ann, images)
    assert errors == []
    assert summary["boxes_per_class"]["person"] == 24
    assert any("truck" in w for w in warnings)

    raw = json.loads(ann.read_text())
    raw["annotations"][0]["bbox"] = [150, 100, 60, 60]  # runs off the image
    raw["images"][1]["file_name"] = "missing.png"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(raw))
    errors, _, _ = validate(bad, images)
    assert len(errors) == 2

    cli = subprocess.run([sys.executable, str(ROOT / "tools" / "validate_dataset.py"), "--images", str(images),
                          "--ann", str(bad)], capture_output=True, text=True)
    assert cli.returncode == 1 and "FAILED" in cli.stdout
