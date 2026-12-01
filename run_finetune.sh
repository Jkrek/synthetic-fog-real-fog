#!/bin/bash
# Fine-tune YOLOv8s with and without fog augmentation, then score both on synthetic and real fog.
# Safe to rerun: every step skips or resumes work that is already done.
#
#   bash run_finetune.sh            (EPOCHS=20 and PYTHON=python by default)
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python}
EPOCHS=${EPOCHS:-10}

$PYTHON tools/make_coco_subset.py --n 2400 --out data/coco_train --seed 1 \
    --exclude data/coco_mini/annotations.json --ann-json data/coco_mini/instances_val2017.json
$PYTHON tools/make_yolo_dataset.py --train data/coco_train --val data/coco_mini --out data/yolo

for name in fogmix clean; do  # fogmix first: its weights are the ones the submission needs
    $PYTHON -m fogbench.train --data data/yolo/$name.yaml --name $name --epochs "$EPOCHS"
    weights=runs/train/$name/weights/last.pt
    $PYTHON tools/sweep.py --images data/coco_mini/images --ann data/coco_mini/annotations.json \
        --models yolov8s --weights $weights --tag yolov8s_$name
    $PYTHON -m fogbench.evaluate --model yolov8s --weights $weights \
        --images data/rtts/images --ann data/rtts/annotations.json --out runs/rtts/yolov8s_$name
done
