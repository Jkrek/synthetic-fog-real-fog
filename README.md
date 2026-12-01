# fogbench

One evaluation path for every detector and dataset in *Synthetic Fog, Real Fog*.
Everyone on the team produces numbers with the same command, so the numbers are comparable.

## What it does

- Runs Faster R-CNN, RetinaNet, YOLOv8s or YOLO11s (COCO-pretrained, or a fine-tuned checkpoint) over a dataset.
- Scores COCO box AP on five shared classes: person, bicycle, car, motorcycle, bus.
- Applies any Robust Detection Benchmark corruption on the fly (`--corruption fog --severity 3`).
- Resumes after a Colab disconnect: rerun the same command and it continues.

## Quickstart (Colab cell)

In a Mac terminal, run the same lines without the leading `!` and use `cd` instead of `%cd`.

```
!pip install -q ultralytics pycocotools imagecorruptions
%cd "/content/drive/My Drive/fogbench"
!python tools/make_coco_subset.py --n 500 --out data/coco_mini
!python -m fogbench.evaluate --model fasterrcnn --images data/coco_mini/images --ann data/coco_mini/annotations.json --out runs/fasterrcnn_clean
!python -m fogbench.evaluate --model fasterrcnn --images data/coco_mini/images --ann data/coco_mini/annotations.json --out runs/fasterrcnn_fog3 --corruption fog --severity 3
```

Each run writes `detections.jsonl`, `config.json` and `metrics.json` to its own `--out` folder.
Use a new folder for every model, dataset and corruption setting; the tool refuses to mix them.
Keep `--batch-size` the same across runs you compare.

## The dataset contract

A dataset is a folder of images plus one COCO-format JSON:

- `images`: `id`, `file_name` (relative to the image folder), `width`, `height`
- `annotations`: `image_id`, `category_id`, `bbox` as `[x, y, width, height]` in pixels; optional `iscrowd`
- `categories`: `id`, `name`

Categories are matched by name, so ids do not matter. `pedestrian` and `rider` count as person,
`motorbike` and `motor` as motorcycle, `bike` as bicycle. Any other class is ignored.

Check a dataset before evaluating on it:

```
!python tools/validate_dataset.py --images data/rtts/images --ann data/rtts/annotations.json
```

## The whole fog sweep

```
python tools/sweep.py --images data/coco_mini/images --ann data/coco_mini/annotations.json
```

Runs all four detectors on clean images and fog severities 1 to 5, skips anything already finished,
then prints the table and saves `runs/summary_fog.csv`.

## Real fog (RTTS)

```
python tools/make_rtts.py --out data/rtts
python -m fogbench.evaluate --model yolov8s --images data/rtts/images --ann data/rtts/annotations.json --out runs/rtts/yolov8s
```

RTTS is the real-haze detection set from the RESIDE benchmark (Li et al., IEEE TIP 2019), labelled with the
same five classes. The default is a 433-image part; `--split all` fetches all 4,322 images (about 1 GB),
which is what published results use.

## Example images for the report

```
python tools/draw_examples.py --images data/coco_mini/images --runs runs/yolov8s_clean runs/yolov8s_fog3 runs/yolov8s_fog5 --out figures/yolov8s_fog.png
python tools/draw_examples.py --images data/rtts/images --runs runs/rtts/yolov8s runs/rtts/fasterrcnn --out figures/rtts.png
```

Rows are images, columns are runs. Solid boxes are detections, dashed boxes are labelled objects the detector missed.
It picks the images where the runs disagree most; `--ids` chooses specific images, `--n` sets how many, and a `.pdf` name gives a vector file.

## Fine-tuning

Two YOLOv8s runs on the same 2,400 images for the same number of steps. The only difference is that
`fogmix` sees a fogged copy of a random half of them, so the gap between the two is the effect of fog augmentation.

```
python tools/make_coco_subset.py --n 2400 --out data/coco_train --seed 1 --exclude data/coco_mini/annotations.json --ann-json data/coco_mini/instances_val2017.json
python tools/make_yolo_dataset.py --train data/coco_train --val data/coco_mini --out data/yolo
python -m fogbench.train --data data/yolo/clean.yaml --name clean
python -m fogbench.train --data data/yolo/fogmix.yaml --name fogmix
```

Each training command prints the sweep command that evaluates its weights. Rerun a training command to resume it.

## Fine-tuned models

```
python -m fogbench.evaluate --model yolov8s --weights runs/train/fogmix/weights/last.pt ...
```

`fogbench.train` keeps the pretrained 80-class head, so its weights need no extra flag. Add `--label-space common`
only for a model trained on just the five shared classes in the order above
(torchvision: labels 1 to 5 with 0 as background; YOLO: 0 to 4).

## Tests

`python -m pytest tests` checks the scoring, class matching, resume and validator without downloading anything.
