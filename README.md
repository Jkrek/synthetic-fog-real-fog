# Synthetic Fog, Real Fog

Does a detector's robustness measured on synthetic fog carry over to real fog?

[View the poster](poster/poster.png) · [Compare predictions](figures/rtts_finetune.png) · [Inspect the scores](runs/summary_fog.csv)

Final project for Deep Learning (CS 5173/6073), University of Cincinnati.
The full write-up is in [report/report.pdf](report/report.pdf) and the poster is [poster/poster.pdf](poster/poster.pdf).

![Detector AP across clean images, synthetic fog and RTTS](demo.gif)

## What we found

- **The ranking transfers.** Four pretrained detectors rank in the same order on clean images, synthetic fog and real fog.
- **The robustness gap does not.** Under synthetic fog the YOLO models keep 88 to 92% of their clean score and the two older detectors about 82%. On real fog all four keep 65 to 67%.
- **Training on synthetic fog still helps on real fog.** YOLOv8s fine-tuned with half its training images fogged scores 1.6 AP higher on real fog than the same model fine-tuned without fog (95% interval 0.5 to 2.8), at a cost of 0.5 AP on clean images.

AP (0 to 100) on five shared classes: person, bicycle, car, motorcycle, bus.

| Detector | Clean | Synthetic fog, mean of 5 severities (mPC) | Kept under synthetic fog (rPC) | Real fog (RTTS) | Real fog ÷ clean |
|---|---|---|---|---|---|
| YOLO11s | 47.1 | 43.5 | 92.4% | 30.8 | 65.5% |
| YOLOv8s | 45.8 | 40.2 | 87.7% | 29.6 | 64.7% |
| Faster R-CNN | 41.0 | 33.5 | 81.7% | 27.2 | 66.2% |
| RetinaNet | 39.9 | 32.5 | 81.5% | 26.6 | 66.7% |

| YOLOv8s | Clean | Synthetic fog (mPC) | Heaviest synthetic fog | Real fog (RTTS) |
|---|---|---|---|---|
| Pretrained | 45.8 | 40.2 | 38.2 | 29.6 |
| Fine-tuned on clean images (control) | 40.8 | 37.7 | 35.6 | 30.9 |
| Fine-tuned with half the images fogged | 40.3 | 39.5 | 39.1 | 32.6 |

![AP against synthetic fog severity](figures/fog_severity.png)

![Real-fog examples for the three YOLOv8s models](figures/rtts_finetune.png)

Limits: four detectors, one corruption type, 500 clean and 433 real-fog images, and one training run per model.
RTTS and COCO are different photographs, so "real fog ÷ clean" only supports comparing detectors with each other.

## Experiment design

```mermaid
flowchart TD
  A[COCO images] --> B[Clean baseline]
  A --> C[Five fog severities]
  D[RTTS photographs] --> E[Real fog]
  B --> F[Four detectors]
  C --> F
  E --> F
  F --> G[AP on five shared classes]
  G --> H[Compare rankings and score retention]
```

The comparison answers two different questions. If you need to shortlist detectors, check the ranking. If you need to estimate the performance loss in deployment, measure it on real images from the target setting. The synthetic test overstates how much performance survives on RTTS.

A useful follow-up is to repeat fine-tuning across seeds and collect paired clear and foggy views of the same scenes. That would help separate training variance from changes in scenery.

## What is in this repository

| Path | Contents |
|---|---|
| `fogbench/` | The evaluation and training package |
| `tools/` | Scripts that build the datasets, run the sweeps and draw the figures and the poster |
| `runs/summary_fog.csv` | Clean and synthetic-fog scores for all six models |
| `runs/summary_real_fog.csv` | Real-fog scores for all six models (`yolov8s_clean` is the control, `yolov8s_fogmix` the fog-trained model) |
| `runs/bootstrap_rtts.txt` | Confidence intervals on the real-fog scores |
| `runs/<model>_<condition>/` | Per-run detections, settings and scores |
| `runs/train/fogmix/weights/last.pt` | **The trained model**: YOLOv8s fine-tuned with fog |
| `runs/train/clean/weights/last.pt` | The control: YOLOv8s fine-tuned without fog |
| `runs/train/*/args.yaml` | Exact training settings |
| `figures/` | Charts and example images |
| `report/` | Final report (LaTeX source and PDF) |
| `poster/` | Poster (PDF, PNG and the page they are made from) |

The images themselves (`data/`) are not stored here; the scripts below download them.

## Reproducing the results

Python 3.10 with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

Build the clean test set (500 COCO val2017 images) and the real-fog test set (RTTS):

```bash
python tools/make_coco_subset.py --n 500 --out data/coco_mini
python tools/make_rtts.py --out data/rtts
```

Score the four pretrained detectors on clean images and fog severities 1 to 5. Finished runs are skipped, and the
table is saved to `runs/summary_fog.csv`:

```bash
python tools/sweep.py --images data/coco_mini/images --ann data/coco_mini/annotations.json
```

Score one detector on real fog (repeat for `yolo11s`, `fasterrcnn`, `retinanet`):

```bash
python -m fogbench.evaluate --model yolov8s --images data/rtts/images --ann data/rtts/annotations.json --out runs/rtts/yolov8s
```

Fine-tune both YOLOv8s models and score them on clean images, synthetic fog and real fog:

```bash
bash run_finetune.sh
```

Confidence intervals, charts and example images:

```bash
python tools/bootstrap.py --ann data/rtts/annotations.json --out runs/bootstrap_rtts.csv --n 300 --runs runs/rtts/yolov8s_clean runs/rtts/yolov8s_fogmix runs/rtts/yolov8s runs/rtts/yolo11s runs/rtts/fasterrcnn runs/rtts/retinanet
python tools/make_report_figures.py
python tools/draw_examples.py --images data/rtts/images --runs runs/rtts/yolov8s runs/rtts/yolov8s_clean runs/rtts/yolov8s_fogmix --n 2 --out figures/rtts_finetune.png
```

The poster, built from the same result files (needs Google Chrome to make the PNG and PDF):

```bash
python tools/make_poster.py
```

## How the evaluation works

- **One code path.** Every detector and dataset goes through `fogbench.evaluate`, so scores are comparable.
- **Five shared classes.** Dataset categories are matched by name (`pedestrian` and `rider` count as person,
  `motorbike` and `motor` as motorcycle, `bike` as bicycle). Everything else is ignored.
- **Fog on the fly.** `--corruption fog --severity 3` applies the Robust Detection Benchmark fog at evaluation
  time, seeded per image, so every detector sees the same fogged pixels.
- **Resumable.** Each run writes `detections.jsonl`, `config.json` and `metrics.json` to its own `--out` folder.
  Rerun an interrupted command and it continues. The tool refuses to mix settings in one folder.
- **Keep `--batch-size` the same** across runs you compare; torchvision pads batches, which shifts boxes slightly.

A dataset is a folder of images plus one COCO-format JSON:

- `images`: `id`, `file_name` (relative to the image folder), `width`, `height`
- `annotations`: `image_id`, `category_id`, `bbox` as `[x, y, width, height]` in pixels; optional `iscrowd`
- `categories`: `id`, `name`

`python tools/validate_dataset.py --images DIR --ann FILE` checks a dataset against this format.

RTTS is the real-haze detection set from the RESIDE benchmark (Li et al., IEEE TIP 2019). The default is a
433-image part taken from a public mirror; `--split all` fetches all 4,322 images (about 1 GB).

## Fine-tuning

Two YOLOv8s runs on the same 2,400 images for the same number of steps. The only difference is that `fogmix` sees a
fogged copy of a random half of them, so the gap between the two is the effect of fog augmentation.

```bash
python tools/make_coco_subset.py --n 2400 --out data/coco_train --seed 1 --exclude data/coco_mini/annotations.json --ann-json data/coco_mini/instances_val2017.json
python tools/make_yolo_dataset.py --train data/coco_train --val data/coco_mini --out data/yolo
python -m fogbench.train --data data/yolo/fogmix.yaml --name fogmix
python -m fogbench.train --data data/yolo/clean.yaml --name clean
```

Settings: 10 epochs, batch 16, 640-pixel images, AdamW at learning rate 1e-4, pretrained 80-class head kept.
Rerun a training command to resume it. To score the result:

```bash
python tools/sweep.py --images data/coco_mini/images --ann data/coco_mini/annotations.json --models yolov8s --weights runs/train/fogmix/weights/last.pt --tag yolov8s_fogmix
```

Weights from `fogbench.train` need no extra flag. Add `--label-space common` only for a model trained on just the
five shared classes (torchvision: labels 1 to 5 with 0 as background; YOLO: 0 to 4).

`runs/train/attempt1_default_settings/` records a first attempt with the library's default settings, which reduced
the detector from 45.8 to 16.9 AP and was abandoned.

## Tests

```bash
python -m pytest tests
```

Checks the scoring, class matching, resume and dataset validator without downloading anything.
