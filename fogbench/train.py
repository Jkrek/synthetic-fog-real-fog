"""Fine-tune the pretrained YOLOv8s. Rerun the same command to resume after a disconnect.

    python -m fogbench.train --data data/yolo/clean.yaml  --name clean
    python -m fogbench.train --data data/yolo/fogmix.yaml --name fogmix

The two runs differ only in their training images, so any gap between them is the effect of fog augmentation.

The settings are deliberately gentle (AdamW, learning rate 1e-4, no bias warm-up spike, pretrained 80-class head
kept). Ultralytics' defaults start every bias at a learning rate of 0.1, which took the pretrained detector from
45.8 AP to 16.9 AP on our classes in six epochs.

Validation during training is off: the weights are scored afterwards by fogbench.evaluate, and the final-epoch
weights are used for both runs, so no checkpoint is picked by looking at the test images.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

RESTART = 75           # exit code: "progress is saved, start me again"
# PyTorch on Apple GPUs leaks memory over long runs; a fresh process gives it back.
MEMORY_LIMIT_GB = float(os.environ.get("FOGBENCH_MEMORY_LIMIT_GB", 16))


class MemoryRestart(Exception):
    pass


def default_device():
    if torch.cuda.is_available():
        return "0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def footprint_gb():
    """This process's memory as macOS counts it (GPU and compressed memory included). 0 on other systems."""
    if sys.platform != "darwin":
        return 0.0
    try:
        out = subprocess.run(["top", "-l", "1", "-pid", str(os.getpid()), "-stats", "mem"],
                             capture_output=True, text=True, timeout=30).stdout.split()
        value = out[-1].rstrip("+-")
        return float(value[:-1]) * {"K": 1e-6, "M": 1e-3, "G": 1.0}[value[-1]]
    except Exception:
        return 0.0


def restart_if_bloated(trainer):
    """Runs right after each epoch's checkpoint is written."""
    used = footprint_gb()
    print(f"epoch {trainer.epoch + 1}/{trainer.epochs} saved, memory {used:.1f} GB", flush=True)
    if trainer.epoch + 1 < trainer.epochs and used > MEMORY_LIMIT_GB:
        raise MemoryRestart


def train(args):
    run_dir = Path(args.project).resolve() / args.name
    last = run_dir / "weights" / "last.pt"
    model = YOLO(last if last.exists() else args.base)
    model.add_callback("on_model_save", restart_if_bloated)
    try:
        if last.exists():
            model.train(resume=True, device=args.device)
        else:
            model.train(data=str(Path(args.data).resolve()), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
                        device=args.device, project=str(run_dir.parent), name=args.name, exist_ok=True, seed=0,
                        optimizer="AdamW", lr0=args.lr, warmup_epochs=1, warmup_bias_lr=0.0,
                        close_mosaic=max(1, args.epochs // 5), val=False, plots=False)
    except MemoryRestart:
        print(f"memory passed {MEMORY_LIMIT_GB:g} GB, restarting from the saved checkpoint", flush=True)
        sys.exit(RESTART)
    except AssertionError as e:  # ultralytics raises this once every epoch has run
        if "nothing to resume" not in str(e):
            raise
        print(f"{args.name} already finished training")

    print(f"\ntrained weights: {last}\nevaluate them with:\n"
          f"  python tools/sweep.py --images data/coco_mini/images --ann data/coco_mini/annotations.json "
          f"--models yolov8s --weights {last} --tag yolov8s_{args.name}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="dataset YAML from tools/make_yolo_dataset.py")
    p.add_argument("--name", required=True, help="run name; weights land in runs/train/<name>/weights/")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--base", default="yolov8s.pt", help="starting checkpoint")
    p.add_argument("--project", default="runs/train")
    p.add_argument("--device", default=default_device())
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.child:
        return train(args)
    while True:  # each attempt is its own process, so a restart really does release the memory
        code = subprocess.run([sys.executable, "-m", "fogbench.train", *sys.argv[1:], "--child"]).returncode
        if code != RESTART:
            sys.exit(code)


if __name__ == "__main__":
    main()
