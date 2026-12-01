"""Detector wrappers. Each takes RGB uint8 arrays and returns boxes labelled in the common class set."""
import numpy as np
import torch

from .classes import COCO80_TO_COMMON, COCO91_TO_COMMON, COMMON_CLASSES

TORCHVISION_ARCHS = ("fasterrcnn", "retinanet")
ULTRALYTICS_WEIGHTS = {"yolov8s": "yolov8s.pt", "yolo11s": "yolo11s.pt"}
MODEL_NAMES = TORCHVISION_ARCHS + tuple(ULTRALYTICS_WEIGHTS)


def _filter(boxes, scores, labels, label_map):
    """Keep detections whose label maps into the common set; return them with common ids."""
    common = np.array([label_map.get(int(l), 0) for l in labels], dtype=np.int64)
    keep = common > 0
    return {"boxes": boxes[keep], "scores": scores[keep], "labels": common[keep]}


class TorchvisionDetector:
    def __init__(self, arch, weights=None, label_space="coco", device="cpu", score_thresh=0.001):
        from torchvision.models import detection

        builder = {"fasterrcnn": detection.fasterrcnn_resnet50_fpn,
                   "retinanet": detection.retinanet_resnet50_fpn}[arch]
        thresh = {"box_score_thresh" if arch == "fasterrcnn" else "score_thresh": score_thresh}
        if weights is None:
            self.model = builder(weights="DEFAULT", **thresh)
        else:
            num_classes = 91 if label_space == "coco" else len(COMMON_CLASSES) + 1
            self.model = builder(weights=None, weights_backbone=None, num_classes=num_classes, **thresh)
            state = torch.load(weights, map_location="cpu")
            self.model.load_state_dict(state.get("model", state))
        self.model.eval().to(device)
        self.device = device
        # A head fine-tuned on the common set already emits 1..5 (0 is background).
        self.label_map = COCO91_TO_COMMON if label_space == "coco" else {i: i for i in range(1, len(COMMON_CLASSES) + 1)}

    @torch.no_grad()
    def predict(self, images):
        tensors = [torch.from_numpy(im).permute(2, 0, 1).float().div(255).to(self.device) for im in images]
        return [_filter(o["boxes"].cpu().numpy(), o["scores"].cpu().numpy(), o["labels"].cpu().numpy(), self.label_map)
                for o in self.model(tensors)]


class UltralyticsDetector:
    def __init__(self, weights, label_space="coco", device="cpu", score_thresh=0.001, imgsz=640):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.kwargs = {"conf": score_thresh, "imgsz": imgsz, "device": device, "max_det": 100, "verbose": False}
        self.label_map = COCO80_TO_COMMON if label_space == "coco" else {i: i + 1 for i in range(len(COMMON_CLASSES))}

    def predict(self, images):
        bgr = [np.ascontiguousarray(im[..., ::-1]) for im in images]  # ultralytics expects BGR arrays
        return [_filter(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy(), self.label_map)
                for r in self.model.predict(bgr, **self.kwargs)]


def build(name, weights=None, label_space="coco", device="cpu", score_thresh=0.001, imgsz=640):
    if name in TORCHVISION_ARCHS:
        return TorchvisionDetector(name, weights, label_space, device, score_thresh)
    if name in ULTRALYTICS_WEIGHTS:
        return UltralyticsDetector(weights or ULTRALYTICS_WEIGHTS[name], label_space, device, score_thresh, imgsz)
    raise ValueError(f"unknown model '{name}'; choose from {MODEL_NAMES}")
