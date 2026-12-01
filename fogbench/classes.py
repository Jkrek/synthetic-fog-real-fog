"""The shared class set. Every number the team reports goes through these mappings."""

# The five classes RTTS and VOC_Foggy annotate; the largest set all our datasets share.
COMMON_CLASSES = ["person", "bicycle", "car", "motorcycle", "bus"]
COMMON_ID = {name: i + 1 for i, name in enumerate(COMMON_CLASSES)}  # 1-based, COCO style

# Dataset-side category names that count as one of the common classes.
# COCO-pretrained detectors label riders as "person", so ground truth must too.
ALIASES = {
    "pedestrian": "person",
    "rider": "person",
    "bike": "bicycle",
    "motorbike": "motorcycle",
    "motor": "motorcycle",
}

# Output label -> common id for COCO-pretrained detectors.
COCO91_TO_COMMON = {1: 1, 2: 2, 3: 3, 4: 4, 6: 5}  # torchvision (91-slot COCO ids)
COCO80_TO_COMMON = {0: 1, 1: 2, 2: 3, 3: 4, 5: 5}  # ultralytics (80 contiguous ids)


def to_common_id(category_name):
    """Common id for a dataset category name, or None if the class is outside the shared set."""
    name = category_name.strip().lower()
    return COMMON_ID.get(ALIASES.get(name, name))
