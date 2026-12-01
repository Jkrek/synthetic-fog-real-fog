"""On-the-fly image corruption, so evaluation never waits on a pre-built corrupted dataset."""
import zlib

import numpy as np


def corrupt(image, name, severity, image_id):
    """Apply one Robust Detection Benchmark corruption. Deterministic per image id."""
    from imagecorruptions import corrupt as _corrupt  # imported late: only needed with --corruption

    np.random.seed(zlib.crc32(f"{image_id}:{name}:{severity}".encode()))
    return np.ascontiguousarray(_corrupt(image, corruption_name=name, severity=severity), dtype=np.uint8)
