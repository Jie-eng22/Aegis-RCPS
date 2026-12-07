"""Calculate whole-tumor morphology on the native label grid, or compare two masks."""

import nibabel as nib
import numpy as np

REGIONS = {"NCR_NET": (1,), "ED": (2,), "ET": (3,), "TC": (1, 3), "WT": (1, 2, 3)}


def require(test, message):
    if not test:
        raise ValueError(message)


def load_mask(path):
    img = nib.load(path)
    labels = np.asanyarray(img.dataobj)
    require(labels.ndim == 3 and np.isin(labels, [0, 1, 2, 3]).all(), "Expected 3-D labels 0 to 3")
    require(img.header.get_xyzt_units()[0] == "mm", "Specify physical spatial units as mm")
    spacing = np.asarray(img.header.get_zooms()[:3], float)
    require(np.isfinite(spacing).all() and spacing.min() > 0, "Invalid spacing")
    return img, labels, spacing


def morphology(labels, spacing):
    indices = np.nonzero(labels)
    count = len(indices[0])
    require(count > 0, "Empty whole-tumor mask: morphology undefined")
    spans = np.asarray([axis.max() - axis.min() + 1 for axis in indices])
    return {"wt_volume_ml": float(count * np.prod(spacing) / 1000),
            "box_occupancy": float(count / np.prod(spans))}


