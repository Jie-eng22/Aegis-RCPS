"""Frozen V6 standardized imaging terms."""
import json
from pathlib import Path

import numpy as np

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
PARAM = json.loads((CONFIG_DIR / "parameters.json").read_text())
FEATURES = ["wt_volume_ml", "box_occupancy"]

def standardized_terms(volume_ml, occupancy):
    volume, fill = np.broadcast_arrays(np.asarray(volume_ml, float), np.asarray(occupancy, float))
    if not (np.isfinite(volume).all() and np.isfinite(fill).all()):
        raise ValueError("Measurements must be finite")
    if np.any(volume <= 0) or np.any((fill <= 0) | (fill > 1)):
        raise ValueError("Expected a nonempty tumor and occupancy in (0, 1]")
    zv = (volume - PARAM["mean"][0]) / PARAM["sd_ddof0"][0]
    zo = (fill - PARAM["mean"][1]) / PARAM["sd_ddof0"][1]
    interaction = (zv * zo - PARAM["interaction_mean"]) / PARAM["interaction_sd"]
    return zv, zo, interaction
