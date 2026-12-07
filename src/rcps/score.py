"""Frozen imaging score and two independently documented grouping rules."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import FEATURES, PARAM, standardized_terms


def calculate(volume_ml, occupancy):
    zv, zo, interaction = standardized_terms(volume_ml, occupancy)
    b = PARAM["beta"]
    return b[0] * zv + b[1] * zo + b[2] * interaction


def classify(scores, cutoff):
    return np.where(np.asarray(scores) >= cutoff, "high", "low")


def score_table(frame):
    scores = calculate(frame[FEATURES[0]], frame[FEATURES[1]])
    return pd.DataFrame({"rcps": scores, "development_group": classify(scores, PARAM["public_cutoff"]),
                         "exploratory_institutional_group": classify(scores, PARAM["hospital_adapted_cutoff"])})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    score_table(pd.read_csv(args.input, usecols=FEATURES)).to_csv(args.output, index=False, mode="x")
