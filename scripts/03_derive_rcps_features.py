from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse
import pandas as pd
from rcps.features import FEATURES, standardized_terms

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()
    data = pd.read_csv(args.input, usecols=FEATURES)
    data["z_volume"], data["z_occupancy"], data["z_interaction"] = standardized_terms(*(data[k] for k in FEATURES))
    data.to_csv(args.output, index=False, mode="x")
