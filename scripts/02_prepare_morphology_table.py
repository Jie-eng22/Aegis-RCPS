from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse
import pandas as pd
from rcps.morphology import load_mask, morphology

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="One output row per supplied prediction, in argument order.")
    parser.add_argument("masks", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for mask in args.masks:
        _, labels, spacing = load_mask(mask)
        rows.append(morphology(labels, spacing))
    pd.DataFrame(rows).to_csv(args.output, index=False, mode="x")
