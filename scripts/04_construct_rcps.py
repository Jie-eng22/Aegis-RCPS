from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse
import pandas as pd
from rcps.io import section_paths
from rcps.score import FEATURES, score_table

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    paths = section_paths(parser.parse_args().config, "score_construction")
    output = paths["output_table"]
    frame = pd.read_csv(paths["input_table"], usecols=FEATURES)
    output.parent.mkdir(parents=True, exist_ok=True)
    score_table(frame).to_csv(output, index=False, mode="x")
