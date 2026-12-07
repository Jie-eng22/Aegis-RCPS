import argparse
import subprocess

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=int)
    args = parser.parse_args()
    subprocess.run(["nnUNetv2_plan_and_preprocess", "-d", str(args.dataset), "--verify_dataset_integrity"], check=True)
