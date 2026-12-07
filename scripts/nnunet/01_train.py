import argparse
import subprocess

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("fold", type=int, choices=range(5))
    parser.add_argument("strategy", choices=["Baseline","FLAIR","Uniform","Weighted"])
    args = parser.parse_args()
    subprocess.run(["nnUNetv2_train", args.dataset, "3d_fullres", str(args.fold), "-tr",
                    "nnUNetTrainer_AegisRevV1_" + args.strategy], check=True)
