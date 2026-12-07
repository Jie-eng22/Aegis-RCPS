"""Segment one registered examination using five final nnU-Net checkpoints."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--channels", nargs=4, required=True, metavar=("T1", "T1ce", "T2", "FLAIR"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    missing = [i for i, value in enumerate(args.channels) if value == "-"]
    if len(missing) > 1:
        parser.error("Supply four channels, or mark one missing sequence with -")
    if args.output.exists() or not args.output.name.endswith(".nii.gz"):
        parser.error("Provide a new output filename ending in .nii.gz")
    images = [nib.load(v) for v in args.channels if v != "-"]
    ref = images[0]
    if len(ref.shape) != 3 or any(img.shape != ref.shape or not np.allclose(img.affine, ref.affine, atol=1e-4, rtol=0) for img in images):
        parser.error("Inputs must share the same registered 3-D voxel grid")
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                                device=torch.device("cuda"), perform_everything_on_device=True)
    predictor.initialize_from_trained_model_folder(args.model, use_folds=(0, 1, 2, 3, 4),
                                                  checkpoint_name="checkpoint_final.pth")
    with TemporaryDirectory() as folder:
        channels = list(args.channels)
        if missing:
            zero = Path(folder) / "missing.nii.gz"
            nib.save(nib.Nifti1Image(np.zeros(ref.shape, dtype=np.float32), ref.affine), zero)
            channels[missing[0]] = str(zero)
        pre = predictor.configuration_manager.preprocessor_class(verbose=False)
        data, _, props = pre.run_case(channels, None, predictor.plans_manager,
                                      predictor.configuration_manager, predictor.dataset_json)
        if data.shape[0] != 4 or not np.isfinite(data).all() or any(np.count_nonzero(data[i]) for i in missing):
            raise ValueError("Invalid preprocessed channels")
        data = np.ascontiguousarray(data, dtype=np.float32)
        logits = predictor.predict_logits_from_preprocessed_data(torch.from_numpy(data))
        from nnunetv2.inference.export_prediction import export_prediction_from_logits
        args.output.parent.mkdir(parents=True, exist_ok=True)
        export_prediction_from_logits(logits.cpu(), props, predictor.configuration_manager,
                                      predictor.plans_manager, predictor.dataset_json, str(args.output)[:-7], False)


if __name__ == "__main__":
    main()
