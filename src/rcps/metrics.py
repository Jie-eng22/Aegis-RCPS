import argparse
import json
import numpy as np
from scipy import ndimage
from .morphology import load_mask, morphology, require, REGIONS

def binary_metrics(pred, gt, spacing):
    pred, gt = np.asarray(pred, bool), np.asarray(gt, bool)
    require(pred.shape == gt.shape and pred.ndim == 3, 'Metric mask dimensions differ')
    require(len(spacing) == 3 and np.isfinite(spacing).all() and min(spacing) > 0, 'Invalid metric spacing')
    p, g = int(pred.sum()), int(gt.sum())
    tp = int(np.count_nonzero(pred & gt))
    result = {'pred_voxels': p, 'gt_voxels': g, 'dice': 2*tp/(p+g) if p+g else None,
              'hd95_mm': None, 'status': 'ok'}
    if not p or not g:
        result['status'] = 'both_empty' if not p and not g else ('prediction_empty' if not p else 'gt_empty')
        return result
    structure = np.ones((3, 3, 3), bool)
    ps = pred ^ ndimage.binary_erosion(pred, structure=structure, border_value=0)
    gs = gt ^ ndimage.binary_erosion(gt, structure=structure, border_value=0)
    distance = ndimage.distance_transform_edt(~gs, sampling=spacing)
    forward = distance[ps]
    del distance
    distance = ndimage.distance_transform_edt(~ps, sampling=spacing)
    backward = distance[gs]
    result['hd95_mm'] = float(np.percentile(np.concatenate((forward, backward)), 95))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prediction")
    parser.add_argument("--reference")
    args = parser.parse_args()
    img, pred, spacing = load_mask(args.prediction)
    if args.reference:
        ref_img, ref, _ = load_mask(args.reference)
        require(pred.shape == ref.shape and np.allclose(img.affine, ref_img.affine, atol=1e-4, rtol=0), "Grid mismatch")
        result = {name: binary_metrics(np.isin(pred, ids), np.isin(ref, ids), spacing)
                  for name, ids in REGIONS.items()}
    else:
        result = morphology(pred, spacing)
    print(json.dumps(result, indent=2, allow_nan=False))
