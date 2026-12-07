"""Bootstrap and sign-flip tests for paired WT Dice differences."""
import argparse
import json
import numpy as np
import pandas as pd

def require(ok, message):
    if not ok:
        raise ValueError(message)

def paired_bootstrap(differences, resamples=10000, seed=20261117):
    values = np.asarray(differences, float)
    if not len(values): return {'n_pairs': 0, 'mean_difference': None, 'ci95_low': None, 'ci95_high': None}
    require(np.isfinite(values).all(), 'Paired differences must be finite')
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, resamples, 1000):
        index = rng.integers(0, len(values), size=(min(1000, resamples-start), len(values)))
        means.append(values[index].mean(axis=1))
    limits = np.percentile(np.concatenate(means), [2.5, 97.5])
    return {'n_pairs': len(values), 'mean_difference': float(values.mean()),
            'ci95_low': float(limits[0]), 'ci95_high': float(limits[1])}


def sign_flip(differences, resamples=100000, seed=20261117):
    values = np.asarray(differences, float)
    require(len(values) > 0 and np.isfinite(values).all(), 'Finite paired differences required')
    observed = abs(float(values.mean()))
    rng = np.random.default_rng(seed)
    extreme = 0
    for start in range(0, resamples, 1000):
        signs = rng.integers(0, 2, size=(min(1000, resamples-start), len(values)), dtype=np.int8) * 2 - 1
        randomized = np.abs((signs * values).mean(axis=1))
        extreme += int(np.count_nonzero(randomized >= observed - 1e-12))
    return {'p_two_sided': (extreme + 1) / (resamples + 1), 'randomization_resamples': resamples,
            'randomization_seed': seed, 'extreme_resamples': extreme,
            'assumption': 'paired sign-exchangeability under the null; patients are sampling units'}



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    args = parser.parse_args()
    df = pd.read_csv(args.input, usecols=["weighted", "uniform"])
    if not df.ge(0).all().all() or not df.le(1).all().all():
        raise ValueError("Each row must have two paired Dice values in [0,1]")
    delta = (df.weighted - df.uniform).to_numpy()
    print(json.dumps({**paired_bootstrap(delta), **sign_flip(delta)}, indent=2))
