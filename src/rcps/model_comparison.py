"""Compare four ridge Cox models in their common development sample."""
import argparse
import json

import numpy as np
import pandas as pd
from .score import FEATURES, calculate
from .survival_core import concordance, evaluate, fit_batch, layout


def standardize(x):
    sd = x.std(axis=0, ddof=0)
    if np.any(sd <= 0):
        raise ValueError("Constant predictors have undefined standard scores")
    return (x-x.mean(axis=0))/sd


def compare(frame):
    calculate(frame[FEATURES[0]], frame[FEATURES[1]])  # validate physical units and ranges
    t = frame.time_days.to_numpy(float)
    events = frame.event.to_numpy(float)
    if not np.isin(events, [0, 1]).all():
        raise ValueError("Expected binary event indicators")
    e = events.astype(int)
    risk = layout(t, e)
    x = standardize(frame[FEATURES].to_numpy(float))
    full = np.column_stack((x, standardize(x[:, 0]*x[:, 1])))
    results = {}
    for name, columns in (("volume", [0]), ("occupancy", [1]), ("additive", [0, 1]), ("interaction", [0, 1, 2])):
        design = full[:, columns][None, :, :]
        beta, ll, _ = fit_batch(design, t, e, np.array([0.01]))
        _, _, _, info = evaluate(beta, design[:, risk["order"]], np.array([0.]), risk, True)
        edf = np.trace(np.linalg.solve(info[0] + 0.01*np.eye(len(columns)), info[0]))
        c, pairs = concordance(t, e, design[0] @ beta[0])
        results[name] = dict(effective_df=edf, partial_AIC=-2*ll[0]+2*edf, apparent_C_index=c[0]/pairs)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    args = parser.parse_args()
    print(json.dumps(compare(pd.read_csv(args.input, usecols=FEATURES+["time_days", "event"])), indent=2))
