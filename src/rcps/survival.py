"""Report continuous Cox HRs, KM medians, nominal log-rank tests and concordance."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from .score import FEATURES, PARAM, calculate
from .survival_core import concordance, evaluate, fit_batch, fixed_logrank, layout
from .survival_helpers import km_table


def hazard_ratios(x, t, e, names):
    z = np.asarray(x, float)[None, :, :]
    penalty = np.array([0.0])
    beta, _, _ = fit_batch(z, t, e, penalty)
    risk = layout(t, e)
    _, _, _, info = evaluate(beta, z[:, risk["order"]], penalty, risk, True)
    se = np.sqrt(np.diag(np.linalg.inv(info[0] * risk["events"])))
    return {name: dict(hr=np.exp(b), lower=np.exp(b-1.95996398454*s),
                       upper=np.exp(b+1.95996398454*s), p=2*norm.sf(abs(b/s)))
            for name, b, s in zip(names, beta[0], se)}


def analyze(frame):
    t = frame.time_days.to_numpy(float)
    events = frame.event.to_numpy(float)
    if not np.isfinite(frame.to_numpy(dtype=float)).all() or np.any(t <= 0) or not np.isin(events, [0, 1]).all() or not events.any():
        raise ValueError("Expected finite measurements, positive times and binary event indicators")
    e = events.astype(int)
    score = calculate(frame[FEATURES[0]], frame[FEATURES[1]])
    age = frame.age_years.to_numpy(float) / 10
    predictors = {"rcps": score / PARAM["reference_score_sd"],
                  "wt_volume_ml": frame[FEATURES[0]] / PARAM["sd_ddof0"][0],
                  "box_occupancy": frame[FEATURES[1]] / PARAM["sd_ddof0"][1]}
    c, pairs = concordance(t, e, score)
    results = {"c_index": float(c[0]/pairs) if pairs else None, "univariable": {}, "age_adjusted": {}, "groups": {}}
    results["univariable"]["age"] = hazard_ratios(age[:, None], t, e, ["age"])["age"]
    for name, pred in predictors.items():
        results["univariable"][name] = hazard_ratios(np.asarray(pred)[:, None], t, e, [name])[name]
        results["age_adjusted"][name] = hazard_ratios(np.column_stack((age, pred)), t, e, ["age", name])
    for key in ("public_cutoff", "hospital_adapted_cutoff"):
        high = score >= PARAM[key]
        stat = fixed_logrank(high, t, e)
        group = {"nominal_logrank_p": float(chi2.sf(stat, 1)) if stat is not None else None}
        for label, mask in (("low", ~high), ("high", high)):
            km = km_table(t[mask], e[mask])
            reached = km.loc[km.survival <= 0.5, "days"]
            group[label] = {"n": int(mask.sum()), "median_months": float(reached.iloc[0]/30.4375) if len(reached) else None}
        results["groups"][key] = group
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    args = parser.parse_args()
    print(json.dumps(analyze(pd.read_csv(args.input, usecols=FEATURES+["age_years", "time_days", "event"])), indent=2, allow_nan=False))
