#!/usr/bin/env python3
"""Post-hoc rank sensitivity with frozen populations and comparator choices.

Real expression scoring is remote CPU work. The old Pearson scores must replay
before any rank result is emitted. No new threshold or test is introduced.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from bioagentvc.metrics import _corrcoef
from bioagentvc.iclr_reliability import strict_json

FAMILY = ("identity", "mean_shift", "pseudobulk_delta", "ridge",
          "expression_magnitude", "cell_cycle")
SEEDS = list(range(1, 11))


def delta_scores(control, truth, prediction):
    arrays = [np.asarray(x) for x in (control, truth, prediction)]
    if any(x.ndim != 2 or x.shape != arrays[0].shape or not np.isfinite(x).all()
           for x in arrays) or arrays[0].shape[0] == 0:
        raise ValueError("finite matched nonempty cell-by-gene matrices required")
    c, y, p = arrays
    # Preserve the producer's float32 reduction, then rank its exact deltas.
    yd, pd = y.mean(axis=0) - c.mean(axis=0), p.mean(axis=0) - c.mean(axis=0)
    return {"pdcorr": _corrcoef(yd, pd),
            "spearman": _corrcoef(rankdata(yd, method="average"),
                                 rankdata(pd, method="average")),
            "constant_truth": bool(np.ptp(yd) == 0),
            "constant_prediction": bool(np.ptp(pd) == 0)}


def require_replay(observed, reference, tolerance):
    if set(observed) != set(reference):
        raise ValueError("replay target population mismatch")
    error = max(abs(observed[t]["pdcorr"] - float(reference[t])) for t in reference)
    if not np.isfinite(error) or error > tolerance:
        raise ValueError(f"Pearson replay failed: max absolute error {error}")
    return error


def summarize(targets, model_scores, comparator_scores, choices):
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("nonempty unique target population required")
    if set(model_scores) != {str(s) for s in SEEDS}:
        raise ValueError("expected all ten frozen seeds")
    for name in ("original_a2", "strong_fixed", "nested_guarded"):
        if not set(targets).issubset(choices[name]) or any(
                choices[name][t] not in FAMILY for t in targets):
            raise ValueError("invalid frozen comparator choices")
    metrics = {}
    for metric in ("pdcorr", "spearman"):
        member = {b: {t: comparator_scores[b][t][metric] for t in targets} for b in FAMILY}
        authorities = {"A1": member["pseudobulk_delta"],
                       "A3": {t: max(member[b][t] for b in FAMILY) for t in targets}}
        for name, selected in (("A2", "original_a2"), ("strong_fixed", "strong_fixed"),
                               ("nested_guarded", "nested_guarded")):
            authorities[name] = {t: member[choices[selected][t]][t] for t in targets}
        metrics[metric] = {}
        for name, scores in authorities.items():
            comparator = float(np.mean(list(scores.values())))
            excess = [float(np.mean([model_scores[str(s)][t][metric] for t in targets]))
                      - comparator for s in SEEDS]
            metrics[metric][name] = {
                "comparator_macro": comparator, "run_excess": excess,
                "mean_excess": float(np.mean(excess)),
                "run_sd": float(np.std(excess, ddof=1)),
                "positive_runs_at_zero": sum(x > 0 for x in excess),
                "ties_at_zero": sum(x == 0 for x in excess), "n_runs": len(SEEDS)}
    return {"n_targets": len(targets), "targets": targets, "metrics": metrics}

