#!/usr/bin/env python3
"""Synthetic expression-level positive controls for the existing run-level rule.

This is a small local software/decision diagnostic, not biological evidence.
The positive predictor receives known latent target signal from the generator;
it is explicitly an oracle, not a trained deployable model. Each synthetic study
generates fresh expression directions and each run fresh continuous noise.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from bioagentvc.iclr_reliability import analytic_power, strict_json, verdict
from bioagentvc.metrics import _corrcoef


def orthogonal_directions(rng, n_targets, n_genes):
    """Centred unit directions: shared effect, target-specific signal, noise."""
    if n_targets < 1 or n_genes < 4:
        raise ValueError("at least one target and four genes required")
    shared = rng.normal(size=n_genes)
    shared -= shared.mean()
    shared /= np.linalg.norm(shared)
    target = rng.normal(size=(n_targets, n_genes))
    target -= target.mean(axis=1, keepdims=True)
    target -= np.sum(target * shared, axis=1)[:, None] * shared
    target /= np.linalg.norm(target, axis=1, keepdims=True)
    return shared, target


def expression_excess(shared, target, noise, amplitude, sigma):
    """Actual expression vectors enter the same correlation helper as the paper."""
    truth = shared[None, :] + target
    prediction = shared[None, :] + amplitude * target + sigma * noise
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("nonfinite synthetic expression; no result may be reported")
    return float(np.mean([_corrcoef(y, p) - _corrcoef(y, shared)
                          for y, p in zip(truth, prediction)]))


def exact_interval(k, n):
    return [0.0 if k == 0 else float(beta.ppf(.025, k, n-k+1)),
            1.0 if k == n else float(beta.ppf(.975, k+1, n-k))]


def run(config):
    c = config["positive_control"]
    rng = np.random.default_rng(c["seed"])
    runs, amplitudes = c["runs"], c["signal_amplitudes"]
    if c["studies"] < 1 or not runs or min(runs) < 1:
        raise ValueError("positive study and run counts required")
    if not all(np.isfinite(a) and a >= 0 for a in amplitudes):
        raise ValueError("signal amplitudes must be finite and nonnegative")
    records = []
    # R=10 is a prefix of the R=30 stream, for paired design comparison only.
    for study in range(c["studies"]):
        shared, target = orthogonal_directions(rng, c["targets"], c["genes"])
        values = {str(a): [] for a in amplitudes}
        for _ in range(max(runs)):
            noise = rng.normal(size=target.shape)
            noise -= noise.mean(axis=1, keepdims=True)
            noise -= np.sum(noise * shared, axis=1)[:, None] * shared
            noise -= np.sum(noise * target, axis=1, keepdims=True) * target
            noise /= np.linalg.norm(noise, axis=1, keepdims=True)
            sigma = float(rng.lognormal(c["noise_log_mean"], c["noise_log_sd"]))
            for a in amplitudes:
                values[str(a)].append(expression_excess(shared, target, noise, a, sigma))
        for a in amplitudes:
            for n in runs:
                excess = values[str(a)][:n]
                k = int(np.sum(np.asarray(excess) > c["delta"]))
                records.append({"study": study, "amplitude": a, "R": n,
                                "run_excess": excess,
                                **verdict(k, n, c["rho"], c["alpha"])})
    rows = []
    for a in amplitudes:
        for n in runs:
            subset = [r for r in records if r["amplitude"] == a and r["R"] == n]
            counts = {label: sum(r["verdict"] == label for r in subset)
                      for label in ("supported", "refuted", "inconclusive")}
            rows.append({"amplitude": a, "R": n, "n_synthetic_studies": len(subset),
                         "decision_counts": counts,
                         "decision_frequencies": {k: v / len(subset) for k, v in counts.items()},
                         "mc_intervals95": {k: exact_interval(v, len(subset)) for k, v in counts.items()},
                         "mean_excess": float(np.mean([r["run_excess"] for r in subset]))})
    return {"schema_version": 1, "status": "completed_synthetic_diagnostic", "design": c,
            "rows": rows, "per_study": records,
            "analytic_reference": [analytic_power(n, c["rho"], c["delta"],
                                                 [.0, .5, .75, .9, .95, 1.], c["alpha"])
                                   for n in runs],
            "interpretation": "Positive signal is supplied by the known synthetic generator. Frequencies are conditional on this DGP and are not biological error rates or performance of a learned predictor. Analytic reference is separate from the expression simulation. Intervals quantify Monte Carlo variation across synthetic studies."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(f"refusing to overwrite {a.out}")
    with np.errstate(all="raise"):
        result = run(strict_json(a.config))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "rows": result["rows"]}, indent=2))


if __name__ == "__main__":
    main()
