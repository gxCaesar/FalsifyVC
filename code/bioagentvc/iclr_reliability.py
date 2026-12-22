"""Explicit run-level inference; fixed-screen uncertainty, not biological replication.

The additional simultaneous family is post hoc. Exact tails assume iid complete
training runs conditional on the frozen data and recipe. No causal validity is implied.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np


def strict_json(path: Path) -> dict:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def constant(value):
        raise ValueError(f"nonfinite JSON value: {value}")

    return json.loads(path.read_text(), object_pairs_hook=pairs, parse_constant=constant)


def validate_seeds(seeds: Sequence[int]) -> tuple[int, ...]:
    values = tuple(seeds)
    if not values or any(type(s) is not int or s < 1 for s in values):
        raise ValueError("seeds must be a nonempty sequence of positive integers")
    if len(set(values)) != len(values):
        raise ValueError("duplicate seeds")
    return tuple(sorted(values))


def validated_scores(scores: Mapping, seeds: Sequence[int]) -> dict[int, float]:
    expected = validate_seeds(seeds)
    result = {}
    for key, value in scores.items():
        seed = int(key)
        if str(seed) != str(key) or seed in result:
            raise ValueError(f"ambiguous or duplicate seed key: {key}")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"nonfinite score for seed {seed}")
        result[seed] = value
    if set(result) != set(expected):
        raise ValueError(f"seed set mismatch: expected {expected}, got {sorted(result)}")
    return result


def binomial_tails(k: int, n: int, rho: float) -> tuple[float, float]:
    """Inclusive upper and lower tails, separately evaluated at arbitrary rho."""
    if type(k) is not int or type(n) is not int or n < 1 or not 0 <= k <= n:
        raise ValueError("requires integer 0 <= k <= n and n >= 1")
    if not math.isfinite(rho) or not 0 < rho < 1:
        raise ValueError("rho must be finite and strictly between zero and one")
    mass = [math.comb(n, j) * rho**j * (1 - rho)**(n-j) for j in range(n+1)]
    return min(1., math.fsum(mass[k:])), min(1., math.fsum(mass[:k+1]))


def verdict(k: int, n: int, rho: float = .75, alpha: float = .0125) -> dict:
    if not math.isfinite(alpha) or not 0 < alpha < .5:
        raise ValueError("alpha must be finite and between zero and one half")
    upper, lower = binomial_tails(k, n, rho)
    label = "supported" if upper <= alpha else "refuted" if lower <= alpha else "inconclusive"
    return {"K": k, "R": n, "rho": rho, "alpha": alpha, "verdict": label,
            "p_supported": upper, "p_refuted": lower}


def score_verdict(scores: Sequence[float], delta: float, rho: float, alpha: float = .0125) -> dict:
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all() or not math.isfinite(delta):
        raise ValueError("requires finite nonempty one-dimensional scores and finite delta")
    result = verdict(int((values > delta).sum()), len(values), rho, alpha)
    return {**result, "delta": delta, "ties_at_delta": int((values == delta).sum()), "W": values.tolist()}


def paired_minimum(per_environment: Mapping[str, Mapping], seeds: Sequence[int]) -> dict[int, float]:
    if not per_environment:
        raise ValueError("no environments")
    validated = [validated_scores(scores, seeds) for scores in per_environment.values()]
    return {s: min(values[s] for values in validated) for s in validate_seeds(seeds)}


def holm_adjust(pvalues: Mapping[str, float]) -> dict[str, float]:
    """All registered slots must be supplied, including internal p=1 for missing."""
    for key, value in pvalues.items():
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"invalid p-value: {key}")
    ordered = sorted(pvalues.items(), key=lambda item: (item[1], item[0]))
    out, running = {}, 0.
    for rank, (key, value) in enumerate(ordered):
        running = max(running, (len(ordered)-rank)*value)
        out[key] = min(1., running)
    return out


def complete_holm(rows: list[dict], expected_size: int = 432, alpha: float = .05) -> list[dict]:
    if len(rows) != expected_size or len({r['id'] for r in rows}) != expected_size:
        raise ValueError("simultaneous family is incomplete or contains duplicate identifiers")
    internal = {}
    for row in rows:
        if row['status'] == 'assessed':
            internal[row['id']] = float(row['p_raw'])
        elif row['status'] == 'not_assessed' and row['p_raw'] is None:
            internal[row['id']] = 1.
        else:
            raise ValueError("invalid missing-result representation")
    adjusted = holm_adjust(internal)
    return [{**r, 'p_holm': adjusted[r['id']] if r['status'] == 'assessed' else None,
             'simultaneous_reject': adjusted[r['id']] <= alpha if r['status'] == 'assessed' else None}
            for r in rows]


def probability_improvement(differences: np.ndarray, *, n_bootstrap: int = 10000, seed: int = 20260914) -> dict:
    """Mean win + half-tie probability against fixed comparators.

Rows are paired training seeds, columns fixed environments. Resample rows jointly,
never environments or cells. Unlike q, this uses delta=0 and half credit for ties.
Percentile bootstrap is descriptive and can degenerate at 0/1 for ten runs.
"""
    x = np.asarray(differences, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not x.shape[0] or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("finite runs-by-environments differences required")
    if n_bootstrap < 1:
        raise ValueError("positive bootstrap count required")
    credit = (x > 0).astype(float) + .5*(x == 0)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, x.shape[0], size=(n_bootstrap, x.shape[0]))
    replicates = credit[indices].mean(axis=(1, 2))
    return {'estimate': float(credit.mean()), 'ci95_percentile': np.quantile(replicates, [.025,.975]).tolist(),
            'n_runs': x.shape[0], 'n_fixed_environments': x.shape[1], 'n_bootstrap': n_bootstrap,
            'bootstrap_seed': seed, 'resampling_unit': 'paired training seed across fixed environments',
            'estimand': 'mean P(score > deterministic comparator) + 0.5 P(tie); delta=0',
            'implementation': 'direct deterministic-comparator estimator; not official rliable package',
            'scope': 'conditional on fixed screens and recipe; pointwise descriptive interval; may degenerate at boundaries'}


def analytic_power(n: int, rho: float, delta: float, q_values: Sequence[float], alpha: float = .0125) -> dict:
    """Exact binomial operating characteristics, not semi-synthetic biology calibration."""
    decisions = [verdict(k, n, rho, alpha) for k in range(n+1)]
    power = []
    for q in q_values:
        if not 0 <= q <= 1:
            raise ValueError("invalid true success probability")
        mass = [math.comb(n,k)*q**k*(1-q)**(n-k) for k in range(n+1)]
        rates = {label: math.fsum(mass[k] for k in range(n+1) if decisions[k]['verdict'] == label)
                 for label in ['supported','refuted','inconclusive']}
        power.append({'q_true': q, **rates})
    return {'R': n, 'rho': rho, 'delta': delta, 'alpha': alpha, 'count_table': decisions,
            'power': power, 'assumption': 'iid Bernoulli run success indicators conditional on fixed data',
            'scope': 'single pointwise test only; does not validate global Holm power or biological operating characteristics'}
