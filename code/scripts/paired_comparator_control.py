#!/usr/bin/env python3
"""Bootstrap the retained run-level excess against A2 and fixed ridge.

This is a descriptive, matched-seed control. It reads only the retained aggregate
JSON files, never predictions or test cells, and does not alter any registered
verdict. The bootstrap resamples the ten training-run IDs synchronously for each
comparator within a model--screen cell.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


MODELS = ("GEARS", "STATE", "CPA")
ENVS = ("K562", "RPE1")
VARIANT = {"GEARS": "full", "STATE": "log", "CPA": "log"}
SEEDS = tuple(range(1, 11))
DEFAULT_SEED = 20260919
DELTA = 0.0139


def bootstrap_mean(values: np.ndarray, n_bootstrap: int, seed: int) -> tuple[float, float]:
    """Return a percentile interval for a mean over the fixed training runs."""
    if values.shape != (len(SEEDS),) or not np.all(np.isfinite(values)):
        raise ValueError("expected ten finite seed-level values")
    rng = np.random.default_rng(seed)
    sample = rng.integers(0, len(values), size=(n_bootstrap, len(values)))
    means = values[sample].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def read_rows(root: Path, n_bootstrap: int, seed: int) -> list[dict]:
    rows: list[dict] = []
    for model in MODELS:
        for env in ENVS:
            path = root / f"confirm_R10_{model}_{env}_{VARIANT[model]}.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            payload = json.loads(path.read_text())
            if payload.get("model") != model or payload.get("seeds") != list(SEEDS):
                raise ValueError(f"unexpected source identity or seed set: {path}")
            block = payload["per_environment"][env]["primary"]
            model_scores = np.array([block["model_macro"][str(s)] for s in SEEDS], dtype=float)
            comparators = block["comparators"]
            if not all(name in comparators for name in ("A2", "ridge")):
                raise ValueError(f"A2/ridge scores missing: {path}")
            for comparator in ("A2", "ridge"):
                score = float(comparators[comparator])
                excess = model_scores - score
                low, high = bootstrap_mean(excess, n_bootstrap, seed)
                rows.append({
                    "model": model,
                    "environment": env,
                    "comparator": comparator,
                    "n_targets": int(block["n_targets"]),
                    "n_runs": len(SEEDS),
                    "delta": DELTA,
                    "model_mean": float(model_scores.mean()),
                    "comparator_score": score,
                    "mean_excess": float(excess.mean()),
                    "ci95_low": low,
                    "ci95_high": high,
                    "successes_excess_gt_delta": int(np.sum(excess > DELTA)),
                    "source": path.name,
                })
    return rows


def write_tex(rows: list[dict], path: Path) -> None:
    by_cell = {(r["model"], r["environment"]): r for r in rows if r["comparator"] == "A2"}
    ridge = {(r["model"], r["environment"]): r for r in rows if r["comparator"] == "ridge"}
    lines = [
        r"\begin{tabular}{llrrrrrr}", r"\toprule",
        r"Model & Screen & $s(A_2)$ & $\bar W_{A_2}$ & 95\% CI & $s(\mathrm{ridge})$ & $\bar W_{\mathrm{ridge}}$ & 95\% CI \\",
        r"\midrule",
    ]
    for model in MODELS:
        for env in ENVS:
            a2 = by_cell[(model, env)]
            rr = ridge[(model, env)]
            lines.append(
                f"{model} & {env} & {a2['comparator_score']:.4f} & "
                f"${a2['mean_excess']:+.4f}$ & [${a2['ci95_low']:+.4f}$, ${a2['ci95_high']:+.4f}$] & "
                f"{rr['comparator_score']:.4f} & ${rr['mean_excess']:+.4f}$ & "
                f"[${rr['ci95_low']:+.4f}$, ${rr['ci95_high']:+.4f}$] \\\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"% Descriptive paired bootstrap over the same ten retained training runs; no screen or target resampling.",
        r"% $\delta=0.0139$; intervals are not simultaneous confidence intervals and do not change registered verdicts.",
    ])
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-tex", type=Path, required=True)
    parser.add_argument("--n-bootstrap", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    if args.n_bootstrap < 10_000:
        raise SystemExit("--n-bootstrap must be at least 10000")
    rows = read_rows(args.analysis_root, args.n_bootstrap, args.seed)
    payload = {
        "schema_version": "1.0",
        "source_kind": "retained rounded aggregate scores",
        "seed_ids": list(SEEDS),
        "bootstrap_replicates": args.n_bootstrap,
        "bootstrap_seed": args.seed,
        "delta": DELTA,
        "scope": "descriptive matched-seed control; no verdict or registered threshold changed",
        "rows": rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n")
    write_tex(rows, args.out_tex)
    print(f"wrote {args.out_json}")
    print(f"wrote {args.out_tex}")
    for row in rows:
        print(f"{row['model']}/{row['environment']} {row['comparator']}: "
              f"mean excess {row['mean_excess']:+.5f} "
              f"95% CI [{row['ci95_low']:+.5f}, {row['ci95_high']:+.5f}] "
              f"K={row['successes_excess_gt_delta']}/{row['n_runs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
