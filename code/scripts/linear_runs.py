#!/usr/bin/env python3
"""Runs of the linear gene-embedding baseline as the predictor under test.

Run r refits the baseline on a bootstrap resample of the registered dataset's perturbed training cells
(`numpy.random.default_rng(r)`, as many draws as cells, with replacement), keeps the registered control
reference, and is scored on the registered held-out cells with the campaign's metric. The output holds
every run's per-target score; `linear_runs_table.py` applies the rule against the retained comparators.

    python linear_runs.py --frozen-dir <dir> --project <root> --out linear_runs.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import replogle_multisplit as rm  # noqa: E402

RUNS = range(1, 31)
DATASETS = (("K562", "full"), ("RPE1", "full"), ("K562", "log"), ("RPE1", "log"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frozen-dir", type=Path, required=True)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    authority, _, _, linear, load_dataset, evaluate = rm._modules(a.project)
    result = dict(schema_version=1, plan="Linear baseline as the predictor under test", runs=list(RUNS),
                  datasets={})
    for env, space in DATASETS:
        ds = load_dataset(a.frozen_dir / f"replogle_{env}_{space}.npz")
        targets = sorted(set(ds.perturbations_test.astype(str)))
        labels = ds.perturbations_test.astype(str)
        control = ds.control_train.mean(axis=0)
        n = len(ds.perturbed_train)
        in_panel = sorted(set(targets) & set(map(str, ds.genes)))
        runs = {}
        for r in RUNS:
            idx = np.random.default_rng(r).integers(0, n, size=n)
            profiles, _ = linear.fit_predict(ds.genes, ds.perturbed_train[idx], ds.perturbations_train[idx],
                                             control, targets)
            pred = np.empty_like(ds.perturbed_test, dtype=np.float32)
            for t in targets:
                pred[labels == t] = profiles[t].reshape(1, -1)
            rep = evaluate(ds.control_test, ds.perturbed_test, pred, ds.perturbations_test)
            runs[str(r)] = authority._per_pert(rep)
            print(env, space, r, round(float(np.mean([runs[str(r)][t] for t in in_panel])), 5), flush=True)
        result["datasets"][f"{env}_{space}"] = dict(targets=targets, in_panel=in_panel, n_train_cells=n,
                                                    per_target=runs)
    result["computed_at"] = datetime.now(timezone.utc).isoformat()
    a.out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
