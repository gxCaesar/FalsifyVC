#!/usr/bin/env python3
"""GEARS runs of both Adamson tests against the linear gene-embedding baseline.

Post hoc and outside the registered family. The baseline (`linear_gene_embedding.py`) is fitted on
each split's training targets, exactly as the Replogle multi-split test fits it, and every GEARS run
is scored against it with the registered rule in both coverage arms: the thirty seeds of the
registered split, and the thirty fresh splits with one run each.

    python3 linear_adamson_control.py --registered <prepared dir> --seed-runs <runs dir> \
        --multisplit <prepared dir> --multisplit-runs <runs dir> --project <root> --out out.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics as st
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import replogle_multisplit as rm  # noqa: E402


def excess(dataset: Path, predictions: list[tuple[str, Path]], project: Path) -> dict:
    authority, _, _, linear, load_dataset, evaluate = rm._modules(project)
    ds = load_dataset(dataset)
    targets = sorted(set(ds.perturbations_test.astype(str)))
    lin, covered_lin = rm.linear_scores(ds, linear, authority, evaluate)
    runs = {}
    for name, path in predictions:
        values, coverage = authority.model_scores(ds, path, evaluate)
        covered = sorted(set(targets) & set(coverage))
        runs[name] = {arm: dict(n_targets=len(ts), model=st.mean(values[t] for t in ts),
                                linear=st.mean(lin[t] for t in ts),
                                excess=st.mean(values[t] for t in ts) - st.mean(lin[t] for t in ts))
                      for arm, ts in (("primary", covered), ("robust", targets))}
    return dict(n_test_targets=len(targets), linear_covered=len(covered_lin), runs=runs)


def decide(block: dict) -> dict:
    out = {}
    for arm in ("primary", "robust"):
        w = [r[arm]["excess"] for r in block.values()]
        k = sum(v > rm.DELTA for v in w)
        v, up, lo = rm.verdict(k, len(w))
        out[arm] = dict(K=k, R=len(w), verdict=v, p_supported=up, p_refuted=lo,
                        mean_excess=st.mean(w), min_excess=min(w), max_excess=max(w))
    out["final"] = out["primary"]["verdict"] if out["primary"]["verdict"] == out["robust"]["verdict"] \
        else "inconclusive"
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registered", type=Path, required=True)
    ap.add_argument("--seed-runs", type=Path, required=True)
    ap.add_argument("--multisplit", type=Path, required=True)
    ap.add_argument("--multisplit-runs", type=Path, required=True)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    seeds = sorted(p.name for p in a.seed_runs.iterdir() if p.name.startswith("seed"))
    reg = excess(a.registered / "adamson_external_v3.npz",
                 [(s, a.seed_runs / s / "prediction_profiles.npz") for s in seeds], a.project)
    splits = json.loads((a.multisplit / "splits.json").read_text())["splits"]
    multi_runs, multi_meta = {}, []
    for s in splits:
        seed = s["seed"]
        res = excess(a.multisplit / f"split_{seed}" / "adamson_external_v3.npz",
                     [(str(seed), a.multisplit_runs / f"split_{seed}" / "prediction_profiles.npz")],
                     a.project)
        multi_runs.update(res["runs"])
        multi_meta.append(dict(split_seed=seed, linear_covered=res["linear_covered"],
                               n_test_targets=res["n_test_targets"]))
    result = dict(schema_version=1, delta=rm.DELTA, rho=rm.RHO, alpha=rm.ALPHA,
                  scope="post hoc, outside the registered family",
                  registered_split=dict(linear_covered=reg["linear_covered"],
                                        n_test_targets=reg["n_test_targets"], runs=reg["runs"],
                                        decision=decide(reg["runs"])),
                  multisplit=dict(splits=multi_meta, runs=multi_runs, decision=decide(multi_runs)))
    a.out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    for key in ("registered_split", "multisplit"):
        d = result[key]["decision"]
        print(key, {arm: (d[arm]["K"], d[arm]["R"], round(d[arm]["mean_excess"], 4), d[arm]["verdict"])
                    for arm in ("primary", "robust")}, d["final"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
