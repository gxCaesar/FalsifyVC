#!/usr/bin/env python3
"""Score the STATE runs with training-data gene features against every comparator.

The comparators are fitted once per screen on the registered log-scale dataset with the same calls
as `replogle_multisplit.score_one` (which reproduces the registered runs), then every run's
prediction is scored against them in both coverage arms. The registered one-hot STATE runs with the
same seeds are read from the retained per-target scores for the paired comparison.

    python state_features_score.py --frozen-dir <dir> --runs <runs dir> --registered-scores \
        <per_target_scores dir> --project <root> --out state_features.json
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

SCREENS = ("K562", "RPE1")


def score_screen(screen: str, frozen_dir: Path, runs: Path, project: Path, reference: Path, stored: dict) -> dict:
    authority, mechanism, helper, linear, load_dataset, evaluate = rm._modules(project)
    ds = load_dataset(frozen_dir / f"replogle_{screen}_log.npz")
    targets = sorted(set(ds.perturbations_test.astype(str)))
    selection = mechanism.select_controls(mechanism.TrainingData.from_dataset(ds), targets, helper=helper,
                                          identity=dict(data_id=f"replogle_{screen}_frozen_v1", variant="log"),
                                          cache_dir=None)
    fam = mechanism.score_selected_comparators(ds, selection, helper=helper)["comparator_scores"]
    choices = selection["selections"]
    lin, _ = rm.linear_scores(ds, linear, authority, evaluate)
    per_run = {}
    preds = [("reference", reference)] + [(p.parent.name.removeprefix("seed"), p)
                                    for p in sorted(runs.glob(f"{screen}/seed*/prediction_profiles.npz"))]
    for seed, pred in preds:
        values, coverage = authority.model_scores(ds, pred, evaluate)
        covered = sorted(set(targets) & set(coverage))
        arms = {}
        for arm, ts in (("primary", covered), ("robust", targets)):
            comp = {"A1": st.mean(fam[authority.A1_FIXED][t] for t in ts),
                    "A2": st.mean(fam[choices["original_a2"][t]][t] for t in ts),
                    "strong_fixed": st.mean(fam[choices["strong_fixed"][t]][t] for t in ts),
                    "nested_guarded": st.mean(fam[choices["nested_guarded"][t]][t] for t in ts),
                    "A3": st.mean(max(fam[b][t] for b in authority.FAMILY_B) for t in ts),
                    "linear": st.mean(lin[t] for t in ts)}
            model = st.mean(values[t] for t in ts)
            arms[arm] = dict(n_targets=len(ts), model=model, comparators=comp,
                             excess={k: model - v for k, v in comp.items()})
        if seed == "reference":
            # Registered one-hot STATE run 1 must reproduce its stored excess before anything else.
            for arm in ("primary", "robust"):
                for name in ("A1", "A2", "A3"):
                    want = stored["arms"][arm][name]["W"]["1"]
                    if abs(arms[arm]["excess"][name] - want) > 1e-6:
                        raise ValueError(f"reference mismatch {screen} {arm}/{name}")
            continue
        per_run[seed] = dict(arms=arms, per_target=values)
    return dict(reference_check="registered one-hot STATE run 1 reproduced to 1e-6 for A1, A2 and A3",training_selected_member=selection["fixed_comparator"],
                training_selected_procedure=selection["selected_arm"], runs=per_run)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frozen-dir", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--registered-scores", type=Path, required=True)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--reference-runs", type=Path, required=True)
    ap.add_argument("--reference-json", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    result = dict(schema_version=1, plan="STATE with training-data gene features",
                  delta=rm.DELTA, rho=rm.RHO, alpha=rm.ALPHA, screens={})
    for screen in SCREENS:
        stored = json.loads((a.reference_json / f"confirm_R10_STATE_{screen}_log.json").read_text())
        res = score_screen(screen, a.frozen_dir, a.runs, a.project,
                           a.reference_runs / screen / "STATE" / "seed1" / "prediction_profiles.npz", stored)
        reg = json.loads((a.registered_scores / f"STATE_{screen}_log.json").read_text())["per_environment"][screen]
        decisions = {}
        for delta in ((rm.DELTA, 0.0346) if res["runs"] else ()):
            for rho in (rm.RHO, 0.5):
                key = f"delta={delta},rho={rho}"
                decisions[key] = {}
                for name in rm.AUTHORITIES:
                    block = {}
                    for arm in ("primary", "robust"):
                        w = [r["arms"][arm]["excess"][name] for r in res["runs"].values()]
                        k = sum(v > delta for v in w)
                        v, up, lo = rm.verdict(k, len(w), rho)
                        block[arm] = dict(K=k, R=len(w), verdict=v, p_supported=up, p_refuted=lo,
                                          mean_excess=st.mean(w), min_excess=min(w), max_excess=max(w),
                                          sd_excess=st.stdev(w) if len(w) > 1 else None)
                    block["final"] = block["primary"]["verdict"] if \
                        block["primary"]["verdict"] == block["robust"]["verdict"] else "inconclusive"
                    decisions[key][name] = block
        paired = {}
        for seed, r in res["runs"].items():
            if seed in reg["model_scores"]:
                ts = reg["robust_targets"]
                one_hot = st.mean(reg["model_scores"][seed][t] for t in ts)
                with_features = st.mean(r["per_target"][t] for t in ts)
                paired[seed] = dict(one_hot=one_hot, features=with_features, difference=with_features - one_hot)
        for r in res["runs"].values():
            r.pop("per_target")
        result["screens"][screen] = dict(res, decisions=decisions, paired_with_one_hot=paired,
                                         n_runs=len(res["runs"]))
        d = decisions.get(f"delta={rm.DELTA},rho={rm.RHO}", {})
        print(screen, res["reference_check"], len(res["runs"]), {n: (d[n]["primary"]["K"], d[n]["robust"]["K"], d[n]["final"],
                                            round(d[n]["primary"]["mean_excess"], 4)) for n in d},
              "paired mean diff", round(st.mean(p["difference"] for p in paired.values()), 4) if paired else None,
              flush=True)
    a.out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
