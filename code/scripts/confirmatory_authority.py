"""Confirmatory comparator-authority analysis: computes W, K and the three-way verdict
from prediction artifacts on the frozen split.

This is the confirmatory counterpart to `authority_ablation_dev.py`. The development-split
script is left untouched so its results stay reproducible. There are four differences here,
all required for the confirmatory analysis:

  1. Parameterised over (model, environment, seed) instead of hardcoded to K562 dev.
  2. `W_r = min over environments`, not a single-environment added value.
  3. An exact binomial test plus a three-way verdict (supported / refuted / inconclusive).
     The development script only counts.
  4. Two arms: a primary arm (the model's covered target set) and a robustness arm (the
     full split, with control fill-in for uncovered targets), plus the rule that
     disagreement between the two arms is always reported as inconclusive.

**The model and every comparator go through the same evaluation path**
(`evaluate_prediction_report` operating on the per-cell matrix), because scores from
different paths are not comparable and mixing them would bias the comparison.

Degenerate correlation: the `identity` predictor is a control whose predicted delta is
always zero, so its delta correlation is undefined. The underlying correlation function
returns 0 for a zero denominator; any other non-finite per-target score is recorded as -1
per the existing rule. Both the input predictions and the aggregated scores used for
statistics are still required to be finite; this does not change the registered scoring
semantics.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import statistics as st
import sys
from pathlib import Path

import numpy as np

_rel_spec = importlib.util.spec_from_file_location(
    "_iclr_reliability", Path(__file__).resolve().parents[1] / "bioagentvc" / "iclr_reliability.py")
_rel = importlib.util.module_from_spec(_rel_spec)
_rel_spec.loader.exec_module(_rel)

A1_FIXED = "pseudobulk_delta"          # fixed as registered, before any numbers were computed
FAMILY_B = ["identity", "mean_shift", "pseudobulk_delta", "ridge",
            "expression_magnitude", "cell_cycle"]
METRIC = "pdcorr"
WORST = -1.0
ALPHA = 0.0125                          # as registered


# ---------------------------------------------------------------- exact binomial
def binom_sf_ge(k: int, n: int, p: float = 0.5) -> float:
    """P(X >= k) for X ~ Bin(n, p), exact, no normal approximation (as registered)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return sum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k, n + 1))


def verdict(k: int, n: int, alpha: float = ALPHA, rho: float = .75) -> tuple[str, float, float]:
    """Three-way verdict.

    supported : P(X >= k | p=rho) <= alpha
    refuted   : P(X <= k | p=rho) <= alpha
    inconclusive : neither side is significant
    """
    result = _rel.verdict(k, n, rho, alpha)
    return result['verdict'], result['p_supported'], result['p_refuted']


# Known-answer checks: kept in the module because this is the definition of the verdict
assert abs(binom_sf_ge(10, 10) - 0.5**10) < 1e-15, "P(X>=n) must be 0.5^n"
assert abs(binom_sf_ge(0, 10) - 1.0) < 1e-15, "P(X>=0) must be 1"
assert abs(binom_sf_ge(5, 10) - 0.623046875) < 1e-12, "P(X>=5 | n=10) known value"
assert verdict(10, 10, rho=.5)[0] == "supported", "secondary rho=.5"
assert verdict(0, 10, rho=.5)[0] == "refuted", "secondary rho=.5"
assert verdict(5, 10, rho=.5)[0] == "inconclusive", "secondary rho=.5"
assert verdict(10, 10, rho=.75)[0] == "inconclusive", "main rho=.75 cannot support at R=10"


# ---------------------------------------------------------------- scoring
def _per_pert(report: dict) -> dict[str, float]:
    out = {}
    for pert, block in report["per_perturbation"].items():
        v = float(block.get(METRIC, float("nan")))
        out[str(pert)] = v if np.isfinite(v) else WORST
    return out


def comparator_scores(ds, fit_predictor, evaluate_prediction_report) -> dict[str, dict[str, float]]:
    scores = {}
    for name in FAMILY_B:
        pred = fit_predictor(name, ds).predict(ds.control_test, ds.perturbations_test)
        rep = evaluate_prediction_report(
            ds.control_test, ds.perturbed_test, np.asarray(pred, dtype=np.float32),
            ds.perturbations_test)
        scores[name] = _per_pert(rep)
    return scores


def model_scores(ds, npz_path: Path, evaluate_prediction_report) -> tuple[dict[str, float], set[str]]:
    """Returns (per-perturbation scores, the set of perturbations this model actually covers).

    Uncovered perturbations are filled in by broadcasting the control, exactly matching
    `official_gears.evaluate_profile_predictions` (the robustness arm scores under this
    fill-in). The primary arm then excludes them.
    """
    npz = np.load(npz_path, allow_pickle=True)
    labels_in = [str(p) for p in npz['perturbations']]
    if len(labels_in) != len(set(labels_in)):
        raise ValueError(f"duplicate prediction target labels: {npz_path}")
    if len(npz['profiles']) != len(labels_in) or not np.isfinite(npz['profiles']).all():
        raise ValueError(f"invalid profile shape or nonfinite prediction: {npz_path}")
    profiles = {str(p): npz["profiles"][i] for i, p in enumerate(npz["perturbations"])}
    covered = set(str(p) for p in npz["covered_perturbations"]) if "covered_perturbations" in npz.files \
        else set(profiles)
    pred = np.empty_like(ds.perturbed_test, dtype=np.float32)
    labels = ds.perturbations_test.astype(str)
    for pert in sorted(set(labels)):
        mask = labels == pert
        prof = profiles.get(pert)
        pred[mask] = ds.control_test[mask] if prof is None else np.asarray(
            prof, dtype=np.float32).reshape(1, -1)
    rep = evaluate_prediction_report(ds.control_test, ds.perturbed_test, pred,
                                     ds.perturbations_test)
    return _per_pert(rep), covered


def authority_means(comp: dict, targets: list[str]) -> dict[str, float]:
    """Macro scores for A1 / A3, plus the macro score for every family member. All on the same target set."""
    a1 = {t: comp[A1_FIXED][t] for t in targets}
    a3 = {t: max(comp[b][t] for b in FAMILY_B) for t in targets}
    # Contract assertion: kept in the code because it is the contract
    for t in targets:
        assert a3[t] >= a1[t] - 1e-12, f"oracle-max below the fixed comparator at {t}"
    solo = {t: max(comp[b][t] for b in [A1_FIXED]) for t in targets}
    assert solo == a1, "with a one-member family the oracle-max must equal A1"
    out = {b: st.mean(comp[b][t] for t in targets) for b in FAMILY_B}
    out["A1"] = st.mean(a1[t] for t in targets)
    out["A3"] = st.mean(a3[t] for t in targets)
    out["gap"] = out["A3"] - out["A1"]
    assert out["gap"] >= -1e-12, "authority gap must be non-negative by construction"
    return out


# ---------------------------------------------------------------- A2 cross-fit selector
def a2_scores(project: Path, ds, comp: dict, targets: list[str], env: str,
              variant: str, cache_dir: Path | None = None) -> tuple[dict[str, float], dict[str, str]]:
    """A2 per-target scores: use the selector frozen as registered to pick a comparator per
    target, then take the chosen comparator's score.

    **Does not reimplement anything, reuses the verified implementation in
    `authority_a2_selector` directly** (2 ground-truth-free features: the mean and standard
    deviation of the target gene in control_train; K_FOLDS=3; K_NEIGHBOURS=15; zero-variance
    columns dropped; targets outside the panel fall back to A1). Reimplementing it would
    replace a frozen object.
    """
    sys.path.insert(0, str(project / "code" / "scripts"))
    sys.path.insert(0, str(project / "code"))
    import authority_a2_selector as a2m

    assert a2m.A1_FIXED == A1_FIXED, "A1 differs between the two modules"
    assert a2m.FAMILY_B == FAMILY_B, "comparator family differs between the two modules"
    assert a2m.METRIC == METRIC, "metric differs between the two modules"

    # The cache key must include both the environment and the value space.
    # Naming it only by environment is not enough, because `ds` is loaded in a
    # model-specific space (GEARS -> `_full`, STATE / CPA -> `_log`). The failure mode
    # is not an error but a silently wrong value: running GEARS first would write
    # raw-count-space out-of-fold labels into the cache, then STATE / CPA would load
    # that cache but score in log space, so A2 would choose comparators based on a
    # win/loss comparison computed in the wrong space. This is the same class of bug
    # as a value-space mismatch elsewhere in the pipeline, and it likewise returns a
    # number that looks plausible but is not.
    cache_dir = cache_dir if cache_dir is not None else project / "experiments" / "confirmatory_iclr"
    cache_dir.mkdir(parents=True, exist_ok=True)   # create eagerly: a missing directory otherwise only surfaces after a long run
    cache = str(cache_dir / f"a2_oof_cache_{env}_{variant}.npz")
    labels, _deltas, _scores = a2m.out_of_fold_labels(ds, cache_path=cache)
    train_perts = sorted(labels)
    Xtr, _ = a2m.features(ds, train_perts)
    Xte, present = a2m.features(ds, targets)
    Ztr, Zte, kept, dropped = a2m.standardise(Xtr, Xte)
    ytr = np.array([labels[t] for t in train_perts], dtype=object)
    chosen = a2m.knn_choose(Ztr, ytr, Zte, present, targets)

    assert set(chosen) == set(targets), "the selector must choose for every target"
    assert all(c in FAMILY_B for c in chosen.values()), "selector chose a non-member"
    n_fallback = sum(1 for t in targets if not present[targets.index(t)])
    print(f"  [A2/{env}/{variant}] features kept={kept} dropped={dropped} "
          f"train_labels={len(train_perts)} fallback_to_A1={n_fallback}")
    return {t: comp[chosen[t]][t] for t in targets}, chosen


# ---------------------------------------------------------------- main pipeline
def analyse(project: Path, model: str, environments: list[str], seeds: list[int],
            runs_root: Path, delta: float, with_a2: bool = True, rho: float = .75,
            value_space: str | None = None,
            cache_dir: Path | None = None, export_target_scores: bool = False) -> dict:
    seeds = list(_rel.validate_seeds(seeds))
    if not environments or len(environments) != len(set(environments)):
        raise ValueError("environment list must be nonempty and have no duplicates")
    _rel.verdict(0, len(seeds), rho, ALPHA)
    if not math.isfinite(delta):
        raise ValueError("delta must be finite")
    sys.path.insert(0, str(project / "code"))
    from bioagentvc.baselines import fit_predictor
    from bioagentvc.data import load_dataset
    from bioagentvc.metrics import evaluate_prediction_report

    # ---- preflight: artifacts must exist before the dataset is loaded ----------------------------------
    # Check for missing artifacts before loading anything. A late-firing check would let
    # the script load the full dataset and compute every comparator before reporting a
    # missing prediction artifact, wasting significant time. Every environment must
    # include every requested seed; an incomplete set must never be silently used for
    # the joint verdict.
    missing = []
    for env in environments:
        found = [s for s in seeds
                 if (runs_root / env / model / f"seed{s}" / "prediction_profiles.npz").exists()
                 or (runs_root / env / model / f"seed{s}" / "predictions.npz").exists()]
        if set(found) != set(seeds):
            missing.append(f"{env}: missing seeds {sorted(set(seeds)-set(found))}")
    if missing:
        raise SystemExit(
            f"no prediction artifact for {model} under {runs_root} in environment(s) "
            f"{missing}; seeds checked {seeds}. Pass --runs-root explicitly.")

    per_env: dict[str, dict] = {}
    target_export = {}
    for env in environments:
        # The value space must be selected per model, not fixed globally. Both the
        # prediction and the ground truth for `perturbation_delta_corr` subtract the
        # same `control`, so they must be in the same space, otherwise `pred_delta` is
        # dominated by `-control.mean()` and returns a value that looks plausible but is
        # meaningless (measured: a perfect log-space prediction scored against raw-count
        # ground truth gets only 0.2527, versus 1.0000 in the matching space). The space
        # each model was run in: GEARS -> raw counts (`_full`); STATE / CPA -> log1p
        # (`_log`). The criterion is not which number looks better, but whether this
        # reproduces the macro pdcorr each wrapper computed for itself: CPA seed1 scores
        # +0.071494 in `_log`, matching the +0.0715 in its own metrics.json. Constructed
        # predictor arms (noise / confounder) fall outside the frozen per-model space
        # rule, so their space must be given explicitly. The three real models pass
        # None and fall back to the original branch, leaving behavior unchanged bit
        # for bit; this is exactly what the self-check below verifies.
        variant = value_space or ("full" if model == "GEARS" else "log")
        npz = project / f"experiments/real/replogle_{env}_{variant}.npz"
        if not npz.exists():
            raise SystemExit(
                f"{model} needs the {variant} variant, but {npz} does not exist. "
                f"Log variants are generated by code/scripts/make_log_variants.sh.")
        ds = load_dataset(str(npz))
        comp = comparator_scores(ds, fit_predictor, evaluate_prediction_report)
        all_targets = sorted(comp[A1_FIXED])

        model_pp, covered_sets = {}, []
        for s in seeds:
            art = runs_root / env / model / f"seed{s}" / "prediction_profiles.npz"
            if not art.exists():
                art = runs_root / env / model / f"seed{s}" / "predictions.npz"
            if not art.exists():
                raise ValueError(f"prediction disappeared after preflight: {model}/{env}/seed{s}")
            pp, cov = model_scores(ds, art, evaluate_prediction_report)
            model_pp[s], _ = pp, covered_sets.append(cov)
        if not model_pp:
            raise SystemExit(f"no prediction artifact found for {model}/{env} under {runs_root}")

        # Primary arm: model-covered targets intersected with the frozen test targets;
        # every comparator is scored on this same set. Intersection rather than union:
        # for a seed that does not cover a given target, that target is control fill-in
        # for that seed, and keeping it in the primary arm would record "the model
        # could not produce a prediction" as "the model predicted poorly", which is the
        # job of the robustness arm instead.
        primary = sorted(set(all_targets).intersection(*covered_sets))
        # Robustness arm: the full frozen test set, with control fill-in for uncovered targets.
        robust = all_targets

        per_env[env] = {}
        for arm, targets in (("primary", primary), ("robust", robust)):
            means = authority_means(comp, targets)
            block = {
                "n_targets": len(targets),
                "comparators": {k: round(v, 6) for k, v in means.items()},
                "model_macro": {s: round(st.mean(model_pp[s][t] for t in targets), 6)
                                for s in sorted(model_pp)},
            }
            if with_a2:
                a2_pp, chosen = a2_scores(project, ds, comp, targets, env, variant, cache_dir)
                block["comparators"]["A2"] = round(st.mean(a2_pp[t] for t in targets), 6)
                block["a2_choice_counts"] = {
                    b: sum(1 for t in targets if chosen[t] == b) for b in FAMILY_B}
                # A2 is chosen by the out-of-fold rule and is not bound by A3's
                # pointwise inequality; it can score below A1 (observed on the
                # development split). No assertion is added here.
            per_env[env][arm] = block
        per_env[env]["n_test_targets"] = len(all_targets)
        per_env[env]["n_excluded"] = len(all_targets) - len(primary)
        per_env[env]["excluded_targets"] = sorted(set(all_targets) - set(primary))
        if export_target_scores:
            target_export[env] = {'variant': variant, 'primary_targets': primary, 'robust_targets': robust,
                                  'comparator_scores': comp, 'model_scores': model_pp}

    # W_r = min over environments, per authority
    out = {"model": model, "environments": environments, "delta": delta,
           "rho": rho, "rho_role": "main" if rho == .75 else "secondary" if rho == .5 else "other",
           "alpha": ALPHA, "multiplicity_scope": "pointwise only; no global FWER claim",
           "seeds": seeds, "per_environment": per_env, "arms": {}}
    for e in environments:
        _rel.validated_scores(per_env[e]['primary']['model_macro'], seeds)
        _rel.validated_scores(per_env[e]['robust']['model_macro'], seeds)
    common_seeds = seeds
    for arm in ("primary", "robust"):
        arm_out = {}
        auths = ["A1", "A3"] + (["A2"] if with_a2 else [])
        for auth in auths:
            W = {}
            for s in common_seeds:
                W[s] = min(per_env[e][arm]["model_macro"][s] - per_env[e][arm]["comparators"][auth]
                           for e in environments)
            k = sum(1 for s in common_seeds if W[s] > delta)
            v, p_sup, p_ref = verdict(k, len(common_seeds), rho=rho)
            arm_out[auth] = {"W": {s: round(W[s], 6) for s in common_seeds},
                             "K": k, "R": len(common_seeds), "verdict": v,
                             "p_supported": p_sup, "p_refuted": p_ref}
        arm_out["authority_gap_per_env"] = {
            e: round(per_env[e][arm]["comparators"]["gap"], 6) for e in environments}
        out["arms"][arm] = arm_out

    # If the two arms disagree, report inconclusive for that unit and record both verdicts.
    out["final"] = {}
    for auth in (["A1", "A3"] + (["A2"] if with_a2 else [])):
        vp = out["arms"]["primary"][auth]["verdict"]
        vr = out["arms"]["robust"][auth]["verdict"]
        out["final"][auth] = {
            "verdict": vp if vp == vr else "inconclusive",
            "primary_verdict": vp, "robust_verdict": vr,
            "arms_agree": vp == vr,
            "rule": "Disagreeing arms are reported inconclusive; "
                    "the more favourable arm is never adopted.",
        }
    if export_target_scores:
        out['target_scores'] = {'schema_version': '1.0', 'model': model, 'seeds': seeds,
                                'family_members': FAMILY_B, 'metric': METRIC,
                                'scope': 'export of scores already evaluated in this invocation',
                                'per_environment': target_export}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, default=Path("."))
    ap.add_argument("--model", required=True,
                    choices=["GEARS", "STATE", "CPA", "noise", "confounder"],
                    help="The three real models use the frozen per-model value space; "
                         "noise / confounder are constructed arms and require "
                         "--value-space explicitly")
    ap.add_argument("--value-space", choices=["full", "log"],
                    help="For constructed arms only. Leave unset for the three real "
                         "models to fall back to the frozen rule, unchanged behavior.")
    ap.add_argument("--environments", nargs="+", default=["K562", "RPE1"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(1, 11)))
    # Required, with no fallback default. A default pointing at a directory that could
    # be stale or missing artifacts would let a missing flag slip through and only
    # surface as "artifact not found" after the script had already loaded the full
    # dataset. A default pointing at an empty directory is not a convenience, it is a
    # trap that wastes time silently.
    ap.add_argument("--runs-root", type=Path, required=True,
                    help="Root directory of confirmatory artifacts (e.g. prediction_profiles). "
                         "Required, no default fallback.")
    ap.add_argument("--delta", type=float, required=True,
                    help="The delta as registered. No default, because it must be the "
                         "cited value, not the script's preference.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rho", type=float, default=.75, choices=[.75, .5],
                    help="registered primary .75 (default), secondary .5")
    ap.add_argument("--cache-dir", type=Path,
                    help="optional A2 cache directory; cache keys retain environment and value space")
    ap.add_argument("--export-target-scores", type=Path,
                    help="write already-computed per-target comparator/model scores to a separate JSON")
    ap.add_argument("--no-a2", action="store_true",
                    help="Skip A2. Computed by default, because the registration froze "
                         "three authorities, not two; skip only for a quick self-check "
                         "(A2's out-of-fold labeling takes about 40 minutes per "
                         "environment, cached after that).")
    a = ap.parse_args()
    for output in (a.out, a.export_target_scores):
        if output is not None and output.exists():
            raise ValueError(f"output exists; use a new path to preserve prior evidence: {output}")
    runs_root = a.runs_root
    if a.model in ("noise", "confounder") and a.value_space is None:
        raise SystemExit("Constructed arms require --value-space full|log explicitly")
    if a.model in ("GEARS", "STATE", "CPA") and a.value_space is not None:
        raise SystemExit("The value space for the three real models is frozen and does not accept a --value-space override")
    res = analyse(a.project, a.model, a.environments, a.seeds, runs_root, a.delta,
                  with_a2=not a.no_a2, rho=a.rho, cache_dir=a.cache_dir,
                  value_space=a.value_space,
                  export_target_scores=a.export_target_scores is not None)
    if a.export_target_scores is not None:
        a.export_target_scores.parent.mkdir(parents=True, exist_ok=True)
        a.export_target_scores.write_text(json.dumps(res.pop('target_scores'), indent=2, allow_nan=False), encoding='utf-8')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    for auth in sorted(res["final"]):
        f = res["final"][auth]
        pr = res["arms"]["primary"][auth]
        print(f"  {auth}: K={pr['K']}/{pr['R']}  primary={f['primary_verdict']}  "
              f"robust={f['robust_verdict']}  FINAL={f['verdict']}")
    print(f"  authority gap per env: {res['arms']['primary']['authority_gap_per_env']}")
    print(f"  written to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
