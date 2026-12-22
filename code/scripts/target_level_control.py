#!/usr/bin/env python3
"""Target-level uncertainty and seed-pairing bounds for the retained Replogle campaign.

Two descriptive controls, neither of which changes a registered verdict.

1. Target resampling. For each model--screen cell and comparator, the per-target excess
   e_t = mean_r s(f_r, t) - s(c, t) is averaged over the covered targets, and a percentile
   interval is formed by resampling targets and training runs independently with replacement.
   The run-level count K conditions on the fixed target split. This interval shows how much the
   mean excess would move under a different draw of targets from the same screen.
2. Seed pairing. Joint counts pair the two screens' runs by seed index. For per-screen counts
   Ka and Kb out of R, every one-to-one pairing gives a joint count in
   [max(0, Ka + Kb - R), min(Ka, Kb)], and both ends are attained. The verdict is reported at
   both ends for every registered authority, coverage arm, margin and reliability threshold.

Before reporting, the script reproduces every stored comparator score and every stored per-run
model score from the per-target files, and stops on a mismatch.

    python3 target_level_control.py --results R --out-json O.json --out-tex T.tex
    python3 target_level_control.py --selftest
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

MODELS = ("GEARS", "STATE", "CPA")
ENVS = ("K562", "RPE1")
VARIANT = {"GEARS": "full", "STATE": "log", "CPA": "log"}
FAMILY = ("identity", "mean_shift", "pseudobulk_delta", "ridge", "expression_magnitude", "cell_cycle")
SEEDS = tuple(str(s) for s in range(1, 11))
DELTAS = (0.0139, 0.0346)
RHOS = (0.75, 0.5)
ALPHA = 0.0125
TOL = 5e-7  # stored aggregates carry six decimals


def verdict(k: int, r: int, rho: float, alpha: float = ALPHA) -> str:
    pmf = [math.comb(r, j) * rho ** j * (1 - rho) ** (r - j) for j in range(r + 1)]
    if sum(pmf[k:]) <= alpha:
        return "supported"
    if sum(pmf[:k + 1]) <= alpha:
        return "refuted"
    return "inconclusive"


def pairing_range(ka: int, kb: int, r: int) -> tuple[int, int]:
    return max(0, ka + kb - r), min(ka, kb)


def per_target_comparators(block: dict, selection: dict, targets: list[str]) -> dict[str, np.ndarray]:
    cs = block["comparator_scores"]
    fam = np.array([[cs[b][t] for b in FAMILY] for t in targets])
    return {
        "A1": np.array([cs["pseudobulk_delta"][t] for t in targets]),
        "A2": np.array([cs[selection[t]][t] for t in targets]),
        "A3": fam.max(axis=1),
        "ridge": np.array([cs["ridge"][t] for t in targets]),
    }


def two_way_interval(scores: np.ndarray, comp: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    """scores: runs x targets. Resample runs and targets independently."""
    rng = np.random.default_rng(seed)
    n_r, n_t = scores.shape
    out = np.empty(n_boot)
    for b in range(n_boot):
        rr = rng.integers(0, n_r, n_r)
        tt = rng.integers(0, n_t, n_t)
        out[b] = scores[np.ix_(rr, tt)].mean() - comp[tt].mean()
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def analyse(results: Path, n_boot: int, seed: int) -> dict:
    rows, pairing = [], []
    for model in MODELS:
        var = VARIANT[model]
        W = {}
        for env in ENVS:
            stored = json.loads((results / "confirmatory_analysis" / f"confirm_R10_{model}_{env}_{var}.json").read_text())
            pt = json.loads((results / "per_target_scores" / f"{model}_{env}_{var}.json").read_text())
            sel = json.loads((results / "selections" / f"{env}_{var}.json").read_text())["selections"]["original_a2"]
            block = pt["per_environment"][env]
            for arm, key in (("primary", "primary_targets"), ("robust", "robust_targets")):
                targets = block[key]
                ref = stored["per_environment"][env][arm]
                if len(targets) != ref["n_targets"]:
                    raise ValueError(f"{model}/{env}/{arm}: target count differs")
                comp = per_target_comparators(block, sel, targets)
                for name, vec in comp.items():
                    if abs(vec.mean() - ref["comparators"][name]) > TOL:
                        raise ValueError(f"{model}/{env}/{arm}: {name} {vec.mean()} vs {ref['comparators'][name]}")
                S = np.array([[block["model_scores"][s][t] for t in targets] for s in SEEDS])
                for i, s in enumerate(SEEDS):
                    if abs(S[i].mean() - ref["model_macro"][s]) > TOL:
                        raise ValueError(f"{model}/{env}/{arm}: run {s} macro does not reproduce")
                for name in ("A1", "A2", "A3"):
                    w = stored["arms"][arm][name]["W"]
                    for i, s in enumerate(SEEDS):
                        if abs((S[i].mean() - comp[name].mean()) - w[s]) > 2 * TOL:
                            raise ValueError(f"{model}/{env}/{arm}/{name}: stored W does not reproduce")
                    W[(env, arm, name)] = np.array([w[s] for s in SEEDS])
                if arm != "primary":
                    continue
                for name, vec in comp.items():
                    e_t = S.mean(axis=0) - vec
                    lo, hi = two_way_interval(S, vec, n_boot, seed)
                    k = int(np.sum(S.mean(axis=1) - vec.mean() > DELTAS[0]))
                    rows.append(dict(model=model, environment=env, comparator=name, n_targets=len(targets),
                                     mean_excess=float(e_t.mean()), ci95_low=lo, ci95_high=hi,
                                     targets_positive=int(np.sum(e_t > 0)), K=k, R=len(SEEDS)))
        for arm in ("primary", "robust"):
            for name in ("A1", "A2", "A3"):
                wa, wb = W[("K562", arm, name)], W[("RPE1", arm, name)]
                for d in DELTAS:
                    ka, kb = int(np.sum(wa > d)), int(np.sum(wb > d))
                    seed_index = int(np.sum(np.minimum(wa, wb) > d))
                    lo, hi = pairing_range(ka, kb, len(SEEDS))
                    if not lo <= seed_index <= hi:
                        raise ValueError("seed-index joint count outside the pairing range")
                    for rho in RHOS:
                        v_lo, v_hi = verdict(lo, len(SEEDS), rho), verdict(hi, len(SEEDS), rho)
                        pairing.append(dict(model=model, arm=arm, authority=name, delta=d, rho=rho,
                                            K_K562=ka, K_RPE1=kb, joint_seed_index=seed_index,
                                            joint_min=lo, joint_max=hi, verdict_min=v_lo, verdict_max=v_hi,
                                            invariant=v_lo == v_hi))
    n_inv = sum(p["invariant"] for p in pairing)
    return dict(schema_version="1.0", bootstrap_replicates=n_boot, bootstrap_seed=seed,
                resampling="training runs and covered targets, independently, with replacement",
                scope="descriptive; no registered verdict changed", target_level=rows,
                pairing=pairing, pairing_invariant=f"{n_inv}/{len(pairing)}")


def write_tex(payload: dict, path: Path) -> None:
    rows = {(r["model"], r["environment"], r["comparator"]): r for r in payload["target_level"]}
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Model & Screen & $A_1$ & $A_2$ & $A_3$ & ridge \\", r"\midrule"]
    for model in MODELS:
        for env in ENVS:
            cells = []
            for name in ("A1", "A2", "A3", "ridge"):
                r = rows[(model, env, name)]
                cells.append(f"$[{r['ci95_low']:+.3f},{r['ci95_high']:+.3f}]$")
            lines.append(f"{model} & {env} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def _selftest() -> None:
    # pairing range equals brute force over all permutations for small R
    for r in range(1, 7):
        for ka in range(r + 1):
            for kb in range(r + 1):
                a = np.array([1] * ka + [0] * (r - ka))
                b = np.array([1] * kb + [0] * (r - kb))
                counts = {int(np.sum(a & b[list(p)])) for p in itertools.permutations(range(r))}
                assert (min(counts), max(counts)) == pairing_range(ka, kb, r), (r, ka, kb)
    # registered decision boundaries
    assert verdict(3, 10, 0.75) == "refuted" and verdict(4, 10, 0.75) == "inconclusive"
    assert verdict(10, 10, 0.75) == "inconclusive" and verdict(9, 10, 0.5) == "supported"
    assert verdict(28, 30, 0.75) == "supported" and verdict(16, 30, 0.75) == "refuted"
    assert verdict(27, 30, 0.75) == "inconclusive" and verdict(17, 30, 0.75) == "inconclusive"
    # a constant excess gives a degenerate interval at that value
    S = np.full((10, 5), 0.3)
    lo, hi = two_way_interval(S, np.full(5, 0.1), 200, 0)
    assert abs(lo - 0.2) < 1e-12 and abs(hi - 0.2) < 1e-12
    print("selftest passed")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path)
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--out-tex", type=Path)
    ap.add_argument("--n-bootstrap", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=20260924)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--render", type=Path, help="write --out-tex from an existing result JSON")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
        return 0
    if a.render:
        write_tex(json.loads(a.render.read_text()), a.out_tex)
        return 0
    if a.out_json.exists():
        raise FileExistsError(a.out_json)
    payload = analyse(a.results, a.n_bootstrap, a.seed)
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n")
    write_tex(payload, a.out_tex)
    for r in payload["target_level"]:
        print(f"{r['model']}/{r['environment']} {r['comparator']}: mean {r['mean_excess']:+.4f} "
              f"[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] pos {r['targets_positive']}/{r['n_targets']} "
              f"K={r['K']}/{r['R']}")
    print("pairing-invariant verdicts:", payload["pairing_invariant"])
    for p in payload["pairing"]:
        if not p["invariant"]:
            print("NOT invariant:", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
