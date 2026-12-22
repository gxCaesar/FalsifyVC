#!/usr/bin/env python3
"""Information access crossed with selection rule, from the retained per-target scores.

The registered authorities vary access and rule together: A1 fixes one member chosen from training
data, A3 picks per target with held-out truth. Crossing the two factors needs two more cells. The
training-only per-target cell is the cross-fit selector A2, scored in the paired analysis. The
remaining cell fixes one member for every target but chooses it with held-out truth, the best single
member in hindsight:

    A1*   = max over members b of the mean score of b over the scored targets.

Crossed with the training-selected member (ridge on every Replogle setting) and the envelope A3,
A1* separates the two factors: A1 -> A1* changes access only, A1* -> A3 changes the rule only.
Post hoc and descriptive, outside the registered family.

    python3 authority_factorial.py results/per_target_scores --out factorial.json --tex factorial.tex
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

DELTA, RHO, ALPHA = 0.0139, 0.75, 0.0125
CELLS = (("GEARS", "K562", "full"), ("GEARS", "RPE1", "full"), ("STATE", "K562", "log"),
         ("STATE", "RPE1", "log"), ("CPA", "K562", "log"), ("CPA", "RPE1", "log"))
TRAINING_SELECTED = "ridge"   # the training-selected member in all four Replogle settings
REGISTERED = "pseudobulk_delta"


def tails(k: int, r: int) -> tuple[float, float]:
    pmf = [math.comb(r, j) * RHO ** j * (1 - RHO) ** (r - j) for j in range(r + 1)]
    return sum(pmf[k:]), sum(pmf[:k + 1])


def decide(k: int, r: int) -> str:
    up, lo = tails(k, r)
    return "supported" if up <= ALPHA else "refuted" if lo <= ALPHA else "inconclusive"


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scores", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tex", type=Path, required=True)
    a = ap.parse_args()
    rows = []
    lines = [r"\begin{tabular}{llrrrrrl}", r"\toprule",
             r"Model & Screen & $A_1$ registered & training-selected & $A_1^\ast$ & $A_3$ & share & $K$, $A_1^\ast$ \\",
             r"\midrule"]
    for model, env, space in CELLS:
        e = json.loads((a.scores / f"{model}_{env}_{space}.json").read_text())["per_environment"][env]
        out = dict(model=model, environment=env, scale=space, arms={})
        for arm, targets in (("primary", e["primary_targets"]), ("robust", e["robust_targets"])):
            comp = e["comparator_scores"]
            member_means = {b: mean(comp[b][t] for t in targets) for b in comp}
            best = max(member_means, key=member_means.get)
            s = dict(A1_registered=member_means[REGISTERED], A1=member_means[TRAINING_SELECTED],
                     A1_star=member_means[best], A3=mean(max(comp[b][t] for b in comp) for t in targets))
            block = dict(n_targets=len(targets), scores=s, best_member=best, member_means=member_means,
                         fixed_share_of_gap=(s["A1_star"] - s["A1_registered"]) / (s["A3"] - s["A1_registered"]))
            for name, c in s.items():
                w = [mean(run[t] for t in targets) - c for run in e["model_scores"].values()]
                k = sum(v > DELTA for v in w)
                block[name] = dict(K=k, R=len(w), verdict=decide(k, len(w)), mean_W=mean(w))
            out["arms"][arm] = block
        rows.append(out)
        p = out["arms"]["primary"]
        verdict = p["A1_star"]["verdict"]
        if verdict != out["arms"]["robust"]["A1_star"]["verdict"]:
            verdict = "inconclusive"
        lines.append(f"{model} & {env} & {p['scores']['A1_registered']:.4f} & {p['scores']['A1']:.4f} & "
                     f"{p['scores']['A1_star']:.4f} & {p['scores']['A3']:.4f} & "
                     f"{100 * p['fixed_share_of_gap']:.1f}\\% & {p['A1_star']['K']}/{p['A1_star']['R']} {verdict} \\\\")
        print(model, env, space, {k: round(v, 4) for k, v in p["scores"].items()}, p["best_member"],
              "share %.3f" % p["fixed_share_of_gap"],
              {n: (p[n]["K"], p[n]["verdict"]) for n in ("A1", "A1_star", "A3")})
    lines += [r"\bottomrule", r"\end{tabular}"]
    a.out.write_text(json.dumps(dict(schema_version=1, delta=DELTA, rho=RHO, alpha=ALPHA,
                                     training_selected=TRAINING_SELECTED,
                                     scope="post hoc, descriptive, outside the 432-direction family",
                                     cells=rows), indent=1) + "\n")
    a.tex.write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
