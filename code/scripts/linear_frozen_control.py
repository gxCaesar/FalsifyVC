#!/usr/bin/env python3
"""Registered runs against the linear gene-embedding baseline.

Post hoc relative to the confirmatory campaign and outside the 432-direction family. The baseline's
per-target scores on the registered datasets come from `replogle_multisplit.py linear-frozen`; the
runs' per-target scores are the retained ones. Each model is scored in its registered expression
scale, and the registered rule is applied in both coverage arms.

    python3 linear_frozen_control.py linear_frozen.json results/per_target_scores \
        --out linear_frozen_control.json --tex linear_frozen_control.tex
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

DELTA, RHO, ALPHA = 0.0139, 0.75, 0.0125
CELLS = (("GEARS", "K562", "full"), ("GEARS", "RPE1", "full"), ("STATE", "K562", "log"),
         ("STATE", "RPE1", "log"), ("CPA", "K562", "log"), ("CPA", "RPE1", "log"))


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
    ap.add_argument("linear", type=Path)
    ap.add_argument("scores", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tex", type=Path, required=True)
    a = ap.parse_args()
    linear = json.loads(a.linear.read_text())["results"]
    rows, lines = [], [r"\begin{tabular}{llrrrrl}", r"\toprule",
                       r"Model & Screen & $s(c)$ & $\bar W$ & $K$ covered & $K$ filled & Verdict \\",
                       r"\midrule"]
    for model, env, space in CELLS:
        runs = json.loads((a.scores / f"{model}_{env}_{space}.json").read_text())["per_environment"][env]
        lin = linear[f"{env}_{space}"]["per_target"]
        if set(lin) != set(runs["robust_targets"]):
            raise ValueError(f"{model}/{env}: target populations differ")
        arms = {}
        for arm, targets in (("primary", runs["primary_targets"]), ("robust", runs["robust_targets"])):
            comp = mean(lin[t] for t in targets)
            w = {seed: mean(scores[t] for t in targets) - comp
                 for seed, scores in runs["model_scores"].items()}
            k = sum(v > DELTA for v in w.values())
            up, lo = tails(k, len(w))
            arms[arm] = dict(n_targets=len(targets), comparator=comp, run_excess=w, K=k, R=len(w),
                             p_supported=up, p_refuted=lo, verdict=decide(k, len(w)))
        final = arms["primary"]["verdict"] if arms["primary"]["verdict"] == arms["robust"]["verdict"] \
            else "inconclusive"
        p = arms["primary"]
        rows.append(dict(model=model, environment=env, scale=space, arms=arms, final=final,
                         linear_covered=len(linear[f"{env}_{space}"]["covered"])))
        lines.append(f"{model} & {env} & {p['comparator']:.4f} & ${mean(p['run_excess'].values()):+.4f}$ & "
                     f"{p['K']}/{p['R']} & {arms['robust']['K']}/{arms['robust']['R']} & {final} \\\\")
        print(model, env, space, f"linear={p['comparator']:.4f}",
              f"W={mean(p['run_excess'].values()):+.4f}", f"K={p['K']}/{arms['robust']['K']}", final,
              "linear covered", rows[-1]["linear_covered"], "of", len(lin))
    lines += [r"\bottomrule", r"\end{tabular}"]
    a.out.write_text(json.dumps(dict(schema_version=1, delta=DELTA, rho=RHO, alpha=ALPHA,
                                     scope="post hoc, outside the 432-direction family", cells=rows),
                                indent=1) + "\n")
    a.tex.write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
