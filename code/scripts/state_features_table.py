#!/usr/bin/env python3
"""Render the STATE gene-feature table from `state_features_score.py` output.

Every count and verdict is recomputed from the stored per-run excesses and checked against the
stored decision, so the table does not trust the stored decisions. The last line of each screen
gives the paired difference from the registered one-hot STATE run with the same seed.

    python3 state_features_table.py state_features.json --tex state_features.tex
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

DELTA, RHO, ALPHA = 0.0139, 0.75, 0.0125
SCREENS = ("K562", "RPE1")
ROWS = (("strong_fixed", r"$A_1$ training-selected"), ("A1", r"$A_1$ registered"),
        ("linear", "linear gene embedding"), ("A2", r"$A_2$ selector"),
        ("nested_guarded", "nested selection"), ("A3", r"$A_3$ envelope"))


def decide(k: int, r: int, rho: float = RHO) -> str:
    pmf = [math.comb(r, j) * rho ** j * (1 - rho) ** (r - j) for j in range(r + 1)]
    return "supported" if sum(pmf[k:]) <= ALPHA else "refuted" if sum(pmf[:k + 1]) <= ALPHA else "inconclusive"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("analysis", type=Path)
    ap.add_argument("--tex", type=Path, required=True)
    a = ap.parse_args()
    d = json.loads(a.analysis.read_text())
    lines = [r"\begin{tabular}{lrrrrrl}", r"\toprule",
             r"Comparator & $K$ covered & $K$ filled & $\bar W$ & min $W$ & max $W$ & Verdict \\"]
    for screen in SCREENS:
        s = d["screens"][screen]
        runs = s["runs"]
        r = len(runs)
        if r == 0:
            raise ValueError(f"{screen}: no completed runs")
        stored = s["decisions"][f"delta={DELTA},rho={RHO}"]
        lines += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{{screen}, $R={r}$}} \\"]
        for key, label in ROWS:
            res = {}
            for arm in ("primary", "robust"):
                w = [run["arms"][arm]["excess"][key] for run in runs.values()]
                k = sum(v > DELTA for v in w)
                if stored[key][arm]["K"] != k or stored[key][arm]["verdict"] != decide(k, r):
                    raise ValueError(f"{screen} {key}/{arm}: stored decision does not reproduce")
                res[arm] = (k, w)
            v1, v2 = decide(res["primary"][0], r), decide(res["robust"][0], r)
            final = v1 if v1 == v2 else "inconclusive"
            if stored[key]["final"] != final:
                raise ValueError(f"{screen} {key}: stored final verdict does not reproduce")
            w = res["primary"][1]
            lines.append(f"{label} & {res['primary'][0]}/{r} & {res['robust'][0]}/{r} & "
                         f"${st.mean(w):+.3f}$ & ${min(w):+.3f}$ & ${max(w):+.3f}$ & {final} \\\\")
            print(screen, key, res["primary"][0], res["robust"][0], final, f"mean={st.mean(w):+.4f}")
        diffs = [p["difference"] for p in s["paired_with_one_hot"].values()]
        if diffs:
            lines.append(rf"\multicolumn{{7}}{{l}}{{Features minus one-hot, same seed: "
                         rf"mean ${st.mean(diffs):+.3f}$, range ${min(diffs):+.3f}$ to ${max(diffs):+.3f}$, "
                         rf"$n={len(diffs)}$}} \\")
            print(screen, "paired", len(diffs), round(st.mean(diffs), 4), round(min(diffs), 4), round(max(diffs), 4))
    lines += [r"\bottomrule", r"\end{tabular}"]
    a.tex.write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
