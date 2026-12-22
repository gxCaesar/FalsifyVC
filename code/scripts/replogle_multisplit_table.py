#!/usr/bin/env python3
"""Render the Replogle multi-split table from `replogle_multisplit.py score` output.

Every count, tail and verdict is recomputed here from the stored per-split excesses, so the table
does not trust the stored decisions.

    python3 replogle_multisplit_table.py analysis.json --tex replogle_multisplit.tex
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

DELTA, RHO, ALPHA = 0.0139, 0.75, 0.0125
SCREENS = ("K562", "RPE1")
ROWS = (("strong_fixed", r"$A_1$ training-selected"), ("A1", r"$A_1$ registered"),
        ("linear", "linear gene embedding"), ("A2", r"$A_2$ selector"),
        ("nested_guarded", "nested selection"), ("A3", r"$A_3$ envelope"))


def tails(k: int, r: int, rho: float = RHO) -> tuple[float, float]:
    pmf = [math.comb(r, j) * rho ** j * (1 - rho) ** (r - j) for j in range(r + 1)]
    return sum(pmf[k:]), sum(pmf[:k + 1])


def decide(k: int, r: int) -> str:
    up, lo = tails(k, r)
    return "supported" if up <= ALPHA else "refuted" if lo <= ALPHA else "inconclusive"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("analysis", type=Path)
    ap.add_argument("--tex", type=Path, required=True)
    a = ap.parse_args()
    d = json.loads(a.analysis.read_text())
    lines = [r"\begin{tabular}{lrrrrrl}", r"\toprule",
             r"Comparator & $K$ covered & $K$ filled & $\bar W$ & min $W$ & max $W$ & Verdict \\"]
    for screen in SCREENS:
        splits = d["per_split"][screen]
        r = len(splits)
        if r == 0 or len({s["split_seed"] for s in splits}) != r:
            raise ValueError(f"{screen}: expected distinct completed splits")
        lines += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{{screen}, $R={r}$}} \\"]
        for key, label in ROWS:
            res = {}
            for arm in ("primary", "robust"):
                w = [s["arms"][arm]["excess"][key] for s in splits]
                k = sum(v > DELTA for v in w)
                stored = d["decisions"][f"{screen}|delta={DELTA},rho={RHO}"][key][arm]
                if stored["K"] != k or stored["R"] != r or stored["verdict"] != decide(k, r):
                    raise ValueError(f"{screen} {key}/{arm}: stored decision does not reproduce")
                res[arm] = (k, w)
            v1, v2 = decide(res["primary"][0], r), decide(res["robust"][0], r)
            w = res["primary"][1]
            lines.append(f"{label} & {res['primary'][0]}/{r} & {res['robust'][0]}/{r} & "
                         f"${sum(w) / r:+.3f}$ & ${min(w):+.3f}$ & ${max(w):+.3f}$ & "
                         f"{v1 if v1 == v2 else 'inconclusive'} \\\\")
            print(screen, key, res["primary"][0], res["robust"][0], v1, v2,
                  f"mean={sum(w) / r:+.4f}", "tails=%.3g/%.3g" % tails(res["primary"][0], r))
        members, procs = {}, {}
        for s in splits:
            members[s["training_selected_member"]] = members.get(s["training_selected_member"], 0) + 1
            procs[s["training_selected_procedure"]] = procs.get(s["training_selected_procedure"], 0) + 1
        cov = [len(s["covered_targets"]) for s in splits]
        print(screen, "training-selected members:", members, "nested:", procs,
              "covered targets:", min(cov), "-", max(cov), "of", len(splits[0]["test_targets"]),
              "linear covered:", sorted({s["linear_covered"] for s in splits}))
    lines += [r"\bottomrule", r"\end{tabular}"]
    a.tex.write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
