#!/usr/bin/env python3
"""Render the Norman positive-control table from its result JSON, recomputing every count.

    python3 norman_positive_table.py RESULT.json --tex OUT.tex
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

LABEL = {"C1_A1_pseudobulk": r"$A_1$ registered",
         "C2_A3_registered": r"$A_3$ registered family",
         "C3_additive_identity": r"additive identity",
         "C4_A3_registered_plus_additive": r"$A_3$ family + additive"}


def fmt_p(p: float) -> str:
    if p >= 0.9999:
        return "1"
    if p >= 1e-3:
        return f"{p:.4f}"
    mant, exp = f"{p:.2e}".split("e")
    return rf"${mant}\times10^{{{int(exp)}}}$"


def render(result: dict) -> str:
    delta, rho, alpha, runs = result["delta"], result["rho"], result["alpha"], result["runs"]
    rows = []
    for key, label in LABEL.items():
        c = result["comparators"][key]
        excess = [c["run_excess"][str(r)] for r in runs]
        k, n = sum(x > delta for x in excess), len(excess)
        pmf = [math.comb(n, j) * rho ** j * (1 - rho) ** (n - j) for j in range(n + 1)]
        up, lo = sum(pmf[k:]), sum(pmf[:k + 1])
        verdict = "supported" if up <= alpha else "refuted" if lo <= alpha else "inconclusive"
        if (k, verdict) != (c["K"], c["verdict"]) or abs(up - c["p_supported"]) > 1e-15:
            raise ValueError(f"{key}: recomputed count or verdict differs from the result file")
        rows.append(f"{label} & {c['comparator_score']:.4f} & ${sum(excess) / n:+.4f}$ & "
                    f"{k}/{n} & {fmt_p(up)} & {fmt_p(lo)} & {verdict} \\\\")
    return "\n".join([r"\begin{tabular}{lrrrrrl}", r"\toprule",
                      r"Comparator & $s(c)$ & $\bar V$ & $K/R$ & $p_+$ & $p_-$ & Verdict \\",
                      r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("result", type=Path)
    ap.add_argument("--tex", type=Path, required=True)
    a = ap.parse_args()
    a.tex.write_text(render(json.loads(a.result.read_text())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
