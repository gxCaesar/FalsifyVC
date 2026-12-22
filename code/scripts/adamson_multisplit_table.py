#!/usr/bin/env python3
"""Render the Adamson multi-split table from `adamson_multisplit.py score` output.

Every count, tail and verdict is recomputed here from the stored per-split excesses, so the table
does not trust the stored decisions.

    python3 adamson_multisplit_table.py analysis_multisplit.json --tex adamson_multisplit.tex
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

DELTA, RHO, ALPHA = 0.0139, 0.75, 0.0125
ROWS = (("strong_fixed", r"$A_1$ training-selected"), ("A1", r"$A_1$ registered"),
        ("A2", r"$A_2$ selector"), ("nested_guarded", "nested selection"), ("A3", r"$A_3$ envelope"))


def tails(k: int, r: int) -> tuple[float, float]:
    pmf = [math.comb(r, j) * RHO ** j * (1 - RHO) ** (r - j) for j in range(r + 1)]
    return sum(pmf[k:]), sum(pmf[:k + 1])


def decide(k: int, r: int) -> str:
    up, lo = tails(k, r)
    return "supported" if up <= ALPHA else "refuted" if lo <= ALPHA else "inconclusive"


def sci(x: float) -> str:
    if x >= 0.01:
        return f"{x:.3f}"
    m, e = f"{x:.2e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("analysis", type=Path)
    ap.add_argument("--tex", type=Path, required=True)
    a = ap.parse_args()
    d = json.loads(a.analysis.read_text())
    splits = d["per_split"]
    if len(splits) != 30 or len({s["split_seed"] for s in splits}) != 30:
        raise ValueError("expected thirty distinct splits")
    lines = [r"\begin{tabular}{lrrrrrl}", r"\toprule",
             r"Comparator & $K$ covered & $K$ filled & $\bar W$ & min $W$ & max $W$ & Verdict \\",
             r"\midrule"]
    for key, label in ROWS:
        res = {}
        for arm in ("primary", "robust"):
            w = [s["arms"][arm]["excess"][key] for s in splits]
            k = sum(v > DELTA for v in w)
            stored = d["decisions"][f"delta={DELTA},rho={RHO}"][key][arm]
            if stored["K"] != k or stored["verdict"] != decide(k, len(w)):
                raise ValueError(f"{key}/{arm}: stored decision does not reproduce")
            res[arm] = (k, w)
        v1, v2 = decide(res["primary"][0], 30), decide(res["robust"][0], 30)
        w = res["primary"][1]
        lines.append(f"{label} & {res['primary'][0]}/30 & {res['robust'][0]}/30 & "
                     f"${sum(w) / len(w):+.3f}$ & ${min(w):+.3f}$ & ${max(w):+.3f}$ & "
                     f"{v1 if v1 == v2 else 'inconclusive'} \\\\")
        print(key, res["primary"][0], res["robust"][0], v1, v2, f"mean={sum(w) / len(w):+.4f}",
              "tails", *(sci(t) for t in tails(res["primary"][0], 30)))
    lines += [r"\bottomrule", r"\end{tabular}"]
    a.tex.write_text("\n".join(lines) + "\n")
    members = {}
    for s in splits:
        members[s["training_selected_member"]] = members.get(s["training_selected_member"], 0) + 1
    print("training-selected members:", members)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
