#!/usr/bin/env python3
"""Tabulate the stronger-selector control from its four test results.

    python3 strong_selector_table.py DIR --tex OUT.tex
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SETTINGS = [("K562", "full", "raw"), ("RPE1", "full", "raw"), ("K562", "log", "log"), ("RPE1", "log", "log")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--tex", type=Path, required=True)
    a = ap.parse_args()
    rows, summary = [], {}
    for env, space, label in SETTINGS:
        d = json.loads((a.dir / f"test_{env}_{space}.json").read_text())
        o, t = d["outer_macro"], d["test_macro"]
        recovered = (t["s"] - t["original_a2"]) / (t["strong_fixed"] - t["original_a2"])
        captured = (t["s"] - t["strong_fixed"]) / (t["envelope"] - t["strong_fixed"])
        guard = "fixed" if d["nested_guard_choice"] == "fixed" else "S"
        ks = sorted({f"{v['K']}/{v['R']}" for v in d["verdicts"].values()})
        summary[f"{env}_{label}"] = dict(recovered=recovered, captured=captured,
                                         s_minus_fixed=t["s"] - t["strong_fixed"], guard=guard, K=ks)
        rows.append(f"{env} & {label} & {o['a2']:.4f} & {o['s']:.4f} & {o['fixed']:.4f} & {guard} & "
                    f"{t['original_a2']:.4f} & {t['s']:.4f} & {t['strong_fixed']:.4f} & "
                    f"{t['envelope']:.4f} & {100 * recovered:.0f}\\% \\\\")
    a.tex.write_text("\n".join([
        r"\begin{tabular}{llrrrlrrrrr}", r"\toprule",
        r"& & \multicolumn{3}{c}{Outer, training only} & & \multicolumn{4}{c}{Test targets} & \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){7-10}",
        r"Screen & Scale & $A_2$ & $S$ & fixed & Nested & $A_2$ & $S$ & fixed & $A_3$ & Recovered \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
