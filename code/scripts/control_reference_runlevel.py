#!/usr/bin/env python3
"""Run-level verdicts under disjoint control references.

The disjoint control-reference sensitivity (batch-stratified halves of the control cells, five
partition seeds) stored each run's macro score and every comparator's macro score after
referencing truth and predictions to disjoint halves. Its appendix reported only median per-target
excess. This script applies the registered run-level rule to those stored scores: for each model,
screen, coverage arm, partition and comparator, W_r = s(f_r) - s(c), K = #{r : W_r > delta}, exact
binomial tails at rho = 0.75 and alpha = 0.0125. Nothing is rescored.

    python3 control_reference_runlevel.py --result result.json --out out.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

DELTA, RHO, ALPHA = 0.0139, 0.75, 0.0125
COMPARATORS = ("A1", "A3", "ridge")


def verdict(k: int, r: int) -> tuple[str, float, float]:
    pmf = [math.comb(r, j) * RHO ** j * (1 - RHO) ** (r - j) for j in range(r + 1)]
    up, lo = sum(pmf[k:]), sum(pmf[:k + 1])
    return ("supported" if up <= ALPHA else "refuted" if lo <= ALPHA else "inconclusive"), up, lo


def write_tex(payload: dict, path: Path) -> None:
    """GEARS on K562, the only cell with K > 0 anywhere: K per partition, covered/filled arms."""
    rows = {(r["comparator"], r["arm"], r["partition"]): r["K"] for r in payload["rows"]
            if r["model"] == "GEARS" and r["environment"] == "K562"}
    parts = sorted({p for _, _, p in rows})
    lines = [r"\begin{tabular}{l" + "c" * len(parts) + "}", r"\toprule",
             "Comparator & " + " & ".join(f"partition {p + 1}" for p in parts) + r" \\", r"\midrule"]
    names = {"A1": "$A_1$ registered", "ridge": "$A_1$ training-selected", "A3": "$A_3$ envelope"}
    for c in ("A1", "ridge", "A3"):
        cells = [f"{rows[(c, 'primary', p)]}/{rows[(c, 'robust', p)]}" for p in parts]
        lines.append(names[c] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--render", type=Path, help="write --tex from an existing output JSON")
    ap.add_argument("--tex", type=Path)
    a = ap.parse_args()
    if a.render:
        write_tex(json.loads(a.render.read_text()), a.tex)
        return 0
    if a.out.exists():
        raise FileExistsError(a.out)
    d = json.loads(a.result.read_text())
    if d.get("status") != "pass":
        raise ValueError("control-reference result did not pass its own checks")
    rows = []
    for lane in d["lanes"]:
        for arm in ("primary", "robust"):
            by_partition: dict[int, list[dict]] = {}
            for e in lane["arms"][arm]:
                by_partition.setdefault(e["partition_seed"], []).append(e)
            for p, entries in sorted(by_partition.items()):
                seeds = sorted(e["prediction_seed"] for e in entries)
                if seeds != list(range(1, 11)):
                    raise ValueError(f"{lane['model']}/{lane['environment']}/{arm}/{p}: runs {seeds}")
                for c in COMPARATORS:
                    w = [e["model_macro"] - e["comparators"][c] for e in entries]
                    k = sum(v > DELTA for v in w)
                    v, up, lo = verdict(k, len(w))
                    rows.append(dict(model=lane["model"], environment=lane["environment"], arm=arm,
                                     partition=p, comparator=c, K=k, R=len(w), verdict=v,
                                     p_refuted=lo, max_W=max(w), mean_W=sum(w) / len(w)))
    counts = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    out = dict(delta=DELTA, rho=RHO, alpha=ALPHA, n_decisions=len(rows), verdict_counts=counts,
               max_K=max(r["K"] for r in rows), max_W=max(r["max_W"] for r in rows), rows=rows,
               source="batch-stratified disjoint control-reference sensitivity, five partitions")
    a.out.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    print(json.dumps({k: out[k] for k in ("n_decisions", "verdict_counts", "max_K", "max_W")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
