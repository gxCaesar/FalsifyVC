#!/usr/bin/env python3
"""Apply the run-level rule to the linear baseline's runs.

Comparator scores and selections are the campaign's retained ones: raw-count comparators from the
GEARS per-target file, log-scale comparators from the STATE per-target file, and the frozen
selections for A2, the training-selected member and nested selection. The primary arm scores the
held-out targets whose gene is in the panel, the second arm all held-out targets.

    python3 linear_runs_table.py linear_runs.json results --out out.json --tex out.tex
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

DELTAS, RHOS, ALPHA, EXPECTED_R = (0.0139, 0.0346), (0.75, 0.5), 0.0125, 30
AUTHORITIES = (("A1", r"$A_1$ registered"), ("strong_fixed", "training-selected"),
               ("A2", r"$A_2$"), ("nested_guarded", "nested"), ("A3", r"$A_3$"))
SOURCE = {"full": "GEARS", "log": "STATE"}


def tails(k: int, r: int, rho: float) -> tuple[float, float]:
    pmf = [math.comb(r, j) * rho ** j * (1 - rho) ** (r - j) for j in range(r + 1)]
    return sum(pmf[k:]), sum(pmf[:k + 1])


def decide(k: int, r: int, rho: float) -> str:
    up, lo = tails(k, r, rho)
    return "supported" if up <= ALPHA else "refuted" if lo <= ALPHA else "inconclusive"


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path)
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tex", type=Path, required=True)
    a = ap.parse_args()
    runs = json.loads(a.runs.read_text())["datasets"]
    out, lines = {}, [r"\begin{tabular}{llccccc}", r"\toprule",
                      "Screen & Scale & " + " & ".join(lab for _, lab in AUTHORITIES) + r" \\", r"\midrule"]
    for key in ("K562_full", "RPE1_full", "K562_log", "RPE1_log"):
        env, space = key.split("_")
        d = runs[key]
        ret = json.loads((a.results / "per_target_scores" / f"{SOURCE[space]}_{key}.json").read_text())
        comp = ret["per_environment"][env]["comparator_scores"]
        if set(ret["per_environment"][env]["robust_targets"]) != set(d["targets"]):
            raise ValueError(f"{key}: target populations differ")
        sel = json.loads((a.results / "selections" / f"{key}.json").read_text())["selections"]
        fam = list(comp)

        def comparator(name: str, t: str) -> float:
            if name == "A1":
                return comp["pseudobulk_delta"][t]
            if name == "A3":
                return max(comp[b][t] for b in fam)
            return comp[sel["original_a2" if name == "A2" else name][t]][t]

        block = {}
        run_ids = list(d["per_target"].keys())
        if len(run_ids) != EXPECTED_R or len(set(run_ids)) != EXPECTED_R:
            raise ValueError(f"{key}: expected {EXPECTED_R} unique runs, got {len(run_ids)}")
        r_count = len(run_ids)
        for name, _ in AUTHORITIES:
            res = {}
            for arm, ts in (("primary", d["in_panel"]), ("robust", d["targets"])):
                c = mean(comparator(name, t) for t in ts)
                w = [mean(scores[t] for t in ts) - c for scores in d["per_target"].values()]
                res[arm] = dict(n_targets=len(ts), comparator=c, mean_W=mean(w), min_W=min(w), max_W=max(w),
                                sd_W=(sum((x - mean(w)) ** 2 for x in w) / (len(w) - 1)) ** 0.5, W=w,
                                decisions={f"delta={dl},rho={rh}": dict(
                                    K=sum(v > dl for v in w), R=len(w),
                                    verdict=decide(sum(v > dl for v in w), len(w), rh),
                                    p_supported=tails(sum(v > dl for v in w), len(w), rh)[0],
                                    p_refuted=tails(sum(v > dl for v in w), len(w), rh)[1])
                                    for dl in DELTAS for rh in RHOS})
            prim = res["primary"]["decisions"]["delta=0.0139,rho=0.75"]
            rob = res["robust"]["decisions"]["delta=0.0139,rho=0.75"]
            res["final"] = prim["verdict"] if prim["verdict"] == rob["verdict"] else "inconclusive"
            block[name] = res
            print(key, name, f"K={prim['K']}/{rob['K']}", res["final"], f"meanW={res['primary']['mean_W']:+.4f}",
                  f"sd={res['primary']['sd_W']:.4f}", f"s(c)={res['primary']['comparator']:.4f}")
        out[key] = block
        sign = {"supported": "$+$", "refuted": "$-$", "inconclusive": "?"}
        cells = [f"{block[n]['primary']['decisions']['delta=0.0139,rho=0.75']['K']}/{r_count} "
                 f"{sign[block[n]['final']]}" for n, _ in AUTHORITIES]
        lines.append(f"{env} & {'raw' if space == 'full' else 'log'} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    a.out.write_text(json.dumps(dict(schema_version=1, alpha=ALPHA, datasets=out), indent=1) + "\n")
    a.tex.write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
