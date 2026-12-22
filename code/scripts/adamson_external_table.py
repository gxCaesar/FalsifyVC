#!/usr/bin/env python3
"""Turn the scored Adamson v3 analysis into the manuscript table and the numbers the text quotes.

Input is the scorer's own `analysis.json` (score_adamson_external_v3.py); nothing is typed in.
For every comparator and both coverage arms it reports the comparator score, the mean run excess
with its exact range, the count K of runs whose excess clears delta, the exact binomial tails at the
registered rho, and the verdict. The verdict and tails are recomputed here from the stored run
excesses and must equal the scorer's, so a disagreement stops the build instead of reaching print.

    python3 adamson_external_table.py ANALYSIS.json --tex OUT.tex [--json OUT.json]
    python3 adamson_external_table.py --selftest
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

ORDER = ["strong_fixed", "A1", "nested_guarded", "A2", "A3"]
LABEL = {"strong_fixed": r"$A_1$ trained (primary)",
         "A1": r"$A_1$ registered",
         "nested_guarded": r"nested selection",
         "A2": r"$A_2$ selector",
         "A3": r"$A_3$ envelope"}
ARM_LABEL = {"primary": "covered", "robust": "control-filled"}


def tails(k: int, r: int, rho: float) -> tuple[float, float]:
    pmf = [math.comb(r, j) * rho ** j * (1 - rho) ** (r - j) for j in range(r + 1)]
    return sum(pmf[k:]), sum(pmf[:k + 1])


def verdict(k: int, r: int, rho: float, alpha: float) -> str:
    up, lo = tails(k, r, rho)
    if up <= alpha:
        return "supported"
    return "refuted" if lo <= alpha else "inconclusive"


def summarise(report: dict) -> dict:
    delta, rho, alpha = report["delta"], report["rho"], report["alpha"]
    seeds = [str(s) for s in report["seeds"]]
    out = {"delta": delta, "rho": rho, "alpha": alpha, "R": len(seeds),
           "training_selected_member": report.get("training_selected_member"),
           "training_selected_procedure": report.get("training_selected_procedure"),
           "n_test_targets": len(report["test_targets"]),
           "n_covered_targets": len(report["covered_targets"]),
           "uncovered": sorted(set(report["test_targets"]) - set(report["covered_targets"])),
           "rows": []}
    for arm in ("primary", "robust"):
        block = report["arms"][arm]
        for name in ORDER:
            a = block["authorities"][name]
            excess = [a["run_excess"][s] for s in seeds]
            k = sum(x > delta for x in excess)
            r = len(excess)
            up, lo = tails(k, r, rho)
            v = verdict(k, r, rho, alpha)
            if (k, r, v) != (a["K"], a["R"], a["verdict"]):
                raise ValueError(f"{arm}/{name}: recomputed {(k, r, v)} != stored "
                                 f"{(a['K'], a['R'], a['verdict'])}")
            if not (math.isclose(up, a["p_supported"], rel_tol=1e-9, abs_tol=1e-15)
                    and math.isclose(lo, a["p_refuted"], rel_tol=1e-9, abs_tol=1e-15)):
                raise ValueError(f"{arm}/{name}: tails differ from the scorer's")
            out["rows"].append({"arm": arm, "comparator": name, "n_targets": block["n_targets"],
                                "score": block["comparators"][name],
                                "mean_excess": st.mean(excess), "min_excess": min(excess),
                                "max_excess": max(excess), "K": k, "R": r,
                                "p_supported": up, "p_refuted": lo, "verdict": v})
    for name in ORDER:
        f = report["final"][name]
        prim = next(x for x in out["rows"] if x["arm"] == "primary" and x["comparator"] == name)
        rob = next(x for x in out["rows"] if x["arm"] == "robust" and x["comparator"] == name)
        combined = prim["verdict"] if prim["verdict"] == rob["verdict"] else "inconclusive"
        if f["verdict"] != combined:
            raise ValueError(f"final verdict for {name} differs from the two-arm rule")
    return out


def fmt_p(p: float) -> str:
    if p >= 1e-3:
        return f"{p:.4f}" if p < 0.9999 else "1"
    mant, exp = f"{p:.2e}".split("e")
    return rf"${mant}\times10^{{{int(exp)}}}$"


def to_tex(s: dict) -> str:
    lines = [r"\begin{tabular}{llrrrrrl}", r"\toprule",
             r"Arm & Comparator & $s(c)$ & $\bar W$ & $K/R$ & $p_+$ & $p_-$ & Verdict \\",
             r"\midrule"]
    for i, row in enumerate(s["rows"]):
        if i and row["arm"] != s["rows"][i - 1]["arm"]:
            lines.append(r"\midrule")
        arm = f"{ARM_LABEL[row['arm']]} ({row['n_targets']})" if row["comparator"] == ORDER[0] else ""
        lines.append(f"{arm} & {LABEL[row['comparator']]} & {row['score']:.4f} & "
                     f"${row['mean_excess']:+.4f}$ & {row['K']}/{row['R']} & "
                     f"{fmt_p(row['p_supported'])} & {fmt_p(row['p_refuted'])} & {row['verdict']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _selftest() -> None:
    import random
    rng = random.Random(0)
    seeds = list(range(1001, 1031))
    def auth(excess, delta=0.0139, rho=0.75, alpha=0.0125):
        k = sum(x > delta for x in excess)
        up, lo = tails(k, 30, rho)
        return {"K": k, "R": 30, "verdict": verdict(k, 30, rho, alpha), "p_supported": up,
                "p_refuted": lo, "run_excess": {str(s): x for s, x in zip(seeds, excess)}}
    arms = {}
    for arm, n in (("primary", 15), ("robust", 16)):
        comps, auths = {}, {}
        for j, name in enumerate(ORDER):
            base = [0.05, -0.02, 0.03, 0.02, -0.3][j]
            ex = [base + rng.gauss(0, 0.01) for _ in seeds]
            comps[name] = 0.3 + 0.01 * j
            auths[name] = auth(ex)
        arms[arm] = {"n_targets": n, "comparators": comps, "authorities": auths}
    final = {}
    for name in ORDER:
        a, b = arms["primary"]["authorities"][name]["verdict"], arms["robust"]["authorities"][name]["verdict"]
        final[name] = {"verdict": a if a == b else "inconclusive"}
    rep = {"delta": 0.0139, "rho": 0.75, "alpha": 0.0125, "seeds": seeds,
           "test_targets": [f"T{i}" for i in range(16)],
           "covered_targets": [f"T{i}" for i in range(15)], "arms": arms, "final": final}
    s = summarise(rep)
    assert len(s["rows"]) == 10 and s["uncovered"] == ["T15"]
    # Known answers for the exact rule at R=30: support needs K>=28 (upper tail 0.010596 at 28,
    # 0.037449 at 27) and refutation K<=16 (lower tail 0.008179 at 16, 0.021594 at 17).
    assert verdict(28, 30, 0.75, 0.0125) == "supported" and verdict(27, 30, 0.75, 0.0125) != "supported"
    assert verdict(16, 30, 0.75, 0.0125) == "refuted" and verdict(17, 30, 0.75, 0.0125) == "inconclusive"
    assert abs(tails(30, 30, 0.75)[0] - 0.75 ** 30) < 1e-15
    # A tampered stored count must stop the build.
    rep["arms"]["primary"]["authorities"]["A1"]["K"] += 1
    try:
        summarise(rep)
    except ValueError:
        pass
    else:
        raise AssertionError("tampered K was not caught")
    print(to_tex(s).splitlines()[4])
    print("selftest passed")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("analysis", nargs="?", type=Path)
    ap.add_argument("--tex", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
        return 0
    s = summarise(json.loads(a.analysis.read_text()))
    if a.tex:
        a.tex.write_text(to_tex(s))
    if a.json:
        a.json.write_text(json.dumps(s, indent=2) + "\n")
    print(json.dumps({k: v for k, v in s.items() if k != "rows"}, indent=2))
    for row in s["rows"]:
        print(f"{row['arm']:8s} {row['comparator']:15s} n={row['n_targets']} s={row['score']:.6f} "
              f"mean={row['mean_excess']:+.6f} [{row['min_excess']:+.6f},{row['max_excess']:+.6f}] "
              f"K={row['K']}/{row['R']} p+={row['p_supported']:.6g} p-={row['p_refuted']:.6g} {row['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
