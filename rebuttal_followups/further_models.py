"""Write further_models_table.tex and further_models_summary.json from the scored DeSCOPE and scGPT runs.

Inputs: data/descope_analysis.json (Replogle multi-split, 24 runs) and data/scgpt_analysis.json
(Adamson multi-split, 12 runs). Both files and their expected comparator keys are required; missing
inputs abort before writing outputs.
"""
from pathlib import Path
import json
import statistics as st
import sys

HERE = Path(__file__).resolve().parent
COMPUTE = HERE / "data"
ROWS = [("strong_fixed", r"$A_1$ training-selected"), ("A1", r"$A_1$ registered"), ("linear", "linear gene embedding"),
        ("A2", r"$A_2$ selector"), ("nested_guarded", "nested selection"), ("A3", r"$A_3$ envelope")]
KEY = "{screen}|delta=0.0139,rho=0.75"


def num(x):
    return f"${x:+.3f}$".replace("+-", "-")


def block(lines, summary, model, analysis, screens, R):
    for screen in screens:
        dec = analysis["decisions"][KEY.format(screen=screen)]
        runs = analysis["per_split"][screen]
        if len(runs) != R:
            sys.exit(f"{model} {screen}: expected {R} runs, found {len(runs)}")
        lines.append(r"\multicolumn{7}{l}{" + f"{model}, {screen}, $R={R}$" + r"} \\")
        for key, label in ROWS:
            if key not in dec:
                continue
            p, r = dec[key]["primary"], dec[key]["robust"]
            lines.append(f"{label} & {p['K']}/{R} & {r['K']}/{R} & {num(p['mean_excess'])} & {num(p['min_excess'])} & "
                         f"{num(p['max_excess'])} & {dec[key]['final']} \\\\")
        # Model minus GEARS on one common target set: every test target, missing predictions filled with controls.
        # The covered-arm difference would compare means over different target sets when coverage differs.
        diffs = [s["minus_gears_model_score"]["robust"] for s in runs]
        lines.append(r"\multicolumn{7}{l}{" + f"{model} minus GEARS on the same split: median {num(st.median(diffs))}, "
                     f"range {num(min(diffs))} to {num(max(diffs))}, higher in {sum(d > 0 for d in diffs)} of {R}" + r"} \\")
        cov = [len(s["covered_targets"]) for s in runs]
        n_t = {len(s["test_targets"]) for s in runs}
        summary[f"{model}|{screen}"] = dict(
            R=R, verdicts={k: dec[k]["final"] for k, _ in ROWS if k in dec},
            K={k: (dec[k]["primary"]["K"], dec[k]["robust"]["K"]) for k, _ in ROWS if k in dec},
            mean_excess={k: dec[k]["primary"]["mean_excess"] for k, _ in ROWS if k in dec},
            min_excess={k: dec[k]["primary"]["min_excess"] for k, _ in ROWS if k in dec},
            max_excess={k: dec[k]["primary"]["max_excess"] for k, _ in ROWS if k in dec},
            minus_gears=dict(median=st.median(diffs), min=min(diffs), max=max(diffs), n_higher=sum(d > 0 for d in diffs)),
            covered_targets=dict(min=min(cov), max=max(cov), test_targets=sorted(n_t)))
        lines.append(r"\midrule")


def main():
    lines, summary = [], {}
    descope_path = COMPUTE / "descope_analysis.json"
    sc_path = COMPUTE / "scgpt_analysis.json"
    if not descope_path.is_file():
        sys.exit(f"missing required input: {descope_path}")
    if not sc_path.is_file():
        sys.exit(f"missing required input: {sc_path}")
    descope = json.loads(descope_path.read_text(encoding="utf-8"))
    assert all("0.00e+00" in v for v in descope["anchors"].values()), descope["anchors"]
    scgpt = json.loads(sc_path.read_text(encoding="utf-8"))
    for screen, req in (("K562", {k for k, _ in ROWS}), ("RPE1", {k for k, _ in ROWS})):
        got = set(descope["decisions"][KEY.format(screen=screen)].keys())
        if not req.issubset(got):
            sys.exit(f"DeSCOPE {screen}: missing comparators {sorted(req - got)}")
    req_sc = {k for k, _ in ROWS if k != "linear"}
    got_sc = set(scgpt["decisions"][KEY.format(screen="Adamson")].keys())
    if not req_sc.issubset(got_sc):
        sys.exit(f"scGPT Adamson: missing comparators {sorted(req_sc - got_sc)}")
    block(lines, summary, "DeSCOPE", descope, ("K562", "RPE1"), 12)
    block(lines, summary, "scGPT", scgpt, ("Adamson",), scgpt["n_runs"]["Adamson"])
    if lines[-1] == r"\midrule":
        lines.pop()
    (HERE / "further_models_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (HERE / "further_models_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
