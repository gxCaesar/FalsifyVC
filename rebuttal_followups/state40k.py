"""Write state40k_table.tex and state40k_summary.json from the scored 40,000-step STATE runs.

Input: compute/FalsifyVC/state_budget/final.json, bundled in data/state_budget_final.json. Prose is written by hand after
reading the summary, because the reading rule depends on the verdicts.
"""
from pathlib import Path
import json
import statistics as st
import sys

HERE = Path(__file__).resolve().parent
FINAL = HERE / "data" / "state_budget_final.json"
d = json.loads(FINAL.read_text(encoding="utf-8"))
if d.get("anchor") is not False or d.get("status") != "post_hoc_follow_up":
    sys.exit("not a final scoring file")
ROWS = [("strong_fixed", r"$A_1$ training-selected"), ("A1", r"$A_1$ registered"), ("linear", "linear gene embedding"),
        ("A2", r"$A_2$ selector"), ("nested_guarded", "nested selection"), ("A3", r"$A_3$ envelope")]
summary, lines = {}, []
for screen in ("K562", "RPE1"):
    block = d["screens"][screen]
    if block["n_runs"] != 5:
        sys.exit(f"{screen}: expected 5 runs, found {block['n_runs']}")
    dec = block["decisions"]
    lines.append(r"\multicolumn{7}{l}{" + screen + r", $R=5$} \\")
    for key, label in ROWS:
        p, r = dec[key]["primary"], dec[key]["robust"]
        lines.append(f"{label} & {p['K']}/5 & {r['K']}/5 & ${p['mean_excess']:+.3f}$ & ${p['min_excess']:+.3f}$ & "
                     f"${p['max_excess']:+.3f}$ & {dec[key]['final']} \\\\")
    diffs = [v["difference"] for v in block["paired_with_4000_steps"].values()]
    lines.append(r"\multicolumn{7}{l}{40{,}000 minus 4{,}000 steps, same seed: mean $" + f"{st.mean(diffs):+.3f}" +
                 r"$, range $" + f"{min(diffs):+.3f}$ to ${max(diffs):+.3f}" + r"$, $n=5$} \\")
    if screen == "K562":
        lines.append(r"\midrule")
    summary[screen] = dict(verdicts={k: dec[k]["final"] for k, _ in ROWS},
                           K={k: (dec[k]["primary"]["K"], dec[k]["robust"]["K"]) for k, _ in ROWS},
                           mean_excess={k: dec[k]["primary"]["mean_excess"] for k, _ in ROWS},
                           max_excess={k: dec[k]["primary"]["max_excess"] for k, _ in ROWS},
                           paired_mean=st.mean(diffs), paired_min=min(diffs), paired_max=max(diffs),
                           model_40000={s: v["model_40000"] for s, v in block["paired_with_4000_steps"].items()})
(HERE / "state40k_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
(HERE / "state40k_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=1))
