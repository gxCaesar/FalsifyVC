"""Describe every nonempty subset of the fixed six-comparator family.

Input is the target-score export from confirmatory_authority.py, without fitting
or reading cell-level truth. Outputs are explicitly post hoc and descriptive.
No p-values or simultaneous guarantees are attached to the 63 subset curves.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

FAMILY = ["identity", "mean_shift", "pseudobulk_delta", "ridge",
          "expression_magnitude", "cell_cycle"]


def describe(family_scores, model_scores, seeds, delta):
    import math
    if not math.isfinite(delta) or delta < 0:
        raise ValueError("delta must be finite and nonnegative")
    if set(family_scores) != set(FAMILY):
        raise ValueError("expected the fixed six-member family")
    targets = sorted(next(iter(family_scores.values())))
    if not targets:
        raise ValueError("empty target population")
    for values in list(family_scores.values()) + list(model_scores.values()):
        if sorted(values) != targets:
            raise ValueError("different target populations")
        if any(not math.isfinite(v) or not -1 <= v <= 1 for v in values.values()):
            raise ValueError("invalid target score")
    if not seeds or len(seeds) != len(set(seeds)) or set(map(str, seeds)) != set(model_scores):
        raise ValueError("missing or duplicate run seeds")
    rows = []
    for size in range(1, 7):
        for members in itertools.combinations(FAMILY, size):
            envelope = {t: max(family_scores[b][t] for b in members) for t in targets}
            baseline = sum(envelope.values()) / len(targets)
            margins = {str(seed): sum(model_scores[str(seed)].values()) / len(targets) - baseline
                       for seed in seeds}
            rows.append(dict(members=list(members), n_targets=len(targets),
                             comparator_macro=baseline, W=margins,
                             K=sum(v > delta for v in margins.values()),
                             R=len(seeds), delta=delta,
                             display_ladder=list(members) == FAMILY[:size]))
    # A mathematical construction checked on the actual exported populations.
    keyed = {frozenset(x["members"]): x for x in rows}
    for members, row in keyed.items():
        for add in set(FAMILY) - members:
            larger = keyed[members | {add}]
            if larger["comparator_macro"] + 1e-12 < row["comparator_macro"]:
                raise ValueError("cumulative maximum decreased")
    return rows


def describe_export(payload, delta):
    """Read the scorer's actual export; keep coverage and value spaces separate."""
    seeds = payload["seeds"]
    if payload["family_members"] != FAMILY:
        raise ValueError("export family differs from frozen family")
    environments = payload["per_environment"]
    if not environments:
        raise ValueError("empty environment set")
    populations = {}
    for coverage in ("primary", "robust"):
        by_environment = {}
        for env, block in environments.items():
            targets = block[coverage + "_targets"]
            if len(targets) != len(set(targets)):
                raise ValueError("duplicate coverage targets")
            def restrict(values):
                return {name: {t: scores[t] for t in targets}
                        for name, scores in values.items()}
            rows = describe(restrict(block["comparator_scores"]),
                            restrict(block["model_scores"]), seeds, delta)
            by_environment[env] = rows
            populations[env + "/" + coverage] = dict(
                variant=block["variant"], targets=targets, subsets=rows)
        if len(environments) > 1:
            joint = []
            for index in range(63):
                rows = [values[index] for values in by_environment.values()]
                if any(row["members"] != rows[0]["members"] for row in rows):
                    raise ValueError("different subset alignment")
                margins = {str(s): min(row["W"][str(s)] for row in rows) for s in seeds}
                joint.append(dict(members=rows[0]["members"], W=margins,
                                  K=sum(w > delta for w in margins.values()), R=len(seeds),
                                  delta=delta, display_ladder=rows[0]["display_ladder"]))
            populations["joint/" + coverage] = dict(
                pairing="same seed id; minimum of environment-specific margins",
                environments=list(environments), subsets=joint)
    return populations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="confirmatory scorer target export, or one-population flat score JSON")
    parser.add_argument("--delta", type=float, default=0.0139)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("output exists; use a new output path")
    payload = json.loads(args.input.read_text())
    populations = describe_export(payload, args.delta) if "per_environment" in payload else {
        "single": dict(subsets=describe(payload["family_scores"], payload["model_scores"],
                                       payload["seeds"], args.delta))}
    result = dict(status="completed", interpretation="post hoc descriptive subset analysis",
                  input=str(args.input.resolve()), family=FAMILY,
                  cumulative_order=FAMILY, subset_count=63, populations=populations,
                  inference="none; do not treat A1/A2/A3 as ordered rungs")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
