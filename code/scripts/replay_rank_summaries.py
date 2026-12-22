"""Replay aggregation from retained target scores; no cell-level rescoring."""
import argparse
import json
from pathlib import Path
import numpy as np
from rank_metric_sensitivity import summarize

def compare(actual, expected):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError("summary fields differ")
        for key in expected:
            compare(actual[key], expected[key])
    elif isinstance(expected, (float, int)) or (isinstance(expected, list) and expected and isinstance(expected[0], (float, int))):
        if not np.allclose(actual, expected, atol=1e-12, rtol=1e-12):
            raise ValueError("summary numbers differ")
    elif actual != expected:
        raise ValueError("summary populations differ")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2] / "results"
    for model in ("GEARS", "STATE", "CPA"):
        space = "full" if model == "GEARS" else "log"
        for env in ("K562", "RPE1"):
            name = f"{model}_{env}_{space}.json"
            retained = json.loads((root / "rank" / name).read_text())
            choices = json.loads((root / "selections" / f"{env}_{space}.json").read_text())["selections"]
            if set(retained["arms"]) != {"primary", "robust"}:
                raise ValueError("coverage arms differ")
            result = {arm: summarize(value["targets"], retained["per_target"]["models"],
                                     retained["per_target"]["comparators"], choices)
                      for arm, value in retained["arms"].items()}
            compare(result, retained["arms"])
            (args.out_dir / name).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("six lanes and both coverage arms match retained summaries")

if __name__ == "__main__":
    main()
