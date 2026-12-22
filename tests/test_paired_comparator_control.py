from __future__ import annotations

import json
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

MODULE = Path(__file__).resolve().parents[1] / "code" / "scripts" / "paired_comparator_control.py"
SPEC = importlib.util.spec_from_file_location("paired_comparator_control", MODULE)
control = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(control)


class PairedComparatorControlTests(unittest.TestCase):
    def test_comparators_share_bootstrap_indices(self):
        root = MODULE.parents[2] / "results/confirmatory_analysis"
        rows = control.read_rows(root, 10_000, 20260919)
        for a2, ridge in zip(rows[::2], rows[1::2]):
            shift = a2["comparator_score"] - ridge["comparator_score"]
            self.assertAlmostEqual(ridge["ci95_low"] - a2["ci95_low"], shift, places=12)
            self.assertAlmostEqual(ridge["ci95_high"] - a2["ci95_high"], shift, places=12)

    def test_bootstrap_is_deterministic_and_contains_constant_mean(self):
        values = np.full(10, 0.25)
        first = control.bootstrap_mean(values, 10_000, 7)
        second = control.bootstrap_mean(values, 10_000, 7)
        self.assertEqual(first, second)
        self.assertEqual(first, (0.25, 0.25))

    def test_read_rows_rejects_incomplete_seed_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for model in control.MODELS:
                for env in control.ENVS:
                    payload = {
                        "model": model,
                        "seeds": list(range(1, 10)),
                        "per_environment": {env: {"primary": {}}},
                    }
                    (root / f"confirm_R10_{model}_{env}_{control.VARIANT[model]}.json").write_text(
                        json.dumps(payload)
                    )
            with self.assertRaisesRegex(ValueError, "seed set"):
                control.read_rows(root, 10_000, 7)

    def test_tex_rows_have_latex_line_terminators(self):
        rows = []
        for model in control.MODELS:
            for env in control.ENVS:
                for comparator in ("A2", "ridge"):
                    rows.append({
                        "model": model,
                        "environment": env,
                        "comparator": comparator,
                        "comparator_score": 0.1,
                        "mean_excess": -0.2,
                        "ci95_low": -0.3,
                        "ci95_high": -0.1,
                    })
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "table.tex"
            control.write_tex(rows, path)
            data_rows = [line for line in path.read_text().splitlines() if " & K562 & " in line]
            self.assertEqual(len(data_rows), 3)
            self.assertTrue(all(line.endswith(r"\\") for line in data_rows))


if __name__ == "__main__":
    unittest.main()
