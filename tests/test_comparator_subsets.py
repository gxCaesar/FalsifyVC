import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / "code/scripts/describe_comparator_subsets.py"
spec = importlib.util.spec_from_file_location("subsets", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ComparatorSubsetTests(unittest.TestCase):
    def test_complete_subsets_keep_targetwise_max_and_ladder(self):
        family = {b: {"a": 0., "b": 0.} for b in module.FAMILY}
        family["mean_shift"] = {"a": 1., "b": 0.}
        family["ridge"] = {"a": 0., "b": 1.}
        model = {"1": {"a": .5, "b": .5}, "2": {"a": .75, "b": .75}}
        rows = module.describe(family, model, [1, 2], .0139)
        self.assertEqual(len(rows), 63)
        self.assertEqual(sum(x["display_ladder"] for x in rows), 6)
        self.assertEqual(rows[-1]["comparator_macro"], 1.)
        self.assertEqual(rows[-1]["K"], 0)
        with self.assertRaisesRegex(ValueError, "populations"):
            module.describe(family, {"1": {"a": .5}}, [1], .0139)
        with self.assertRaisesRegex(ValueError, "seeds"):
            module.describe(family, model, [1, 1], .0139)

    def test_export_coverage_and_joint_pairing(self):
        family = {b: {"a": 0., "b": 0.} for b in module.FAMILY}
        first = dict(variant="full", primary_targets=["a"], robust_targets=["a", "b"],
                     comparator_scores=family,
                     model_scores={"1": {"a": .5, "b": -.5}, "2": {"a": -.2, "b": -.2}})
        second = dict(first, model_scores={"1": {"a": -.3, "b": -.3},
                                          "2": {"a": .8, "b": .8}})
        result = module.describe_export(dict(seeds=[1, 2], family_members=module.FAMILY,
                                             per_environment=dict(K562=first, RPE1=second)), .0139)
        self.assertEqual(result["joint/primary"]["subsets"][0]["W"], {"1": -.3, "2": -.2})
        self.assertEqual(result["K562/primary"]["subsets"][0]["K"], 1)
        self.assertEqual(result["K562/robust"]["subsets"][0]["K"], 0)
        second["model_scores"] = {"2": {"a": .8, "b": .8}}
        with self.assertRaisesRegex(ValueError, "seeds"):
            module.describe_export(dict(seeds=[1, 2], family_members=module.FAMILY,
                                        per_environment=dict(K562=first, RPE1=second)), .0139)
