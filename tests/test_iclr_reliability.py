"""Focused contracts for the ICLR offline inference and fixed simultaneous family."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

STAGED = Path(__file__).resolve().parents[1]


def module(name, relative):
    spec = importlib.util.spec_from_file_location(name, STAGED / relative)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


rel = module('test_reliability_module', 'code/bioagentvc/iclr_reliability.py')
summary = module('test_reliability_summary', 'code/scripts/summarize_iclr_reliability.py')
authority = module('test_authority_module', 'code/scripts/confirmatory_authority.py')


class TailsAndSeeds(unittest.TestCase):
    def test_nonhalf_known_answers_and_wrong_tail_mutation(self):
        upper, lower = rel.binomial_tails(0, 2, .75)
        self.assertEqual(upper, 1.)
        self.assertEqual(lower, .0625)
        mutated_lower = rel.binomial_tails(2, 2, .75)[0]
        self.assertEqual(mutated_lower, .5625)
        self.assertNotAlmostEqual(lower, mutated_lower)
        self.assertEqual(rel.binomial_tails(1, 2, .75), (.9375,.4375))

    def test_primary_cannot_inherit_secondary_support(self):
        self.assertEqual(rel.verdict(10,10,.75)['verdict'],'inconclusive')
        self.assertEqual(rel.verdict(10,10,.5)['verdict'],'supported')
        self.assertAlmostEqual(rel.verdict(0,10,.75)['p_refuted'], .25**10)
        self.assertEqual(authority.verdict(10,10)[0],'inconclusive')
        self.assertEqual(authority.verdict(10,10,rho=.5)[0],'supported')

    def test_ties_are_failures_not_removed(self):
        out=rel.score_verdict([.1,.1,.2], .1, .75)
        self.assertEqual((out['K'],out['R'],out['ties_at_delta']),(1,3,2))

    def test_strict_seed_identity_and_nonfinite(self):
        for bad in ([1,1],[],[0],[True]):
            with self.assertRaises(ValueError):rel.validate_seeds(bad)
        with self.assertRaises(ValueError):rel.validated_scores({'1':0},[1,2])
        with self.assertRaises(ValueError):rel.validated_scores({'01':0,'1':0},[1])
        with self.assertRaises(ValueError):rel.validated_scores({'1':float('nan')},[1])
        # Preserve the registered per-target metric floor; aggregation inputs remain strict.
        self.assertEqual(authority._per_pert({'per_perturbation':{
            'undefined':{'pdcorr':float('nan')}, 'infinite':{'pdcorr':float('inf')},
            'identity':{'pdcorr':0.}, 'finite':{'pdcorr':.2}}}),
            {'undefined':-1., 'infinite':-1., 'identity':0., 'finite':.2})
        with self.assertRaises(ValueError):
            authority.analyse(Path('/unused'), 'GEARS', ['K562'], [1,1], Path('/unused'), .0139)

    def test_joint_pairs_by_seed_not_input_order(self):
        out=rel.paired_minimum({'a':{'2':.8,'1':.1},'b':{'1':.9,'2':-.2}},[1,2])
        self.assertEqual(out,{1:.1,2:-.2})
        with self.assertRaises(ValueError):
            rel.paired_minimum({'a':{'1':.1},'b':{'1':.1,'2':.2}},[1,2])

    def test_duplicate_json_keys_and_nan_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'input.json'
            for content in ('{"1":0,"1":1}', '{"1":NaN}'):
                p.write_text(content)
                with self.assertRaises(ValueError):rel.strict_json(p)


class InferenceContracts(unittest.TestCase):
    def test_cache_override_retains_environment_and_value_space(self):
        captured=[]
        fake=SimpleNamespace(A1_FIXED=authority.A1_FIXED,FAMILY_B=authority.FAMILY_B,METRIC=authority.METRIC,
                             out_of_fold_labels=lambda ds,cache_path: (captured.append(cache_path) or {'t':'identity'},{},{}),
                             features=lambda ds,targets:(np.ones((len(targets),2)),[True]*len(targets)),
                             standardise=lambda a,b:(a,b,[0,1],[]),
                             knn_choose=lambda a,b,c,d,targets:{t:'identity' for t in targets})
        with tempfile.TemporaryDirectory() as tmp, patch.dict('sys.modules',{'authority_a2_selector':fake}):
            cache=Path(tmp)/'new-cache'
            result,_=authority.a2_scores(Path(tmp),object(),{'identity':{'t':0}},['t'],'K562','full',cache)
            self.assertEqual(result,{'t':0})
            self.assertEqual(captured,[str(cache/'a2_oof_cache_K562_full.npz')])

    def test_target_export_reuses_scores_without_rescoring(self):
        package=ModuleType('bioagentvc');package.__path__=[]
        modules={'bioagentvc':package,
                 'bioagentvc.data':SimpleNamespace(load_dataset=lambda path:object()),
                 'bioagentvc.baselines':SimpleNamespace(fit_predictor=lambda *a:None),
                 'bioagentvc.metrics':SimpleNamespace(evaluate_prediction_report=lambda *a:None)}
        comp={name:{'t':.1} for name in authority.FAMILY_B}
        with tempfile.TemporaryDirectory() as tmp, patch.dict('sys.modules',modules):
            root=Path(tmp)
            data=root/'experiments/real/replogle_K562_full.npz';data.parent.mkdir(parents=True);data.touch()
            for seed in [1,2]:
                p=root/f'runs/K562/GEARS/seed{seed}/prediction_profiles.npz';p.parent.mkdir(parents=True);p.touch()
            with patch.object(authority,'comparator_scores',return_value=comp) as comparator_call, \
                 patch.object(authority,'model_scores',return_value=({'t':.23456789},{'t'})) as model_call:
                result=authority.analyse(root,'GEARS',['K562'],[1,2],root/'runs',.0139,
                                         with_a2=False,export_target_scores=True)
            self.assertEqual(comparator_call.call_count,1)
            self.assertEqual(model_call.call_count,2)
            self.assertEqual(result['target_scores']['per_environment']['K562']['model_scores'][1]['t'],.23456789)
            self.assertEqual(result['rho'],.75)

    def test_holm_missing_slots_not_dropped(self):
        rows=[{'id':str(i),'status':'not_assessed','p_raw':None} for i in range(432)]
        rows[0]={'id':'0','status':'assessed','p_raw':.001}
        out=rel.complete_holm(rows)
        self.assertAlmostEqual(out[0]['p_holm'],.432)
        self.assertFalse(out[0]['simultaneous_reject'])
        self.assertIsNone(out[1]['p_holm'])
        with self.assertRaises(ValueError):rel.complete_holm(rows[:-1])
        rows[-1]['id']='0'
        with self.assertRaises(ValueError):rel.complete_holm(rows)

    def test_improvement_ties_and_paired_bootstrap(self):
        x=np.asarray([[1,-1],[-1,1]])
        out=rel.probability_improvement(x,n_bootstrap=1000)
        self.assertEqual(out['estimate'],.5)
        self.assertEqual(out['ci95_percentile'],[.5,.5])
        self.assertEqual(rel.probability_improvement([0,0],n_bootstrap=10)['estimate'],.5)
        self.assertEqual(rel.score_verdict([0,0],0,.5)['K'],0)

    def test_analytic_power_sums_and_boundary(self):
        out=rel.analytic_power(10,.75,.0139,[.75,.9])
        self.assertFalse(any(r['verdict']=='supported' for r in out['count_table']))
        for row in out['power']:
            self.assertAlmostEqual(sum(row[k] for k in ('supported','refuted','inconclusive')),1.)
        null=out['power'][0]
        self.assertLessEqual(null['supported']+null['refuted'],2*.0125)

    def test_missing_a2_preserves_all_432_hypotheses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for model in summary.MODELS:
                for env in ('K562','RPE1'):
                    block={'n_targets':2,'comparators':{'A1':.2,'A3':.3},
                           'model_macro':{str(s):.1 for s in range(1,11)}}
                    payload={'model':model,'environments':[env],'delta':.0139,'alpha':.0125,
                             'seeds':list(range(1,11)),'per_environment':{env:{'primary':block,'robust':block}},
                             'arms':{'retained':'unchanged'},'final':{}}
                    variant='full' if model=='GEARS' else 'log'
                    (root/f'confirm_R10_{model}_{env}_{variant}.json').write_text(json.dumps(payload))
            report=summary.build_report(root,n_bootstrap=10)
            self.assertEqual(len(report['family']),432)
            self.assertEqual(sum(r['status']=='not_assessed' for r in report['family']),144)
            self.assertEqual(report['legacy_pointwise'][0]['arms'],{'retained':'unchanged'})
            joint=[r for r in report['outcomes'] if r['endpoint']=='joint' and r['authority']=='A1']
            self.assertTrue(all(r['R']==10 for r in joint))


if __name__=='__main__':
    unittest.main()
