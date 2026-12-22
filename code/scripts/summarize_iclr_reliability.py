#!/usr/bin/env python3
"""Offline analysis of retained scores; never loads predictions or test data."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

# Also works in a staged overlay without importing the canonical regular package.
MODULE = Path(__file__).resolve().parents[1] / 'bioagentvc' / 'iclr_reliability.py'
spec = importlib.util.spec_from_file_location('iclr_reliability_local', MODULE)
rel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rel)

MODELS = ('GEARS', 'STATE', 'CPA')
AUTHS = ('A1', 'A2', 'A3')
ENDPOINTS = ('K562', 'RPE1', 'joint')
COVERAGE = ('primary', 'robust')
RHOS = (.75, .5)
DELTAS = (.0139, .0346)
SEEDS = tuple(range(1, 11))


def load_sources(root: Path):
    cells, legacy, sources = {}, [], []
    for model in MODELS:
        for env in ENDPOINTS[:2]:
            variant = 'full' if model == 'GEARS' else 'log'
            name = f'confirm_R10_{model}_{env}_{variant}.json'
            p = root / name
            base = rel.strict_json(p)
            inputs = [(p, base)]
            a2 = root / f'a2_{model}_{env}_{variant}.json'
            if a2.is_file():
                inputs.append((a2, rel.strict_json(a2)))
            for path, data in inputs:
                if data['model'] != model or data['environments'] != [env]:
                    raise ValueError(f'identity mismatch: {path}')
                if rel.validate_seeds(data['seeds']) != SEEDS:
                    raise ValueError(f'incomplete campaign: {path}')
                if data['delta'] != .0139 or data['alpha'] != .0125:
                    raise ValueError(f'unexpected retained protocol: {path}')
                source_rho = data.get('rho', .5)
                if source_rho not in RHOS:
                    raise ValueError(f'unexpected source rho: {path}')
                legacy.append({'source': str(path), 'rho': source_rho,
                               'role': 'main' if source_rho == .75 else 'secondary',
                               'label': 'source pointwise output; not global FWER',
                               'arms': data['arms'], 'final': data['final']})
                sources.append(str(path))
                for coverage in COVERAGE:
                    block = data['per_environment'][env][coverage]
                    scores = rel.validated_scores(block['model_macro'], SEEDS)
                    for auth in AUTHS:
                        if auth not in block['comparators']:
                            continue
                        comparator = float(block['comparators'][auth])
                        if not math.isfinite(comparator):
                            raise ValueError('nonfinite comparator')
                        key = (model, env, coverage, auth)
                        item = {'scores': scores, 'comparator': comparator,
                                'n_targets': block['n_targets'], 'source': str(path)}
                        if key in cells and (cells[key]['scores'] != scores or cells[key]['comparator'] != comparator):
                            raise ValueError(f'conflicting overlapping source: {key}')
                        cells[key] = item
    return cells, legacy, sources


def endpoint_values(cells, model, auth, endpoint, coverage):
    envs = ENDPOINTS[:2] if endpoint == 'joint' else (endpoint,)
    if any((model,e,coverage,auth) not in cells for e in envs):
        return None
    differences = {e: {s: cells[model,e,coverage,auth]['scores'][s] - cells[model,e,coverage,auth]['comparator']
                       for s in SEEDS} for e in envs}
    values = rel.paired_minimum(differences, SEEDS)
    return [values[s] for s in SEEDS]


def build_report(root: Path, n_bootstrap: int = 10000):
    cells, legacy, sources = load_sources(root)
    outcomes, family, improvements = [], [], []
    for model in MODELS:
        for auth in AUTHS:
            for endpoint in ENDPOINTS:
                for coverage in COVERAGE:
                    values = endpoint_values(cells,model,auth,endpoint,coverage)
                    identity = dict(model=model,authority=auth,endpoint=endpoint,coverage=coverage)
                    if values is not None:
                        pi = rel.probability_improvement(values,n_bootstrap=n_bootstrap)
                        if endpoint == 'joint':
                            pi.update(n_fixed_environments=2,
                                      estimand='P(min_environment(score-comparator)>0) + 0.5 P(min_gap=0); not mean-over-environment PI',
                                      aggregation='minimum before sign; same paired seed in both environments')
                        improvements.append({**identity, **pi})
                    for rho in RHOS:
                        for delta in DELTAS:
                            key = f'{model}/{auth}/{endpoint}/{coverage}/rho={rho}/delta={delta}'
                            row = {**identity, 'id':key, 'rho':rho, 'rho_role':'main' if rho==.75 else 'secondary',
                                   'delta':delta, 'delta_role':'main' if delta==.0139 else 'sensitivity',
                                   'status':'assessed' if values is not None else 'not_assessed'}
                            if values is None:
                                row.update(K=None,R=None,verdict=None,W=None,reason='required authority/environment score artifact absent')
                            else:
                                row.update(rel.score_verdict(values,delta,rho))
                            outcomes.append(row)
                            for direction in ('supported','refuted'):
                                family.append({**identity,'id':key+'/'+direction,'outcome_id':key,
                                               'rho':rho,'delta':delta,'direction':direction,'status':row['status'],
                                               'p_raw':row.get('p_'+direction)})
    family = rel.complete_holm(family,432,.05)
    by_id = {r['id']:r for r in family}
    for row in outcomes:
        if row['status']=='not_assessed':
            row['simultaneous_verdict']=None
            continue
        sup,ref = [by_id[row['id']+'/'+d] for d in ('supported','refuted')]
        row['p_supported_holm'],row['p_refuted_holm']=sup['p_holm'],ref['p_holm']
        row['simultaneous_verdict']='supported' if sup['simultaneous_reject'] else 'refuted' if ref['simultaneous_reject'] else 'inconclusive'
    # Mean PI over fixed screens: paired seed resampling, no environment resampling.
    for model in MODELS:
        for auth in AUTHS:
            for coverage in COVERAGE:
                arrays = [endpoint_values(cells,model,auth,e,coverage) for e in ENDPOINTS[:2]]
                if all(x is not None for x in arrays):
                    improvements.append(dict(model=model,authority=auth,endpoint='mean_over_fixed_environments',coverage=coverage,
                                             **rel.probability_improvement(np.asarray(arrays).T,n_bootstrap=n_bootstrap)))
    return {'schema_version':'2.0','source_kind':'retained rounded aggregate scores; no prediction rescoring',
            'sources':sources,'seed_ids':list(SEEDS), 'pointwise_alpha':.0125,
            'simultaneous':{'label':'post hoc simultaneous-control sensitivity','alpha':.05,'method':'Holm',
                            'family_size':432,'definition':'2 rho x 2 delta x 3 model x 3 authority x 3 endpoint x 2 coverage x 2 direction',
                            'missing_policy':'fixed slots retained; internal p=1 only, published p=null; not an observed p-value',
                            'scope':'directional decisions across every listed coordinate; not simultaneous confidence intervals',
                            'assumptions':'valid one-sided p-values from iid training-run indicators conditional on frozen screens/recipe'},
            'outcomes':outcomes,'family':family,'legacy_pointwise':legacy,'probability_improvement':improvements,
            'analytic_calibration':[rel.analytic_power(n,rho,delta,[.1,.5,.75,.9,.95,1.])
                                    for n in (3,5,10,16,20,29,30,40) for rho in RHOS for delta in DELTAS]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-root',type=Path,required=True)
    parser.add_argument('--out-dir',type=Path,required=True)
    parser.add_argument('--n-bootstrap',type=int,default=10000)
    args=parser.parse_args()
    report=build_report(args.analysis_root,args.n_bootstrap)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    (args.out_dir/'reliability_v2.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    columns=['model','authority','endpoint','coverage','rho','delta','status','K','R','verdict',
             'p_supported','p_refuted','p_supported_holm','p_refuted_holm','simultaneous_verdict']
    with (args.out_dir/'reliability_v2.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(report['outcomes'])
    # Render from the serialized result, not a second calculation or transcribed numbers.
    saved=json.loads((args.out_dir/'reliability_v2.json').read_text())
    selected=[r for r in saved['outcomes'] if r['coverage']=='primary' and r['delta']==.0139
              and ((r['rho']==.75 and r['endpoint'] in ('K562','RPE1','joint'))
                   or (r['rho']==.5 and r['authority']=='A2' and r['endpoint']=='K562'))]
    tex=[r'\begin{tabular}{lllrrrrll}', r'\toprule',
         r'Model & Endpoint & Authority & $\rho$ & $K/R$ & $p_+$ & $p_-$ & Pointwise & Global Holm \\',r'\midrule']
    for r in selected:
        if r['status']=='not_assessed':
            vals=[r['model'],r['endpoint'],r['authority'],str(r['rho']),'--','--','--','not assessed','not assessed']
        else:
            vals=[r['model'],r['endpoint'],r['authority'],str(r['rho']),f"{r['K']}/{r['R']}",
                  f"{r['p_supported']:.4g}",f"{r['p_refuted']:.4g}",r['verdict'],r['simultaneous_verdict']]
        tex.append(' & '.join(vals)+r' \\')
    tex.extend([r'\bottomrule',r'\end{tabular}',
                '% Primary coverage; delta=0.0139. rho=.75 main, rho=.5 secondary.',
                '% Pointwise alpha=.0125. Global Holm is post hoc across all 432 fixed directional slots at alpha=.05.',
                '% Missing slots retain internal p=1 and are not assessed; neither an observed result nor a zero effect.'])
    (args.out_dir/'reliability_v2_table.tex').write_text('\n'.join(tex)+'\n')
    a2_rows=[r for r in saved['outcomes'] if r['model']=='GEARS' and r['authority']=='A2'
             and r['endpoint']=='K562' and r['coverage']=='primary']
    a2_tex=[r'\begin{tabular}{rrcrrll}',r'\toprule',
            r'$\delta$ & $\rho$ & $K/R$ & $p_+$ & Holm $p_+$ & Pointwise & Simultaneous \\',r'\midrule']
    for r in a2_rows:
        a2_tex.append(' & '.join([str(r['delta']),str(r['rho']),f"{r['K']}/{r['R']}",
                                  f"{r['p_supported']:.6g}",f"{r['p_supported_holm']:.6g}",
                                  r['verdict'],r['simultaneous_verdict']])+r' \\')
    a2_tex.extend([r'\bottomrule',r'\end{tabular}',
                   '% GEARS/K562 A2, primary coverage. rho=.75 main; rho=.5 secondary.',
                   '% Pointwise alpha=.0125; post hoc Holm alpha=.05 over the complete 432-slot family.'])
    (args.out_dir/'a2_threshold_sensitivity_table.tex').write_text('\n'.join(a2_tex)+'\n')
    joint_rows=[r for r in saved['outcomes'] if r['endpoint']=='joint' and r['coverage']=='primary'
                and r['authority'] in ('A1','A3') and r['rho']==.75 and r['delta']==.0139]
    joint_tex=[r'\begin{tabular}{llcrrl}',r'\toprule',
               r'Model & Authority & $K/R$ & $p_-$ & Holm $p_-$ & Simultaneous \\',r'\midrule']
    for r in joint_rows:
        joint_tex.append(' & '.join([r['model'],r['authority'],f"{r['K']}/{r['R']}",
                                    f"{r['p_refuted']:.6g}",f"{r['p_refuted_holm']:.6g}",
                                    r['simultaneous_verdict']])+r' \\')
    joint_tex.extend([r'\bottomrule',r'\end{tabular}',
                      '% Joint minimum across paired K562/RPE1 training seeds; primary coverage.',
                      '% Main rho=.75, delta=.0139; post hoc global Holm over 432 directional slots.'])
    (args.out_dir/'joint_reliability_table.tex').write_text('\n'.join(joint_tex)+'\n')
    print(json.dumps({'out_dir':str(args.out_dir),'family':len(report['family']),
                      'assessed':sum(r['status']=='assessed' for r in report['family']),
                      'missing':sum(r['status']=='not_assessed' for r in report['family'])}))


if __name__=='__main__':
    main()
