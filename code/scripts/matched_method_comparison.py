"""Compare ordinary exact binomial + Holm with retained FalsifyVC results.

No predictions are rescored. This post hoc analysis uses the same retained
rounded scores, estimand, thresholds, and complete 432-direction family.
Mean-excess bootstrap intervals describe a different estimand, not a competing
test of run reliability. They cannot establish superiority to rliable.
"""
from __future__ import annotations
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import numpy as np
from scipy.stats import binom
SCRIPT = Path(__file__).with_name('summarize_iclr_reliability.py')
SPEC = importlib.util.spec_from_file_location('matched_existing_summary', SCRIPT)
existing = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(existing)

def independent_holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Standard sorted step-down adjustment, retaining all supplied slots."""
    keys = sorted(pvalues, key=lambda key: (pvalues[key], key))
    raw = np.array([pvalues[key] for key in keys], dtype=float)
    if not np.isfinite(raw).all() or np.any((raw < 0) | (raw > 1)):
        raise ValueError('invalid ordinary p-value')
    adjusted = np.minimum(1.0, np.maximum.accumulate(raw * np.arange(len(raw), 0, -1)))
    return dict(zip(keys, adjusted.tolist()))

def require_close(observed, expected, label: str) -> None:
    if observed is None or expected is None:
        if observed != expected:
            raise ValueError(f'reference mismatch: {label}')
    elif not np.allclose(observed, expected, rtol=1e-12, atol=1e-14):
        raise ValueError(f'reference mismatch: {label}')

def bootstrap_summary(values: np.ndarray, indices: np.ndarray) -> dict:
    samples = values[indices].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return dict(mean_excess=float(values.mean()), ci95_low=float(low), ci95_high=float(high))

def build_report(analysis_root: Path, reference_path: Path, n_bootstrap: int=10000, seed: int=20260919) -> dict:
    if n_bootstrap < 1:
        raise ValueError('positive bootstrap count required')
    cells, _, sources = existing.load_sources(analysis_root)
    reference = existing.rel.strict_json(reference_path)
    if reference['seed_ids'] != list(existing.SEEDS):
        raise ValueError('reference seed set mismatch')
    if reference['pointwise_alpha'] != 0.0125:
        raise ValueError('reference pointwise alpha mismatch')
    if reference['simultaneous']['family_size'] != 432 or reference['simultaneous']['alpha'] != 0.05:
        raise ValueError('reference family protocol mismatch')
    if sorted((Path(p).name for p in sources)) != sorted((Path(p).name for p in reference['sources'])):
        raise ValueError('reference source identity mismatch')
    ref_outcomes = {r['id']: r for r in reference['outcomes']}
    ref_family = {r['id']: r for r in reference['family']}
    if len(ref_outcomes) != 216 or len(reference['outcomes']) != 216:
        raise ValueError('reference outcomes incomplete or duplicated')
    if len(ref_family) != 432 or len(reference['family']) != 432:
        raise ValueError('reference family incomplete or duplicated')
    outcomes, family, mean_rows = ([], [], [])
    indices = np.random.default_rng(seed).integers(0, 10, size=(n_bootstrap, 10))
    for model in existing.MODELS:
        for authority in existing.AUTHS:
            for endpoint in existing.ENDPOINTS:
                for coverage in existing.COVERAGE:
                    envs = existing.ENDPOINTS[:2] if endpoint == 'joint' else (endpoint,)
                    keys = [(model, env, coverage, authority) for env in envs]
                    values = None
                    if all((key in cells for key in keys)):
                        gaps = np.array([[cells[key]['scores'][s] - cells[key]['comparator'] for s in existing.SEEDS] for key in keys])
                        values = gaps.min(axis=0)
                    identity = dict(model=model, authority=authority, endpoint=endpoint, coverage=coverage)
                    if values is not None:
                        mean_rows.append({**identity, **bootstrap_summary(values, indices), 'seed_gaps': values.tolist(), 'estimand': 'mean of paired minimum gaps' if endpoint == 'joint' else 'mean score minus fixed comparator'})
                    for rho in existing.RHOS:
                        for delta in existing.DELTAS:
                            outcome_id = f'{model}/{authority}/{endpoint}/{coverage}/rho={rho}/delta={delta}'
                            if outcome_id not in ref_outcomes:
                                raise ValueError(f'reference outcome identity mismatch: {outcome_id}')
                            ref = ref_outcomes[outcome_id]
                            status = 'assessed' if values is not None else 'not_assessed'
                            if ref['status'] != status:
                                raise ValueError(f'reference missing status mismatch: {outcome_id}')
                            for name, value in {**identity, 'rho': rho, 'delta': delta}.items():
                                if ref[name] != value:
                                    raise ValueError(f'reference coordinate mismatch: {outcome_id}/{name}')
                            row = {**identity, 'id': outcome_id, 'rho': rho, 'delta': delta, 'status': status}
                            if values is None:
                                row.update(K=None, R=None, p_supported=None, p_refuted=None, ordinary_pointwise=None)
                            else:
                                k, n = (int((values > delta).sum()), len(values))
                                upper, lower = (float(binom.sf(k - 1, n, rho)), float(binom.cdf(k, n, rho)))
                                current = existing.rel.score_verdict(values, delta, rho)
                                for name, value in dict(K=k, R=n, W=values, p_supported=upper, p_refuted=lower).items():
                                    require_close(ref[name], value, f'{outcome_id}/{name}')
                                    require_close(current[name], value, f'current/{outcome_id}/{name}')
                                label = 'supported' if upper <= 0.0125 else 'refuted' if lower <= 0.0125 else 'inconclusive'
                                if ref['verdict'] != label or current['verdict'] != label:
                                    raise ValueError(f'reference pointwise verdict mismatch: {outcome_id}')
                                row.update(K=k, R=n, p_supported=upper, p_refuted=lower, ordinary_pointwise=label)
                            row['fvc_pointwise'] = ref['verdict']
                            outcomes.append(row)
                            for direction in ('supported', 'refuted'):
                                ident = outcome_id + '/' + direction
                                if ident not in ref_family:
                                    raise ValueError(f'reference directional identity mismatch: {ident}')
                                reference_slot = ref_family[ident]
                                if reference_slot['status'] != status or reference_slot['outcome_id'] != outcome_id:
                                    raise ValueError(f'reference directional status mismatch: {ident}')
                                raw = row['p_' + direction]
                                require_close(reference_slot['p_raw'], raw, ident + '/p_raw')
                                family.append(dict(id=ident, outcome_id=outcome_id, status=status, direction=direction, p_raw=raw))
    adjusted = independent_holm({r['id']: 1.0 if r['p_raw'] is None else r['p_raw'] for r in family})
    for slot in family:
        ident = slot['id']
        value = adjusted[ident] if slot['status'] == 'assessed' else None
        require_close(ref_family[ident]['p_holm'], value, ident + '/p_holm')
        slot['p_holm'] = value
        slot['reject'] = value <= 0.05 if value is not None else None
        if ref_family[ident]['simultaneous_reject'] != slot['reject']:
            raise ValueError(f'reference rejection mismatch: {ident}')
    for row in outcomes:
        ident = row['id']
        for direction in ('supported', 'refuted'):
            value = adjusted[ident + '/' + direction] if row['status'] == 'assessed' else None
            require_close(ref_outcomes[ident].get('p_' + direction + '_holm'), value, ident + '/p_' + direction + '_holm')
        label = None if row['status'] != 'assessed' else 'supported' if adjusted[ident + '/supported'] <= 0.05 else 'refuted' if adjusted[ident + '/refuted'] <= 0.05 else 'inconclusive'
        row.update(ordinary_holm=label, fvc_holm=ref_outcomes[ident]['simultaneous_verdict'])
        if row['fvc_holm'] != label:
            raise ValueError(f'reference simultaneous verdict mismatch: {ident}')
    paired_controls = []
    for model in existing.MODELS:
        for env in existing.ENDPOINTS[:2]:
            path = analysis_root / f"confirm_R10_{model}_{env}_{('full' if model == 'GEARS' else 'log')}.json"
            block = existing.rel.strict_json(path)['per_environment'][env]['primary']
            scores = existing.rel.validated_scores(block['model_macro'], existing.SEEDS)
            vector = np.array([scores[s] for s in existing.SEEDS])
            for comparator in ('A2', 'ridge'):
                gap = vector - float(block['comparators'][comparator])
                if not np.isfinite(gap).all():
                    raise ValueError(f'nonfinite paired-control gap: {path}/{comparator}')
                paired_controls.append(dict(model=model, endpoint=env, comparator=comparator, **bootstrap_summary(gap, indices), n_runs=10, n_targets=block['n_targets'], K_delta_0139=int((gap > 0.0139).sum())))
    main = [row for row in outcomes if row['rho'] == 0.75 and row['delta'] == 0.0139 and (row['coverage'] == 'primary')]
    return dict(schema_version='1.0', analysis_root=str(analysis_root), reference=str(reference_path), sources=sources, source_kind='retained rounded aggregate scores; no prediction rescoring', independent_implementation='scipy.stats.binom inclusive tails and NumPy sorted Holm', estimand='q=P(min over specified fixed environments(score-comparator)>delta), conditional on frozen screens and recipe', family_size=len(family), assessed_directional_slots=sum((r['status'] == 'assessed' for r in family)), outcome_count=len(outcomes), identical_pointwise=sum((r['ordinary_pointwise'] == r['fvc_pointwise'] for r in outcomes)), identical_holm=sum((r['ordinary_holm'] == r['fvc_holm'] for r in outcomes)), pointwise_counts=dict(Counter((r['ordinary_pointwise'] for r in outcomes))), holm_counts=dict(Counter((r['ordinary_holm'] for r in outcomes))), main_primary_counts=dict(n=len(main), pointwise=dict(Counter((r['ordinary_pointwise'] for r in main))), holm=dict(Counter((r['ordinary_holm'] for r in main)))), pointwise_supported_coordinates=[r['id'] for r in outcomes if r['ordinary_pointwise'] == 'supported'], conclusion='No added statistical decision benefit over matched ordinary exact binomial plus Holm. Any contribution must be supported by comparator-authority workflow and scientific findings, not a new statistical test. This analysis does not establish novelty or superiority to rliable.', bootstrap=dict(n_bootstrap=n_bootstrap, seed=seed, seed_ids=list(existing.SEEDS), pairing='one identical seed-index matrix shared by every row, including both comparators', scope='pointwise descriptive percentile intervals over training runs; fixed screens, no biological replication or simultaneous CI'), outcomes=outcomes, family=family, mean_excess=mean_rows, paired_comparator_control=paired_controls)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-bootstrap", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=20260919)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    report = build_report(args.analysis_root, args.reference, args.n_bootstrap, args.seed)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["identical_pointwise"], report["identical_holm"])
