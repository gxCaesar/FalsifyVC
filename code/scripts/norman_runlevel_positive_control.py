#!/usr/bin/env python3
"""Run-level positive control on the Norman screen.

A random-feature ridge head predicts each held-out perturbation's mean shift from the sum of its
genes' random 512-dimensional embeddings, fitted on the training perturbations. Each of R runs
draws a fresh embedding table, so runs differ only in the random feature map. The earlier study
found, with one fixed table, that this head clears the registered comparator family by a wide
margin on Norman and that registering an additive-identity baseline removes the advantage.

This script scores the head at the run level under the FalsifyVC rule against four comparators:

  C1  registered fixed comparator A1 (pseudobulk-delta);
  C2  per-target envelope A3 over the registered six-member family;
  C3  the additive-identity baseline alone (one-hot ridge on training perturbations);
  C4  per-target envelope over the registered family plus the additive-identity baseline.

Before any run-level number is written, two published values from the earlier study must reproduce with
the earlier deterministic embedding table: the head's median per-target excess over the earlier
five-member envelope (0.27572, 63 of 71 positive) and the additive-identity median delta
correlation (0.89374). A mismatch stops the script.

    python norman_runlevel_positive_control.py --dataset DATA.npz --train-h5ad TRAIN.h5ad --out OUT.json
    python norman_runlevel_positive_control.py --selftest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

FAMILY = ["identity", "mean_shift", "pseudobulk_delta", "ridge", "expression_magnitude", "cell_cycle"]
EARLIER_ENVELOPE = ["mean_shift", "pseudobulk_delta", "ridge", "expression_magnitude", "cell_cycle"]
EARLIER_HEAD_MEDIAN_EXCESS = 0.27572
EARLIER_HEAD_POSITIVE = (63, 71)
EARLIER_ADDITIVE_MEDIAN = 0.89374
DIM, HEAD_LAMBDA, ADDITIVE_LAMBDA = 512, 10.0, 1.0


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, np.float64) - np.mean(a)
    b = np.asarray(b, np.float64) - np.mean(b)
    d = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else float("nan")


def skill(pred_delta: np.ndarray, true_delta: np.ndarray) -> float:
    """Delta correlation with the manuscript's rule: a zero-denominator correlation scores zero."""
    value = pearson(pred_delta, true_delta)
    return 0.0 if not math.isfinite(value) else value


def parse_targets(label: str) -> list[str]:
    return [x for x in str(label).replace("_", "+").split("+") if x and x.lower() != "ctrl"]


def ridge_fit_predict(Xtr, Ytr, Xte, lam):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = Ytr.mean(0)
    W = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1]), Xtr.T @ (Ytr - ym))
    return Xte @ W + ym


def gene_seed(gene: str) -> int:
    return int(hashlib.md5(gene.upper().encode()).hexdigest()[:8], 16)


def embedding_table(genes: set[str], run: int | None) -> dict[str, np.ndarray]:
    """run=None reproduces the earlier deterministic table; run=r draws an independent table."""
    out = {}
    for g in sorted({x.upper() for x in genes}):
        rng = (np.random.default_rng(gene_seed(g)) if run is None
               else np.random.default_rng([run, gene_seed(g)]))
        out[g] = rng.standard_normal(DIM)
    return out


def featurize(labels, table):
    feats, keep = [], []
    for i, lab in enumerate(labels):
        vecs = [table[g.upper()] for g in parse_targets(lab) if g.upper() in table]
        if vecs:
            feats.append(np.sum(vecs, 0))
            keep.append(i)
    return np.asarray(feats), keep


def exact_verdict(k: int, r: int, rho: float, alpha: float) -> dict:
    pmf = [math.comb(r, j) * rho ** j * (1 - rho) ** (r - j) for j in range(r + 1)]
    up, lo = sum(pmf[k:]), sum(pmf[:k + 1])
    v = "supported" if up <= alpha else "refuted" if lo <= alpha else "inconclusive"
    return dict(K=k, R=r, p_supported=up, p_refuted=lo, verdict=v)


class Problem:
    """Per-target truth, comparator skills and the head's training data for one frozen split."""

    def __init__(self, ds, symbol_of):
        from bioagentvc.baselines import fit_predictor, _cell_cycle_axis, CELL_CYCLE_SYMBOLS
        self.ds = ds
        self.perts = ds.perturbations_test.astype(str)
        self.targets = sorted(set(self.perts.tolist()))
        self.ctrl = ds.control_test.astype(np.float64)
        lab_tr = ds.perturbations_train.astype(str)
        self.train_labels = sorted(set(lab_tr.tolist()))
        ctrl_tr_mean = ds.control_train.astype(np.float64).mean(0)
        self.Dtr = np.stack([ds.perturbed_train[lab_tr == lab].astype(np.float64).mean(0) - ctrl_tr_mean
                             for lab in self.train_labels])
        self.ctrl_mean_test = self.ctrl.mean(0)
        self.cm, self.truth = {}, {}
        for p in self.targets:
            m = self.perts == p
            self.cm[p] = self.ctrl[m].mean(0)
            self.truth[p] = ds.perturbed_test[m].astype(np.float64).mean(0) - self.cm[p]
        # registered family, predicted per test row then averaged per target
        rows = {}
        for b in FAMILY:
            if b == "identity":
                rows[b] = ds.control_test.astype(np.float64)
            elif b == "cell_cycle":
                ind = _cell_cycle_axis(ds.genes)
                if ind.sum() == 0:
                    ind = np.array([1.0 if symbol_of.get(str(g), "").upper() in CELL_CYCLE_SYMBOLS else 0.0
                                    for g in ds.genes])
                tdm = (ds.perturbed_train.astype(np.float64) - ds.control_train.astype(np.float64)).mean(0)
                den = float(ind @ ind)
                a = float(tdm @ ind / den) if den > 0 else 0.0
                rows[b] = ds.control_test.astype(np.float64) + a * ind
            else:
                rows[b] = fit_predictor(b, ds).predict(ds.control_test, ds.perturbations_test).astype(np.float64)
        self.member_skill = {b: np.array([skill(rows[b][self.perts == p].mean(0) - self.cm[p], self.truth[p])
                                          for p in self.targets]) for b in FAMILY}
        vocab = sorted({g for lab in self.train_labels for g in parse_targets(lab)})
        gidx = {g: i for i, g in enumerate(vocab)}

        def onehot(labels):
            M = np.zeros((len(labels), len(vocab)))
            for i, lab in enumerate(labels):
                for g in parse_targets(lab):
                    if g in gidx:
                        M[i, gidx[g]] = 1.0
            return M
        add_delta = ridge_fit_predict(onehot(self.train_labels), self.Dtr, onehot(self.targets), ADDITIVE_LAMBDA)
        # profile = test control mean + predicted delta, scored against the per-target reference
        self.additive_skill = np.array([skill(self.ctrl_mean_test + add_delta[i] - self.cm[p], self.truth[p])
                                        for i, p in enumerate(self.targets)])
        self.additive_raw = np.array([pearson(self.ctrl_mean_test + add_delta[i] - self.cm[p], self.truth[p])
                                      for i, p in enumerate(self.targets)])

    def head_skill(self, run):
        genes = {g for lab in self.train_labels + self.targets for g in parse_targets(lab)}
        table = embedding_table(genes, run)
        Ftr, kt = featurize(self.train_labels, table)
        Fte, ke = featurize(self.targets, table)
        pred = ridge_fit_predict(Ftr, self.Dtr[kt], Fte, HEAD_LAMBDA)
        out = np.full(len(self.targets), np.nan)
        for j, i in enumerate(ke):
            out[i] = skill(pred[j], self.truth[self.targets[i]])
        return out, len(ke)

    def comparators(self):
        env_b = np.max(np.stack([self.member_skill[b] for b in FAMILY]), 0)
        env_badd = np.maximum(env_b, self.additive_skill)
        return {"C1_A1_pseudobulk": self.member_skill["pseudobulk_delta"], "C2_A3_registered": env_b,
                "C3_additive_identity": self.additive_skill, "C4_A3_registered_plus_additive": env_badd}


def reference_checks(problem: Problem) -> dict:
    head, n_feat = problem.head_skill(None)
    earlier_env = np.max(np.stack([problem.member_skill[b] for b in EARLIER_ENVELOPE]), 0)
    exc = head - earlier_env
    exc = exc[np.isfinite(exc)]
    median_exc = float(np.median(exc))
    positive = (int((exc > 0).sum()), int(exc.size))
    add_median = float(np.nanmedian(problem.additive_raw))
    ok = (abs(median_exc - EARLIER_HEAD_MEDIAN_EXCESS) < 5e-5 and positive == EARLIER_HEAD_POSITIVE
          and abs(add_median - EARLIER_ADDITIVE_MEDIAN) < 5e-5 and n_feat == len(problem.targets))
    return dict(head_median_excess=median_exc, head_positive=list(positive), additive_median=add_median,
                featurizable=n_feat, n_targets=len(problem.targets), reproduced=ok)


def run_control(problem: Problem, runs: list[int], delta: float, rho: float, alpha: float) -> dict:
    comps = problem.comparators()
    comp_score = {c: float(np.mean(v)) for c, v in comps.items()}
    per_run = {}
    for r in runs:
        h, n_feat = problem.head_skill(r)
        if n_feat != len(problem.targets) or not np.isfinite(h).all():
            raise ValueError(f"run {r}: head did not score every target")
        per_run[str(r)] = float(np.mean(h))
    result = {}
    for c, s in comp_score.items():
        excess = {r: v - s for r, v in per_run.items()}
        k = sum(x > delta for x in excess.values())
        result[c] = dict(comparator_score=s, run_excess=excess,
                         mean_excess=float(np.mean(list(excess.values()))),
                         min_excess=float(min(excess.values())), max_excess=float(max(excess.values())),
                         **exact_verdict(k, len(runs), rho, alpha))
    return dict(head_score=per_run, comparators=result)


def _selftest() -> None:
    assert skill(np.zeros(5), np.arange(5.0)) == 0.0
    assert abs(pearson(np.arange(5.0), 2 * np.arange(5.0) + 1) - 1.0) < 1e-12
    v = exact_verdict(28, 30, 0.75, 0.0125)
    assert v["verdict"] == "supported" and abs(v["p_supported"] - 0.010595870683420876) < 1e-12
    assert exact_verdict(16, 30, 0.75, 0.0125)["verdict"] == "refuted"
    assert exact_verdict(17, 30, 0.75, 0.0125)["verdict"] == "inconclusive"
    t1, t2 = embedding_table({"A", "B"}, 1), embedding_table({"A", "B"}, 2)
    assert not np.allclose(t1["A"], t2["A"]) and np.allclose(t1["A"], embedding_table({"A"}, 1)["A"])
    t0 = embedding_table({"A"}, None)
    assert np.allclose(t0["A"], np.random.default_rng(gene_seed("A")).standard_normal(DIM))
    F, keep = featurize(["A+B", "ctrl", "A"], t1)
    assert keep == [0, 2] and np.allclose(F[0], t1["A"] + t1["B"])
    print("selftest passed")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--train-h5ad", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--delta", type=float, default=0.0139)
    ap.add_argument("--rho", type=float, default=0.75)
    ap.add_argument("--alpha", type=float, default=0.0125)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check-only", action="store_true",
                    help="reproduce the earlier study's published numbers and stop")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
        return 0
    if not a.check_only and a.out.exists():
        raise FileExistsError(a.out)
    from bioagentvc.data import load_dataset
    import anndata
    ds = load_dataset(a.dataset)
    A = anndata.read_h5ad(a.train_h5ad, backed="r")
    symbol_of = {str(e): str(s) for e, s in zip(A.var_names, A.var["gene_name"])}
    problem = Problem(ds, symbol_of)
    reference = reference_checks(problem)
    print(json.dumps({"reference_checks": reference}, indent=2))
    if not reference["reproduced"]:
        raise SystemExit("earlier-study values did not reproduce; no run-level result written")
    if a.check_only:
        return 0
    runs = list(range(1, a.runs + 1))
    result = run_control(problem, runs, a.delta, a.rho, a.alpha)
    out = dict(schema_version=1, plan="norman_runlevel_positive_control",
               n_targets=len(problem.targets), n_train_perturbations=len(problem.train_labels),
               runs=runs, delta=a.delta, rho=a.rho, alpha=a.alpha, head_lambda=HEAD_LAMBDA,
               additive_lambda=ADDITIVE_LAMBDA, embedding_dim=DIM, reference_checks=reference,
               member_scores={b: float(np.mean(v)) for b, v in problem.member_skill.items()},
               additive_identity_score=float(np.mean(problem.additive_skill)), **result)
    a.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for c, v in result["comparators"].items():
        print(f"{c:34s} s(c)={v['comparator_score']:.4f} mean V={v['mean_excess']:+.4f} "
              f"[{v['min_excess']:+.4f},{v['max_excess']:+.4f}] K={v['K']}/{v['R']} {v['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
