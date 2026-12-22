#!/usr/bin/env python3
"""Perturbation features for STATE from the training data only.

Each target gets its gene's row of the linear gene-embedding baseline's gene embedding: the first
ten principal-component scores of the training pseudobulk, the control included
(`linear_gene_embedding.pca_scores`). Every dimension is scaled to unit standard deviation over the
gene panel, a linear map that leaves the information unchanged. A target outside the panel and the
control get the zero vector, which is also what cell-load assigns to a perturbation missing from
the file. Nothing from held-out targets is read.

    python state_gene_features.py --dataset replogle_K562_log.npz --perts train.h5ad test.h5ad \
        --out K562_gene_features.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from linear_gene_embedding import PCA_DIM, pca_scores  # noqa: E402


def gene_features(genes, perturbed_train, perturbations_train, control_mean, k: int = PCA_DIM):
    labels = np.asarray(perturbations_train).astype(str)
    conditions = sorted(set(labels))
    x = np.column_stack([perturbed_train[labels == c].mean(axis=0, dtype=np.float64) for c in conditions]
                        + [np.asarray(control_mean, dtype=np.float64)])
    a = pca_scores(x, k)
    sd = a.std(axis=0)
    sd[sd == 0] = 1.0
    return {str(g): (a[i] / sd).astype(np.float32) for i, g in enumerate(genes)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--perts", type=Path, nargs="+", required=True,
                    help="h5ad files whose obs['perturbation'] lists every name STATE will see")
    ap.add_argument("--control-label", default="control")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import anndata as ad
    import torch
    from bioagentvc.data import load_dataset
    ds = load_dataset(a.dataset)
    emb = gene_features(ds.genes, ds.perturbed_train, ds.perturbations_train, ds.control_train.mean(axis=0))
    names = set()
    for path in a.perts:
        names |= set(ad.read_h5ad(path, backed="r").obs["perturbation"].astype(str))
    zero = np.zeros(PCA_DIM, dtype=np.float32)
    feats = {n: torch.from_numpy(emb.get(n, zero).copy()) for n in sorted(names)}
    feats[a.control_label] = torch.from_numpy(zero.copy())
    torch.save(feats, a.out)
    covered = sorted(n for n in names if n != a.control_label and n in emb)
    test = sorted(set(ds.perturbations_test.astype(str)))
    summary = dict(n_names=len(names), n_in_panel=len(covered), dim=PCA_DIM,
                   test_targets=len(test), test_in_panel=sum(t in emb for t in test))
    a.out.with_suffix(".json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
