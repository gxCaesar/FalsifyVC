"""Linear gene-embedding baseline of Ahlmann-Eltze, Huber and Anders (Nature Methods 2025).

Translation of `run_linear_pretrained_model.R` in const-ae/linear_perturbation_prediction-Paper
with its defaults (gene and perturbation embeddings from the training data, pca_dim 10,
ridge_penalty 0.1):

  baseline  mean expression of the training control cells
  X         pseudobulk mean expression of every training condition, control included
  change    X - baseline
  gene emb  A = PCA scores of X (genes as rows, conditions as columns, columns centred)
  pert emb  B = the rows of A for the perturbed genes, zero for the control
  fit       Y = change, center = row means of Y,
            K = (A'A + l I)^-1 A' (Y - center) B' (B B' + l I)^-1
  predict   A K b_p + center + baseline for a target whose gene is in the panel

A target whose gene is not in the panel has no embedding. The R code returns NA for it; here it
receives b_p = 0, the mean training change, and is reported as uncovered.
"""
from __future__ import annotations

import numpy as np

PCA_DIM = 10
RIDGE = 0.1


def pca_scores(x: np.ndarray, k: int) -> np.ndarray:
    """prcomp(x, center=TRUE, scale.=FALSE)$x[, 1:k]: rows are observations."""
    centred = x - x.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(centred, full_matrices=False)
    return u[:, :k] * s[:k]


def solve_y_axb(y: np.ndarray, a: np.ndarray, b: np.ndarray, a_ridge: float, b_ridge: float):
    center = y.mean(axis=1, keepdims=True)
    yc = y - center
    left = np.linalg.solve(a.T @ a + a_ridge * np.eye(a.shape[1]), a.T)
    right = np.linalg.solve(b @ b.T + b_ridge * np.eye(b.shape[0]), b).T
    k = left @ yc @ right
    k[~np.isfinite(k)] = 0.0
    return k, center[:, 0]


def fit_predict(genes, perturbed_train, perturbations_train, control_mean, targets,
                pca_dim: int = PCA_DIM, ridge: float = RIDGE):
    """Return ({target: predicted expression profile}, sorted covered targets)."""
    genes = [str(g) for g in genes]
    labels = np.asarray(perturbations_train).astype(str)
    conditions = sorted(set(labels))
    baseline = np.asarray(control_mean, dtype=np.float64)
    columns = [perturbed_train[labels == c].mean(axis=0, dtype=np.float64) for c in conditions]
    x = np.column_stack(columns + [baseline])            # genes x (conditions + ctrl)
    names = conditions + ["__ctrl__"]
    a = pca_scores(x, pca_dim)                           # genes x k
    row = {g: i for i, g in enumerate(genes)}
    keep = [j for j, c in enumerate(names) if c == "__ctrl__" or c in row]
    b = np.column_stack([np.zeros(a.shape[1]) if names[j] == "__ctrl__" else a[row[names[j]]]
                         for j in keep])                 # k x kept conditions
    y = (x - baseline[:, None])[:, keep]
    k, center = solve_y_axb(y, a, b, ridge, ridge)
    profiles, covered = {}, []
    for t in sorted(map(str, targets)):
        emb = a[row[t]] if t in row else np.zeros(a.shape[1])
        if t in row:
            covered.append(t)
        profiles[t] = (a @ k @ emb + center + baseline).astype(np.float32)
    return profiles, covered


def selftest() -> None:
    rng = np.random.default_rng(0)
    n_genes, k = 40, 4
    genes = [f"G{i}" for i in range(n_genes)]
    # Exact low-rank training data: in the ridge-free limit the fit reproduces it.
    a0 = rng.normal(size=(n_genes, k))
    conds = genes[:25]
    base = rng.normal(size=n_genes)
    x = base[:, None] + a0 @ rng.normal(size=(k, len(conds)))
    cells = np.repeat(x.T, 3, axis=0)
    labels = np.repeat(np.array(conds), 3)
    prof, cov = fit_predict(genes, cells, labels, base, conds[:5], pca_dim=k, ridge=1e-9)
    xa = np.column_stack([x, base])
    a = pca_scores(xa, k)
    b = np.column_stack([a[genes.index(c)] for c in conds] + [np.zeros(k)])
    y = xa - base[:, None]
    kk = np.linalg.pinv(a) @ (y - y.mean(1, keepdims=True)) @ np.linalg.pinv(b)
    for c in conds[:5]:
        want = a @ kk @ a[genes.index(c)] + y.mean(1) + base
        assert np.allclose(prof[c], want, atol=1e-5), c
    assert cov == sorted(conds[:5])
    # Invariant to the sign of each principal component.
    flip = np.diag([1, -1, 1, -1])
    a2 = a @ flip
    b2 = flip @ b
    kk2 = np.linalg.pinv(a2) @ (y - y.mean(1, keepdims=True)) @ np.linalg.pinv(b2)
    assert np.allclose(a2 @ kk2 @ a2[0], a @ kk @ a[0], atol=1e-8)
    # A target outside the gene panel gets the mean training change and is not covered.
    prof, cov = fit_predict(genes, cells, labels, base, ["NOT_A_GENE"], pca_dim=k, ridge=0.1)
    _, center = solve_y_axb(y, a, b, 0.1, 0.1)
    assert cov == [] and np.allclose(prof["NOT_A_GENE"], center + base, atol=1e-5)
    print("linear_gene_embedding selftest passed")


if __name__ == "__main__":
    selftest()
