# Pre-registration v1, Amendment 11 — Replogle multi-split test with GEARS reference preprocessing

Written 2026-09-25 before any split of this test was built, before any GEARS run on it existed and
before the linear gene-embedding baseline was scored on any dataset. Known when written: every
registered result, including the Adamson multi-split test of Amendment 10 (K = 0/30 against every
comparator), and a third cold review of the submission.

## A. Purpose and status

The review names three limits of the Replogle evidence. GEARS is trained on raw counts, whereas its
reference pipeline uses log-normalised expression. Each screen has one target split, and the
GEARS/K562 refutation against the fixed comparator does not survive resampling of targets. Model runs
draw their own training cells while the comparators are fitted once on a different sample, and the
comparator family omits the linear gene-embedding baseline of Ahlmann-Eltze, Huber and Anders
(Nature Methods 2025). This test addresses all three at once. It is reported beside the registered
Replogle result, not in place of it, and is not added to the 432-direction family.

## B. Data, splits and preprocessing

- Source: the scPerturb Replogle K562 essential and RPE1 files of the registered campaign (raw
  counts, 8,563 and 8,749 genes). Targets with at least twenty cells are eligible.
- Twelve splits per screen, drawn by the registered procedure (`make_replogle_split.py`: eligible
  targets sorted, `numpy.random.default_rng(seed).shuffle`, the first round(0.2 n) held out) with
  seeds 20260951, ..., 20260962 (K562) and 20260971, ..., 20260982 (RPE1). A split that repeats
  another stops preparation.
- Anchors before any training: seed 7 must reproduce the registered held-out targets of each screen,
  the gene panel must equal the registered dataset's, and the source must be raw counts. Any failure
  stops the test.
- Preprocessing: every cell is scaled to 10,000 counts over the gene panel and log1p-transformed, the
  GEARS reference preprocessing. The panel is not reduced to highly variable genes.
- Cells: the training file (controls and training targets) is subsampled once by the GEARS
  wrapper's own rule (at most 80,000 cells, at most one fifth controls) with the run's training seed.
  GEARS and every comparator are fitted on exactly these cells, and the control reference is their
  control mean. The truth is at most 20,000 held-out cells drawn by the registered rule.

## C. Model and runs

- GEARS with the registered recipe: 20 epochs, hidden width 64, batch 32, test batch 128,
  validation fraction 0.1, profile-only prediction without internal test evaluation, in the
  registered cell-gears 0.1.2 environment.
- One run per split, training seed 5000 + i (K562) and 6000 + i (RPE1) for the i-th split, R = 12
  per screen. No run is dropped, added or repeated after its prediction exists.
- A run that fails, or has not produced a validated prediction by 2026-09-26 06:00 Beijing time, is
  reported by name and excluded, and R is reduced to the completed runs. Completion time does not
  depend on any score.
- Code: `code/scripts/replogle_multisplit.py` and `code/scripts/linear_gene_embedding.py`. Each run's
  own GEARS cache is deleted after its prediction passes validation (regenerable).

## D. Comparators, statistic and decision rule

For run i on split i, every comparator is fitted on split i's training cells: the training-selected
fixed member (primary), registered pseudobulk-delta, the cross-fit selector A2, nested
training-only selection, the per-target envelope A3, and the linear gene-embedding baseline (gene
and perturbation embeddings from the training pseudobulk, ten principal components, ridge penalty
0.1, as in the authors' code; a target outside the gene panel receives the mean training change).
Scores are the per-target delta correlation averaged over the covered test targets (primary arm)
and over all test targets with uncovered targets filled by the control profile (control-filled arm).

W_i = s(GEARS_i) - s(c_i), K = #{i : W_i > 0.0139}, exact binomial tests at rho = 0.75, individual
alpha = 0.0125, per screen. At R = 12 refutation needs K <= 4 and support is not attainable
(0.75^12 = 0.032). The two arms must agree or the verdict is inconclusive. The screens are reported
separately and not pooled. Secondary, reported but not decisive: delta = 0.0346, rho = 0.5, the other
comparators, and the mean, spread and range of W_i.

Before any split is scored, the scoring code must reproduce the stored excess of registered GEARS
run 1 on each registered split for A1, A2 and A3 in both arms to 1e-6 (the stored values are
rounded to six decimals).

## E. The linear baseline on the registered datasets

The linear gene-embedding baseline is also scored on the four registered datasets (two screens, raw
and log scale). The registered runs' excess over it is counted with the registered rule (delta,
rho, alpha, both arms) and reported as a post-hoc comparator, outside the 432-direction family.

## F. Expected outcome and reporting

H1: on both screens GEARS is refuted against the training-selected fixed comparator (K <= 4). If a
screen is inconclusive or supported, the registered refutation does not carry over to the reference
preprocessing or to other target draws on that screen, and that is reported as such, in the
abstract if it changes the paper's Replogle statement. Every comparator's count, tails and excess
range are reported whatever the outcome.
