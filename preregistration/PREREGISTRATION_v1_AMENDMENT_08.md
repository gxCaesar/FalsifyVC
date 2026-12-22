# Pre-registration v1, Amendment 08 — a run-level positive control on the Norman screen

Written 2026-09-24 before any run-level number for this control existed. The only numbers computed
so far are two anchors that reproduce the earlier study's published single-table results (section E).

## A. Purpose and status

Every run-level verdict in the campaign is a refutation or inconclusive. This control asks whether
the same rule, on real expression, (i) supports a predictor that has a real, reproducible advantage
over the registered comparator family, and (ii) withdraws that support once a comparator that
explains the advantage is registered, as Proposition 2 of the manuscript requires.

This is a **method positive control, not a confirmatory claim.** The Norman screen was excluded
from the confirmatory claim before the campaign, and that exclusion stands. The pattern tested here
was already observed once, with one fixed embedding table, in the earlier study: the head cleared
the earlier five-member envelope (median per-target excess 0.27572, 63 of 71 positive) and lost the
advantage after an additive-identity baseline was registered (median excess 0.00). The control
therefore demonstrates the rule's behaviour on a known positive; it does not discover one.

## B. Data and split

- Dataset: the earlier study's frozen Norman K562 genetic-interaction split,
  `norman_k562.npz` (sha256 b0ce2f85ded684392f531a6ef89f12473e15fc0574066a1c4e09bb168333d251),
  71 held-out perturbations, 5045 genes, log-transformed expression. No new split is drawn.
- Gene symbols for the cell-cycle member come from the GEARS Norman `perturb_processed.h5ad`
  (sha256 23ffb0fac6a847ff927cf7509d80d85052bfefbfb97610786a2dafaaefa0b6a0), whose index equals the
  dataset's 5045 Ensembl ids. Only its `var` table is read.

## C. Predictor and runs

- Random-feature ridge head exactly as in the earlier study: a perturbation's feature is the sum of
  its genes' 512-dimensional standard-normal embeddings, ridge with lambda 10 on standardised
  features, fitted to the training perturbations' mean shifts.
- Run r in 1..30 draws every gene's embedding from `numpy.random.default_rng([r, md5(gene)[:8]])`.
  Runs differ only in the random feature map. R = 30 is fixed; no run is dropped or added.
- Code: `code/scripts/norman_runlevel_positive_control.py`
  (sha256 d694f56ab606ca4a5f08d83855fc9c92a007a4e6ddb010d846af20cfbeff5040), CPU only, on l20.

## D. Comparators, statistic and decision rule

Per-target skill is the delta correlation with the earlier Norman scoring conventions; a
zero-denominator correlation scores zero. A comparator's score is the mean over the 71 targets.

- C1: registered fixed comparator A1, pseudobulk-delta.
- C2: per-target envelope A3 over the registered six-member family (identity, mean-shift,
  pseudobulk-delta, ridge, expression magnitude, cell cycle).
- C3: the additive-identity baseline alone (one-hot ridge, lambda 1, training perturbations only).
- C4: per-target envelope over the registered family plus the additive-identity baseline.

Single environment, so W_r = V_r = s(head_r) - s(c). K = #{r : V_r > 0.0139}. Exact binomial tests
at rho = 0.75, individual alpha = 0.0125, R = 30: support needs K >= 28, refutation K <= 16. These
four tests are reported individually and are not added to the 432-direction family.

## E. Expected outcomes and how each will be reported

- H1 (support against the registered family): C2 supported. Also expected for C1.
- H2 (revocation by an explanatory comparator): C4 not supported; refuted if K <= 16. Also expected
  for C3.
- If H1 fails, the rule lacks power on real data even for this effect, and that is reported as
  such. If H2 fails, the additive baseline does not explain the head's advantage at the run level,
  and that is reported. Every comparator's count, tails and run range are reported whatever the
  outcome, together with this amendment's disclosure that the pattern was previously observed.

Anchors computed before this amendment (reproduction of published numbers, no run-level result):
head median excess over the earlier five-member envelope 0.275722, 63 of 71 positive; additive
identity median delta correlation 0.893741; 71 of 71 targets featurisable.
