# Pre-registration v1, Amendment 13 — the linear gene-embedding baseline as the predictor under test

Written 2026-09-25 before any run of this test. Known when written: the linear baseline's single fit
on each registered dataset (post hoc comparator of Amendment 11, section E), whose mean score exceeds
the registered pseudobulk-delta comparator by about 0.005 to 0.014 depending on screen and scale.

## A. Purpose and status

Every predictor tested so far scores far below the registered comparators or, for the Norman positive
control, far above them. This test applies the rule to a real predictor whose mean excess over the
registered fixed comparator lies near the margin, so that the three-way decision and the dependence of
the verdict on comparator authority can be seen where they matter. It is reported as a demonstration
of the rule, not as a claim about the linear baseline, and it is not added to the 432-direction family.

## B. Predictor and runs

- Predictor: the linear gene-embedding baseline of Amendment 11 (`code/scripts/linear_gene_embedding.py`,
  ten principal components, ridge penalty 0.1, a target outside the gene panel receives the mean
  training change).
- A run fits the predictor on a bootstrap resample of the registered dataset's perturbed training cells
  (as many draws as cells, with replacement, `numpy.random.default_rng(r)`), with the registered
  control reference unchanged. Runs r = 1, ..., 30. No run is dropped, added or repeated.
- Datasets: the four registered datasets, K562 and RPE1 in raw counts and in log scale. Each is
  reported separately.

## C. Comparators, statistic and decision rule

The comparators are those of the registered campaign, fitted once on the registered training set and
taken from the retained per-target scores and selections: registered pseudobulk-delta A1 (primary),
the training-selected fixed member, the cross-fit selector A2, nested training-only selection, and
the per-target envelope A3. The primary arm scores the held-out targets whose gene is in the panel; the
second arm scores all held-out targets. W_r = s(f_r) - s(c), K = #{r : W_r > 0.0139}, exact binomial
tests at rho = 0.75 and individual alpha = 0.0125. At R = 30 support needs K >= 28 and refutation
K <= 16. The two arms must agree or the verdict is inconclusive. Secondary: delta = 0.0346, rho = 0.5,
mean, spread and range of W_r.

## D. Expected outcome and reporting

No directional expectation is registered. Every dataset's and comparator's count, tails and excess
range are reported whatever the outcome, including any verdict that differs between the registered
fixed comparator and the training-selected one.
