# Pre-registration v1, Amendment 10 — Adamson multi-split test

Written 2026-09-24 before any GEARS run on a new split existed and before any new split was scored.
The registered Adamson result (Amendment of the K card, 30 seeds on one split, K = 0/30 against every
comparator) is known and is the reason for this test.

## A. Purpose and status

The registered Adamson test repeats thirty training seeds on one 66/16 target split, so its count
conditions on that split. A cold-review panel and a target-resampling analysis (GEARS/K562 against
the fixed comparator: run-level K = 0/10, run-and-target interval [-0.099, +0.043]) show that a
seed count can be decisive while a different draw of targets is not. This test gives every run its
own target split, so the count covers split and training randomness together. It is reported
beside the registered Adamson result, not in place of it, and is not added to the 432-direction
family.

## B. Data and splits

- Source: the prepared, label-corrected Adamson UPR data of the registered test (82 targets with at
  least twenty cells, 4,595 controls, 5,060 genes, values as distributed with GEARS).
- Thirty splits drawn by the registered procedure (targets sorted, 16 = round(0.2 x 82) test
  targets, `numpy.random.default_rng(seed).choice` without replacement) with seeds
  20260920, ..., 20260949. The registered seed 20260919 is excluded, and a split that repeats an
  earlier one stops preparation.
- Anchors before any training: the procedure must reproduce the registered split's target lists
  from its own seed, and rebuilding the registered split must reproduce the frozen dataset array
  for array. Either failure stops the test.

## C. Model and runs

- GEARS with the registered recipe and code snapshot of the Adamson test: 20 epochs, hidden width
  64, batch 32, validation fraction 0.1, at most 80,000 training and 20,000 evaluation cells,
  profile-only prediction without internal test evaluation.
- One run per split, training seed 3000 + i for the i-th split, R = 30. No run is dropped, added or
  repeated after its prediction exists. A run that fails before predicting is reported as failed and
  counts as not clearing the margin.
- Code: `code/scripts/adamson_multisplit.py` on l20, two GPUs. Each run's own GEARS cache is
  deleted after its prediction passes validation (approved by the PI; regenerable).

## D. Comparators, statistic and decision rule

For run i on split i, every comparator is fitted on split i's training targets exactly as in the
registered Adamson test: the training-selected fixed member (primary), registered pseudobulk-delta,
the cross-fit selector A2, nested training-only selection, and the per-target envelope A3. Scores
are the per-target delta correlation averaged over the covered test targets (primary arm) and over
all test targets with uncovered targets filled by the control profile (control-filled arm).

W_i = s(GEARS_i) - s(c_i), K = #{i : W_i > 0.0139}, exact binomial tests at rho = 0.75, individual
alpha = 0.0125, R = 30: support needs K >= 28, refutation K <= 16. The two arms must agree or the
verdict is inconclusive. Secondary, reported but not decisive: delta = 0.0346 and rho = 0.5, the
other four comparators, and the mean, spread and range of W_i across splits.

Before any split is scored, the scoring code must reproduce the stored excess of registered run
seed 1001 on the registered split for every comparator and both arms to 1e-9.

## E. Expected outcome and reporting

H1: GEARS is refuted against the training-selected fixed comparator (K <= 16). If instead the count
is inconclusive or supported, the registered single-split refutation does not generalise across
target draws, and that is reported as such, in the abstract if it changes the paper's Adamson
statement. Every comparator's count, tails and excess range are reported whatever the outcome.
