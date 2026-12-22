# Pre-registration v1, Amendment 12 — STATE with training-data gene features

Written 2026-09-25 before any run of this test and before its feature files were built. Known when
written: every registered result, Amendment 11 (launched, no GEARS run finished), and the linear
gene-embedding baseline scored post hoc on the registered datasets (every registered run refuted,
K = 0/10).

## A. Purpose and status

In the registered campaign STATE encodes each perturbation one-hot, so a held-out target reaches
weights that received no gradient and STATE is reported as an unsupported-regime observation. STATE
accepts a perturbation feature file instead of the one-hot encoding. This test gives every target a
feature vector computed from the training data only, which puts held-out targets inside STATE's
supported regime, and asks whether STATE then adds value over the registered comparators. It is
reported beside the registered STATE result, not in place of it, and is not added to the
432-direction family.

## B. Data and features

- The registered Replogle K562 and RPE1 splits in log scale, the datasets and files of the registered
  STATE runs.
- Features: for each screen, the gene embedding of the linear gene-embedding baseline
  (`code/scripts/linear_gene_embedding.py`: first ten principal-component scores of the training
  pseudobulk, control included) computed from the registered dataset's training cells, each dimension
  scaled to unit standard deviation over the gene panel. A target's feature is its gene's row; a
  target outside the panel and the control get the zero vector. Code:
  `code/scripts/state_gene_features.py`. No held-out cell is read.

## C. Model and runs

- STATE with the registered recipe (state_sm, 4,000 steps, batch 2, validation every 20 steps, cell
  set length 32, validation fraction 0.1, at most 80,000 training and 20,000 evaluation cells), the
  registered arc-state 0.10.5 and cell-load 0.10.3 environment, and one change: the perturbation
  feature file above (`--perturbation-features-file`).
- Training seeds 1 to 10 on each screen, the seeds of the registered STATE runs, R = 10 per screen.
  No run is dropped, added or repeated after its prediction exists. A run that fails, or has not
  produced a prediction by 2026-09-26 06:00 Beijing time, is reported by name and excluded.

## D. Comparators, statistic and decision rule

Each run is scored on the registered log-scale dataset against the registered pseudobulk-delta A1,
the training-selected fixed member, the cross-fit selector A2, nested training-only selection, the
per-target envelope A3 and the linear gene-embedding baseline, with the same scorer as Amendment 11,
in the covered and control-filled arms. W_r = s(STATE_r) - s(c), K = #{r : W_r > 0.0139}, exact
binomial tests at rho = 0.75, individual alpha = 0.0125: at R = 10 refutation needs K <= 3 and
support is unattainable. The two arms must agree or the verdict is inconclusive. Screens are
reported separately. Secondary: delta = 0.0346, rho = 0.5, mean, spread and range of W_r, and the
paired difference from the registered one-hot STATE runs with the same seeds.

## E. Expected outcome and reporting

No directional expectation is registered. If STATE with features is refuted, STATE's refutation no
longer rests on the unsupported regime; if it is inconclusive or clears the linear baseline, that is
reported as such. Every comparator's count, tails and excess range are reported whatever the outcome.
