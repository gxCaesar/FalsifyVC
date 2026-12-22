# Pre-registration v1, Amendment 09 — a stronger training-only per-target selector

Written 2026-09-24 after the training-side (nested out-of-fold) evaluation below and before any
test-set score of the new selector was computed.

## A. Question

The registered cross-fit selector A2 is weaker than a single fixed comparator chosen on training
data. Is that a property of A2's rule, or of per-target selection with these features? A
stronger selector S keeps A2's information (the target gene's control mean and standard deviation
in training control cells), standardisation and 15-neighbour neighbourhood, and changes only the
rule: for each family member it averages that member's out-of-fold training scores over the 15
nearest training targets and chooses the member with the highest average. A target without
features falls back to the training-selected fixed member.

## B. Protocol

- Inputs: the stored mechanism-control results for K562/raw, RPE1/raw, K562/log and RPE1/log
  (inner out-of-fold scores, outer held-out scores, test comparator scores), and features exported
  by `code/scripts/export_selector_features.py` with the stored outer folds verified. Code:
  `code/scripts/strong_selector_control.py` (sha256 d6a96b471fef5f7b6715a3d8f8487faa44d4a25dc1adb4e4c4226da22b3b9b99), run on l20 in the environment that
  produced the stored A2 choices, which it must reproduce exactly before reporting anything.
- Nested guard: S is used instead of the training-selected fixed member only if its outer
  (three-fold, training-only) macro score is higher; a tie chooses fixed.
- Training-side outer macro scores already computed (S / A2 / fixed): K562/raw 0.166587 / 0.102306 /
  0.182408; RPE1/raw 0.410611 / 0.363535 / 0.412100; K562/log 0.201698 / 0.179549 / 0.201705;
  RPE1/log 0.387000 / 0.377751 / 0.387036. The guard chooses fixed in all four settings.
- Terminal test stage, run once after this amendment: the test macro score of S and of the guarded
  choice on each setting's control-filled test targets, and each model's run-level verdict
  (rho 0.75, delta 0.0139, individual alpha 0.0125) against S and against the guarded choice.
  These are post-hoc mechanism controls outside the 432-direction family.

## C. Reading

S recovering most of A2's deficit identifies A2's rule as the weakness. S not exceeding the fixed
member means per-target selection with these features adds no deployable increment over a strong
fixed comparator, which is the reading reported whatever the test scores show. Every number is
reported, including any setting where S's test score exceeds the fixed member's.
