# Pre-registration v1, Amendment 06 — the two branches of the GEARS verdict

**Written 2026-09-13, before the GEARS R=10 verdicts exist.** At the time of writing, four of the
six confirmatory cells have landed and the fifth and sixth are still training. This amendment
records, in advance, what the paper claims under each possible GEARS outcome, so that neither
outcome can be met by adjusting the criterion afterwards.

## A. State of the evidence at the moment of writing

Four cells complete at R=10, all with the pre-registered one-sided exact binomial at
alpha = 0.0125 and delta = 0.0139, both arms of Amendment 02 agreeing:

| cell | model macro pdcorr, 10 seeds | A1 | W^A1 range | A1 verdict | A3 verdict |
|---|---|---|---|---|---|
| CPA / K562 (log) | -0.079810 … +0.111869 | 0.229093 | -0.308903 … -0.117224 | refuted | refuted |
| CPA / RPE1 (log) | -0.189438 … +0.071494 | 0.393900 | -0.583338 … -0.322406 | refuted | refuted |
| STATE / K562 (log) | +0.007054 … +0.090813 | 0.229093 | -0.222039 … -0.138280 | refuted | refuted |
| STATE / RPE1 (log) | +0.157900 … +0.234892 | 0.393900 | -0.236000 … -0.159008 | refuted | refuted |

All four are K = 0 of 10, p_refuted = 0.0009765625. **Zero authority flips so far**: A1 and A3
give the identical verdict in every cell, because the authority gap (0.034816 on K562, 0.037441 on
RPE1, both in log space) is 4x to 16x smaller than the model's own deficit.

The one measured point where authority could matter is GEARS: on K562 seed1, in raw-count space,
`W^A1 = -0.000243` against `W^A3 = -0.219349`. That is a model sitting essentially exactly at
parity with the deployable comparator, which is the only regime in which the choice of comparator
can change a verdict.

## B. Branch 1 — GEARS shows an authority flip

**Trigger, stated numerically and in advance.** In at least one GEARS cell, at R = 10,
`verdict(A1) = supported` (K >= 9, p_supported <= 0.0125) while `verdict(A3) = refuted`
(K <= 1, p_refuted <= 0.0125), with both arms of Amendment 02 agreeing in each case.

**What the paper then claims.** The verdict about a published predictor is decided by the
comparator's authority level rather than by the predictor or the data: the same ten runs, the same
frozen split, the same primary metric, and the same pre-registered decision rule yield "adds value"
against the comparator a practitioner can actually deploy and "decisively refuted" against the
per-target envelope, with the switch being a single unstated protocol choice.

**What the paper must NOT claim under Branch 1**, recorded now: that this is symmetric (it is
"barely supported to decisively refuted", an asymmetry already measured on the development split);
that it generalises beyond the cells where it is observed; or that the flip is a property of the
method rather than of the data, since the gap is 6x larger in raw-count space than in log space.

## C. Branch 2 — GEARS shows no flip

**Trigger.** In both GEARS cells, `verdict(A1) = verdict(A3)`, whatever that verdict is.

**What the paper then claims.** The headline moves from "authority decides the verdict" to a
conditional, predictive statement that our measurements license: **the comparator's authority level
changes a verdict only when the predictor sits within the authority gap of the deployable
comparator, and we measure both quantities, so the condition is checkable in advance.** The gap is
0.0348 (K562, log), 0.0374 (RPE1, log), 0.1179 (RPE1, raw), 0.2191 (K562, raw); the deficits are
0.117 to 0.583. Four cells sit far outside the gap and do not flip, and the one near-parity
observation we have is GEARS K562 seed1 at `W^A1 = -0.000243`. The paper reports the gap as a
measured property of the benchmark, and the flip as a regime rather than a phenomenon.

**The paper's load-bearing result under Branch 2 is the negative one**, and it is strong: three
published virtual-cell predictors, across two environments, at ten runs each, under a decision rule
fixed in advance, are refuted against a comparator that is a pseudobulk delta. p = 0.0009765625 per
cell, both arms agreeing, coverage accounted per target.

**What the paper must NOT do under Branch 2**, recorded now: relax delta, switch to the range-based
delta (0.0346) to manufacture a flip, change the primary metric, add comparators after seeing the
result, report the raw-count gap next to a log-space verdict, or promote the development-split
flip (Amendment 01) to a confirmatory claim. The development-split observation stays in the paper
as what motivated the confirmatory design, explicitly labelled as such.

## D. What is identical across both branches

These are already measured and are not contingent on GEARS:

1. **Aggregation form decides whether a verdict is reachable at all.** Same predictions, same data:
   pooled pdcorr s.d. 3.339e-01 versus per-target 1.387e-02, a factor of 24.
2. **The value space of the comparison changes the authority gap by a factor of 6** (0.0348 and
   0.0374 in log space against 0.2191 and 0.1179 in raw-count space), and it changes which
   comparators constitute the envelope, with the two shortcut comparators swapping rank between
   spaces on RPE1.
3. **A mis-paired value space returns a plausible positive number rather than failing.** The
   diagnostic signature is the seed variance collapsing toward zero, because the prediction delta
   becomes dominated by a seed-independent term.
4. **At alpha = 0.0125, R = 3 and R = 5 cannot produce any verdict for any K.** The minimum
   attainable p_refuted is 0.125 and 0.03125. Only R >= 10 can decide, where K <= 1 refutes,
   K >= 9 supports, and the seven intermediate counts are inconclusive.

## E. Integrity

This file's SHA-256 is recorded in `PREREGISTRATION_v1_AMENDMENT_06.md.sha256` and timestamped with
OpenTimestamps in `PREREGISTRATION_v1_AMENDMENT_06.md.ots`, both created before the GEARS
confirmatory analyses were run. The five completed cells' artifacts carry
`code_fingerprint = b9246e54e95cb9f0` and split checksums `14dfa75c12087914` (K562) and
`219a4c4ec5c07893` (RPE1), the values frozen on 2026-09-10.
