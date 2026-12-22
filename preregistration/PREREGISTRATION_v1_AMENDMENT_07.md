# Pre-registration v1, Amendment 07 — the A2 outcome, and a gap in Amendment 06

**⚠ This amendment is written AFTER seeing the result it describes.** Amendment 06 was stamped at
14:59 on 2026-09-13, before the GEARS verdicts existed at 15:17 and 15:19. This one is written at
roughly 17:00 on the same day, after the first two three-authority runs completed at 16:48. It is
therefore a record of a deviation and of a reading made post hoc, not a prospective commitment, and
nothing in it may be presented as having been anticipated. The distinction matters more than the
result.

## A. What happened

The confirmatory analysis was re-run with the cross-fit selector A2 enabled. A2 was frozen in
pre-registration v1 section 9 as one of the three authority levels, before any number existed, and
its implementation was not modified for this run beyond a cache-naming fix recorded in section D.

`GEARS / K562`, raw-count space, ten runs, alpha = 0.0125, delta = 0.0139:

```
A1  s(c)=0.185115  K= 0/10  refuted     W in [-0.049108, -0.000243]  mean -0.027998
A2  s(c)=0.114884  K=10/10  supported   W in [+0.021123, +0.069988]  mean +0.042234
A3  s(c)=0.404221  K= 0/10  refuted     W in [-0.268214, -0.219349]  mean -0.247104
```

Both coverage arms agree within each authority. `STATE / K562`, log space, gives A1, A2 and A3 all
refuted, so the pattern is not universal.

## B. Amendment 06's branch triggers did not fire as written, and that is my error

Amendment 06 defined Branch 1 as `verdict(A1) = supported` together with `verdict(A3) = refuted`,
and Branch 2 as `verdict(A1) = verdict(A3)`. **Both branches were written in terms of A1 and A3
only.** The observed pattern is a third one: the middle rung disagrees with both outer rungs.
Branch 2's trigger is literally satisfied, since A1 and A3 do agree, but Branch 2's stated claim was
that the authority level changes a verdict only for a model inside the gap that also crosses delta,
and here the authority level did change the verdict without the model crossing delta against A1.

**So Amendment 06's conditional claim, as phrased, is falsified by its own experiment.** The reason
is that it treated the ladder as ordered, with A1 at the bottom and A3 at the top, and asked only
whether a model could cross the distance between them. The measured ladder is not ordered:
0.1149 (A2) < 0.1851 (A1) < 0.4042 (A3). A rung can sit below the deployable comparator, and a
verdict can turn on that instead of on the gap.

## C. What the paper may claim, and what it may not

**May claim.** The verdict about a fixed set of runs is determined by which comparator class is
granted authority. On one cell, the same ten runs under the same metric and the same decision rule
are refuted against the deployable comparator, refuted against the per-target envelope, and
supported against the cross-fit selector. All three authorities, the metric, delta, alpha and the
decision rule were fixed before any confirmatory number existed.

**May claim, and this is the mechanism.** The selector reaches its low score by choosing the two
shortcut baselines for 80.4 per cent of targets, 252 of 403 for expression magnitude and 72 for cell
cycle, whose standalone scores are 0.114839 and 0.002541. A2's aggregate, 0.114884, is therefore
within 5e-5 of the expression-magnitude comparator alone. The same two baselines dominated the
per-target envelope on the development split, where they won 196 of 323 targets. **Selection on
truth-free features lands on the same two baselines as selection on the truth, and the consequence
is opposite: the envelope becomes strong and the cross-fit selector becomes weak.** On STATE in log
space the selector instead picks ridge and the pseudobulk delta for 71.8 per cent of targets, A2 lands
at 0.199684, and no verdict moves.

**May not claim.** That this was predicted. That a flip is general, since it occurs in one of the
cells measured so far. That A2 is a defect, since pre-registration v1 section 9 states A2 is not
bounded below by A1 and the analysis code declines to assert it. That GEARS adds value, since being
supported against a comparator weaker than a deployable pseudobulk delta is not evidence of value.
The honest reading is the reverse: a selection rule that avoids looking at held-out truth can yield
a comparator so weak that a refuted model becomes supported, and a benchmark that adopted such a
rule for principled-sounding reasons would report the wrong verdict.

**Must state in the body.** That Amendment 06's branch definitions omitted A2, that its conditional
claim is falsified, and that this amendment is post hoc. A paper whose integrity chain is a selling
point cannot quietly repair a pre-registration.

## D. The cache-naming fix, recorded because it touches a reported number

The out-of-fold cache was named `a2_oof_cache_{env}.npz`, keyed on environment only, while the
dataset is loaded in the model's own value space. Running GEARS first would have written raw-count
fold labels that STATE and CPA would then have loaded while scoring in log space. Fixed before any
A2 number was produced, by keying the cache on environment and variant together. Regression evidence
that the fix changed nothing already computed: re-running `STATE / RPE1` with A2 off reproduced the
existing artifact on all 128 fields with zero differences. The analysis script's SHA-256 prefix moved
from `3cb629af14142b18` to `a5c4974b2d17b0e0`, identical on all three machines. The sixty training
runs are unaffected, since their `code_fingerprint` covers the runner, which was not touched.

## E. Integrity

SHA-256 in `PREREGISTRATION_v1_AMENDMENT_07.md.sha256`, timestamped in
`PREREGISTRATION_v1_AMENDMENT_07.md.ots`. The timestamp proves only that this text existed at
stamping time, which is after the result. It is not evidence of prospective commitment and must
never be cited as such.
