# Amendment 11, note on a second compute host (2026-09-25)

Written before any run of the six splits named below had started, and before any of the first twelve
runs had produced a prediction.

To finish the second half of the test well before its completion deadline, six of the twenty-four
splits run on a second host: K562 splits 20260960, 20260961 and 20260962 and RPE1 splits 20260980,
20260981 and 20260982. That host's GPU (RTX PRO 6000, Blackwell) is not supported by the registered
torch 2.5.1+cu121 build, so these runs use torch 2.7.1+cu128 with the registered cell-gears 0.1.2,
torch-geometric 2.8.0 and the registered versions of every other package. Their splits are built on
that host from the same source files by the same code, and each is checked array for array against
the split built on the first host before training. Recipe, seeds, comparators, scoring and decision
rule are unchanged, the other eighteen runs stay on the first host, and every run is scored and
reported, with the host of each run recorded.
