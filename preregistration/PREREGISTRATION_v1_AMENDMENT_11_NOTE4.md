# Amendment 11, note on runs stopped by memory exhaustion on the second host (2026-09-25)

Written before any run of Amendment 11 had produced a prediction.

At about 14:30 Beijing time the second host ran out of memory while six runs built their datasets,
and the kernel stopped five other runs between epochs 2 and 4 without a prediction (K562 splits
20260960 and 20260961, RPE1 splits 20260980, 20260981 and 20260982). Under the rule of the
storage-failure note these five restart from the beginning, with the same split, seed and recipe, on
the first host in the registered environment (torch 2.5.1+cu121). The decision precedes any outcome,
and every restart and host is reported.
