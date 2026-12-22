# Amendments 11 and 12, note on runs stopped by a storage quota (2026-09-25)

Written before any GEARS run of Amendment 11 had produced a prediction and before any STATE run of
Amendment 12 had been scored.

Between about 13:50 and 14:05 Beijing time the first host's per-user storage quota was exhausted.
All twelve Amendment 11 GEARS runs on that host stopped between epochs 9 and 10 of 20 without
writing a prediction (K562 splits 20260951 to 20260956, RPE1 splits 20260971 to 20260976), and 14 of
the 20 Amendment 12 STATE runs failed before predicting (K562 seeds 3, 4, 5, 8, 9 and 10, RPE1 seeds
2, 3, 4, 5, 7, 8, 9 and 10). Six STATE runs had produced predictions, which have not been scored.
The runs on the second host were not affected.

Runs stopped by the storage failure before any prediction are restarted from the beginning with the
same split, seed, recipe and environment, with their caches and outputs on another filesystem of the
same host. This is decided before any of their outcomes exists and does not depend on any result. The
exclusion rule of the amendments still applies to a run that fails for any other reason or has no
validated prediction by 2026-09-26 06:00 Beijing time, and every restart is reported.
