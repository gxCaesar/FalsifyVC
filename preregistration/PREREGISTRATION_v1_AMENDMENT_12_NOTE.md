# Amendment 12, note on the compute host (2026-09-25)

Written before any STATE run of Amendment 12 had produced a prediction.

The first launch of the twenty runs shared a four-core CPU quota with other users' jobs and reached
about 300 of 4,000 training steps in forty minutes, which would have taken about nine hours per run.
The runs were therefore relaunched on a second host with the same software environment (arc-state
0.10.5, cell-load 0.10.3), the byte-identical feature files and the same command, sharing two GPUs
with the Amendment 11 runs. The relaunched runs are the registered runs. The first launch is
abandoned for throughput, no prediction of it existed when this note was written, and none of it will
be scored.
