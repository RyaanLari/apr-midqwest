# REP / BASE GPU custody

This operational handoff records the approved, outcome-independent administrative interleave. Only the experiments role launches work on the GTX 1650 Max-Q. The registered scientific queues and their source hashes remain fixed.

## Verified first turnover

Original REP writer 11980 completed the designated first fidelity endpoints, exited 0 after 4,034.421 seconds and checkpointed the next MNIST scratch job at update 99. The independent restore witness verifies checkpoint identity, all seven Adam counters and 760 subsequent batch/tuple updates through the immutable first resumed epoch at update 859. [First paired block](FIRST_BLOCK.md) · [Restoration witness](../../../artifacts/rep001-base002-v2-custody-03/restore-step99.json)

The first BASE C01 segment launched as Windows wrapper PID 19856 and actually trained as PID 23776. It exited 0 after 5,384.938 seconds of outer wall time. The calibration wrapper used 39.953 seconds, giving 5,424.891 seconds of measured exclusive wall for the whole block. The initial clock was implemented in the inner runtime, which excluded interpreter startup and allowed the next safe update boundary. The outcome-independent next clock also observes the outer process. The original run recorded 11 terminal jobs, with the next R1 slot 2, seed 104759 paused at update 84 and 21,715 targets. Carry its 274.507 seconds prior active wall, optimizer and AMP state through the source's original resume path. The checkpoint hash is 0982649d646c8266a6ad8c6ffe81217a846d05ab546512adbfbe75ae3b4f4634. Feeder setup across invocations remains in the original additive process-cost ledger. [Original bridge journal](../../../artifacts/rep001-base002-v2-interleave-02/interleave.json) · [C01 summary](../../../artifacts/rep001-base002-v2-interleave-02/language-c01/trial/summary.json)

## Active lease and continuation

REP resumed as actual GPU PID 23688 under launcher PID 12152. The original first productive clock is 08:33:49 UTC and the 90-minute request boundary is approximately 10:03:49 UTC, or an earlier definitive queue completion. The passive custody observer PID 12680 in session 86938 is bound to that actual writer. It inherits the clock from the original observation and waits for the named writer's durable checkpoint and exit before any BASE launch. Earlier passive observer versions were replaced before launching work. Their records preserve the original transition and fixes for Windows launcher identity and outer stop-clock handling. The actual GPU writer was continuously active through those replacements. [Current custody journal](../../../artifacts/rep001-base002-v2-custody-06/custody.json)

The observer holds the Windows byte-range lease at artifacts/.rep-base-gpu-custody.lock. Scientific writer locks remain artifacts/rep-001-v1-queue/.queue.lock and artifacts/rep001-base002-v2-interleave-02/language-c01/.segment.lock. The next BASE turn uses the same frozen source directory, exact v2 ledger, calibration, output and ordering. It permits at most 13 new terminal slots or 90 minutes, with a cooperative signal and final checkpoint at the next safe boundary. The journal preserves actual launcher and training IDs, cumulative preparation, checkpoint hashes, exits and each subsequent command. REP wall charge includes every original attempt segment up to its 480-minute limit. After the first 24 C01 slots finish, the controller lets the remaining original REP allowance run without interleaving. If BASE cannot execute normally, the remaining REP allowance remains available. [Operational source](continue_gpu.py)

~~~powershell
& C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -s -B -X utf8 workstreams/experiments/rep001/continue_gpu.py --prior-bridge artifacts/rep001-base002-v2-interleave-02/interleave.json --continued-clock artifacts/rep001-base002-v2-custody-03/custody.json --output artifacts/rep001-base002-v2-custody-06 --vision-minutes 90 --language-minutes 90
~~~

This command identifies the already active observer. Interrupting a GPU writer or launching a duplicate would invalidate the custody chain. The next action is driven by the existing journal and lease.
