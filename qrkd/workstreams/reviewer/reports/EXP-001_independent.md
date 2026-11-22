# Independent review of the CPU instrumentation

The corrected diagnostic reproduced all ten numerical checks with exit zero and the same result-file digest. The deliberately tighter tolerances produced six failed checks with child exit one. The reviewer recommends accepting EXP-001 for reproducibility, process status and diagnostic resource instrumentation.

Reviewer `01a20188-c71a-7c51-9938-ddccdca93cd0` read the producer's task and failure histories at `0cc39670e9b7ccd384d7711d556dd175c40900cb`, verified all 28 raw digests, and reconstructed pass counts and exit status from the four archived runs. The first archived primary passed. Its replay launcher rejected inconsistent line-ending normalization before starting a child. The corrected code at `f7df44f9fc070e922eb46d84770fcc4d21547323` made the two protocol fingerprints agree. The original failure is retained. [Producer's run index](../../../research/evidence/EXP-001_X1.json)

The reviewer code at `212a2f89d7c1064f1eecf40a2c42ac11c90b54dd` also exercised the public verification and replay commands. Adding a space to a reviewer-owned numerical result left its JSON semantics intact and caused verification to reject the changed bytes with exit two. Attempting to reuse an existing output directory returned exit two and preserved every file. A replay using a fresh directory matched the original numerical SHA-256 `ff10726956e78945b68768e9687016fd2cf969384ff6f5a537f30c4baa68cf17` and linked the correct original manifest. A preliminary reviewer invocation against the now-advanced producer worktree correctly failed an input fingerprint check. The recorded replay used a fresh checkout of the exact fixed commit. [Reviewer output](../exp001_checks.json)

I inspected the independent tensor-network run at `e242d9aabc67125699827f1d0068b9c56c6438b1` and its Windows process-time measurement. Its independently observed child lifetime used 0.2500 CPU seconds against the child's 0.0625 workload CPU seconds. The shorter interval excludes interpreter startup and exit. Peak working set is measured within the workload child and includes earlier process allocations. There is one cold observation per archived configuration. The test supports resource accounting for this deterministic CPU diagnostic. F01 still needs a complete training step and operation ledger, and A04 still needs a language evaluator audit. The environment recorded NVIDIA and Intel display hardware but did not test accelerator execution. [Resource assessment](../../tensor_networks/exp001_review/ASSESSMENT.md)

The independent successful run under CPython 3.11.5 took 3.615 seconds of shell wall time on 2026-11-22 from 04:50:27.567 UTC, shell PID 15276. It used an ordinary local clone under the reviewer's cache, no dataset, model, holdout, training or paid hardware. The producer's broader Windows operations-suite limitations remain recorded.

```powershell
git clone --no-hardlinks --no-checkout --local . workstreams/reviewer/cache/EXP-001-fixed-code
git -C workstreams/reviewer/cache/EXP-001-fixed-code -c core.autocrlf=true checkout --detach f7df44f9fc070e922eb46d84770fcc4d21547323
C:/ProgramData/Anaconda3/python.exe -B -X utf8 workstreams/reviewer/check_instrumentation.py C:/Users/Ryaan/Desktop/qrkd workstreams/reviewer/cache/EXP-001-fixed-code workstreams/reviewer/cache/EXP-001-replay-new
```
