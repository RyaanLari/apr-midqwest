# Milestone 1 laptop custody

November 22, 2026 UTC. The laptop stopped at the next valid checkpoint after the 09:20:56 UTC request. Both passive supervisors ended before the stop marker was created. The original interleave reached terminal exit and has no queued launch. The GTX 1650 Max-Q reported zero compute processes, 0 MiB and 0% utilization. Laptop demo fits were zero. [Immutable stop record](../../../artifacts/milestone1-laptop-cooperative-stop-02/record.json) · [File hash index](../../../artifacts/milestone1-laptop-cooperative-stop-02/files.json)

## Suspended native studies

| Study | Valid saved position | Checkpoint SHA-256 | Charged and remaining |
| --- | --- | --- | --- |
| REP MNIST R1 seed 327071 | 4,840/8,590 updates, five epochs | a02e34924b827afd04c9cfe4dced9d3c8a79d546aa0f26f374ed9a3e1c72eeb6 | 6879.202 s charged, 21920.798 s original attempt allowance remains |
| W2 dense R1 slot 2, seed 104759 | 84/127 updates, 21,715/32,805 owned targets | 0982649d646c8266a6ad8c6ffe81217a846d05ab546512adbfbe75ae3b4f4634 | 274.507 s active in this partial, 43 updates and 11,090 targets remaining |


REP writer PID 23688 and launcher PID 12152 both exited 0. The closed native registry and original bridge are retained. The C01 laptop stage still has 11 terminal slots and 13 remaining, including the partial above. The lifetime preparation ledger, complete receipts, underlying checkpoint identities, ordered batch/tuple hashes, Adam tensor fingerprints and W2 AMP scaler fingerprint are preserved. The first read-only freeze was retained separately after direct tuple/list object comparison failed. The successful read-only pass used the native serialized setup identity and verified both original checkpoint byte hashes. [Retained first audit](../../../artifacts/milestone1-laptop-cooperative-stop-01/freeze-failure.json)

The following commands are exact suspended resume references. A resumed REP attempt requires separately authorized handling of its retained stop marker and existing lock. All laptop training remains suspended during Milestone 1. The W2 reference retains the original interrupted study, same GPU runtime, same output and verified calibration with 13 outstanding C01 exits. Its earlier administrative future slot is canceled. [Resume identities](../../../artifacts/milestone1-laptop-cooperative-stop-02/record.json)

### REP fixed repeat

~~~powershell
Set-Location -LiteralPath 'C:\Users\Ryaan\.codex\worktrees\qrkd-experiments\qrkd'
& 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe' '-s' '-B' '-X' 'utf8' 'scripts/run_vision_trial.py' '--vision-root' 'C:\Users\Ryaan\Desktop\qrkd\data\vision' '--output' 'C:\Users\Ryaan\.codex\worktrees\qrkd-experiments\qrkd\artifacts\rep-001-v1-queue' '--mode' 'all' '--wall-minutes' '365.3466333333334' '--stop-file' 'C:\Users\Ryaan\.codex\worktrees\qrkd-experiments\qrkd\artifacts\rep-001-v1-queue\pause.request'
~~~

### W2 original C01 continuation

~~~powershell
Set-Location -LiteralPath 'C:\Users\Ryaan\.codex\worktrees\qrkd-experiments\qrkd\artifacts\base002-language-cuda-source-de70cf1'
& 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe' '-s' '-B' '-X' 'utf8' 'scripts/run_comparative_language.py' '--device' 'cuda' '--model' 'C:\Users\Ryaan\Desktop\qrkd\artifacts\spec002-gpt2-checkpoint-20261122T050508Z\model' '--language' 'C:\Users\Ryaan\Desktop\qrkd\artifacts\spec002-language-sources-20261122T045645Z' '--ledger-dir' 'C:\Users\Ryaan\Desktop\qrkd\artifacts\proto001-wikitext-articles-v2' '--ledger-manifest-sha256' '7a992eb0fef5b44d01c1af0f60c3ae06c560301fd243a489d37503f19a87bae9' '--mode' 'trial' '--calibration-dir' 'C:\Users\Ryaan\.codex\worktrees\qrkd-experiments\qrkd\artifacts\rep001-base002-v2-interleave-02\language-calibration' '--output' 'C:\Users\Ryaan\.codex\worktrees\qrkd-experiments\qrkd\artifacts\rep001-base002-v2-interleave-02\language-c01' '--max-new-jobs' '13' '--wall-minutes' '90' '--stop-file' 'C:\Users\Ryaan\.codex\worktrees\qrkd-experiments\qrkd\artifacts\rep001-base002-v2-interleave-02\pause-language.request'
~~~
