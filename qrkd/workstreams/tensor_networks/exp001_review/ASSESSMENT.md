# Independent replay and resource audit for EXP-001

On 2026-11-22 UTC, a single-core Windows run reproduced the producer’s original preflight rejection, corrected replay and scientific failure control. The four canonical directories contain 28 files totaling 47,393 bytes. Their file sets, byte counts and raw SHA-256 digests match the four retention manifests. Each producer run manifest separately matches its six non-manifest files. The archived replay identifies the corrected primary by its raw manifest digest. [Independent audit receipt](audit.json)

| Independent check | OS exit | Observed result |
| --- | ---: | --- |
| Initial revision replay against its archived primary | 2 | Protocol fingerprint rejected, before output-directory creation or workload launch. The archived primary had already passed all 10 numerical checks. |
| Fixed revision replay against its archived primary | 0 | All 10 checks passed. The numerical result was byte-identical to the archived primary and replay. |
| Fixed revision with the strict archived configuration | 1 | Four checks passed and six failed. The numerical result was byte-identical to the archived failure control. |
| Direct execution of the fixed workload child | 0 | All 10 checks passed with the same successful numerical digest. |

The first revision was `9c103b9205a48b8e2a58286a4c09216b86674284`. Its manifest writer hashed raw protocol bytes, and its replay reader normalized CRLF to LF. The Windows checkout reproduced the resulting conflict. The corrected revision `f7df44f9fc070e922eb46d84770fcc4d21547323` uses the same protocol normalization in both paths. Its successful raw results digest is `ff10726956e78945b68768e9687016fd2cf969384ff6f5a537f30c4baa68cf17`. The strict fixture retained its original tolerance of 10⁻³⁰ and produced `a4c86da44d9fdf20a997bacc89a6392ab57e86e515afd21bbdfd6df6a18f43d0`. The reference config and code identity were verified independently of the producer checkout.

For the direct worker, the audit parent retained the process handle and queried Windows after exit. PID 20600 consumed 0.078125 s kernel CPU and 0.171875 s user CPU over its lifetime. Its internal workload consumed 0.0625 s CPU, within the externally measured 0.2500 s lifetime total. The recorded workload wall time was 0.0647431 s within a 0.3051551 s outer launch-to-exit interval. The child reported a peak working set of 22,503,424 bytes. The parent checked CPU time independently. Memory has only the producer’s in-process measurement. One cold observation per configuration supports a check of measurement scope. It provides no throughput estimate or training-step cost. [Windows GetProcessTimes documentation](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-getprocesstimes)

The audit used CPython 3.11.5 and a clean local clone of the producer revisions. The fixed launcher recorded a clean tree for both executed workloads. The auditor was frozen at `af28edd4f6b43fd61139ae92da28acdc31ac3a25` on the tensor-network role branch. Its receipt SHA-256 is `473d634840a3d83370cf96cb7b15b6bb2b79b5c23d2e85c3f9cd1362e9e85337`. Raw rerun files are in `artifacts/exp-001-tn-review-01/{corrected-replay,strict-control,direct-worker}` in that role’s worktree. The tracked receipt includes the replay and failure manifests, file hashes, commands, observed process exits, and the preflight stderr. No active jobs remain. EXP-001 acceptance belongs to the coordinator and independent reviewer. F01 and A04 remain unresolved by this diagnostic.

From the tensor-network worktree, run these PowerShell commands with the producer revisions available in the local Git object store and a fresh output path. The first three commands bind the shell and its child processes to one available logical CPU. [Audit code](audit.py)

```powershell
$auditProcess = [Diagnostics.Process]::GetCurrentProcess()
$auditMask = $auditProcess.ProcessorAffinity.ToInt64()
$auditProcess.ProcessorAffinity = [IntPtr]($auditMask -band (-$auditMask))
& 'C:\ProgramData\Anaconda3\python.exe' -B -X utf8 workstreams/tensor_networks/exp001_review/audit.py 'C:\Users\Ryaan\Desktop\qrkd' artifacts/exp-001-tn-review-rebuild
```
