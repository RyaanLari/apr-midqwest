# Independent EFF-LM-01 CPU review

On four genuine WikiText-2 fit rows, all three native backends passed the checks against an independent path-sum calculation at one and two encoding blocks. The checks covered every student pair's entire raw hidden-input Jacobian, the signed VJP and the actual coefficient-0.025 Huber gradient. The teacher received no training adjoint. A second edge set exercised reversed, repeated and self-pairs. For two blocks, the FP32 transfer differed from the reference by at most 2.37×10⁻⁷ on scores and 8.47×10⁻¹² on the raw weighted gradient, a relative gradient difference of 1.84×10⁻⁶. FP64 errors were 4.44×10⁻¹⁶ and 3.13×10⁻²⁰. Dropping the interior CNOT staircase changed an actual student score by 0.01729475. Removing the repeated edge changed weighted Huber loss from 1.85528×10⁻⁵ to 1.30671×10⁻⁵. [Full derivative checks](jacobian.json)

On the same four rows the four-state transfer had lower median CPU time for the two-role forward plus student reverse. The table gives each implementation's median block time, and a separately calculated median paired log-speed ratio. Its descriptive 95% interval resamples ten matched blocks. Each block contained 16 calls in alternating backend order. [Paired samples and calculation](cpu_costs.json)

| Two-block dtype | Dense median | Transfer median | Paired dense/transfer ratio | 95% interval | Dense / transfer saved storage |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 14.075 ms | 8.347 ms | 1.721× | 1.316–2.300× | 2,992 / 6,128 B |
| FP64 | 13.899 ms | 9.721 ms | 1.311× | 1.227–1.816× | 5,728 / 11,872 B |

The faster transfer saved **more autograd storage** for this two-block case. I re-executed the graph-storage hooks and recovered every saved logical- and distinct-byte count for the eight configurations. Windows process peak working-set growth included the interpreter and other allocations. The classical R1 producer separately instrumented PyTorch allocation timelines. All 12 of its trace digests, allocation peaks, and end balances matched an independent replay.

With one role-specific pair-plan construction charged per call, the classical grouped-wire R1 implementation had lower median time than the native eager trig path in both precisions. The paired ratios were **1.318×** (1.166–1.981) at FP32 and **1.715×** (1.497–2.279) at FP64. Cached bins were faster than grouped wire in FP32 on this execution. Reversing the order of stored teacher rows while preserving semantic IDs passed the independent raw-gradient check. Using an uncorrected index table changed a teacher score by 0.012077. [Reordered-row checks](r1_plans.json)

These measurements cover the hidden-to-relation computation on the recorded CPU. The two studies have distinct native baselines and cannot be pooled into one speed ratio. They supply no measured whole-model training or GPU speed ratio. Separate matched complete-step receipts are needed for those claims. [Signed CPU scope](CPU_REVIEW.json)

The commands below run on CPU with a single Torch thread. Supply the classical producer's retained raw directory, including its 12 compressed allocator traces.

```powershell
$py = 'C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe'
& $py -s -B -X utf8 workstreams/reviewer/language_efficiency/jacobian.py
& $py -s -B -X utf8 workstreams/reviewer/language_efficiency/r1_plans.py
& $py -s -B -X utf8 workstreams/reviewer/language_efficiency/cpu_costs.py C:/Users/Ryaan/.codex/worktrees/qrkd-classical-baselines/qrkd/artifacts/eff-lm-01-run2
```
