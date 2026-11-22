# BASE-002 D1 MNIST development results

2026-11-22 UTC. All 160 fixed-dose jobs and all 48 separate same-ceiling jobs completed at the registered scope. Both searches selected the same C01 and C02 settings and produced identical selected development accuracy numerators across phases. The same-ceiling comparisons exceeded P1's 1.05 realized-spend criterion. This report covers MNIST development. The corrected WikiText-2 GPU queue is still running. [D1 protocol](../../../research/protocols/BASE-002-D1.md) · [P1 A1](../../../research/protocols/PROTO-001-P1-A1.md) · [Complete machine evidence](../../../research/evidence/BASE-002_D1-MNIST-full.json)

The common fresh teacher used the native compact MNIST implementation and trained task CE for ten Adam epochs on 8,192 fit images. Every scored model used 128 student updates at batch 16. Each development score covers the same 2,048 selected official-training images. Across all valid jobs for a seed, the initial parameter hash, image ID order and semantic tuple schedule hash matched. The final audit verified all retained student checkpoint bytes. [Teacher and primary split identity](../../../research/evidence/BASE-002_D1-MNIST-primary.json)

| P1 comparison | Reference, mean accuracy | Candidate, mean accuracy | Candidate minus reference, seed 104729 | Candidate minus reference, seed 104759 |
|---|---:|---:|---:|---:|
| C01, KD slot 3 versus dense R1 slot 0 | 22.6074% | 22.0947% | +0.4395 pp | −1.4648 pp |
| C02, trig R1 slot 0 versus first-wire HS slot 2 | 22.0947% | 22.6563% | +0.0488 pp | +1.0742 pp |

C01 selected ordinary KD at T=2 and β=0.5. Its R1 counterpart adds lambda 0.025 to that same KD objective and uses scale one. The C02 classical portfolio selected the explicit trig R1 at that setting. First-wire HS selected lambda 0.4 at scale one. C01's mean change is −0.5127 points, and C02's is +0.5615 points. These are paired development results after tuning. The held-out practical-effect tests remain unmeasured.

All twelve dense/trig R1 pairs across both seeds and six settings gave the same final accuracy numerator. Their FP32 optimizer trajectories had largest absolute objective difference 2.48×10⁻⁵ across 1,536 matched update records. No paired model checkpoint was bitwise identical. On the training-only FP64 batch, the methods' maximum R1 value and student VJP discrepancies were 4.44×10⁻¹⁶ and 2.50×10⁻¹⁶. The analytic code reproduces the same specified kernel at numerical precision, and its paired learning results agree at the measured accuracy resolution.

The broader unequal-opportunity comparison ranks cosine slot 2 first among the 54 paired settings of nine generic families at 22.8271% mean accuracy. Dense R2 slot 0 ranks first across the 18 settings of three quantum-derived families at 23.0469%. Task-only and the RKD anchor reach 18.6035% and 22.8271%, respectively. The recipe, outcomes, fit overhead and all schedules remain in the raw ledger.

| Same-ceiling search | Cold wall reference | Cold wall candidate | Seed wall ratios | Cold aggregate ratio |
|---|---:|---:|---:|---:|
| C01 | 309.166 s | 346.383 s | 1.627, 1.185 | 1.1204 |
| C02 | 416.420 s | 432.426 s | 1.075, 1.159 | 1.0384 |

The four group ceilings were 1,800 seconds, with 1,368 to 1,491 seconds remaining at closure after rounding. The groups each ran their six prescribed slots on both seeds and reached the quota. The independent compute phase saved every update. The measured worker ledgers total 2,150.379 seconds for fixed-dose and 887.569 seconds for same-ceiling, counting common preparation once in each phase total. Shared preparation used about 206 seconds. Cold accounting charges it to each relevant arm, with measured process CPU and wall retained separately. These are one-CPU-core measurements under normal concurrent host activity. The phase ledger separately includes input verification, per-method training-time calibration, optimization, checkpoint writes and development work. Python import time is outside the inner worker clock.

Twelve initial feature-match jobs ended before optimization because the code looked for the declared ridge key at the wrong configuration level. A technical path correction reran the same twelve recipes and charged the original 34.994 seconds. In the compute phase one KD job reached update 33 before a Windows sharing error replacing its synced checkpoint file. A bounded same-file replacement retry was added, and the original identical slot completed on replay. The 4.168-second failed run and its 33 unscored optimizer steps remain charged. The final audit uses the repaired receipts while keeping the original failed job histories. The 44-job aggregate JSON interruption also remains in the attempt timeline. [Attempt ledger](../attempts/BASE-002_D1.json)

## Replay and custody

Use the recorded project Python and the assigned repository checkout. Point the commands at the canonical official vision data directory and P1 vision ledger. Run prepare, calibrate, trial and compute as distinct modes on the same hardware. The two exact retry modes apply only when the archived original technical failures are present. The complete raw archive is closed to writes, and its manifest covers 881 files and 142,928,409 bytes after excluding transient temporary files and the output lock.

~~~powershell
$py = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
$shared = @('--data-root','C:\Users\Ryaan\Desktop\qrkd\data\vision',
            '--ledger-dir','C:\Users\Ryaan\Desktop\qrkd\artifacts\proto001-group-ledger-v1\vision',
            '--output','artifacts/base002-vision-replay')
foreach($mode in 'prepare','calibrate','trial','compute') {
    & $py -s -B -X utf8 scripts/run_comparative_vision.py @shared --mode $mode
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& $py -s -B -X utf8 workstreams/classical_baselines/base002/check_vision.py artifacts/base002-vision-d1-20261122 --phase trial
& $py -s -B -X utf8 workstreams/classical_baselines/base002/check_vision.py artifacts/base002-vision-d1-20261122 --phase compute
~~~

[Audit implementation](../base002/check_vision.py) · [Current D1 continuation](../base002/HANDOFF.md)
