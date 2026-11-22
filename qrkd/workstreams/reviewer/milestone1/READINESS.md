# Milestone 1 independent review of the external return and representation

The external return at `649ffa7bbcd17a4c73b4b39adb714b9ae8122650` establishes **0 of 4 fits**. Windows and PyTorch identified one RTX 4070 Laptop GPU with 8,188 MiB. The committed launcher requires an RTX 4080 and exits before calibration on that device. Both registered seed differences, all development losses and all experiment wall times are missing observations. The input revision supplied independently to this review matches the worker's fetched commit. [Direct Git adjudication](partial.json)

I checked all nine payload sizes and SHA-256 digests against the exact Git blob bytes. The four CSV rows match the frozen roster and each records zero attempted and applied updates. The registered arms use ordinary KD slot 3 and native trig R1 slot 0, $T=2$, $\beta=0.5$, relation coefficients 0 and 0.025, and scale 1. The pinned executable selects the classical trigonometric backend for `trig_r1` and the dense state vector for `dense_fidelity_r1`. The GPT-2 revision, tokenizer, seven input archive members and training/development ledger agree with the independent source copy. [External audit script](inspect_partial.py) · [Independent enrollment and owners](input_reference.json)

| Seed | Logical updates planned | Owned fit tokens | Development tokens | Existing GTX 1650 dense R1 NLL | PPL | Active wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 104729 | 127 | 32,812 | 129,276 | 8.279661125 | 3942.8580 | 455.646 |
| 104759 | 127 | 32,805 | 129,276 | 8.262836539 | 3877.0760 | 431.218 |

I rebuilt the fit tapes and development ownership independently from the bytes of the released 256 fit and 32 development articles. The hash for the full set of development owners is `4fceb36804ff38c7b0429c2c50556a247677d3a8ed3a1801468188c02f33d600`. The historical GTX roster has neither ordinary KD slot-3 control and has dense R1 training for both seeds. Its 319-token disposable calibration took 3.18943 s with peak allocated device memory of 954,097,152 bytes. A separately authorized fresh GTX four-arm/seed roster will require its own full same-host pairing. [Input and historical receipt reconstruction](input_reference.py)

## Independent representation check

I multiplied explicit four-qubit state amplitudes, including the CNOT permutation, and compared them to the product of four squared cosines on real GPT-2 hidden rows for W2 training article 22064. The offsets were 1, 42, 85 and 126 in the first 128-token window. I averaged 32 contiguous coordinate bins for each representation, divided by $\sqrt{32}$, and grouped bin indices modulo four. Within each of the four aggregated coordinates the overlap is periodic and even in the angle difference. The linear map from native hidden coordinates has rank four and nullity 380 for the student, 764 for the teacher. [Explicit state and derivative calculation](actual_pair.py)

Keeping directed occurrences (0,1), (1,2), (0,1), (2,3) yielded maximum value discrepancy $3.33\times10^{-16}$, scaled Huber loss $2.0478973709\times10^{-6}$, and raw student-gradient norm $6.5243386914\times10^{-6}$. An independent dense finite difference gave $6.5645195391\times10^{-6}$ for the signed directional VJP, versus $6.5645202897\times10^{-6}$ analytically. Endpoint coordinate finite differences agreed within $5.77\times10^{-16}$. Dropping the repeated pair changed the weighted loss to $1.4294021150\times10^{-6}$ and exchanging two teacher identities changed it to $6.2652948610\times10^{-6}$. The producer's four fp32/fp64 native checks meet the declared tolerances and the teacher gradient is absent in each weighted Huber graph. The capture uses a CPU fp32 forward with matching initial student tensors. The historical GPU calibration preserved pooled-input VJP statistics. [Independent results](actual_pair.json)

The tensor-role source is `499ef38726e1a5dcdc48ec95dc27eda24e99893b`. Its isolated CPU four-pair plus VJP timings are 3.021 ms dense and 1.655 ms trig. These measure fixed-feature evaluation. Student utility and end-to-end runtime require the four actual training receipts. The existing representation evidence supports a classical expression for this specific global one-block kernel. The two-seed development experiment can provide a descriptive effect; the full paper's claims, other depths/tasks and protected confirmation require additional evidence.

## Replay

Run these from the reviewer checkout with the three pinned commits available locally. The scripts read data and do not invoke a model optimizer.

```powershell
$root = 'C:/Users/Ryaan/Desktop/qrkd'
$laptop = 'C:/Users/Ryaan/.codex/worktrees/qrkd-experiments/qrkd/artifacts/rep001-base002-v2-interleave-02'
& "$root/.venv/Scripts/python.exe" -s -B -X utf8 workstreams/reviewer/milestone1/input_reference.py $root $laptop
C:/ProgramData/Anaconda3/python.exe -B -X utf8 workstreams/reviewer/milestone1/actual_pair.py
C:/ProgramData/Anaconda3/python.exe -B -X utf8 workstreams/reviewer/milestone1/inspect_partial.py
```

Independent reviewer `01a20188-c71a-7c51-9938-ddccdca93cd0`. Accept the external partial run record and the scoped representation identity. The fresh GTX training comparison awaits terminal receipts.
