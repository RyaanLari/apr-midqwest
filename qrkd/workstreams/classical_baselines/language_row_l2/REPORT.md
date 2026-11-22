# Row-L2 R1 preserves the native relation graph

The candidate replaces the native division by √32 with the historical division by max(row L2, 10⁻¹²) after forming 32 contiguous bin means. The final-layer tap, ordered first-window pairs, unit angular scale, four-wire R1 fidelity, teacher targets, mean Huber and outer coefficient 0.025 follow the registered design. [Prospective protocol](PROTOCOL.md) · [Objective](objective.py)

The synthetic FP32 and FP64 checks compare the exact trigonometric scores with a separate 16-state simulation of Ry and the open CNOT chain. They also compare signed score and weighted Huber adjoints against a separate analytic raw-hidden pullback. Maximum score errors were 4.34e−8 and 3.33e−16, respectively. Maximum weighted Huber raw-hidden derivative errors were 3.12e−11 and 1.05e−19. All six FP64 directional and coordinate finite differences agreed within 8.53e−14. Reordering physical teacher rows with correctly resolved pair indices preserved the loss exactly. Using stale indices changed the raw Huber by 0.02420. Identical rows had exact zero Huber and zero gradient. Repeated occurrences keep their weight. Positive rescaling of rows whose norm stays above epsilon preserved row-L2 scores, while the native objective changed. [Fixture](verify.py) · [Measurements](verification.json)

| Archived GEOM fit seed | Native λ=.025 hidden gradient L2 | Row-L2 λ=.025 hidden gradient L2 | Historical native selected-parameter ratio | Historical row-L2 selected-parameter ratio |
| ---: | ---: | ---: | ---: | ---: |
| 104729 | 6.5243e−6 | 1.1497e−3 | 0.00023192 | 0.03978489 |
| 104759 | 6.3536e−6 | 1.7612e−3 | 0.00018539 | 0.06871577 |

The two archived physical first windows use the original four semantic positions and four ordered occurrences, with the 01 edge repeated. They reproduce the historical Huber terms to 3.73e−8 and the row-L2 raw-hidden gradient agrees with the independent oracle to 3.38e−11 across both. The last two columns reaggregate the sealed historical embedding, block and final LayerNorm tap measurements from that study. They describe selected parameter tensors at the archived after-one-step state and initially motivated the candidate. Eligibility requires the prospective full-parameter evidence at the untouched seed-209837 initialization. The local process used one CPU thread and opened no model weights, corpus or development data. [Archive checks and SHA-256 identities](verification.json)

The epsilon test correctly distinguishes the finite smooth-side adjoints and the radial kink at epsilon. PyTorch uses the outer-rule derivative at equality, zero in the tested radial direction, while the left radial derivative is one in epsilon-scaled coordinates. Ordinary half and BF16 trials promote the forward calculation to FP32 and have finite student gradients. A deliberately zero FP16 leaf with an active unit upstream normalization adjoint has a finite FP32 forward and overflows when its gradient is cast back to FP16. This is a representability limit of the historical rule. The precision-matched live gate refuses nonfinite full-parameter gradients. [Clamp and mixed-dtype fixtures](verification.json)

A separate synthetic causal-actor smoke exercised the exact portable inner calculation on four physical windows, 19 owned targets, a tied output projection and a 29-class full vocabulary. One expected relation ran on physical row zero. An untiled oracle checked full CE/KD and both relation parameter gradients using the same tensors. The only initial failure was the smoke's absolute tolerance for an ordinary gradient of roughly 105.1 under distinct FP32 reduction orders. The observed relative difference was 5.70e−8. The rerun used a relative tolerance of 5e−7 for the synthetic ordinary quantities and preserved the original fixed scientific checks and auxiliary tolerances. Its auxiliary norm discrepancies were at most 1.86e−9. The smoke checked that model weights, RNG and installed gradients remained unchanged. [Actor smoke](smoke_actor.py) · [Actor measurements](actor_smoke.json)

## Reproduction and next evidence

The source packet is pinned at 1cae52f7dba13395cc54e22e31741cdc35373f40, with prospective protocol frozen at 0078ee2dfc572da19d0a1d2417bbd144aecfbadf. Reproduce the model-free checks from this worktree using the project interpreter and a new output path.

~~~powershell
python -s -B -X utf8 workstreams/classical_baselines/language_row_l2/verify.py --archive-root <GEOM-fit-bank> --output <new verification.json>
python -s -B -X utf8 workstreams/classical_baselines/language_row_l2/smoke_actor.py --output <new actor_smoke.json>
~~~

The full-model CPU8 invocation is separate. It requires the immutable de70cf1dd6c0f57ef59455a8eefe5c493c5d722e native snapshot and only the two frozen GMATCH helper scripts at 9be00036395455e90846275b363d91172056fe64. The exact native loader uses the original SPEC-002 manifest and prepared train path to verify pretrained model origin. The probe independently binds all actual gradient batches to the corrected P1 training ledger.

~~~powershell
python -s -B -X utf8 <row-l2>/probe.py --native-root <de70cf1-native-snapshot> --gmatch-root <9be0003-helper-directory> --input-root <wiki4080-input> --spec-source <wiki4080-input>/spec002-language-sources-20261122T045645Z --cpu-core 8 --output <new-output-directory>
~~~

The supervisor owns CPU affinity and process limits. The command emits source identity, per-anchor masks and numerical results, or a preserved failure. Only the first four registered logical batches can contribute to the median. The fixed criterion is 0.01–0.10 inclusive for the median auxiliary/base full-parameter norm ratio, with finite live gradients and all shared identity checks. A verified CPU result measures its own precision and device. A subsequent GPU trajectory requires its precision-matched gate, its independent review and the coordinator's separate release. No quality, optimizer or official-comparison result has been measured under this packet. [Portable probe](probe.py) · [Source and measurement hashes](packet.json)


The returned CPU8 diagnosis passed its registered strength gate. [Native results and independent sign-off](CPU8.md)
