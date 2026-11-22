# PETE CPU screen review

The fixed four-qubit mixer missed both promotion rules. Across the six fitting articles it averaged 0.523810 Spearman correlation with the teacher's next-token distribution distances. Current row-L2 R1 averaged 0.666667 and matched classical pooling averaged 0.390476. The mixer beat R1 on one window. Against pooling it won two, tied three and lost one. Each comparator required a 0.05 mean gain and four strict wins.

An independent read-only reviewer (`/root/review`) replayed the retained contexts using NumPy complex128, explicit dense gate matrices, a matrix polynomial and analytic derivatives. Across 108 teacher distances the maximum absolute discrepancy was 1.34e-15. Within-window correlations agreed to 1.12e-16, and all 36 reference Jensen–Shannon distances matched. Independent per-position and whole-input mixer gradient norms and per-window Huber losses agreed within 7.59e-19. The six mixer gradient norms ranged from 4.37e-5 to 5.81e-4. This replay checked the saved contexts against signed endpoint references. It did not constitute a second model-forward reconstruction of the intervening positions.

The producer ran on CPU with one Torch thread, seed 104729, with zero optimizer updates. Replayed endpoint errors (maximum absolute error scaled by the largest reference magnitude or one) were at most 1.08e-6 across both roles, within the frozen 1e-4 tolerance. The largest mixer central-difference error was 5.01e-14. This fitting result concerns the specified coefficients, inputs and observable. No held-out language loss was scored.

The [pre-scoring protocol](../../protocols/W2-PETE-CPU.md) was committed at `000d327`, the [runner](../../../scripts/run_pete_cpu_screen.py) at `48f89dd`, and the [per-window evidence](W2-PETE-CPU.json) at `7bd86c2`. The independent review used the Windows measurement file with SHA-256 `8876bbb0b664010b464f676a57955fd8dd41f7d257dc2e00e9e72fcda8404a63` before Git newline normalization and the retained binary `artifacts/W2-PETE-CPU-v1/contexts.npz` with SHA-256 `1bd0b62d88461dee98cf2116f2bd9f5ed911ff74b10fc3a48742b9e5ce4002f3`.

Reproduce from QRKD with the pinned local model and article release and the sibling PETE checkout. Use fresh output filenames for a second run.

```powershell
.\.venv\Scripts\python.exe -B scripts/run_pete_cpu_screen.py --raw artifacts/W2-PETE-CPU-replay/contexts.npz --result artifacts/W2-PETE-CPU-replay/result.json
```
