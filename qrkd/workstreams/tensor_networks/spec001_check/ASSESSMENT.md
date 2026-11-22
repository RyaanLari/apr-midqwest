# SPEC-001 independent check of pair correspondence and student derivatives

On 2026-11-22 UTC, run SPEC-001-TN-001 exercised the `image_group_chw_v1` adapter at producer commit `d024f907172fffa132764d837ee3405e75328b29`. It used the producer semantics with an independent five-image input, changed physical and group orders on each side, and native channel widths two and four. The explicit two-wire statevector evaluator consumed the resolved teacher and student endpoint tensors on their respective sides. The analytic reference and all expected native gradients were frozen before execution at `54e3c2a95c42786dfd76e339f0a3ad259c16a422`. [Hand derivation](protocol.md) · [Input and evaluator](check.py)

The requested pair sequence was BC, AB, CA, AB, BB. Teacher indices were (0,1), (2,0), (1,2), (2,0), (0,0). Student indices were (2,0), (1,2), (0,1), (1,2), (2,2). Expected teacher fidelities were ½, ½, 0, ½, 1, and expected student fidelities were ½, ¼, ½, ¼, 1. The maximum absolute error was 1.110e-16. All 20 signed raw-input VJP entries agreed to 2.220e-16 and the raw teacher gradient was absent. Changing only the view of one member of the unselected C group, then requesting the otherwise common BB pair, raised the required complete-catalog mismatch. [Observed values and gradients](results.json)

Training integration must provide each side’s physical image keys, augmentation views, explicit group members, tap, channel layout and registered grid identity. Draw ordered pairs once from the semantic catalog. Resolve these keys separately on each side and pass each side’s native gathered vectors and encoding width to its own kernel. The comparison consumes the two scalar relation vectors in their shared order. Keep the student gather and encoder in the autograd graph and supply detached teacher targets. For this two-wire map both native vector widths are divisible by two. Other widths require a compatible declared encoding or adapter. The check exercises one image adapter with synthetic metadata and provides no evidence about historical author pair choices, other adapters, model optimization or final quality.

The program ran to exit 0 on one CPU thread in 4.456 s with 2.7.1+cu118 and float64. Reproduce from the frozen audit commit using the following command. It reads the pinned producer Git blob directly. The recorded output SHA-256 is `88d07fd43816df18bfaa65a398bc6a7397b69af6821302612206b445dfd98093`. [Run manifest](manifest.json)

```powershell
& 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe' -B -X utf8 workstreams/tensor_networks/spec001_check/check.py
```

This supporting assessment is ready for the independent reviewer making the SPEC-001 and A03 recommendations.
