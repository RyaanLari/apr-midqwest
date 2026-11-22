# W2-WARM-R1-PROBE remote CPU0 handoff

Root authorized the read-only fitting probe after the heavy CPU8 L2 process exits. The companion fixed protocol is commit `048e3cb`. Fetch the two child runtimes from `b565d92`, and pin the independent Windows Job Object supervisor already used by the peer for PCA-GRAD/L2. Its historical control receipt is `952b87aa:handoff/language-minilm-v1/peer/w2-pca-r1-grad-v1/outer.json`. Before dispatch the peer must record the exact local supervisor hashes, the actual complete child argv, the checkpoint path and its SHA-256, and an absent output directory. The liaison handles the hard launch after the independent source review.

| File under language_warm_r1 | SHA-256 (LF Git bytes) |
|---|---|
| probe.py | 50f95b08991faa4a962f9a8b1d671d2ed8ef97e6393785a3cae73cf3928fca3d |
| math_probe.py | d166d2de4273b07345b5a577d98699747832b7afb2617671e17eb91696ffe09c |

**Hard outer bounds** are 900 seconds, Windows Job Object with affinity mask 1 (CPU0), hard committed memory at most 5,905,575,936 bytes, monitored exclusive process-tree working set below 5,905,580,032 bytes, one intra-op and inter-op Torch thread. Preserve all owned descendants including venv launchers. Return the real observer’s argv, timing, peak working-set/committed memory, spawned processes, exit code and zero active job processes. Use the usual kill-on-close job. The temporary generic polling supervisor at `4654458` was withdrawn after independent review of Windows venv descendants. The driver adds its own elapsed-time, RSS and no-CUDA guards inside the outer hard envelope.

Use the existing authenticated native source tree at de70cf1dd6c0f57ef59455a8eefe5c493c5d722e and wiki4080-input mirror cddf1b8c07c77611c62b9abe99ccf1b07bbd22ef. These three fitting-only inputs are separate: native public GPT-2 archive/model directory; original SPEC language source directory for the native model loader; corrected public W2-only fitting ledger for the 254-step tape. Historical ordinary KD checkpoint `artifacts/W2-LU1-R1/ordinary_kd/student.latest.pt` is opened read-only with trusted hash, restricted weights-only load and private mmap. The output directory must not yet exist and must be outside any input directory. The child saves one scalar/identity record per completed anchor, plus final eligibility or an explicit failure. Preserve partial records and skip any insufficient result.

The peer should substitute its absolute paths in this argv and run it through the existing signed hard outer supervisor. Use the CPU-only venv with PyTorch/Transformers release matching earlier diagnostics. The source detector rechecks eleven native files.

```text
<venv-python> -s -B -X utf8 <warm>/probe.py --mode probe --native-root <workspace>/wt-eff-native --input-root <workspace>/qrkd/artifacts/wiki4080-input --spec-source <workspace>/qrkd/artifacts/wiki4080-input/spec002-language-sources-20261122T045645Z --checkpoint <workspace>/qrkd/artifacts/W2-LU1-R1/ordinary_kd/student.latest.pt --output <fresh-probe-output> --cpu 0
```

The four new fit batches carry 256, 293, 256 and 256 owned targets on training articles row24323 and row18418. Their ordered four-batch digest is `d3666a4083754a5853cc4c02b3e1084e487b4187022b7a1b1a7ec24f0fa2ca24`. The local tape-only replay used logical CPU6 and materialized zero GPT-2 models. The separate disposable synthetic six-layer test matched whole-parameter ordinary-KD and weighted-R1 gradients with relative L2 errors 1.43e−7 and 2.54e−7, and signed cosine within 2.31e−8. One simulated AdamW step from a synthetic nonzero moment/counter fixture agreed with a real disposable optimizer exactly in FP32 parameter coordinates. All seven gate/boundary controls passed. [Source and token owners](fit_tape/tape.json) · [Synthetic measured checks](smoke.json)

The host CPU diagnostic uses the actual warmed parameter and moment tensors, signed gradients from FP32 compute and the archived CPU RNG. CPU0 never initializes CUDA. Historical CUDA RNG bytes and the AMP state are only identified. The returned `simulated_AdamW_step_128` metrics are FP32 scalar-operation deltas on cloned parameter chunks, each computed from the same retained moments, even for scientific anchors 129–131. A separate matched suffix would be scientifically discussable only if the four-anchor gate passes. A source/resource failure remains unassessable.
