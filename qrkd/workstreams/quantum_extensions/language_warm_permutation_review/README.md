# Warm R1 teacher-target permutation

The frozen mapping and detached target-bank API pass the independent source and fitting-tape audit. The native bank's factual target values, changed-vector count, and parameter-gradient magnitudes require the same-device receipt. This review used the original public fitting rows and historical checkpoint restore identities. It accessed zero new learning outcomes.

## What actually changes

All 127 native B4s and their four physical inputs agree with the original fit journal. They carry 32,779 owned predictions. At step 164 the first B1 owns one predictor and produces zero relation occurrences. The other 126 first windows each carry the ordered local graph [(0,1),(1,2),(0,1),(2,3)]. Its three unique edges have multiplicities (2,1,1). One fixed cycle permutes 126 *whole vectors*, with identical per-slot and joint distributions in exact FP32. The student still uses the recipient's live scores. Its ordinary four-window CE and output KD still use its own tokens and frozen teacher logits. Neither the optimizer tape nor the donor map requires shuffling during fitting.

The reconstruction found 111 cross-article donors and 15 same-article donors across 13 fitting articles. All 126 are different input windows. None of the 15 same-article matches shares any input token position or selected predictor with its recipient. Every active input has 128 tokens. In 11 moves the source and recipient's selected offsets relative to their own window differ despite having identical ordered local pair indices. The first four donors are 184, 240, 210, and 230. Sixty-eight donors occur later in the registered fit order. The design uses their frozen, fitting-only teacher targets before their turn and uses no future optimizer or student state.

For student unique scores s and detached targets t, all fidelity scores lie in [0,1]. With Huber delta one, mean over four occurrences, and weight four, the unique score VJP equals (2,1,1) times (s−t), componentwise. Its sign and size may both change. A bijection preserves the rolewise residual sums for fixed student scores. After multiplication by each recipient's different student Jacobian, it need not preserve the total parameter gradient, its alignment with ordinary KD or its magnitude. During fitting the student states can also diverge. Weights stay fixed. A synthetic accidental equality, left intact on purpose, yielded 125 changed vectors and zero signed-VJP discrepancy. It illustrates why the observed count of numerically changed vectors must be measured on actual bank bytes.

## Same-device execution requirements

The historical intact journal stores only semantic row identities and one mean Huber per eligible row. It cannot supply individual teacher targets. The historical ordinary and intact arms restored the same step-127 checkpoint, student weights, optimizer, loss scaler, and both RNG states. See the exact hashes in `map.json`. A keyed nonempty prepass on the original frozen FP16 RTX 4070 Laptop teacher should consume 126 singleton teacher calls and 16,128 input token presentations. This adds 126/508, or 24.8%, to the number of teacher calls over the continuation if run separately, without estimating a percentage of wall time. The bank payload is 2,016 bytes. One 128×768 final FP16 hidden tensor occupies 196,608 bytes, plus native model, activations, allocator workspace and metadata. Measure actual wall, allocation and replay overhead on the device.

Capture using the original causal sequences, B1 physical layout, model state, backend, evaluation mode and FP16 autocast for the transformer. Perform the original FP32 32-bin mean, wire reduction and native trig R1 outside autocast. The language-model head is unnecessary for the prepass. During real updates the ordinary KD path still requires its native head. Check each factual bank vector bit-for-bit against the corresponding live teacher first-B1 vector and compare a same-row loss, signed raw VJP and selected full-parameter witness against the original route. A structurally valid transposed source dictionary passes the bare marginal checks. The order of factual captures therefore matters. Restore/verify both RNG streams and AMP/optimizer/student/checkpoint identity before fitting. Check empty-row and duplicate treatment, teacher detach and ordinary lambda-zero replay. Charge fitting-only checks and any retries separately.

## Prospective interpretation

Follow reviewer registration `12324bd`. Primary is broken minus intact global token-weighted NLL at step 254. A negative value indicates directional attenuation of the prior harm. A value at most −0.0100 nats per owned token meets the frozen substantial-attenuation criterion. Broken minus ordinary uses ±0.02 separately. The original panel and its prespecified sensitivity remain with the formal reviewer. This one assignment estimates the effect of replacing target correspondence at fixed lambda on the named continuation.

## Replay

From the role worktree with the signed Git objects and the original fitting/tokenizer artifacts available in the canonical repository, run:

```powershell
C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe -B -s -X utf8 workstreams/quantum_extensions/language_warm_permutation_review/map_check.py --canonical C:\Users\Ryaan\Desktop\qrkd
C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe -B -s -X utf8 workstreams/quantum_extensions/language_warm_permutation_review/bank_check.py
```

Compare stdout as UTF-8 LF with `map.json` and `bank.json`. The latter is a synthetic API/VJP test. Numeric field reconciliation belongs to the subsequent fitting-only native receipt.
