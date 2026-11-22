# C03 preparation replay

The pipeline checks the signed staged BASE review, canonical fit-only teacher, and retained MNIST equal-trial audit before constructing a C03 target. It uses the native BASE vision objective with a relation-only override. The same teacher logits, task, student, labels, and semantic tuple tape carry through all five branches. The launcher runs a fit-only covariance bank and backward diagnostics. It has no optimizer or evaluation phase.

~~~powershell
& 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe' -s -B -X utf8 workstreams/classical_baselines/ctrl001/run.py --project-root 'C:\Users\Ryaan\Desktop\qrkd' --output artifacts/ctrl001-prep-d1-replay
~~~

The positive and negative target factories in controls.py receive a typed ordered item tape and an authenticated fitted bank. The vision adapter records the source indices after permutation, handles the one frozen random teacher forward for its target, and leaves the genuine teacher's KD path unchanged. Covariance fit artifacts are derived from a dedicated training-only tape excluding the backward fixture IDs. Future training requires an accepted BASE-002 dependency and independent authorization. The current staged WikiText evidence cannot provide C03 selection. [Protocol](../../../research/protocols/CTRL-001-PREP-D1.md) · [Result](../reports/CTRL-001_PREP_D1.md) · [Machine evidence and hashes](evidence.json)

## Guarded WikiText-2 fit-only route

The separate fixture launcher binds the actual corrected W2 training tape and 124M teacher, and uses an already-executed R1 slot only as a numerical anchor. It checks original output KD, typed repeated token pairs, shared Gaussian covariance and live first-window embedding gradients across all four controls. It stays outside the production language selector and runs zero optimizer updates.

~~~powershell
$py='C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
$out='artifacts/ctrl001-prep-w2-replay'
& $py -s -B -X utf8 workstreams/classical_baselines/ctrl001/run_language_fixture.py --project-root 'C:\Users\Ryaan\Desktop\qrkd' --output $out
& $py -s -B -X utf8 workstreams/classical_baselines/ctrl001/verify_language_seeds.py $out
~~~

The raw W2 inputs, fit covariance, model/logit and gradient records, and exact stochastic replay are bound in the [evidence index](evidence_w2.json). The full C01 language grid and independent review still gate C03 training. [W2 fixture report](../reports/CTRL-001_PREP_D1_W2.md)
