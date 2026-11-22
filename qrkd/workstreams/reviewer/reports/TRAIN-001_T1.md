# Independent TRAIN-001 and A02 review

I recommend accepting the controlled training integration and marking A02 supported **for the audited method-by-method gradient disposition**. The accepted training paths propagate their intended derivatives to student parameters. Two third-party wrappers and its quantum-only trainer gate have specific documented exclusions.

## An independent real-model derivative check

I loaded the corrected run's warm MNIST teacher and step-zero student, and decoded its selected training images from their raw IDX files. I reproduced task CE, temperature-2 output KD, sampled RKD distance and angle, both full-state fidelities and first-wire overlap in a separate NumPy calculation. For the circuit terms I explicitly grouped image activations and applied each four-wire rotation/staircase. Each real CNN forward also ran through the production `vision_terms` entry point. I selected the largest-magnitude last-convolution derivative per term and centrally perturbed that single weight in the independent scalar calculation. All seven scalar discrepancies were below 4.48e-16, and the largest derivative discrepancy was 8.74e-11. Every selected coordinate had a nonstationary derivative and the teacher remained fixed. The producer's seven real one-step on/off controls complement this finite-difference check. [Independent observed values](../checks/train001_results.json)

The initial run's final assertion correctly reported existing teacher gradients. Its teacher fingerprint was unchanged. The producer cleared the supervised warmup buffers at the freeze transition and retained the failed run. I rehashed 42 raw payload entries and four manifest files across initial, corrected, resumed and CUDA runs. The corrected CPU run used 256 training and 64 development examples from official MNIST training data. The teacher reached only 10/64 development accuracy. Those data and eight student Adam steps form an integration diagnostic.

Starting at the actual step-four checkpoint, I invoked the ordinary CLI in separate processes to stop at six and resume through eight. All 1,340 scalar/tensor leaves matched the uninterrupted final checkpoint exactly, including the full Adam state, model, teacher binding, sampling RNG/cursor and development statistics. The four replayed logs matched all semantic draws, IDs, losses and metrics after removing wall time. The final student fingerprint was `0e438d15198fedf6e3d14d927d7f6cdfb784ab57f37104d805ce142e2480eec5`. CUDA's two-step diagnostic remains observational.

The supplementary language trainer gathers the same owned predecessor/target positions before both heads. On an independent overlapping, padded input with five owned labels in nine predictor slots and three genuine token-zero targets, its CE, temperature-scaled teacher-to-student KL, hidden derivatives and head derivatives agreed with float64 equations within 7.11e-15 across three temperatures and three tile sizes. The separate language workstream's tiny transformer run also recorded objective ablations, direct uneven-microbatch update comparisons and exact segmented restart. [Language evidence](../../quantum_extensions/train_language/EVIDENCE.json) · [G1 fixed-length distinction](G1_heads.md)

## A02 method dispositions

| Method or training branch | Evidence and disposition |
| --- | --- |
| Registered dense R1/R2 fidelity and first-wire R1 overlap | Verified live student weight path, detached teacher, same-key pairing, signed VJP, finite differences and controlled SGD. Eligible for the stated paths. |
| Classical kernel losses, RKD distance/angle, task CE and output KD | Former independent checks cover six kernel families, normalized discrepancies and the upstream optimizer. Native MNIST and masked-language checks verify their integrated subsets. [BASE-001](../reviews/BASE-001_B1_replay2.json) · [EVAL-001](../reviews/EVAL-001_V1.json) |
| Exact MPS of the same registered kernels | Independent site tangents and signed raw VJPs plus six producer dense/MPS matched SGD updates support equivalence on tested inputs. The primary MNIST integration used dense. [TN-003](../reviews/TN-003_M1.json) |
| Public squared-cosine branch | The isolated upstream branch is differentiable. The public trainer evaluates it only when KD, distance or angle activates distillation. A positive kernel coefficient alone yields the task-only update. [SRC-002](../reviews/SRC-002_P1.json) |
| Public MerLin and Qiskit branches | Feature-dependent forward scalars with disconnected student input and no isolated update in the pinned third-party wrapper. Exclude these paths from student-gradient training. [Source implementation audit](SRC-002_P1.md) |
| Experimental encodings and later approximation backends | Each new method needs its own gradient and training eligibility determination. A truncated objective can have a different derivative at an identical scalar. |

The disposition applies to the stated versioned methods and interventions. It does not establish the authors' original training path, real quality effects or derivative validity for new backends. The CIFAR classifier is a local shape/count reconstruction; primary training evidence is train-only MNIST. [Vision model provenance](../../reproduction/vision_models/README.md)

## Replay

From the reviewer checkout, use the canonical project Python with `-s -B -X utf8`. Arguments to `workstreams/reviewer/checks/train001_native_loss.py` are the official vision data directory and corrected run directory. Arguments to `workstreams/reviewer/checks/train001_resume.py` are the checkout containing the frozen vision code and the canonical data/artifact root; it writes two fresh runs to the reviewer cache. Run `workstreams/reviewer/checks/train001_token_mask.py` without arguments. The structured recommendation binds the three checker source commits, original artifacts and code.
