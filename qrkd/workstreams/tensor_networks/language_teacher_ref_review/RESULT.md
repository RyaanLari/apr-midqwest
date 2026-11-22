# Frozen GPT-2 reference on the W2-LU1 development evaluator

The pinned public GPT-2 teacher scored **3.760394 nats per owned token**, perplexity **42.965365**, on the same 28 WikiText-2 articles used to score the short student runs. The ordinary-KD student at step 127 had 4.514058 more nats of loss per target. Continuing the same student to step 254 reduced that gap to 3.653655. The teacher had lower NLL on every article at both checkpoints. [Full paired article numerators](numeric.json)

| Population | Owned targets | Teacher total NLL | Teacher NLL / target | Teacher PPL | Step-127 student NLL / target | Step-254 student NLL / target |
|---|---:|---:|---:|---:|---:|---:|
| Original 28 articles | 118,080 | 444,027.361901 | 3.760394 | 42.965365 | 8.274452 | 7.414049 |
| Fixed 26 articles | 115,741 | 434,312.384113 | 3.752451 | 42.625412 | 8.275611 | 7.416349 |

| Population | Step-127 student − teacher NLL / target | Step-127 student / teacher PPL | Step-254 student − teacher NLL / target | Step-254 student / teacher PPL |
|---|---:|---:|---:|---:|
| Original 28 | +4.514058 | 91.2915× | +3.653655 | 38.6155× |
| Fixed 26 | +4.523160 | 92.1263× | +3.663898 | 39.0131× |

The fixed sensitivity drops the two previously registered articles row3141 and row3266, with 892 and 1,447 owned targets. Both aggregate scores come from the same 28 original article sums. The check reconciled the original student archive, ordered token owners and numerator for each of 56 student article records. [Archived student controls](controls.json)

**Comparison with the paper.** The original version’s Table 3 prints a WikiText-2 teacher perplexity of **1.5362**. Our 42.965365 is a measurement for the public GPT-2 checkpoint, the specified subset, and the local 128-token-context, stride-64 evaluator. A difference at this scale makes the two reported numbers unsuitable as interchangeable teacher baselines. The author checkpoint and complete author-side evaluation conditions would be needed to assign a cause. The local comparison quantifies the gap available to these students. It leaves language reproduction under the author’s procedure open. [Frozen source table](../../reproduction/rep002/source_tables.json)

**Independent checks.** I retokenized the original released validation transport, recovered all 28 complete article token-ID hashes and their 118,108 input tokens, and verified the actual masks and every input-ID batch against the returned native sidecars. There were 1,830 causal windows in 468 microbatches and 948 vocabulary head tiles. Each absolute position from 1 through the final token had exactly one owner and used its immediately preceding predictor. The native model used FP16 teacher and head with SDPA, eval mode, no dropout, disabled TF32/autocast and FP64 logsumexp after head emission. It performed zero student operations and zero optimizer updates. [Frozen ownership and witnesses](owners.json) · [Signed protocol](PROTOCOL.md)

The operator saved complete 50,257-coordinate FP16 head outputs for the three prespecified targets on their original scored forwards. On the workstation, an independent CPU worker read the raw vectors and ran the preregistered standard-library FP64 logsumexp and indexed-logit check. Target IDs 911, 2422 and 628 yielded 8.8287490442, 3.2071331297 and 9.2509332445 nats. All three normalizers and token losses matched the native values with zero recorded difference. The three 100,514-byte raw payloads remain on the workstation. I verified their raw and NPY SHA-256 identities, onsite CPU receipt, original native metadata and all 34 returned archive members. [Witness and resource receipts](resource.json) · [Source review](SOURCE_REVIEW.json)

The operator used one NVIDIA GeForce RTX 4070 Laptop GPU, native PID 33908. The full process took 19.032 s, including 7.994 s for scoring and writing article receipts, and exited successfully under the 150 s cap with zero remaining processes. Peak committed host memory for the Job was 2,157,092,864 bytes. The frozen public model archive SHA-256 is `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707` and the loaded FP16 tensor digest is `50a4abf42ec3d650b223e4f3c9777e2a34d48b2d415ec46d2b1beb2b32ddbdc8`. The 19-directory historical search found no matching prior standalone teacher score. [Field sign-off and native evidence references](FIELD_REVIEW.json)

These are previously used public validation articles analyzed as development data, including articles with known historical BANK prefixes. The fixed sensitivity addresses the two preregistered exact-span articles. The public teacher’s complete pretraining exposure is unknown. This reference concerns one teacher and one student's ordinary-KD trajectory.

Replay the independent field checks using the immutable peer Git object `fcc8fc655d0d5d6f72278d11ef55b3ba245e56a2`, the locally retained released public artifacts, and the project tokenizer dependency:

```text
python -B workstreams/tensor_networks/language_teacher_ref_review/receive_field.py ARTIFACTS --numeric replay-teacher-numeric.json --resource replay-teacher-witnesses.json
```
