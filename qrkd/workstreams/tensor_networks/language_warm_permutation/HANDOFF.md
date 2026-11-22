# Warm R1 teacher derangement

The fixed map moves all 126 nonempty detached teacher target vectors on the step-128–254 fitting tape. It assigns 111 to a window in another training article (88.10%) and 15 to a distinct window in the same article. Among these 15, no original input-token interval overlaps and no selected absolute predictor location is shared. Each nonempty source and each of its four ordered edge occurrences is used exactly once. There are 504 occurrences. Step 164 has zero eligible pairs and keeps its ordinary distillation objective. [Source-order roster](plan.json) · [Plan and gradient checks](checks.json)

The hash ordering forms one cycle over all active windows. Source window, semantic layout, and valid-edge multiplicity are identified separately. Eleven donors and recipients differ in the local predictor offsets selected by the native mask, although their four local **index roles** all have the same order (01,12,01,23). This follows from moving an intact teacher vector between valid windows. The student always uses its own four native predictor identities, and vocabulary KD always uses the actual local teacher logits. The protocol fixes this distinction. [Preregistration](PROTOCOL.md)

| Fitting step | Recipient first-B1 article | Donor step | Donor first-B1 article |
|---:|---|---:|---|
| 128 | row24323 | 184 | row22949 |
| 129 | row24323 | 240 | row20052 |
| 130 | row18418 | 210 | row3821 |
| 131 | row18418 | 230 | row35958 |

All article IDs carry the prefix `wikitext2:train:`. The original warm journals saved the averaged relation loss and semantic identities. Materializing the original FP32 teacher target values requires the training owner's native fitting-only prepass. The four earlier CPU fitting records contain the true teacher vectors and the actual ordinary/student Jacobian Grams at these recipients. Their displaced donors all fall outside the four original records. The native field receiver will report each observed target discrepancy, signed ordinary-gradient cosine, displaced/aligned R1 gradient cosine, and shift in effective R1 norm on that frozen CPU linearization. It will also verify the full vector and per-slot marginals at the bit level. [Field receiver](inspect_targets.py)

The plan depends only on the fitting witness already shared by the training owner. Hash `5366face1726e8544e5512311011948083c79bf62fce9c2bb6ba04b4d5a13519` covers its canonical compact JSON before the digest field is added. SHA-256 `d78315bcb062abcd881f52bb8bd2dcbe333f5334c5f6084b8edaf768c19b0240` covers the complete human-readable file. Teacher bank input is one detached FP32 rank-one tensor for every absolute suffix step, including the correctly shaped empty tensor at step 164. The API keeps a private value copy. It returns a fresh detached FP32 tensor on the student's existing device. An AMP retry with the same batch and semantic plan gets identical values. The code does not access the native student's ordinary loss, logits or optimizer.

```python
from target_bank import TargetBank, make_plan

plan = make_plan(witness_path)
bank = TargetBank.from_ordered(plan, aligned_targets_by_absolute_step)
target = bank.lookup(step, batch_sha256, relation_sha256, like=student_values)
receipt = bank.receipt()
```

Publish the actual native acquisition provenance, device/precision, inputs, cost and receipt. `lookup` checks the pinned batch and semantic digests and the live student's vector shape. `receipt` provides complete factual/displaced vectors and their little-endian FP32 SHA-256 values at every row. A candidate with no numerically changed targets is rejected. Coincident target values at some origins are retained and counted.

**Verified before native field capture.** The local test covered all 127 factual row identities, synthetic teacher tensors and a separate ordinary student derivative. For every update the autograd result matched an independently written signed four-slot Huber derivative exactly in FP32. Thirteen malformed-plan, attached-target, duplicate, off-tape, empty-step, all-identical and other input controls were rejected. Mutating the returned tensor, original input or exported receipt cannot change the stored bank. Student-side numerical checks leave the Torch RNG unchanged. [Lookup implementation](target_bank.py) · [Executable checks](check.py)

The frozen acquisition contract is `980fd24efa6a812d5a8f537af6aa1ffe2ad9f861`. The stable training helper is `8ec5a1e23ced17bf5953db843c5a8b3181782b06`, file SHA-256 `b617002b1c548ea73e7ce821a9c9e9a3a87719a4c4cd94e751ea0f105e28325e`. Relative paths below assume a shell in this packet directory and fresh output names.

```text
python -B check.py --plan replay-plan.json --output replay-checks.json
python -B check_strength.py replay-strength-checks.json
python -B inspect_targets.py --bank original-fitting-bank.json --output replay-field.json
```

This one fixed derangement is a control at a previously measured seed and dose. It changes correspondence, and can change both gradient direction and strength. The first four Grams resolve those quantities on the warmed initial actor only. The training owner separately governs the causal development comparison.
