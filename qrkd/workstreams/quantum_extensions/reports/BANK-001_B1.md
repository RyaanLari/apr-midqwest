# BANK-001-B1 | Paired model features across two short trajectories

**2026-11-22 UTC · C04 and D03.** The CPU bank contains 1,408 unique MNIST training images with a frozen teacher and three retained student checkpoints, plus 512 token positions from 64 WikiText-2 documents with a frozen public GPT-2 teacher and three six-layer student checkpoints. Fitting, development scoring and late scoring have disjoint source identities. Fitting is available only at student initialization. [Frozen protocol](../../../research/protocols/BANK-001-B1.md) · [Exact evidence and raw locations](../../../research/evidence/BANK-001-B1.json)

| Cell | MNIST image rows, steps | WikiText-2 token rows, steps | Presampled ordered pair list length per checkpoint |
| --- | --- | --- | ---: |
| Fit | 256 at 0 | 192 from 24 train documents at 0 | 1,024 |
| Development validation | 1,024 at 0 and 4 | 192 from 24 development documents at 0 and 2 | 512 |
| Late scoring | 128 at 0, 4 and 8 | 128 from 16 other development documents at 0, 2 and 4 | 512 |

The same row identities and pair draws recur at available checkpoints within a cohort. This allows a locked method to compare drift on identical examples. A model fit or normalization fit uses the early fit cohort. The late cohort supports locked development stress tests. Both captures excluded official test partitions and campaign confirmation. Immutable model, data, ordered endpoint and raw-file hashes are in the manifests. [Reader](../../../src/qrkd/feature_bank.py) · [Builder](../../../scripts/build_feature_bank.py)

## MNIST

The student and teacher use the accepted TRAIN-001 checkpoints. The teacher had 24 short supervised updates, and the student had eight updates with the registered combined loss. We excluded all 320 input IDs previously used for model training or development and their exact-content matches. The raw `trunk.relu3` activations have 12 channels on a common 4×4 grid from the same 28×28 image, with fixed unit-scale input and no augmentation. Pixel digests, original IDX indices, true digit labels and view IDs are stored per image. The compatible transformations include C-order flattening to 192 features and the explicitly registered EXT spatial summaries. The three frozen EXT development draws at seeds 127, 257 and 521 contain 24 images each, have disjoint membership, and each has both positive and negative class-equality pairs.

The teacher and initial student each processed 1,408 images. The intermediate student processed 1,152 and the final student 128. Teacher features are reused across checkpoints. Capture took 1.64 s internal wall time and 1.47 s process CPU time.

## WikiText-2

The locally pinned GPT-2 teacher emits 768 coordinates per token after its final layer normalization. An independent six-layer, four-head, width-64 causal student trained on eight distinct 24-token WikiText-2 training prefixes. Its four AdamW updates each owned 46 shifted predictions. Both models consumed 192 training input tokens and emitted 9,649,344 vocabulary logits each during these updates. Bank-fitting documents are disjoint from all eight optimization documents. The tokenizer, full unpadded inference prefixes, attention masks, document/source-group IDs, token offsets, current token IDs and next-token IDs are retained. Within each selected document the bank captures eight valid predictive positions. The two final layer norms are identified separately. Coordinates in each raw array are exactly those returned by that model. The SPEC-001 whole-token adapter is available explicitly for producing aligned 32-bin means.

Teacher feature capture processed 64 prefixes or 1,536 input tokens. Student captures processed 64, 40 and 16 prefixes at steps 0, 2 and 4 respectively. All three actual student weight files and tensor-state hashes are retained. The successful language trajectory plus capture took 33.32 s internal wall time and 21.38 s process CPU time. Both modalities ran one CPU numerical thread, in Torch 2.7.1+cu118 and NumPy 1.26.4. Kernel, gradient-label oracle and physical shot counts were all zero at bank production. Downstream methods must count their own oracle access.

## Accession and limitations

The accession check opened all 12 permitted cells, verified 39 data files against their manifests and recomputed ordered semantic pair hashes. It compared three raw MNIST fit rows directly against the original teacher and student checkpoint modules, and eight GPT-2 token rows from a single held-back-from-training fit prefix against a separately reloaded teacher and student. All four direct comparisons had zero maximum absolute difference in the executed environment. Every token and next-token label matched the recorded prefix position. For both modalities seven deliberate failures were rejected, including trying to fit on a later checkpoint, requesting an endpoint from another cohort, corrupting a file, and swapping teacher rows in a temporary copy even after recalculating the file hash. [Accession script](../bank001/check.py)

The original language run stopped before row selection or model execution because the prepared `dev` file uses the row split tag `validation`. The correction at `bf602ebf727037a842a9564a1e05e061e1ec59df` changed the validator to the actual source tag. All corpus/partition choices, seeds, budgets and model specifications remained as frozen at `67f5abc32e8212205fbf9bd35c75b58fa073e1f7`. The MNIST capture used that initial commit. The accession checker used `35198c29f0282ed57f0290d6d1ce4a8b2a401e08`. The initial rejected invocation and the recovered run are both recorded. [Attempt ledger](../attempts/BANK-001-B1.json)

The banks support finite CPU experiments on two models and two short student trajectories. The vision features expose a single shared layer; the language bank includes one final layer and one short context policy. Its document-level independent sample sizes are 24, 24 and 16, smaller than its token-row counts. Class-equality screening under D1 is applicable to the digit bank. Language next-token IDs enable other registered investigations; a language row is not a supervised image class. Weight hashes and deterministic split guards address reproducibility. Neither bank establishes learning benefit, late-checkpoint approximation accuracy, optimal feature tap, or a hardware result.

## Reading and replay

```python
from qrkd.feature_bank import TrajectoryBank

bank = TrajectoryBank(mnist_directory, expected_manifest_sha256=registered_hash)
fit = bank.load("fit", 0, purpose="fit")
student, teacher = fit.vectors("flatten_chw_C")
assert (fit.pair_indices(fit.endpoint_pairs()) == fit.pairs).all()
dev = bank.load("validation", 4, purpose="validate")
```

Run the builder separately with `mnist --trajectory <TRAIN-001-fixed-dir> --vision-root <vision-data-root>` or `language --model <pinned-GPT2-dir> --language <pinned-corpus-dir>` and a fresh `--output` each time. The measured runs' exact argv, input commits, raw locations, file digests and expected shapes are in the evidence manifest. Keep the full directories for replay. The independent reviewer and coordinator decide task acceptance. [Configuration](../../../configs/experiments/bank001_b1.json)
