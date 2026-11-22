# Independent review of BANK-001 · 2026-11-22 UTC

I recommend accepting BANK-001 for the two retained CPU feature banks. Their public reader permits fitting only on the registered initial checkpoint and fit cohort. Real input bytes, ground-truth digit labels, genuine text prefixes, paired endpoint occurrence order and model outputs agreed with independent checks. C04 feature choice and D03 behavior under distribution drift remain open. [Frozen review protocol](../bank001_review/PROTOCOL.md) · [Producer report](../../quantum_extensions/reports/BANK-001_B1.md)

## Partition access and correspondence

The review rehashed 42 files across the two canonical capture directories and the producer check directory. For each modality, six permitted cohort/checkpoint combinations opened exactly the declared row, pair, student and teacher files. All 45 invalid purpose or step requests per modality failed before any request to open a data file. These included future-checkpoint fitting, validation or late data requested for fitting, malformed step types, and unavailable checkpoints. The files materialized for the fit cohort contain only the initial student features. The reader checks ordinary scientific workflow requests. An authorized process with direct filesystem access can still open the raw files. The registered manifest digest binds the reader to the intended bank version. [Access matrix and raw hashes](../bank001_review/measurements.json)

Every admitted cell returned finite, read-only float32 arrays and int64 pair indices. By independently mapping each pair (i,j) back to its rank among i<j, I recovered the precise seeded occurrence order for all fit, validation and late cohorts. Resolving endpoint keys reproduced those indices and rejected cross-cohort keys. The ordered pair list, row keys and teacher feature bytes stayed fixed within each cohort across student steps. The image adapter preserved C-order channel and grid coordinates. The token adapter returned the expected 32 ordered bin means for each independently sized feature width. [Executable checks](../bank001_review/verify.py)

| Bank | Fit | Validation | Late scoring |
| --- | --- | --- | --- |
| MNIST | 256 images, step 0 | 1,024 images, steps 0/4 | 128 images, steps 0/4/8 |
| WikiText-2 | 192 token rows in 24 train documents, step 0 | 192 rows in 24 validation documents, steps 0/2 | 128 rows in 16 other validation documents, steps 0/2/4 |

Each fit cell has 1,024 sampled pairs and each validation or late cell has 512. The statistical unit for an independently sampled language input is the document. The eight correlated rows per prefix share one document. [Feature bank evidence](../../../research/evidence/BANK-001-B1.json)

## Independent content and model checks

**MNIST.** All 1,408 stored IDs, labels, source pixel SHA-256 values and fixed-view keys matched the official training IDX files. Their IDs and pixel-content digests were disjoint from each other and from the 320 previous model-training/development examples. The three frozen D1 draws selected 24 disjoint validation images each at seeds 127, 257 and 521. Among the 276 unordered pairs in each batch, same-digit counts were 24, 23 and 24 respectively. Only these three image batches carry this D1 screening authorization. [Draw identities and counts](../bank001_review/measurements.json)

I independently evaluated the functional convolutions, ReLUs, max pooling and adaptive average pooling of the declared `trunk.relu3` layer for original IDX images 5140, 18856, 38410 and 52522. The frozen teacher and students at steps 0, 4 and 8 produced byte-identical 12×4×4 float32 features. The receipt records each actual checkpoint digest and both stored and recomputed array digests. [Checkpoint receipts](../bank001_review/measurements.json)

**WikiText-2.** I matched the selected records against the authenticated prepared train and development files and re-tokenized all 72 source documents with the pinned local BPE. The eight trajectory-only documents, 24 fitting documents, 24 validation documents and 16 late documents had disjoint document IDs, source groups and canonical-text hashes. Every 24-token prefix and attention mask matched. For all 512 captured token rows, the declared absolute offset, current-token ID, shifted next-token ID, source group and semantic key matched the original text. The four update records referenced only the eight training prefixes, two per step and 46 valid next-token targets per step. [Source and token verification](../bank001_review/measurements.json)

A separate CPU float32 implementation evaluated GPT-2 from serialized tensors using explicit causal attention scores, feed-forward blocks, residuals and final layer normalization. On validation document `wikitext2:dev:row79`, offsets [1,3,6,9,12,15,18,21] mapped to token IDs [337,12,357,1267,628,12,318,21427]. Across the eight full 768-coordinate teacher vectors, the maximum absolute difference was 7.63×10⁻⁵. For the 64-coordinate students at steps 0 and 2 it was 5.97×10⁻⁷. All passed the predeclared 4×10⁻⁴ and 2×10⁻⁵ bounds. Direct float32 attention uses a different reduction order from the capture's scaled-dot-product backend. All three student checkpoint files and the teacher safetensors file were independently rehashed. Step 4 received a file-integrity check and a reader-content check. The language numerical replay covered steps 0 and 2. [Independent model implementation](../bank001_review/verify.py)

## Reproduction and scope

Producer checkpoint `01b02a98ed5a93816534388dbb85920000f00237`. Independent run `BANK-001-R1-20261122` used clean commit `d3b3a9b63431678ff3c6ec3e186211e21e49b697`, one numerical thread on logical CPU 2, Torch 2.7.1+cu118 running on CPU and NumPy 1.26.4. Its timed check section took 4.878 s. Peak process working set was 738,181,120 bytes. The raw and tracked measurement file is 19,009 bytes with SHA-256 `043713b78b5cec4fd586c344d7e35ba90076941f9b1ea3b43b159d76b3b6e8fe`. [Structured review](../bank001_review/REVIEW.json)

```powershell
& 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe' -s -B -X utf8 workstreams/tensor_networks/bank001_review/verify.py 'C:\Users\Ryaan\Desktop\qrkd' artifacts/BANK-001-R1-replay
```

The producer's initial language capture stopped during validation of the source split tag. The successful R2 capture used the authentic development file's `validation` tag. The task delivers one image tap and one final language layer per model, two short student trajectories and a fixed context policy for WikiText. Later evaluations must preserve the fit/validation/late policy. These checks address feature provenance and access. They supply no estimated student quality or approximation tolerance. [Producer attempt history](../../quantum_extensions/attempts/BANK-001-B1.json)
