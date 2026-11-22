# Feature correspondence · SPEC-001-S1

Frozen 2026-11-22 UTC. Source scope is arXiv v1 Appendix C and the named revised OpenReview indexed Appendix C, as mapped in [SRC-001](../source_audit/SRC-001-S1.md). The papers report flattening the last hidden state to rows of width 32, but give only the teacher shape and four sampled rows. The correspondence and pair list are undocumented. This specification defines a diagnostic and explicit campaign alternatives. It cannot identify the authors’ executed pairing.

## Where the same integer changes its meaning

For a contiguous (B,T,H) tensor, row r after reshape(-1,32) has chunk c=r mod (H/32), position t=floor(r/(H/32)) mod T, and batch b=floor(r/(T*H/32)). The diagnostic ID is `paper_flat32_diagnostic_v1`. It returns the **physical** (batch, position, chunk) tuple and validates row bounds. It does not choose shared semantic objects.

| Zero-based row with B=4,T=512 | Teacher H=768 | Student H=384 |
| --- | --- | --- |
| 0 | (0,0,0) | (0,0,0) |
| 12 | (0,0,12) | (0,1,0) |
| 24 | (0,1,0) | (0,2,0) |
| 6144 | (0,256,0) | (1,0,0) |
| 24575 | (1,511,23) | (3,511,11) |
| 24576 | (2,0,0) | outside student rows |
| 49151 | (3,511,23) | outside student rows |

After a prefix restriction to the 24,576 student rows, only r=0 through 11 have the same physical batch, position **and** chunk. For equal token positions to hold, with a=floor(r/24), the student token index is either 2a or 2a+1 and must equal a, forcing a=0 and first half. Learned hidden channels of two models need not correspond even on those twelve rows.

## Chosen language alternatives

The input is a floating tensor from the explicitly named teacher/student layers, plus metadata for each physical (batch, time) position. Each valid token has (sample/window ID, document ID, absolute document offset, token ID). A distinct window ID is required for overlapping windows or different conditioning context. Use shared tokenization and document boundaries. Different tokenizers or context windows need a separately registered alignment. Padding/excluded feature positions have metadata None. EOS is valid when present and included under the declared feature mask. Feature eligibility is independent of the label-shift or NLL mask. Duplicate complete semantic keys are invalid. Derive the metadata from the data loader, separately for each side, before feature extraction.

- `token_binmean32_v1` represents an entire token with 32 contiguous equal-size arithmetic means along the ordered hidden width. For width H, bin j averages indices jH/32 through (j+1)H/32−1. At 768 and 384 the bin sizes are 24 and 12. A perturbation to the last coordinate changes bin 31. This choice imposes coordinate-order dependence, uses every channel, introduces no learned parameters, and makes no inference that the native channels have the same semantics.
- `relative_chunk_binmean32_v1` uses a declared common number C>1 of **relative** bands per token. Band c covers [cH/C,(c+1)H/C) and is reduced to 32 ordered means. Require H divisible by 32C. The row is keyed by (token,band c), and C is part of the adapter identity. With C=12 each teacher band covers 64 channels and each student band covers 32. Forbid positional-prefix pairing. The repaired whole-token and band maps are distinct from selecting native chunks.
- `prefix32_negative_control_v1` takes the first 32 coordinates for a test contrast. Its sensitivity to channel order and invisibility to changes outside its prefix are deliberate. The repair also depends on coordinate order, but retains dependence on every channel.
- For a downstream four-wire version based on arXiv Fig. 3, projected coordinate j belongs to wire j mod 4 in the flattened vector. Feature construction ends at the ordered vector. Kernel repetition, pair sampling and loss reduction require separate declared settings.

## Images, groups and spatial positions

An image key contains dataset/example identity and a view identifier including crop/flip/resize or augmentation draw. Pass the same registered group plan to each side or match complete group-member sets. Ordered input samples may differ. A group key is its sorted immutable member list with IDs and views. Within each group take the mean over its **explicit** member set.

- `image_group_chw_v1` produces one object per group by flattening its mean activation in C,H,W order. Teacher/student may have different channel counts when each computes its own scalar relation, but a common spatial grid is required by this specification. The coordinate widths remain native and must be declared to the kernel backend. A size-one group gives a sample-level object.
- `image_group_spatial_v1` produces a channel vector per (group, height index, width index) on that common grid. Positions assume identical spatial transforms, orientation, registered receptive-field grid and coordinate system at the named taps. Callers specify a shared grid ID plus actual spatial shape. Features at unrelated layers may violate this assumption despite matching dimensions.
- For paper-shaped batches, choose group member lists [0..15], [16..31], [32..47], [48..63] in the shared sample-ID order. With B=64 the group mean gives four vectors of native width 192 on MNIST or 2,048 on CIFAR-10 at the reported teacher shapes. The paper samples four ordered MNIST pairs from the 4×4 choices and evaluates all 16 CIFAR-10 pairs. Draw once and retain the exact pair list. Identity of the student tap and handling of short batches are undocumented. Campaign alternatives either drop short batches explicitly in the loader or supply a complete partition including a final short group. Implicit remainder loss is rejected.

## Pair order, masks and derivatives

Index fixtures refer to one canonical ordered catalog of unique semantic keys. All integer row selections must be zero-based, nonnegative and in range. Convert selected indices to semantic endpoint pairs once. For each side resolve those keys in its local catalog. Require the same complete valid object set and compatible adapter identities. Preserve pair order, duplicate pair occurrences, self-pairs and direction. A deliberately empty pair list has shape (0,2,D) and contributes no pairs. For distinct corpora, mask disagreement or missing/repeated metadata, fail explicitly. Negative cotangents are valid as derivative weights, and negative row indices are invalid.

The outputs contain the detached teacher pair vectors and the student pair vectors gathered on the existing graph. A derivative through a mean is distributed over every contributing coordinate/member; repeated gathers accumulate contributions. The registered tests isolate this adapter derivative before any downstream loss. They do not verify a particular author kernel, trained model or held-out learning outcome.
