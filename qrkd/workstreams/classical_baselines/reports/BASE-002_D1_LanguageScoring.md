# BASE-002 D1 and EVAL-001 CPU language scorer check

2026-11-22 UTC. The CPU scorer reproduced corrected WikiText-2 development results for both archived first-pair GPU checkpoints on the preregistered subset. The largest CPU versus GPU difference across two complete documents was 1.76×10⁻⁸ nats per token. CPU batched scoring and the isolated oracle agreed to 4.44×10⁻¹⁵ nats for the largest individual token difference. This is development evaluator evidence under the named checkpoint, corpus and precision. [Code and replay](../language_scoring/README.md) · [Frozen protocol](../language_scoring/protocol.json)

## Corpus, checkpoints and causal ownership

The corrected WikiText-2 development release SHA-256 is 7a992eb0fef5b44d01c1af0f60c3ae06c560301fd243a489d37503f19a87bae9. The selection procedure ranked source groups using a frozen hash salt without using model metrics. It produced 91 windows and 5,944 scored targets. Both complete articles contributed 5,813 targets. A third article supplied two windows in reverse order, contributing 131 targets. Its 128-token tail window includes 124 context-only tokens and owns the last four targets. The initial window owns offsets 1 through 127. Their absolute next-token keys and input order were checked independently. [Exact selected groups and windows](../language_scoring/selection.json)

Both GPU checkpoints came from seed 104729, fixed-dose slot 0 and 127 updates on the corrected P1 tape. The CPU reader checked each full archive SHA, rebuilt its archived GPT-2 student architecture and validated its model tensor hash and terminal step. The causal scorer used physical CPU logical 3, one thread, Torch 2.7.1+cu118 in CPU mode, Transformers 4.51.3, Tokenizers 0.21.4 and the pinned GPT-2 tokenizer. The output records source file digests and the exact executable. The active GPU supervisor and runner remained unchanged.

## Numerical agreement

| Archived checkpoint | CPU mean NLL on 5,813 whole-document targets | Original GPU mean NLL recombined on those targets | CPU minus GPU, nats/token | Maximum CPU versus isolated token error |
|---|---:|---:|---:|---:|
| Ordinary KD | 8.336187438395 | 8.336187452379 | −1.3983×10⁻⁸ | 4.4409×10⁻¹⁵ |
| Dense R1 | 8.366344818276 | 8.366344828173 | −9.8967×10⁻⁹ | 3.5527×10⁻¹⁵ |

The two complete articles contributed 2,811 and 3,002 targets. The CPU and GPU document NLL sums used those exact denominators. The largest individual document difference was 1.7585×10⁻⁸ nats/token. The prespecified CPU versus GPU tolerance was 5×10⁻⁵ nats/token at both document and recombined subset levels. The original GPU receipts retained per-document sums, so cross-device parity is measured at that resolution.

Both CPU paths used all 50,257 model vocabulary logits per target. An independent public GPT-2 forward used one unpadded causal row at a time, explicit reset positions, reconstructed predecessors and FP64 cross-entropy. The batched CPU path used right padding and the current BASE-002 shifted-mask helper. The first owned predictor in every window was checked across all 50,257 vocabulary coordinates. The two CPU paths had exact logits for that 91-row sample in each checkpoint. The token-weighted NLL means over all 5,944 scored owners were also identical between the CPU paths for each checkpoint. The replay took 243.889 elapsed seconds and 131.234 process CPU seconds. [Raw evidence and hashes](../language_scoring/evidence.json)

The original train/development adapter checks verified corrected WikiText-2 and PTB, plus the superseded IMDb text-only v1 release. The active IMDb adapter now uses reviewed Stanford movie-group G2. The original IMDb receipt is retained as historical evidence. The synthetic fixture exercises unequal target counts and changes the PPL from 23.2843 to 23.2356 when the invalid equal-document weighting replaces token weighting. Nine negative controls detect repeated groups, missing documents, duplicate and overlapping owner windows, corrupt input context, cross-split group/ID/content overlap, and an attempt to read outside train/development. The generic CLI also accepts an exact registered ordered subset of causal windows.

The two checkpoint replays cover released development data and a bounded model/subset sample. A prospective locked run needs its own immutable source release, exact eligible group and owner roster, model archives, prespecified analyses and resource clock, independent review and authorization to read the protected lane.

The standalone score command replayed the same archived KD checkpoint with just the reversed two-window request, at 131 exact targets. Its largest difference from isolated CPU execution was 1.3895×10⁻⁶ nats for an individual target, below the frozen 2×10⁻⁵ threshold. Its token-weighted mean differed from the same target subset within the larger batched audit by 1.1850×10⁻⁸ nats. This observed batch-shape variation is recorded alongside the exact sampled logits. The synthetic suite also retains the identity of a zero-owner document at zero contribution to the global denominator.
