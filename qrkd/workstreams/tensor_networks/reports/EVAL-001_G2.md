# EVAL-001 G2 · Corrected packed GPT-2 evaluation on 93 actual targets

The original CPU FP64 packed evaluator passed all registered tests after replacing one development excerpt excluded by corrected IMDb movie grouping. Across all full-vocabulary active outputs, its largest packed-versus-isolated discrepancy was 1.56×10⁻¹³. The separate historical FP32 evaluation again exceeded its original 2×10⁻⁴ full-logit tolerance on both splits. [Protocol](../../../research/protocols/EVAL-001-G2.md) · [Results and hashes](../../../research/evidence/EVAL-001-G2.json)

## Fixture correction and chronology

The earlier FP32 check completed at 05:21:41 UTC on November 22, 2026 and failed its original cutoff. The subsequently frozen FP64 numerical check completed at 05:25:24 UTC and passed. Both used IMDb published-training row 16 as a 15-token development excerpt. Its preliminary SPEC-002 content-based split was development. Corrected P1/G2 provenance links its movie tt0083189 to 22 physical reviews in preliminary training, placing its component in excluded_known_overlap. That later custody finding applies to the interpretation of the earlier fixture. Its original records remain accessible. [Historical FP32 record](../../../research/evidence/retained/eval001-gpt2-packed-20261122T052105Z.json) · [Historical FP64 record](../../../research/evidence/retained/eval001-gpt2-packed-fp64-20261122T052420Z.json) · [Corrected custody](../../../research/evidence/PROTO-001-G2-index.json)

The score-free rule took the first numeric IMDb published-training row in both the original SPEC-002 development text and the corrected eligible development lane with at least 15 GPT-2 tokens. Of 68 eligible original-development rows, the first was 4490, movie tt0318974. The published text has 349 tokens. Its first 15 supply 14 targets. The selector independently joined the published training archive review to its movie URL, checked raw source transport and prepared text for all six documents, validated the WikiText original excerpt against its corrected article, and verified six distinct corrected components. The source selector and six-excerpt fixture were committed before scoring. A data-only preflight corrected a stale crosswalk-manifest path without opening the model. [Sealed identities, text hashes and token IDs](../eval001_g2/fixture.json) · [Source audit](../eval001_g2/select_fixture.py)

| Lane | WikiText-2 excerpt | PTB excerpt | IMDb published-training excerpt | Scored targets |
|---|---|---|---|---:|
| Train | row 2, 21 tokens | line 1, 16 tokens | row 0, 20 tokens | 54 |
| Development | row 2, 17 tokens | line 1, 10 tokens | row 4490, 15 tokens | 39 |

## Numerical replay

The offline model was the unmodified 124,439,808-parameter GPT-2 checkpoint at revision 607a30d783dfa663caf39e06633721c8d4cfcd7e. The evaluator used Transformers 4.51.3 stock eager attention, two CPU threads, row width 39, context length 12, stride 5 and no special-token insertion. The scored contexts and target ownership were derived again from absolute source-token offsets. The reference stock forward consumed isolated windows. Both stored logit modes include every vocabulary coordinate at all 96 active training and 58 active development positions. These active positions include repeated context where a window overlaps its predecessor. Each of the 93 target tokens was scored exactly once. [Scoring implementation](../eval001_g2/run.py) · [Independent NumPy checker](../eval001_g2/check_raw.py)

| Precision / lane | Packed NLL numerator | Count | Mean NLL | PPL | Max active logit error | Max target NLL error |
|---|---:|---:|---:|---:|---:|---:|
| FP64 train | 355.8544245741859 | 54 | 6.5898967514 | 727.705731 | 1.56×10⁻¹³ | 5.68×10⁻¹⁴ |
| FP64 development | 222.4664086718616 | 39 | 5.7042668890 | 300.145360 | 1.42×10⁻¹³ | 4.26×10⁻¹⁴ |
| FP32 train | 355.8542754569628 | 54 | 6.5898939899 | 727.703722 | 3.9673×10⁻⁴ | 7.3662×10⁻⁵ |
| FP32 development | 222.4664684387174 | 39 | 5.7042684215 | 300.145819 | 3.6621×10⁻⁴ | 1.4561×10⁻⁴ |

The FP64 pooled diagnostic numerator is 578.3208332460474 over 93 targets. The old development numerator was 216.6089354455704 over 39. Replacing an excerpt changes that diagnostic score. NumPy reconstructed each new loss from raw logits by subtracting the target logit from stable log-sum-exp, with a largest difference from the Torch per-target trace of 2.85×10⁻¹⁴. The frozen FP64 threshold was 10⁻⁹. The historical FP32 adapter passed per-token NLL checks at 2×10⁻⁴ while failing the stricter all-vocabulary check at that same threshold. The current production packed entry point rejected an FP32 call as specified. [Full precision-specific diagnostics and inventory](../eval001_g2/verified.json)

At FP64, changing an earlier neighboring segment, an in-window future token, or padded inputs gave zero change in all applicable protected logits in both lanes. The modified future token changed its own logits by 10.6331 in training and 9.0168 in development. With the deliberately incomplete public 2D padding mask, altering the neighboring document changed later logits by 14.5236 and 28.6087, and changed scored NLLs by as much as 13.1841 and 8.4136. The stock top-level call rejected the query-by-key 3D mask in both lanes. FP32 retained the same control outcomes. [Complete checks and mutation results](../eval001_g2/verified.json)

The run used 61.98 seconds for FP64 and 60.92 seconds for FP32, excluding separate archive reconstruction. The 58 raw files occupy 307,569,028 bytes. They preserve both original output tensors, target and mask traces, plus independently verified lossless delta files for all 30 auxiliary full-vocabulary tensors. Review can reconstruct every forward bitwise. The study used training/development text only, zero physical GPU time and no official holdout scoring. Its numerical claims cover these fixed excerpts and the pinned CPU implementation. The workstream requests independent review of this A04 custody supplement. [Commands and raw-array restoration](../eval001_g2/HANDOFF.md)
