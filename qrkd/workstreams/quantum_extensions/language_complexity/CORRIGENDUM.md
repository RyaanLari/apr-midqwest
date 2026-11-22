# Native feature-map corrigendum for COMPLEX-LM-01

22 November 2026 · Version 2 · Submitted for independent re-review

Version 1 at `71c70757cc749b139975396fe5a2208935d13f9d` used cyclic groups of the raw hidden coordinates and divided by the square root of the raw width. That formula gives a different map. The first verifier started at wire angles, so its gate and tied-angle derivative checks could pass despite the incorrect M1 adapter. The archived V1 text has SHA-256 6539100fd626bf9c89ae9d01c488667da019a524c80b9a80983948c1a7377cd4, identical to the original committed blob content. The current report applies the correction throughout. [Corrected derivation](README.md) · [Superseded text](V1_SUPERSEDED.md)

The signed native path at `de70cf1dd6c0f57ef59455a8eefe5c493c5d722e` selects the four first-window predictor hidden rows, casts to FP32 and detaches the teacher in `comparative_language_train._banks`. Next `features.token_features` makes 32 contiguous bin means, `comparative_relations.prepare_rows` divides that 32-wide representation by √32 at unit scale, and `baselines.kernel_values` forms the R1 difference of two bin vectors and sums cyclic groups of those bins over four wires. The native R2 branch receives the same 32 adapted inputs. A student coordinate in bin *t* enters wire *t* mod 4 with coefficient 1/(12√32); a teacher coordinate enters with 1/(24√32). Coordinate 1 goes to wire 0 in both widths. V1 routed it to wire 1. Native eager pair processing therefore scales with the 32-wide adapted vectors after raw pooling. Version 2 also corrects the raw pullback, the numerical input-perturbation factor, the pooled encoding gate count and the shot-error bound on the raw Huber gradient. [Source file digests and results](adapter_verified.json)

The new fixture unpacks the exact registered Python source and runs native code on CPU. Every raw basis impulse was checked at both widths. The V1 wire index differed at 288 of 384 student coordinates and 576 of 768 teacher coordinates. The largest absolute FP32 error against the corrected coefficient was 5.84×10⁻¹¹ and 2.92×10⁻¹¹ respectively. Even impulses sharing a wire with V1 have a different coefficient. [Impulse verifier](verify_adapter.py)

Two synthetic five-token hidden tensors then exercised the signed native semantic loss, including the repeated (0,1) edge. An independent scalar oracle grouped raw coordinates by their bin and wire index, enumerated circuit amplitudes, differentiated tied gate occurrences and applied the corrected raw pullback. Each comparison covered 1,920 student coordinates. All 384 coordinates of the unselected fifth row had zero gradient, and both teacher gradients were absent. [Native and oracle outputs](adapter_verified.json)

| Quantity | Native R1 | Native R2 comparator |
|---|---:|---:|
| Native weighted Huber | 0.0000807797478 | 0.000584805559 |
| V1 formula on the same raw fixture | 0.00715275246 | 0.00622378641 |
| V2 vs native absolute loss error | 1.40×10⁻¹¹ | 3.87×10⁻¹⁰ |
| V2 vs native maximum raw VJP error | 3.63×10⁻¹² | 2.66×10⁻¹¹ |

Both tests used one CPU thread and synthetic inputs. The independent CPU and RTX sources provide their original measured timing scopes. Version 2 makes no new measured learning or hardware-speed claim. Run `python -B -X utf8 workstreams/quantum_extensions/language_complexity/verify_adapter.py` with the campaign Torch environment and the signed Git object available. No model weights or language corpus are required.
