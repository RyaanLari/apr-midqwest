# MiniLMv2 and Liu et al. source interpretation

22 November 2026 · W2-MINILM1 · Prospective source interpretation

Wang et al. use actual projected self-attention vectors. In §3.1, let $A_1=Q,A_2=K,A_3=V$. For each stream, concatenate the native attention heads in channel order, then repartition into a common number $r$ of relation heads. A teacher with hidden width $H_T$ and student with width $H_S$ therefore use head widths $D_T=H_T/r$ and $D_S=H_S/r$. For role $j$, layer $l$, relation head $a$ and query token $t$, Eqs. 7–8 give a distribution over token positions $k$ proportional to $\exp(A^j_{i,l,a,t}\cdot A^j_{i',l,a,k}/\sqrt{D_j})$. Eq. 6 averages KL(teacher row || student row) over $r$ heads and $|x|$ query tokens. Eq. 5 sums the active stream-pair losses. The chosen nonzero coefficients are one for QQ, KK and VV and zero for the six off-diagonals. Their loss is the sum of the three separately averaged KLs. Attention probabilities from QK alone cannot reconstruct it. [Wang et al., Findings ACL 2021, §§3.1–3.2, Eqs. 5–8](https://aclanthology.org/2021.findings-acl.188.pdf)

The paper uses bidirectional pretrained encoders, sequence-wide row normalization, a single selected teacher layer, and the last student layer. Its base-size teacher setup uses the last teacher layer and 48 relation heads. The large-size experiments use 64 relation heads and selected upper-middle teacher layers. Changing the number of relation heads, using causal masks, restricting scored positions and adding an existing task/output-KD loss are explicit adaptations in GPT-2. [Wang et al., Figure 1 and §§3.2–4.1](https://aclanthology.org/2021.findings-acl.188.pdf)

### WikiText-2 as printed in Liu et al. Table 3

Each delta below is $\ln(\mathrm{PPL}_{\mathrm{first}}/\mathrm{PPL}_{\mathrm{second}})$ using the displayed **WikiText-2** fidelity-kernel row. Negative favors the first method. These are log contrasts of the authors' rounded PPLs. Their equality to differences in token-weighted mean NLL depends on the authors having computed each PPL as the exponential of that NLL on identical targets.

| Source | KD | QRKD-Q | Full QRKD | Q − KD | Full − KD | Q − full |
|---|---:|---:|---:|---:|---:|---:|
| S01, arXiv v1 | 1.9573 | 1.9547 | 2.3409 | −0.001329244 | +0.178969498 | −0.180298742 |
| S02, indexed OpenReview revision | 1.9573 | 1.9515 | 2.3052 | −0.002967665 | +0.163601468 | −0.166569133 |

QRKD-Q uses task and output-KD losses alongside the quantum relation; the paper's full QRKD also includes distance and angle relations. Its registered GPT-2 coefficient table lists task 1, KD 0.5, quantum 0.1 for the two quantum variants and classical relation coefficients 0.1 each for full QRKD. S01 writes one fidelity encoding block; the indexed S02 writes two. S02's Table 3 row is the revised numeric source, while nearby text repeats older numbers. The S02 evidence is indexed table text. Its direct PDF bytes were unavailable in the campaign's accession, and the PMLR record did not establish a third numeric version. [S01 Table 3 and appendix](https://arxiv.org/html/2508.13054v1#S4.T3) · [S02 Table 3, paper locator](https://openreview.net/pdf/bc5f6bd8a38eff58202267a3b25945d11244ef43.pdf) · [Pinned source audit](../../../research/specifications/source_audit/SRC-001-S1.md)

Expressed as improvement over KD, the QRKD-Q gaps are **+0.001329244 nats** in S01 and **+0.002967665 nats** in S02. Full QRKD has **higher** WikiText-2 PPL than KD in both tables. The campaign’s ±0.02-nat practical margin is a separately declared effect size. The source rows supply neither a paired uncertainty interval nor a target effect for a different local method. M1 compared ordinary KD with an analytically evaluated, four-wire R1 term at coefficient 0.025. W2-LU1 uses its separately frozen seed, coverage and arms. The added MiniLMv2-style control is a new objective.

### Exposure at source freeze

This author knew the previously released M1 results, hardware component timings, the prior Liu papers, and that W2-LU1 had been launched. Before writing this interpretation the author had received no W2-LU1 utility score, direction, ranking, interim comparison or endpoint result and opened no utility output, validation examples or holdout. A tracked filename search exposed the existence of protocol/decision files. Only the prospective offer, training/protocol fields and earlier studies were accessed. This is a statement about this author’s exposure. The liaison separately recorded the prospective queue reservation at `19b945a29b4d14c8936d97293eca459d5538d562`, independent of whether any W2-LU1 result is favorable. No new fit is authorized by this note.
