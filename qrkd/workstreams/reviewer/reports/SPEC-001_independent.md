# Independent review of feature correspondence

At widths 768 and 384 a native token supplies 24 and 12 width-32 chunks, respectively. For teacher token index t, a shared flat row belongs to student token 2t or 2t+1. Equality therefore forces t=0 in the first half of that teacher token. A lexicographic enumeration over the four batches, 512 positions and each model's chunks matched the producer decoder at all 24,576 shared row positions and found exactly the first twelve triples equal.

I independently labeled three tokens with identical document, absolute offset and token ID but distinct window identities. I permuted their physical positions and padding independently in a width-256 teacher and a width-128 student. The whole-token and relative-band adapters mapped the same selected semantic endpoints to the correct native coordinates. For signed repeated and self pairs, each selected endpoint contributed its weight divided by the bin width to every contributing coordinate. The full student pullback matched this prediction exactly, including masked zeros. Changing just one window ID was rejected. For image CHW and spatial modes, independently reordered inputs and group records gave the exact pixel gradients expected from both duplicate endpoints of a two-member group. Teacher tensors remained detached. [Checker](../check_spec001.py) · [Results](../spec001_checks.json)

This is a check of campaign-defined alternatives. The two manuscripts leave the author-run correspondence, exact row draws, tokenizer and padding metadata unresolved. Matching physical chunk numbers also gives no guarantee of hidden-channel semantic equivalence. In a downstream experiment, reliable sample, context and grid identities must be supplied by the loader.

Producer `d024f907172fffa132764d837ee3405e75328b29` submitted the map and seven original checks. Reviewer `01a20188-c71a-7c51-9938-ddccdca93cd0` independently tested the frozen implementation at `83dc34e9f2147e188299ad0fb2aa787216884b8a` on 2026-11-22 UTC with CPU PyTorch 2.5.1. The independent checker was frozen at `19ae4089ae1a577d4a1cf9c8e481ad822f9305e6`. No models or holdouts were used.

```powershell
C:/Users/Ryaan/.conda/envs/ece313/python.exe -s -B -X utf8 workstreams/reviewer/check_spec001.py
```
