# Quantum Relational Knowledge Distillation (QRKD)

Can a smaller model learn from the similarities its teacher sees between examples? In QRKD, a quantum circuit encodes each example’s hidden features. For the fidelity kernel, the similarity score is the squared magnitude of the overlap between two encoded states. During training, the student tries to match the teacher’s scores for the same pairs of examples.

This repository is an independent investigation of QRKD. It tests how efficiently classical algorithms can compute those scores and whether adding them to ordinary distillation improves the trained student. The source audit identifies the original paper, its indexed revision and a third-party implementation. [Source and circuit versions](research/specifications/source_audit/SRC-001-S1.md)

## A reviewed result

For the one-block circuit written in the original paper, the final entangling gates cancel when computing the full-state overlap. The same similarity score can therefore be computed classically as a product of squared cosines. On student features from a WikiText-2 experiment with a GPT-2 teacher, independent checks compared both the score and its derivative with respect to the student’s inputs against a direct statevector calculation. The revised two-block circuit has a separate derivation. [One-block derivation and gradient checks](reports/updates/U0030_milestone_1_representation.md) · [Classical algorithms for both circuits](reports/milestones/02_CLASSICAL_TRACTABILITY.md)

Whether matching these scores helps the student predict the next token is a separate experiment. The WikiText-2 study pairs ordinary distillation with a run that adds the one-block relation, using the same student initialization and training tokens for each seed. [Study design and results](state/MILESTONE_1.md) · [Latest research report](reports/LATEST.md)

## Run a numerical check

From the repository root, run the following commands with Python 3.10 or newer. Both use the standard library and run offline on a CPU.

```sh
python scripts/qrkd.py validate
python scripts/qrkd.py smoke
```

`validate` checks the question catalogue and task dependencies. `smoke` compares small circuit calculations and checks input derivatives by finite differences. Look for `"passed": true` in each command’s JSON output. Each smoke run writes its measurements to `artifacts/<run-id>/smoke_results.json` and records the configuration and result hashes in the accompanying `manifest.json`. [Smoke configuration](configs/experiments/smoke.json)

## Explore the research

| To find | Start here |
| --- | --- |
| The questions about reproduction, classical simulation, learning, approximation, circuit design and hardware cost | [Scientific programme](docs/SCIENCE.md) · [Question catalogue](research/questions.json) |
| How experiments handle gradients, token-weighted perplexity and held-out comparisons | [Evaluation protocol](docs/EVALUATION.md) · [Experiment protocols](research/protocols/) |
| Kernel implementations and experiment entry points | [Python modules](src/qrkd/) · [Scripts](scripts/) · [Recorded environments](configs/environment/) |
| Results, independent reviews and run records | [Report index](reports/INDEX.md) · [Evidence by report](reports/EVIDENCE_LINKS.md) · [Run manifests](research/evidence/) |

Training experiments have additional data, model and software requirements. For a particular result, follow its protocol and run manifest for the exact versions, inputs and commands. [Third-party material notice](NOTICE.md)
