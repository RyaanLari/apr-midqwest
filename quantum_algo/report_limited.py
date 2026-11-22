import json,statistics
from pathlib import Path
p=Path('results/words_8q_benchmark');r=json.loads((p/'metrics.json').read_text());execution=json.loads((p/'execution.json').read_text())
lines=['# Eight-qubit quartic benchmark','',f'Status: {execution["status"]}. Hard compute limit: 3,600 seconds. Data: 10,000 train / 2,000 validation / 5,000 test word windows; context3; vocabulary8192; embedding32. Seeds42,43,44; batch32; up to20 epochs; AdamW lr=.003 and weight decay=.01. One epoch per model/seed per round. Checkpoint selected by validation CE.','', '| Model | Epochs completed per seed | Parameters | Test accuracy ± SD | Known-word accuracy | Test perplexity |','|---|---|---:|---:|---:|---:|']
for variant in ['ry_crx','ry_crz','ry_mixed','transformer']:
 rows=[x for x in r['runs'] if x['variant']==variant];tested=[x for x in rows if 'test' in x]
 epochs=', '.join(f'{x["seed"]}: {x["epochs_completed"]}' for x in rows)
 if len(tested)==3:
  acc=[100*x['test']['accuracy'] for x in tested];accuracy=f'{statistics.mean(acc):.2f}% ± {statistics.stdev(acc):.2f} pp';known=f'{statistics.mean(100*x["test"]["known_word_accuracy"] for x in tested):.2f}%';ppl=f'{statistics.mean(x["test"]["perplexity"] for x in tested):.2f}'
 else:accuracy=known=ppl='Not fully evaluated'
 lines.append(f'| {variant} | {epochs} | {rows[0]["parameters"]} | {accuracy} | {known} | {ppl} |')
lines+=['', '## Validation progress','', '| Model | Seed | Best epoch | Best validation CE | Validation accuracy at best epoch |','|---|---:|---:|---:|---:|']
for row in r['runs']:
 if row['best_epoch'] is not None:
  val=row['history'][row['best_epoch']-1]['validation'];lines.append(f'| {row["variant"]} | {row["seed"]} | {row["best_epoch"]} | {val["cross_entropy"]:.4f} | {val["accuracy"]:.2%} |')
lines+=['', 'Quantum models: eight data qubits; W_E40×32 with scaled orthogonal initialization; 40-angle Uj includes the final RY layer; local RY–RZ–RY Uff; real polynomial starts at (0.025,0.35,0.30,0.025,0.30) and trains freely. Transformer: width32, two attention heads, one causal block, feed-forward width32. Both predict only the next word from three preceding words.','', 'This is a fixed-budget comparison without per-model hyperparameter tuning. ± is sample standard deviation across seeds, not a confidence interval. Unknown targets are included in overall accuracy/perplexity and excluded from known-word accuracy. All vocabulary fitting uses training data only. If interrupted by the time limit, partial validation results are not final test benchmarks; remaining test evaluation was not performed after the cutoff.','', 'Best checkpoints, vocabulary, window indices and per-epoch metrics are preserved. Earlier architecture results are not directly comparable to this eight-qubit model.']
(p/'RESULTS.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines[:11]))
