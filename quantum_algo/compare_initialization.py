"""Compare W_E, b_j, c_d sampling for two Uff designs and a Transformer."""
import argparse
import json
import platform
import statistics
from pathlib import Path
import torch
import qiskit
from benchmark import prepare, train
from models import Transformer
from uff_variants import UffQuixer
from initialization import SCHEMES, DESCRIPTIONS, initialize


def write_report(report, out):
    summary=[]
    for variant in ('local_euler','ring_2','transformer'):
        for scheme in (('standard',) if variant=='transformer' else SCHEMES):
            rows=[r for r in report['runs'] if r['uff']==variant and r['initialization']==scheme]
            if not rows:
                continue
            acc=[100*r['test']['accuracy'] for r in rows]
            val=[r['history'][r['best_epoch']-1]['validation']['cross_entropy'] for r in rows]
            summary.append(dict(uff=variant, initialization=scheme, seeds=len(rows), parameters=rows[0]['parameters'],
                accuracy_mean_pct=statistics.mean(acc), accuracy_sd_pp=statistics.stdev(acc) if len(acc)>1 else 0,
                perplexity_mean=statistics.mean(r['test']['perplexity'] for r in rows),
                validation_cross_entropy_mean=statistics.mean(val),
                training_seconds_mean=statistics.mean(r['training_seconds'] for r in rows)))
    report['summary']=summary
    report['validation_selected_initialization']={v:min([r for r in summary if r['uff']==v],key=lambda r:r['validation_cross_entropy_mean'])['initialization'] for v in ('local_euler','ring_2') if any(r['uff']==v for r in summary)}
    (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=['# Initialization sampling benchmark','',
        'Two Uff architectures × five initialization schemes × three seeds, plus three freshly trained Transformer runs. Each model is fully retrained. Only the named parameter group changes at initialization; embeddings, Uff angles, prediction head, data windows and batch order are matched within each seed. All parameters remain trainable.','',
        '| Uff / model | Initialization | Parameters | Test accuracy ± SD | Perplexity | Validation CE | Training seconds |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f'| {r["uff"]} | {r["initialization"]} | {r["parameters"]} | {r["accuracy_mean_pct"]:.2f}% ± {r["accuracy_sd_pp"]:.2f} pp | {r["perplexity_mean"]:.3f} | {r["validation_cross_entropy_mean"]:.4f} | {r["training_seconds_mean"]:.2f} |')
    lines+=['','## Sampling definitions','']+[f'- **{k}:** {v}' for k,v in DESCRIPTIONS.items()]
    lines+=['', 'The orthogonal initialization controls scale relative to the original distribution; Xavier has larger expected weight variance. The b experiment changes both magnitude and phase initialization, so their effects cannot be separated from this comparison. Dirichlet coefficients sum to one only at initialization; subsequent AdamW steps leave them unconstrained.', '',
        'local_euler is local RY–RZ–RY (9 Uff angles); ring_2 is the original two RY/CRX sweeps (12 Uff angles). Character Uj circuits remain unchanged. Models have 3,742, 3,745, and 4,657 parameters for local_euler, ring_2, and Transformer respectively.','',
        'Protocol: 16-character context, 10,000 train / 2,000 validation / 5,000 test windows, fixed data seed 1729, initialization/training seeds 42/43/44, 20 epochs, AdamW lr=0.003, weight decay=0.01, batch=128, gradient norm clip=1, two CPU threads. Best epoch selected by validation cross-entropy. ± is sample standard deviation across seeds, not a confidence interval. Timings include validation and are implementation-dependent.','',
        f'Initialization selected by mean validation cross-entropy, separately per architecture: {report["validation_selected_initialization"]}. All test rows are reported descriptively. This is a continuing exploratory benchmark on a reused test set, not an untouched final generalization test. No statistical significance claim is made.', '',
        'Every quantum checkpoint is independently verified through Qiskit on all test windows. Raw errors and per-seed metrics are in metrics.json. Initial state_dict snapshots are in initial_states/; trained checkpoints are in this directory.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('results/initialization_comparison'))
    p.add_argument('--data',type=Path,default=Path('data/input.txt'))
    args=p.parse_args()
    args.epochs,args.context,args.batch_size,args.lr=20,16,128,.003
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'metrics.json').exists():
        p.error('Output already contains metrics; use a fresh --output directory')
    (args.output/'initial_states').mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data,metadata=prepare(args.data,16,(10000,2000,5000),1729,args.output)
    report=dict(dataset=metadata,config=dict(epochs=20,seeds=[42,43,44],context=16,batch_size=128,lr=.003,weight_decay=.01,data_seed=1729,threads=2),
        environment=dict(torch=torch.__version__,qiskit=qiskit.__version__,platform=platform.platform()),initialization_definitions=DESCRIPTIONS,runs=[])
    cases=[(v,s) for v in ('local_euler','ring_2') for s in SCHEMES]+[('transformer','standard')]
    for index,seed in enumerate([42,43,44]):
        order=cases[index:]+cases[:index]
        for variant,scheme in order:
            torch.manual_seed(seed)
            model=Transformer() if variant=='transformer' else initialize(UffQuixer(variant,seed),scheme,seed)
            name='transformer' if variant=='transformer' else variant+'__'+scheme
            torch.save(dict(state_dict=model.state_dict(),seed=seed,uff=variant,initialization=scheme),args.output/'initial_states'/f'{name}_{seed}.pt')
            result=train(model,data,args,seed,name,args.output)
            result.update(uff=variant,initialization=scheme)
            report['runs'].append(result)
            write_report(report,args.output)
    print((args.output/'RESULTS.md').read_text(),flush=True)

if __name__=='__main__':
    main()
