"""Run matched-initialization Uff ablations and rerun the classical baseline."""
import argparse
import json
import platform
from pathlib import Path
import statistics
import torch
from benchmark import prepare, train
from models import Transformer
from uff_variants import UffQuixer, VARIANTS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('results/uff_comparison'))
    p.add_argument('--data',type=Path,default=Path('data/input.txt'))
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    args=p.parse_args()
    if args.epochs<1:
        p.error('epochs must be positive')
    args.context,args.batch_size,args.lr=16,128,.003
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data,metadata=prepare(args.data,16,(10000,2000,5000),1729,args.output)
    report=dict(dataset=metadata,config=dict(epochs=args.epochs,seeds=args.seeds,context=16,batch_size=128,lr=.003,weight_decay=.01,data_seed=1729,threads=2),environment=dict(torch=torch.__version__,platform=platform.platform()),runs=[])
    for seed in args.seeds:
        # Rotate execution order to distribute warmup/order effects.
        names=list(VARIANTS)+['transformer']
        offset=args.seeds.index(seed)%len(names)
        for name in names[offset:]+names[:offset]:
            torch.manual_seed(seed)
            model=Transformer() if name=='transformer' else UffQuixer(name,seed)
            result=train(model,data,args,seed,name,args.output)
            report['runs'].append(result)
            (args.output/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=['# Uff comparison','', 'Each model trained independently for 20 epochs on the same 10,000 / 2,000 / 5,000 training / validation / test windows. Seeds 42, 43, 44. Non-Uff quantum parameters and batch order match at initialization within a seed. Checkpoints selected by validation cross-entropy. ± denotes sample standard deviation across seeds, not a confidence interval.','', '| Uff / model | Parameters | Test accuracy | Perplexity | Training seconds |','|---|---:|---:|---:|---:|']
    for name in list(VARIANTS)+['transformer']:
        runs=[r for r in report['runs'] if r['model']==name]
        acc=[r['test']['accuracy']*100 for r in runs]
        sd=statistics.stdev(acc) if len(acc)>1 else 0
        lines.append(f'| {name} | {runs[0]["parameters"]} | {statistics.mean(acc):.2f}% ± {sd:.2f} pp | {statistics.mean(r["test"]["perplexity"] for r in runs):.3f} | {statistics.mean(r["training_seconds"] for r in runs):.2f} |')
    lines+=['','Uff definitions (execution order):','', '- identity: fixed 8×8 identity; no angles.', '- local_ry: RY on each qubit; 3 angles, no entanglement.', '- local_euler: RY–RZ–RY on each qubit; 9 angles, no entanglement.', '- ring_1: RY on qubits 0,1,2 then CRX 0→1,1→2,2→0; 6 angles.', '- ring_2: original two such sweeps; 12 angles.', '- ring_4: four such sweeps; 24 angles.','', 'Character circuits Uj remain the original two-sweep ansatz in every model. All parameters are trained, except identity has no Uff parameters. This measures retrained architectures, not swapping Uff on a fixed trained representation. Local rotations can be absorbed into the first linear readout layer because all three local Pauli expectations are retained; their effects primarily concern optimization and regularization. Entangling circuits can expose correlations beyond those local expectations.','', 'Timings are CPU wall time with two threads and include validation. They are implementation-dependent single-run measurements per seed. Parameter counts differ. No per-variant hyperparameter tuning was done. Test comparisons are descriptive, not evidence of statistical significance. Reusing this test set for further tuning would require a fresh held-out evaluation.','', 'Full per-seed metrics, Qiskit verification errors, epoch histories and checkpoints accompany this report.']
    (args.output/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[:13]))

if __name__=='__main__':
    main()
