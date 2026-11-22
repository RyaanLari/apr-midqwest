"""Character-circuit axis comparison with fixed orthogonal W and local Euler Uff."""
import argparse,json,statistics
from pathlib import Path
import torch
from torch import nn
from benchmark import prepare,train
from models import Transformer
from uff_variants import UffQuixer
from initialization import initialize

CASES=['x_x','y_x','z_x','x_z','y_z','z_z']
class AxisQuixer(UffQuixer):
    def __init__(self,axes,seed):
        super().__init__('local_euler',seed)
        self.axes=axes
        initialize(self,'w_orthogonal',seed)
    def character_unitaries(self,angles):
        eye=torch.eye(8,dtype=torch.complex64)
        u=eye.expand(angles.shape[0],8,8)
        local,controlled=self.axes.split('_')
        k=0
        for sweep in range(2):
            for q in range(3):
                a=angles[:,k,None,None]/2;k+=1
                op=self.observables[3*q+'xyz'.index(local)]
                u=(a.cos()*eye-1j*a.sin()*op)@u
            for q in range(3):
                a=angles[:,k,None,None]/2;k+=1
                p=(eye-self.observables[3*q+2])/2
                op=self.observables[3*((q+1)%3)+'xyz'.index(controlled)]
                u=(eye-p+a.cos()*p-1j*a.sin()*(p@op))@u
        return u
    def character_qiskit(self,a):
        from qiskit import QuantumCircuit
        qc=QuantumCircuit(3);k=0
        local,controlled=self.axes.split('_')
        for sweep in range(2):
            for q in range(3):
                getattr(qc,'r'+local)(float(a[k]),q);k+=1
            for q in range(3):
                getattr(qc,'cr'+controlled)(float(a[k]),q,(q+1)%3);k+=1
        return qc

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('results/pqc_comparison'));args=p.parse_args()
    args.epochs,args.context,args.batch_size,args.lr=20,16,128,.003
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'metrics.json').exists():raise ValueError('Use fresh output')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    data,meta=prepare(Path('data/input.txt'),16,(10000,2000,5000),1729,args.output)
    report=dict(dataset=meta,config=dict(epochs=20,seeds=[42,43,44],lr=.003,batch_size=128,initialization='w_orthogonal',uff='local_euler'),runs=[])
    for seed in [42,43,44]:
        for axes in CASES+['transformer']:
            torch.manual_seed(seed)
            m=Transformer() if axes=='transformer' else AxisQuixer(axes,seed)
            result=train(m,data,args,seed,axes,args.output)
            report['runs'].append(result)
            (args.output/'metrics.json').write_text(json.dumps(report,indent=2))
    lines=['# Character PQC comparison','', 'Fixed local RY–RZ–RY Uff and scaled-orthogonal W_E. Each character circuit has two sweeps of three local rotations followed by controlled rotations on 0→1, 1→2, 2→0, for 12 angles. Same sampled data, three seeds, 20 epochs, validation-selected checkpoints. All quantum models have 3,742 parameters.','', '| Local / controlled axis | Test accuracy ± SD | Perplexity | Validation CE | Mean training seconds |','|---|---:|---:|---:|---:|']
    vals={}
    for name in CASES+['transformer']:
        rows=[r for r in report['runs'] if r['model']==name]
        acc=[r['test']['accuracy']*100 for r in rows]
        val=statistics.mean(r['history'][r['best_epoch']-1]['validation']['cross_entropy'] for r in rows)
        vals[name]=val
        lines.append(f'| {name} | {statistics.mean(acc):.2f}% ± {statistics.stdev(acc):.2f} pp | {statistics.mean(r["test"]["perplexity"] for r in rows):.3f} | {val:.4f} | {statistics.mean(r["training_seconds"] for r in rows):.2f} |')
    lines+=['',f'Best quantum architecture by mean validation cross-entropy: {min(CASES,key=lambda k:vals[k])}.','', 'x/y/z denote Pauli RX/RY/RZ and CRX/CRY/CRZ. y_x reproduces the previous character circuit. z_z is a deliberately diagonal control: acting on |000>, all diagonal matrices preserve its direction, so normalization and fixed Uff leave no context-dependent readout. This tests the importance of amplitude mixing.','', 'These are exploratory results on the reused test set. ± is seed standard deviation, not a confidence interval. No significance or quantum advantage claim. Uff, embeddings, prediction head, position and polynomial initialization are matched within each seed. All parameters train jointly. Qiskit independently verifies every test example.']
    (args.output/'RESULTS.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
