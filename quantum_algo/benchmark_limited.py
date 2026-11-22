import json,copy,time,subprocess,sys
from pathlib import Path
import torch
from torch.nn import functional as F
from models import Transformer
from word_model import WordQuixer,VARIANTS
from word_data import prepare_words
from train_words import evaluate
OUT=Path('results/words_8q_benchmark')
def save(name,value):
 p=OUT/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2));t.replace(p)
def worker():
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
 data,_=prepare_words('data/wikitext2',OUT,(10000,2000,5000),context=3)
 report=dict(status='running',config=dict(qubits=8,context=3,embedding=32,angles=40,epochs=20,seeds=[42,43,44],train=10000,validation=2000,test=5000,batch=32,lr=.003,weight_decay=.01),runs=[]);jobs=[]
 for seed in [42,43,44]:
  for variant in ('transformer',)+VARIANTS:
   torch.manual_seed(seed);m=Transformer(8192,3,32) if variant=='transformer' else WordQuixer(variant,seed)
   row=dict(variant=variant,seed=seed,parameters=sum(p.numel() for p in m.parameters()),epochs_completed=0,history=[],best_epoch=None,best_validation_ce=None)
   report['runs'].append(row);jobs.append(dict(model=m,opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01),rng=torch.Generator().manual_seed(seed),row=row,best=None))
 save('metrics.json',report);x,y=data['train']
 for epoch in range(1,21):
  for job in jobs:
   m,opt,row=job['model'],job['opt'],job['row'];m.train();total=0.;start=time.perf_counter()
   for idx in torch.randperm(len(y),generator=job['rng']).split(32):
    opt.zero_grad(set_to_none=True);loss=F.cross_entropy(m(x[idx]),y[idx]);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step();total+=float(loss.detach())*len(idx)
   val=evaluate(m,data['validation'],32);row['epochs_completed']=epoch;row['history'].append(dict(epoch=epoch,training_ce=total/len(y),validation=val,seconds=time.perf_counter()-start))
   if row['best_validation_ce'] is None or val['cross_entropy']<row['best_validation_ce']:
    row['best_validation_ce']=val['cross_entropy'];row['best_epoch']=epoch;job['best']=copy.deepcopy(m.state_dict())
    path=OUT/f'{row["variant"]}_{row["seed"]}.pt';tmp=path.with_suffix('.tmp')
    torch.save(dict(state_dict=job['best'],variant=row['variant'],seed=row['seed'],vocab=8192,context=3,qubits=8,embedding=32,final_ry=True,angle_count=40,polynomial_degree=4),tmp);tmp.replace(path)
   save('metrics.json',report)
   print(row['variant'],row['seed'],epoch,'validation',val,flush=True)
 for job in jobs:
  job['model'].load_state_dict(job['best']);job['row']['test']=evaluate(job['model'],data['test'],32);save('metrics.json',report)
 report['status']='complete';save('metrics.json',report)
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 if '--worker' in sys.argv:worker();return
 if (OUT/'metrics.json').exists():raise ValueError('Output exists')
 start=time.time();save('execution.json',dict(status='running',start_unix=start,deadline_unix=start+3600))
 child=subprocess.Popen([sys.executable,__file__,'--worker'])
 try:status='complete' if child.wait(timeout=max(0,3600-(time.time()-start)))==0 else 'failed'
 except subprocess.TimeoutExpired:child.kill();child.wait();status='time_limit'
 except KeyboardInterrupt:child.terminate();child.wait();status='stopped'
 save('execution.json',dict(status=status,start_unix=start,end_unix=time.time(),limit_seconds=3600))
 if status!='complete' and (OUT/'metrics.json').exists():
  r=json.loads((OUT/'metrics.json').read_text());r['status']=status;save('metrics.json',r)
 print('Benchmark status:',status,flush=True)
if __name__=='__main__':main()
