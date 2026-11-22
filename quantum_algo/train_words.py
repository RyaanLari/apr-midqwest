import argparse,json,time,copy
from pathlib import Path
import torch
from torch.nn import functional as F
from word_data import prepare_words
from word_model import WordQuixer,VARIANTS
from models import Transformer
@torch.no_grad()
def evaluate(model,pair,batch):
 model.eval();x,y=pair;loss=correct=known_correct=known=0
 for i in range(0,len(y),batch):
  target=y[i:i+batch];z=model(x[i:i+batch]);hit=z.argmax(-1)==target;mask=target!=0
  loss+=F.cross_entropy(z,target,reduction='sum').item();correct+=int(hit.sum());known_correct+=int((hit&mask).sum());known+=int(mask.sum())
 return dict(accuracy=correct/len(y),known_word_accuracy=known_correct/max(known,1),unknown_target_rate=1-known/len(y),cross_entropy=loss/len(y),perplexity=float(torch.exp(torch.tensor(loss/len(y)))))
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('results/words'));p.add_argument('--context',type=int,default=3);p.add_argument('--epochs',type=int,default=20);p.add_argument('--train',type=int,default=10000);p.add_argument('--validation',type=int,default=2000);p.add_argument('--test',type=int,default=5000);p.add_argument('--batch',type=int,default=2);p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]);args=p.parse_args()
 if min(args.context,args.epochs,args.train,args.validation,args.test,args.batch)<1:p.error('Counts must be positive')
 if (args.output/'metrics.json').exists():p.error('Use fresh output directory')
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
 data,meta=prepare_words('data/wikitext2',args.output,(args.train,args.validation,args.test),context=args.context);report=dict(config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},runs=[])
 for seed in args.seeds:
  for variant in VARIANTS+('transformer',):
   torch.manual_seed(seed);m=Transformer(8192,args.context,32) if variant=='transformer' else WordQuixer(variant,seed,context=args.context)
   opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01);rng=torch.Generator().manual_seed(seed);best=float('inf');history=[];begin=time.perf_counter()
   x,y=data['train']
   for epoch in range(args.epochs):
    m.train();total=0
    for idx in torch.randperm(len(y),generator=rng).split(args.batch):
     opt.zero_grad(set_to_none=True);loss=F.cross_entropy(m(x[idx]),y[idx]);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step();total+=float(loss.detach())*len(idx)
    val=evaluate(m,data['validation'],args.batch);history.append(dict(epoch=epoch+1,training_ce=total/len(y),validation=val))
    if val['cross_entropy']<best:best=val['cross_entropy'];saved=copy.deepcopy(m.state_dict());best_epoch=epoch+1
    print(variant,seed,epoch+1,history[-1],flush=True)
   elapsed=time.perf_counter()-begin;m.load_state_dict(saved)
   torch.save(dict(state_dict=saved,variant=variant,seed=seed,vocab=8192,context=args.context,qubits=8,embedding=32,final_ry=True,angle_count=40,polynomial_degree=4,polynomial_initial=[.025,.35,.30,.025,.30]),args.output/f'{variant}_{seed}.pt')
   report['runs'].append(dict(variant=variant,seed=seed,parameters=sum(p.numel() for p in m.parameters()),training_seconds=elapsed,best_epoch=best_epoch,history=history,test=evaluate(m,data['test'],args.batch)))
   (args.output/'metrics.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
