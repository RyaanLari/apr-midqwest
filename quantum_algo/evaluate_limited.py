"""Evaluate saved best checkpoints only before the original one-hour deadline."""
import json,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
from models import Transformer
from word_model import WordQuixer
from word_data import prepare_words
from train_words import evaluate
P=Path('results/words_8q_benchmark')
def save(name,r):
 p=P/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(r,indent=2));t.replace(p)
def main():
 execution=json.loads((P/'execution.json').read_text());deadline=execution['start_unix']+3600
 if '--worker' not in sys.argv:
  remaining=deadline-time.time()
  if remaining<=0:print('No compute budget remains');return
  child=subprocess.Popen([sys.executable,__file__,'--worker'])
  try:child.wait(timeout=remaining)
  except subprocess.TimeoutExpired:child.kill();child.wait()
  execution['end_unix']=time.time();execution['status']='budgeted_partial';save('execution.json',execution);return
 torch.set_num_threads(2)
 original=np.load(P/'window_indices.npz');indices={k:original[k].copy() for k in original.files}
 data,_=prepare_words('data/wikitext2',P,(10000,2000,5000),context=3)
 now=np.load(P/'window_indices.npz')
 for key in indices:np.testing.assert_array_equal(indices[key],now[key])
 report=json.loads((P/'metrics.json').read_text());report['status']='budgeted_partial'
 for row in report['runs']:
  if time.time()>=deadline:return
  checkpoint=torch.load(P/f'{row["variant"]}_{row["seed"]}.pt',weights_only=True)
  m=Transformer(8192,3,32) if row['variant']=='transformer' else WordQuixer(row['variant'],row['seed'])
  m.load_state_dict(checkpoint['state_dict']);row['test']=evaluate(m,data['test'],32);save('metrics.json',report)
  print(row['variant'],row['seed'],row['test'],flush=True)
if __name__=='__main__':main()
