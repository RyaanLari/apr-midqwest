"""Word-only 8192-entry vocabulary; train-only frequency fitting."""
import re,json,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
WORD=re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*",re.UNICODE)
def prepare_words(root,out,counts=(10000,2000,5000),context=3):
 root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
 docs={};hashes={}
 for split in ['train','validation','test']:
  path=root/f'{split}.parquet';hashes[split]=hashlib.sha256(path.read_bytes()).hexdigest()
  rows=pq.read_table(path,columns=['text']).column('text').to_pylist();articles=[];current=[]
  for row in rows:
   if re.match(r'^\s*= [^=].*[^=] =\s*$',row):
    if current:articles.append(current)
    current=[]
   else:current.extend(w.lower().replace('’',"'") for w in WORD.findall(row))
  if current:articles.append(current)
  docs[split]=articles
 freq=Counter(w for doc in docs['train'] for w in doc)
 vocab=['<unk>']+[w for w,n in sorted(freq.items(),key=lambda x:(-x[1],x[0]))[:8191]]
 if len(vocab)!=8192:raise ValueError('Insufficient training vocabulary')
 lookup={w:i for i,w in enumerate(vocab)};rng=np.random.default_rng(1729);data={};indices={};stats={}
 for split,count in zip(docs,counts):
  encoded=[np.array([lookup.get(w,0) for w in doc],dtype=np.int64) for doc in docs[split]]
  lengths=np.array([max(0,len(d)-context) for d in encoded]);ends=np.cumsum(lengths)
  if count>ends[-1]:raise ValueError('Too many windows')
  picks=rng.choice(int(ends[-1]),count,replace=False);article=np.searchsorted(ends,picks,side='right');starts=picks-np.r_[0,ends[:-1]][article]
  windows=np.stack([encoded[a][s:s+context+1] for a,s in zip(article,starts)])
  data[split]=(torch.from_numpy(windows[:,:context].copy()),torch.from_numpy(windows[:,context].copy()))
  indices[split]=np.stack([article,starts],axis=1)
  stats[split]=dict(words=sum(map(len,encoded)),articles=len(encoded),unknown_rate=sum(int((d==0).sum()) for d in encoded)/sum(map(len,encoded)),sampled_windows=count)
 np.savez(out/'window_indices.npz',**indices)
 meta=dict(vocabulary=vocab,source='Salesforce/wikitext wikitext-2-raw-v1',sha256=hashes,tokenization='lowercase Unicode words; internal apostrophes retained; numbers/punctuation discarded; article boundaries preserved',data_seed=1729,context=context,splits=stats)
 (out/'data.json').write_text(json.dumps(meta,indent=2));return data,meta
