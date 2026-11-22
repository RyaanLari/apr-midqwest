import argparse,json
from pathlib import Path
import torch
from word_model import WordQuixer
from models import Transformer
from word_data import WORD
p=argparse.ArgumentParser();p.add_argument('checkpoint',type=Path);p.add_argument('--text',required=True);a=p.parse_args()
torch.set_num_threads(2);saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
vocab=json.loads((a.checkpoint.parent/'data.json').read_text())['vocabulary'];lookup={w:i for i,w in enumerate(vocab)}
words=[w.lower().replace('’',"'") for w in WORD.findall(a.text)]
context=saved['context']
if len(words)<context:p.error(f'Provide at least {context} words; the last {context} are used')
model=Transformer(len(vocab),context,32) if saved['variant']=='transformer' else WordQuixer(saved['variant'],saved['seed'],qubits=saved['qubits'],vocab=len(vocab),context=context,coefficients=saved['state_dict']['coefficients'].tolist(),final_ry=saved.get('final_ry',saved['state_dict']['projection.weight'].shape[0]==5*saved['qubits']))
model.load_state_dict(saved['state_dict']);model.eval()
with torch.no_grad():
 values,indices=model(torch.tensor([[lookup.get(w,0) for w in words[-context:]]])).softmax(-1).topk(5)
for value,index in zip(values[0].tolist(),indices[0].tolist()):print(f'{vocab[index]}\t{value:.6f}')
