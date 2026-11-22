"""Sample characters from a saved benchmark checkpoint."""
import argparse
import json
from pathlib import Path
import torch
from models import Quixer, Transformer

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('checkpoint', type=Path)
p.add_argument('--prompt', default='First Citizen:\nB')
p.add_argument('--length', type=int, default=200)
p.add_argument('--temperature', type=float, default=.8)
p.add_argument('--seed', type=int, default=123)
a = p.parse_args()
if a.temperature <= 0 or a.length < 0:
    p.error('temperature must be positive and length nonnegative')
torch.set_num_threads(2)
torch.manual_seed(a.seed)
saved = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
chars = json.loads((a.checkpoint.parent/'metrics.json').read_text())['dataset']['vocabulary']
mapping = {c:i for i,c in enumerate(chars)}
context = saved['context']
if len(a.prompt) < context or any(c not in mapping for c in a.prompt):
    p.error(f'prompt needs at least {context} characters, all present in the vocabulary')
if saved.get('character_axes'):
    from compare_pqc import AxisQuixer
    model = AxisQuixer(saved['character_axes'], saved['seed'])
elif saved.get('uff_variant', 'original') != 'original':
    from uff_variants import UffQuixer
    model = UffQuixer(saved['uff_variant'], saved['seed'])
else:
    model = (Quixer if saved['model']=='quixer' else Transformer)(len(chars),context)
model.load_state_dict(saved['state_dict'])
model.eval()
tokens = [mapping[c] for c in a.prompt]
with torch.no_grad():
    for _ in range(a.length):
        logits = model(torch.tensor([tokens[-context:]])) / a.temperature
        tokens.append(torch.multinomial(logits.softmax(-1),1).item())
print(''.join(chars[i] for i in tokens))
