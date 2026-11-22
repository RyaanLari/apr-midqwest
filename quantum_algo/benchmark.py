"""Reproducible next-character benchmark. CPU execution supports complex autograd."""
import argparse
import copy
import hashlib
import json
import math
import platform
import resource
import time
from pathlib import Path
from urllib.request import urlretrieve
import numpy as np
import torch
from torch.nn import functional as F
from models import Quixer, Transformer, qiskit_features

URL = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'


def prepare(path, context, counts, seed, out):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(URL, path)
    raw = path.read_bytes()
    text = raw.decode('utf-8')
    chars = sorted(set(text))
    if len(text) != 1115394 or len(chars) != 65:
        raise ValueError('Expected canonical Tiny Shakespeare: 1,115,394 characters and 65 symbols')
    mapping = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([mapping[c] for c in text])
    ntrain, nval = int(.9 * len(ids)), int(.05 * len(ids))
    splits = (ids[:ntrain], ids[ntrain:ntrain+nval], ids[ntrain+nval:])
    rng = np.random.default_rng(seed)
    data, indices = {}, {}
    for name, split, count in zip(('train', 'validation', 'test'), splits, counts):
        available = len(split) - context
        if not 0 < count <= available:
            raise ValueError(f'{name} sample count must be in [1,{available}]')
        ix = rng.choice(available, count, replace=False)
        indices[name] = ix
        starts = torch.from_numpy(ix)
        data[name] = (split[starts[:, None] + torch.arange(context)], split[starts + context])
    np.savez(out / 'window_indices.npz', **indices)
    return data, dict(url=URL, sha256=hashlib.sha256(raw).hexdigest(), vocabulary=chars,
                      split_characters=[len(s) for s in splits], sampled_windows=list(counts))


@torch.no_grad()
def evaluate(model, data, batch):
    model.eval()
    loss, correct = 0., 0
    x, y = data
    begin = time.perf_counter()
    for i in range(0, len(y), batch):
        logits = model(x[i:i+batch])
        loss += F.cross_entropy(logits, y[i:i+batch], reduction='sum').item()
        correct += (logits.argmax(-1) == y[i:i+batch]).sum().item()
    seconds = time.perf_counter() - begin
    ce = loss / len(y)
    return dict(accuracy=correct/len(y), cross_entropy=ce, perplexity=math.exp(ce),
                evaluation_seconds=seconds, examples_per_second=len(y)/seconds)


def train(model, data, args, seed, name, out):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    generator = torch.Generator().manual_seed(seed)
    best_loss, best_state, best_epoch = float('inf'), None, 0
    history = []
    begin = time.perf_counter()
    x, y = data['train']
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(y), generator=generator)
        total = 0.
        for idx in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[idx]), y[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(idx)
        val = evaluate(model, data['validation'], args.batch_size)
        history.append(dict(epoch=epoch, train_cross_entropy=total/len(y), validation=val))
        if val['cross_entropy'] < best_loss:
            best_loss, best_epoch = val['cross_entropy'], epoch
            best_state = copy.deepcopy(model.state_dict())
        print(f'{name} seed={seed} epoch={epoch}/{args.epochs} train_ce={total/len(y):.4f} val_acc={val["accuracy"]:.3%}', flush=True)
    duration = time.perf_counter() - begin
    model.load_state_dict(best_state)
    torch.save(dict(state_dict=best_state, model=name, context=args.context, seed=seed, uff_variant=getattr(model, 'variant', 'original'), character_axes=getattr(model, 'axes', None)), out / f'{name}_{seed}.pt')
    result = dict(model=name, seed=seed, parameters=sum(p.numel() for p in model.parameters()),
                  best_epoch=best_epoch, training_seconds=duration, history=history,
                  test=evaluate(model, data['test'], args.batch_size))
    if isinstance(model, Quixer):
        # Verify the complete test set through independent Qiskit Operator matrices.
        begin = time.perf_counter()
        features = qiskit_features(model, data['test'][0])
        with torch.no_grad():
            reference = model.features(data['test'][0]).numpy()
            qlogits = model.head(torch.tensor(features, dtype=torch.float32))
            logits = model(data['test'][0])
        error = float(np.max(np.abs(features-reference)))
        logits_error = float((qlogits-logits).abs().max())
        if error > 3e-4 or logits_error > 1e-3:
            raise AssertionError(f'Qiskit parity failed: {error}, {logits_error}')
        result['qiskit'] = dict(feature_max_abs_error=error, logits_max_abs_error=logits_error,
            test_accuracy=float((qlogits.argmax(-1)==data['test'][1]).float().mean()),
            verification_seconds=time.perf_counter()-begin, data_qubits=3,
            character_gates=dict(model.character_qiskit([0.]*12).count_ops()), final_gates=dict(model.final_qiskit_circuit().count_ops()), state_amplitudes=8)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/input.txt'))
    p.add_argument('--output', type=Path, default=Path('results/default'))
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--train-windows', type=int, default=10000)
    p.add_argument('--validation-windows', type=int, default=2000)
    p.add_argument('--test-windows', type=int, default=5000)
    p.add_argument('--context', type=int, default=16)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=.003)
    p.add_argument('--seeds', type=int, nargs='+', default=[42])
    p.add_argument('--data-seed', type=int, default=1729)
    p.add_argument('--threads', type=int, default=2)
    args = p.parse_args()
    if min(args.epochs, args.context, args.batch_size, args.threads) < 1 or args.lr <= 0:
        p.error('epochs, context, batch size, threads, and lr must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    data, metadata = prepare(args.data, args.context, (args.train_windows,args.validation_windows,args.test_windows), args.data_seed,args.output)
    report = dict(config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                  dataset=metadata, environment=dict(python=platform.python_version(),torch=torch.__version__,platform=platform.platform()), runs=[])
    majority = torch.bincount(data['train'][1], minlength=65).argmax()
    report['majority_test_accuracy'] = float((data['test'][1]==majority).float().mean())
    for seed in args.seeds:
        for name, cls in [('quixer',Quixer),('transformer',Transformer)]:
            torch.manual_seed(seed)
            report['runs'].append(train(cls(65,args.context),data,args,seed,name,args.output))
            # Process-wide high-water RSS, not an isolated per-model measurement.
            report['process_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if platform.system()=='Darwin' else 1024)
            (args.output/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps([{k:v for k,v in run.items() if k!='history'} for run in report['runs']],indent=2))


if __name__ == '__main__':
    main()
