"""Compare RY–CRX Quixer and Transformer on the same WikiText-2 windows."""

import argparse
import json
from pathlib import Path
import sys

from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'wikitext2_20_epochs_fast'))
from run import FusedWordQuixer, check_equivalence, numba, torch

from models import Transformer
from train_words import evaluate
from word_data import prepare_words


def write_report(output, report):
    temporary = output / 'metrics.tmp'
    temporary.write_text(json.dumps(report, indent=2), encoding='utf-8')
    temporary.replace(output / 'metrics.json')


def write_checkpoint(output, name, checkpoint):
    temporary = output / f'{name}.tmp'
    torch.save(checkpoint, temporary)
    temporary.replace(output / f'{name}.pt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=0.006)
    parser.add_argument('--context', type=int, default=3, help='Number of consecutive input words.')
    parser.add_argument('--qubits', type=int, default=8, help='Number of Quixer data qubits.')
    parser.add_argument('--output', type=Path, default=Path('results/wikitext2_32_angles'))
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0 or args.context < 1:
        parser.error('Epochs, learning rate, and context length must be positive.')
    if args.qubits < 2:
        parser.error('The controlled-rotation ring requires at least two qubits.')
    if (args.output / 'metrics.json').exists():
        parser.error('Use a fresh output directory.')

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    numba.set_num_threads(4)
    check_equivalence(final_ry=False, context=args.context, qubits=args.qubits)

    context, seed, batch, vocabulary_size = args.context, 42, 32, 8192
    qubits, embedding_width = args.qubits, 32
    angle_count = 4 * qubits
    counts = (10000, 2000, 5000)
    data, _ = prepare_words('data/wikitext2', args.output, counts, context=context)
    report = {
        'status': 'running',
        'config': {
            'epochs': args.epochs, 'lr': args.lr, 'weight_decay': 0.01,
            'context': context, 'seed': seed, 'batch': batch, 'vocab': vocabulary_size,
            'train': counts[0], 'validation': counts[1], 'test': counts[2],
            'qubits': qubits, 'projection_shape': [angle_count, embedding_width], 'angle_count': angle_count,
            'final_ry': False, 'polynomial_degree': 4,
        },
        'runs': [],
    }
    jobs = []
    for variant in ('transformer', 'ry_crx'):
        torch.manual_seed(seed)
        model = (
            Transformer(vocabulary_size, context, embedding_width) if variant == 'transformer'
            else FusedWordQuixer(variant, seed, context=context, qubits=qubits, final_ry=False)
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        row = {
            'variant': variant, 'seed': seed,
            'parameters': sum(p.numel() for p in model.parameters()),
            'best_epoch': None, 'history': [],
        }
        jobs.append((model, optimizer, torch.Generator().manual_seed(seed), row))
        report['runs'].append(row)
    write_report(args.output, report)

    x, y = data['train']
    try:
        for epoch in range(1, args.epochs + 1):
            for model, optimizer, generator, row in jobs:
                model.train()
                total_loss = 0.0
                for indices in torch.randperm(len(y), generator=generator).split(batch):
                    optimizer.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(x[indices]), y[indices])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                    optimizer.step()
                    total_loss += float(loss.detach()) * len(indices)

                validation = evaluate(model, data['validation'], batch)
                row['history'].append({
                    'epoch': epoch, 'training_ce': total_loss / len(y), 'validation': validation,
                })
                best_epoch = row['best_epoch']
                if best_epoch is None or validation['cross_entropy'] < row['history'][best_epoch - 1]['validation']['cross_entropy']:
                    variant = row['variant']
                    checkpoint = {
                        'state_dict': model.state_dict(), 'variant': variant,
                        'seed': seed, 'context': context, 'vocab': vocabulary_size,
                        'epoch': epoch,
                    }
                    if variant == 'ry_crx':
                        checkpoint.update(
                            qubits=qubits, embedding=embedding_width, final_ry=False, angle_count=angle_count,
                            polynomial_degree=4,
                        )
                    write_checkpoint(args.output, f'{variant}_{seed}', checkpoint)
                    row['best_epoch'] = epoch
                write_report(args.output, report)
                print(row['variant'], epoch, validation, flush=True)

        for model, _, _, row in jobs:
            checkpoint = torch.load(args.output / f'{row["variant"]}_{seed}.pt', weights_only=True)
            model.load_state_dict(checkpoint['state_dict'])
            row['test'] = evaluate(model, data['test'], batch)
        report['status'] = 'complete'
    except KeyboardInterrupt:
        report['status'] = 'stopped'
        raise
    except Exception:
        report['status'] = 'failed'
        raise
    finally:
        write_report(args.output, report)


if __name__ == '__main__':
    main()
