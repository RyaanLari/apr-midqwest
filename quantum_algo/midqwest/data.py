import hashlib
from pathlib import Path
import urllib.request
import torch

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def download(path):
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(DATA_URL, timeout=60) as response:
        content = response.read()
    if len(content) < 1_000_000 or b"First Citizen:" not in content[:1000]:
        raise ValueError("Download does not look like Tiny Shakespeare")
    temporary = path.with_suffix(".download")
    temporary.write_bytes(content)
    temporary.replace(path)
    return path


def load_data(path, context):
    raw = Path(path).read_bytes()
    text = raw.decode("utf-8")
    train_end, val_end = int(len(text) * 0.8), int(len(text) * 0.9)
    parts = {"train": text[:train_end], "val": text[train_end:val_end], "test": text[val_end:]}
    # Fit vocabulary on training text only. ID 0 is reserved for unseen characters.
    chars = sorted(set(parts["train"]))
    vocabulary = ["<unk>", *chars]
    lookup = {character: i + 1 for i, character in enumerate(chars)}
    tensors = {key: torch.tensor([lookup.get(c, 0) for c in value], dtype=torch.long)
               for key, value in parts.items()}
    if any(len(value) <= context for value in tensors.values()):
        raise ValueError("Every split must contain more characters than the context length")
    metadata = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
                "characters": len(text), "split_characters": {k: len(v) for k, v in parts.items()},
                "split_boundaries": [0, train_end, val_end, len(text)],
                "unknown_characters": {k: int((v == 0).sum()) for k, v in tensors.items()},
                "vocabulary": vocabulary}
    return tensors, metadata


def batch_at(data, starts, context, device):
    positions = starts[:, None] + torch.arange(context)
    return data[positions].to(device), data[starts + context].to(device)


def evaluation_starts(data, context, maximum):
    count = len(data) - context
    if maximum == 0 or maximum >= count:
        return torch.arange(count)
    return torch.linspace(0, count - 1, maximum).long()
