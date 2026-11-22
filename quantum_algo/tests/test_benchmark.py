import json
import pytest
import torch
from midqwest.benchmark import Config, generate, run
from midqwest.data import batch_at, evaluation_starts, load_data


def test_split_boundaries_and_train_only_vocabulary(tmp_path):
    path = tmp_path / "text.txt"
    path.write_text("a" * 80 + "b" * 10 + "c" * 10)
    splits, metadata = load_data(path, 3)
    assert metadata["vocabulary"] == ["<unk>", "a"]
    assert metadata["split_characters"] == {"train": 80, "val": 10, "test": 10}
    assert metadata["unknown_characters"] == {"train": 0, "val": 10, "test": 10}
    data = torch.arange(20)
    starts = evaluation_starts(data, 4, 0)
    assert starts.tolist() == list(range(16))
    x, y = batch_at(data, starts, 4, "cpu")
    assert torch.equal(y, x[:, -1] + 1)
    assert len(evaluation_starts(data, 4, 7).unique()) == 7


def test_end_to_end_checkpoint_metrics_and_generation(tmp_path):
    path = tmp_path / "corpus.txt"
    path.write_text("To be, or not to be.\n" * 30)
    config = Config(data=str(path), out=str(tmp_path / "run"), models=("quixer", "basic"),
                    seeds=(0,), steps=2, batch_size=3, context=3, width=8,
                    qubits=2, eval_windows=7, eval_every=1)
    results = run(config)
    assert len(results) == 2
    assert all(r["test"]["windows"] == 7 for r in results)
    summary = json.loads((tmp_path / "run/summary.json").read_text())
    assert summary["quixer"]["nll"]["sample_std"] is None
    sample = generate(tmp_path / "run/quixer-seed0/best.pt", "To", 4, .8, 0)
    assert sample.startswith("To") and len(sample) >= 6
    assert (tmp_path / "run/benchmark.png").is_file()
    with pytest.raises(FileExistsError):
        run(config)


@pytest.mark.parametrize("kwargs", [{"qubits": 1}, {"steps": 0}, {"eval_windows": -1},
                                    {"width": 7}, {"lr": float("nan")}, {"seeds": (0, 0)}])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs).validate()
