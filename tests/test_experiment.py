import csv
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'model.toml').write_text("""
[model]
name = "Tiny"
version = "1"
[input]
shape = [1]
[[layers]]
type = "linear"
out = 1
""")
    (tmp_path / 'data.toml').write_text("""
[dataset]
name = "Toy"
task = "regression"
[data]
X_train = [[1], [2]]
Y_train = [[2], [4]]
X_validate = [[3]]
Y_validate = [[6]]
X_test = [[4]]
Y_test = [[8]]
""")
    path = tmp_path / 'run.toml'
    path.write_text("""
[experiment]
name = "Toy"
models = ["model.toml"]
dataset = "data.toml"
[training]
epochs = 2
learning_rate = 0.01
[inference]
warmup = 1
iterations = 3
batch_size = 4
[reproducibility]
seed = 42
[output]
plots = false
directory = "out"
""")
    return path


def test_repeated_load_reproduces_weights_and_preserves_splits(experiment):
    import torch
    from experiment import load_experiment

    _, models, data = load_experiment(experiment)
    _, again, _ = load_experiment(experiment)
    assert torch.equal(models['Tiny'][0].weight, again['Tiny'][0].weight)
    for split, expected in [('train', [1, 2]), ('validate', [3]), ('test', [4])]:
        x, y = data[split]
        assert x.dtype == y.dtype == torch.float32
        assert x.tolist() == [[v] for v in expected]
        assert torch.equal(y, 2 * x)


@pytest.mark.parametrize('old, new, error', [
    ('epochs = 2', 'epochs = 0', 'Number of epochs'),
    ('0.01', '0.0', 'Learning rate'),
    ('warmup = 1', 'warmup = -1', 'Warmup iterations'),
    ('iterations = 3', 'iterations = 0', 'Benchmark iterations'),
    ('batch_size = 4', 'batch_size = 0', 'Inference batch size'),
    ('["model.toml"]', '["model.toml", "model.toml"]', 'Duplicate model name'),
])
def test_invalid_experiment(experiment, old, new, error):
    from experiment import load_experiment

    experiment.write_text(experiment.read_text().replace(old, new))
    with pytest.raises(SystemExit, match=error):
        load_experiment(experiment)


@pytest.mark.parametrize('split', ['train', 'validate', 'test'])
def test_empty_split(experiment, split):
    from experiment import load_dataset

    path = experiment.parent / 'data.toml'
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        if line.startswith(f'X_{split} '):
            lines[i] = f'X_{split} = []'
    path.write_text('\n'.join(lines))
    with pytest.raises(SystemExit, match=f'{split.capitalize()} dataset cannot be empty'):
        load_dataset(path)


def test_mismatched_labels(experiment):
    from experiment import load_dataset

    path = experiment.parent / 'data.toml'
    path.write_text(path.read_text().replace('[[6]]', '[[6], [7]]'))
    with pytest.raises(SystemExit, match='same number of samples'):
        load_dataset(path)


def test_cli_without_plots(experiment):
    main = Path(__file__).resolve().parents[1] / 'src' / 'main.py'
    result = subprocess.run(
        [sys.executable, str(main), '-p', str(experiment)],
        env={**os.environ, 'MPLBACKEND': 'Agg', 'MPLCONFIGDIR': str(experiment.parent)},
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stderr
    assert 'batch size: 1' in result.stdout.lower()
    out = experiment.parent / 'out'
    assert (out / 'experiment.toml').read_bytes() == experiment.read_bytes()
    assert 'Tiny' in (out / 'report.md').read_text(encoding='utf-8')
    assert not (out / 'convergence.png').exists()
    for filename, count in [('metrics.csv', 1), ('history.csv', 2)]:
        with (out / filename).open(newline='') as f:
            assert [row['model'] for row in csv.DictReader(f)] == ['Tiny'] * count


@pytest.mark.parametrize('task', ['regression', 'binary_classification'])
def test_dataset_metadata(experiment, task):
    from experiment import load_dataset

    path = experiment.parent / 'data.toml'
    path.write_text(path.read_text().replace('regression', task))
    dataset = load_dataset(path)
    assert dataset['name'] == 'Toy'
    assert dataset['task'] == task


def test_unknown_dataset_task(experiment):
    from experiment import load_dataset

    path = experiment.parent / 'data.toml'
    path.write_text(path.read_text().replace('regression', 'unknown'))
    with pytest.raises(SystemExit, match="Unknown dataset task 'unknown'"):
        load_dataset(path)
