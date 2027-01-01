import csv

import pytest

from report import gen_report, save_config, save_history, save_metrics


@pytest.fixture
def history():
    return {'A|B': {
        'loss': {'train': [0.4, 0.1], 'validate': [0.3, 0.6],
                 'best_epoch': 1, 'best_loss': 0.3, 'test': 0.5},
        'time': {'train': [1, 2], 'validate': [0.1, 0.2]},
    }}


def test_history_has_one_row_per_epoch(tmp_path, history):
    save_history(history, tmp_path)
    with (tmp_path / 'history.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert [row['epoch'] for row in rows] == ['1', '2']
    assert rows[1] == {
        'model': 'A|B', 'epoch': '2', 'train_loss': '0.1',
        'validation_loss': '0.6', 'train_time': '2', 'validation_time': '0.2',
    }


@pytest.fixture
def metrics_file(tmp_path, history):
    info = {'parameters': 12, 'trainable_parameters': 8, 'parameter_memory': 48}
    benchmark = {'mean_latency': 0.001, 'median_latency': 0.0009,
                 'p95_latency': 0.002, 'throughput': 1000}
    save_metrics(history, {'A|B': info}, {'A|B': benchmark}, tmp_path)
    return tmp_path / 'metrics.csv'


def test_metrics_use_best_epoch_and_total_training_time(metrics_file):
    with metrics_file.open(newline='') as f:
        row, = csv.DictReader(f)
    assert row['best_epoch'] == '1'
    assert float(row['train_loss']) == 0.4
    assert float(row['validation_loss']) == 0.3
    assert float(row['test_loss']) == 0.5
    assert float(row['training_time']) == 3
    assert int(row['parameter_memory']) == 48


@pytest.mark.parametrize('plots', [True, False])
def test_markdown_report(metrics_file, plots):
    config = {'experiment': {'name': 'Toy'}, 'output': {'plots': plots},
              'training': {'epochs': 2, 'learning_rate': 0.01}}
    gen_report(config, metrics_file.parent)
    text = (metrics_file.parent / 'report.md').read_text(encoding='utf-8')
    assert text.startswith('# Toy\n')
    assert r'A\|B' in text
    assert '1000.00 | 900.00 | 2000.00' in text
    assert ('convergence.png' in text) == plots


def test_save_config_preserves_original_bytes(tmp_path):
    source = tmp_path / 'toy.toml'
    source.write_bytes(b'# comment\r\n[experiment]\r\n')
    save_config(source, tmp_path)
    assert (tmp_path / 'experiment.toml').read_bytes() == source.read_bytes()
