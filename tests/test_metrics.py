from types import SimpleNamespace

import pytest


def test_frozen_parameters_still_use_memory():
    import torch
    import metrics

    model = torch.nn.Linear(2, 4).double()
    model.bias.requires_grad_(False)
    assert metrics.model_info(model) == {
        'parameters': 12, 'trainable_parameters': 8, 'parameter_memory': 96,
    }


@pytest.mark.parametrize('training', [True, False])
def test_benchmark_excludes_warmup_and_restores_mode(monkeypatch, training):
    import torch
    import metrics

    model = torch.nn.Identity().train(training)
    calls = []

    def record_mode(module, inputs, output):
        calls.append((module.training, torch.is_inference_mode_enabled()))

    model.register_forward_hook(record_mode)
    clock = iter([0, 1, 1, 3, 3, 6])
    monkeypatch.setattr(metrics, 'time', SimpleNamespace(perf_counter=clock.__next__))
    config = {'inference': {'warmup': 2, 'iterations': 3}}
    result = metrics.benchmark_inference(model, torch.ones(4, 1), config)
    assert model.training is training
    assert calls == [(False, True)] * 5
    assert result == pytest.approx({
        'mean_latency': 2, 'median_latency': 2, 'p95_latency': 2.9, 'throughput': 2,
    })


def test_binary_accuracy_includes_zero_as_positive():
    import torch
    from metrics import METRICS

    logits = torch.tensor([[0.0], [-1.0], [0.2], [4.0]])
    targets = torch.tensor([[1.0], [0.0], [0.0], [1.0]])
    assert METRICS['accuracy'](logits, targets).item() == 0.75


def test_accuracy_rejects_broadcasting():
    import torch
    from metrics import accuracy

    with pytest.raises(ValueError, match='same shape'):
        accuracy(torch.ones(3, 1), torch.ones(3))
