import pytest


@pytest.mark.parametrize('name, expected', [
    ('mse', 'MSELoss'), ('MAE', 'L1Loss'), ('bce', 'BCEWithLogitsLoss'),
])
def test_get_loss(name, expected):
    from torch import nn
    from trainer import get_loss

    assert isinstance(get_loss({'training': {'loss': name}}), getattr(nn, expected))


@pytest.mark.parametrize('name, expected', [
    ('sgd', 'SGD'), ('Adam', 'Adam'), ('adamw', 'AdamW'),
])
def test_get_optimizer(name, expected):
    import torch
    from torch import nn
    from trainer import get_optimizer

    config = {'training': {'optimizer': name, 'learning_rate': 0.012}}
    opt = get_optimizer(nn.Linear(1, 1), config)
    assert isinstance(opt, getattr(torch.optim, expected))
    assert opt.param_groups[0]['lr'] == 0.012


def test_warmup_does_not_update_weights_or_leave_gradients():
    import torch
    from torch import nn
    from trainer import warmup

    model = nn.Linear(1, 1)
    before = [p.detach().clone() for p in model.parameters()]
    warmup(model, [(torch.ones(2, 1), torch.zeros(2, 1))], nn.MSELoss())
    for param, original in zip(model.parameters(), before):
        assert torch.equal(param, original)
        assert param.grad is None or torch.count_nonzero(param.grad) == 0


def test_test_split_uses_best_validation_weights():
    import torch
    from torch import nn
    from trainer import train

    model = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(model.weight)
    x = torch.ones(1, 1)
    dataset = {'train': (x, x), 'validate': (x, x * 0.75), 'test': (x, x * 0)}
    config = {'training': {'epochs': 3, 'learning_rate': 0.25}}

    # SGD visits weights 0.5, 0.75 and 0.875. Validation prefers epoch 2.
    losses, times = train(model, dataset, config)
    assert losses['train'] == pytest.approx([1, 0.25, 0.0625])
    assert losses['validate'] == pytest.approx([0.0625, 0, 0.015625])
    assert losses['best_epoch'] == 2
    assert losses['best_loss'] == 0
    assert model.weight.item() == pytest.approx(0.75)
    assert losses['test'] == pytest.approx(0.75 ** 2)
    for split in ('train', 'validate'):
        assert len(times[split]) == 3
        assert all(t >= 0 for t in times[split])


def test_short_last_batch_is_weighted_by_sample_count():
    import torch
    from torch import nn
    from trainer import train

    model = nn.Linear(1, 1, bias=False)
    split = (torch.zeros(3, 1), torch.tensor([[0.], [0.], [3.]]))
    dataset = {name: split for name in ('train', 'validate', 'test')}
    config = {'training': {'epochs': 1, 'learning_rate': 0.1, 'batch_size': 2},
              'inference': {'batch_size': 2}}
    losses, _ = train(model, dataset, config)
    assert losses['train'] == [3.0]
    assert losses['validate'] == [3.0]
    assert losses['test'] == 3.0
