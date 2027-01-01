def test_flatten_preserves_batch_and_linear_tracks_width():
    import torch
    from torch import nn
    from builder import build_model

    data = {'input': {'shape': [1, 3, 4]}, 'layers': [
        {'type': 'flatten'}, {'type': 'linear', 'out': 5, 'bias': False},
        {'type': 'relu'}, {'type': 'linear', 'out': 2},
    ]}
    model = build_model(data)
    assert model[1].in_features == 12
    assert model[1].bias is None
    assert isinstance(model[2], nn.ReLU)
    assert model[3].in_features == 5
    assert model[3].bias is not None
    assert model(torch.zeros(7, 1, 3, 4)).shape == (7, 2)


def test_linear_changes_only_last_axis_without_mutating_config():
    import torch
    from builder import build_model

    data = {'input': {'shape': [3, 4]}, 'layers': [{'type': 'linear', 'out': 2}]}
    model = build_model(data)
    assert model(torch.ones(5, 3, 4)).shape == (5, 3, 2)
    assert data['input']['shape'] == [3, 4]
