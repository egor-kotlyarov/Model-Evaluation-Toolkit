import pytest

from layers import validate_layers


@pytest.mark.parametrize('options', [{}, {'bias': True}, {'bias': False}])
def test_valid_linear(options):
    validate_layers({'layers': [{'type': 'Linear', 'out': 128, **options}]})


def test_invalid_bias():
    layer = {'type': 'linear', 'out': 128, 'bias': 1}
    with pytest.raises(SystemExit, match="Parameter 'bias' must be of type bool"):
        validate_layers({'layers': [layer]})


@pytest.mark.parametrize('layer, message', [
    ({'type': 'linear'}, "Missing required parameter 'out'"),
    ({'type': 'linear', 'out': -1}, 'greater than zero'),
    ({'type': 'linear', 'out': 0}, 'greater than zero'),
    ({'type': 'linear', 'out': True}, 'type int'),
    ({'type': 'linear', 'out': 1.5}, 'type int'),
    ({'type': 'relu', 'bias': True}, "Unknown parameter 'bias'"),
    ({'type': 'unknown'}, 'Unknown layer type'),
])
def test_invalid_second_layer(layer, message):
    with pytest.raises(SystemExit, match=message + '.*layer 2'):
        validate_layers({'layers': [{'type': 'flatten'}, layer]})
