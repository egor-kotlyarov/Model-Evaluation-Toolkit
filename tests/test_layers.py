import pytest
from src.layers import validate_layers


def test_valid_linear():
    data = {
        'layers': [
            {'type': 'linear', 'out': 128, 'bias': True}
        ]
    }
    validate_layers(data)

def test_linear_without_bias():
    data = {
        'layers': [
            {'type': 'linear', 'out': 128, 'bias': False}
        ]
    }
    validate_layers(data)

def test_invalid_bias():
    data = {
        'layers': [
            {'type': 'linear', 'out': 128, 'bias': 1}
        ]
    }

def test_missing_out():
    data = {
        'layers': [
            {'type': 'linear', 'bias': True}
        ]
    }
    with pytest.raises(SystemExit):
        validate_layers(data)

def test_negative_out():
    data = {
        'layers': [
            {'type': 'linear', 'out': -1, 'bias': True}
        ]
    }
    with pytest.raises(SystemExit):
        validate_layers(data)