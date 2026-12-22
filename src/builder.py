import sys
import math
import torch.nn as nn

def build_model(data):
    try:
        input_config = data['input']
    except KeyError:
        sys.exit("No input module defined")
    try:
        current_shape = input_config['shape'].copy()
    except KeyError:
        sys.exit("No shape defined")

    layers = []

    for layer in data['layers']:
        if layer['type'].lower() == 'linear':
            layers.append(nn.Linear(current_shape[-1], layer['out'], bias=layer.get('bias', True)))
            current_shape[-1] = layer['out']
        elif layer['type'].lower() == 'relu':
            layers.append(nn.ReLU())
        elif layer['type'].lower() == 'flatten':
            layers.append(nn.Flatten())
            current_shape = [math.prod(current_shape)]
        else:
            sys.exit(f"error: Unknown layer ({layer['type'].lower()})")

    model = nn.Sequential(*layers)
    return model