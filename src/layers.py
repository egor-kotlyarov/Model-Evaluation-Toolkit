import sys

PARAMS = {
    'linear': {'type': str, 'out': int, '@bias': bool},
    'flatten': {'type': str},
    'relu': {'type': str}
}

def validate_layers(data):
    i = 0
    for layer in data['layers']:
        i += 1
        layer_type = layer['type'].lower()

        if layer_type not in PARAMS:
            sys.exit(f"error: Unknown layer type '{layer_type}' in layer {i}")

        for key in layer:
            if key not in PARAMS[layer_type] and "@" + key not in PARAMS[layer_type]:
                sys.exit(f"error: Unknown parameter '{key}' in layer {i} ({layer_type})")

        for param, t in PARAMS[layer_type].items():
            if not param.startswith("@") and param not in layer:
                sys.exit(f"error: Missing required parameter '{param}' in layer {i} ({layer_type})")
            if param.startswith("@"):
                param = param[1:]
                if param not in layer:
                    continue
            if type(layer[param]) is not t:
                sys.exit(f"error: Parameter '{param}' must be of type {t.__name__} in layer {i} ({layer_type})")
            if layer_type == 'linear' and param == 'out' and layer[param] <= 0:
                sys.exit(f"error: Parameter '{param}' must be greater than zero in layer {i} ({layer_type})")
            