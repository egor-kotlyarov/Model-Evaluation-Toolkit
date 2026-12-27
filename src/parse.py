import sys
import tomllib

def parse(path):
    try:
        with open(path, 'rb') as f:
            data = tomllib.load(f)
    except FileNotFoundError:
        sys.exit(f"error: File not found: {path}")
    except tomllib.TOMLDecodeError as e:
        sys.exit(f"error: {e}")

    return data

def validate(data, schema, path=""):
    for key in data:
        current_path = f"{path}.{key}" if path else key

        if key.startswith("@") or (key not in schema and "@" + key not in schema):
            sys.exit(f"error: Unknown field '{current_path}'")

    for key, value in schema.items():
        optional = key.startswith("@")
        if optional:
            key = key[1:]
        current_path = f"{path}.{key}" if path else key
        if key not in data:
            if optional:
                continue
            sys.exit(f"error: Missing required field '{current_path}'")
        if type(value) is dict:
            if type(data[key]) is not dict:
                sys.exit(f"error: Section '{current_path}' must be a dictionary")
            validate(data[key], value, current_path)
        elif type(data[key]) is not value:
            sys.exit(f"error: Field '{current_path}' must be of type {value.__name__}")
        


def resolve(data):
    j = 0
    dimensions = data.get('dimensions', {})
    for layer in data['layers']:
        j += 1
        for key, value in layer.items():
            if type(value) is str and value.startswith(("$", "&")):
                if value[1:] not in dimensions:
                    sys.exit(f"error: Unknown dimension '{value}' in layer ({j})")
                if key == 'type':
                    sys.exit(f"error: Layer type cannot reference a dimension")
                layer[key] = dimensions[value[1:]]

    return data
    
def display(data):
    print(f"{data['model']['name']} v{data['model']['version']}")

    dimensions = data.get('dimensions', {})
    if dimensions:
        print("\nDimensions")
        for key, value in dimensions.items():
            print(f"\t{key}\t{value}".expandtabs(4))

    layers = data['layers']
    cnt_layers = len(layers)
    print(f"\nLayers ({cnt_layers})")
    for i in range(cnt_layers):
        print(f"\t{i+1}. {layers[i]['type']}")
        for key, value in layers[i].items():
            if key != 'type':
                print(f"\t\t{key}\t{value}".expandtabs(6))
