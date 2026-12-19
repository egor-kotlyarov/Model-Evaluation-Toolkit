import sys
import tomllib
import optparse


def parse(path):
    try:
        with open(path, 'rb') as f:
            data = tomllib.load(f)
    except FileNotFoundError:
        sys.exit("error: File not found")
    except tomllib.TOMLDecodeError as e:
        sys.exit(f"error: {e}")

    return data

def validate(data):
    if 'model' not in data:
        sys.exit("Missing model section")
    if type(data['model']) is not dict:
        sys.exit("Model type is not dict")

    if 'name' not in data['model']:
        sys.exit("Missing model name")
    if type(data['model']['name']) is not str:
        sys.exit("Name is not string")
    if data['model']['name'].strip() == "":
        sys.exit("Name is empty")

    if 'version' not in data['model']:
        sys.exit("Missing model version")
    if type(data['model']['version']) is not str:
        sys.exit("Version is not string")
    if data['model']['version'].strip() == "":
        sys.exit("Version is empty")

    if 'dimensions' not in data:
        sys.exit("Missing dimensions section")
    if type(data['dimensions']) is not dict:
        sys.exit("Dimensions is not dictionary")
    for key, value in data['dimensions'].items():
        if type(value) is not int or value <= 0:
            sys.exit(f"Invalid dimension: {key}")

    if 'layers' not in data:
        sys.exit("No layers defined")
    if type(data['layers']) is not list:
        sys.exit("Layers is not list")
    if len(data['layers']) == 0:
        sys.exit("No layers defined")
    
    i = 0
    for layer in data['layers']:
        i += 1
        if type(layer) is not dict:
            sys.exit(f"Layer ({i}) is not dictionary")
        if 'type' not in layer:
            sys.exit(f"Missing type in layer {i}")
        if type(layer['type']) is not str:
            sys.exit(f"Type of layer ({i}) is not string")
        if layer['type'].strip() == "":
            sys.exit(f"Layer type ({i}) is empty")

def resolve(data):
    j = 0
    for layer in data['layers']:
        j += 1
        for key, value in layer.items():
            if type(value) is str and value.startswith(("$", "&")):
                if value[1:] not in data['dimensions']:
                    sys.exit(f"error: Unknown dimension '{value}' in layer ({j})")
                if key == 'type':
                    sys.exit(f"error: Type must be string ({j})")
                layer[key] = data['dimensions'][value[1:]]

    return data
    
def display(data):
    print(f"{data['model']['name']} v{data['model']['version']}\n\nDimensions")
    for i in data['dimensions']:
        print(f"\t{i}\t{data['dimensions'][i]}".expandtabs(4))

    layers = data['layers']
    cnt_layers = len(layers)
    print(f"\nLayers ({cnt_layers})")
    for i in range(cnt_layers):
        print(f"\t{i+1}. {layers[i]['type']}")
        for key, value in layers[i].items():
            if key != 'type':
                print(f"\t\t{key}\t{value}".expandtabs(6))


def main(path):
    data = parse(path)
    validate(data)
    resolve(data)
    display(data)

if __name__ == '__main__':
    parser = optparse.OptionParser()
    parser.add_option('-p', '--path')
    args = parser.parse_args()
    if args[0].path is None:
        parser.error("Path is required")
    else:
        main(args[0].path)