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

if __name__ == '__main__':
    parser = optparse.OptionParser()
    parser.add_option('-p', '--path')
    args = parser.parse_args()
    if args[0].path is None:
        parser.error("Path is required")
    else:
        parse(args[0].path)