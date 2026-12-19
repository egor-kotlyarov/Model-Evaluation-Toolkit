import optparse
from schemas import MODEL_SCHEMA
from builder import build_model
from layers import validate_layers
from parse import parse, validate, resolve, display

def main(path):
    data = parse(path)
    validate(data, MODEL_SCHEMA)
    resolve(data)
    validate_layers(data)
    model = build_model(data)
    display(data)

if __name__ == '__main__':
    parser = optparse.OptionParser()
    parser.add_option('-p', '--path')
    args = parser.parse_args()
    if args[0].path is None:
        parser.error("Path is required")
    else:
        main(args[0].path)