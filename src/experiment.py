import sys
import torch
from parse import parse, validate, resolve
from schemas import MODEL_SCHEMA, DATASET_SCHEMA, EXPERIMENT_SCHEMA
from layers import validate_layers
from builder import build_model

def load_model(path):
    data = parse(path)
    validate(data, MODEL_SCHEMA)
    resolve(data)
    validate_layers(data)
    model = build_model(data)
    return data['model']['name'], model

def load_dataset(path):
    data = parse(path)
    validate(data, DATASET_SCHEMA)
    X = torch.tensor(data['data']['X'], dtype=torch.float32)
    Y = torch.tensor(data['data']['Y'], dtype=torch.float32)
    if len(X) == 0 or len(Y) == 0:
        sys.exit("error: Dataset cannot be empty")
    if len(X) != len(Y):
        sys.exit("error: X and Y must have the same number of samples")
    return X, Y

def load_experiment(path):
    data = parse(path)
    validate(data, EXPERIMENT_SCHEMA)
    seed = data.get('reproducibility', {}).get('seed')
    if seed is not None:
        torch.manual_seed(seed)
    
    models = {}

    for i in data['experiment']['models']:
        model_name, model = load_model(i)
        if model_name in models:
            sys.exit(f"error: Duplicate model name '{model_name}'")
        models[model_name] = model

    X, Y = load_dataset(data['experiment']['dataset'])

    return data, models, X, Y