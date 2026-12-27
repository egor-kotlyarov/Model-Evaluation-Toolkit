import os
import sys
import torch
from trainer import OPTIMIZERS, LOSSES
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
    
    models = {}

    seed = data.get('reproducibility', {}).get('seed')
    if seed is not None:
        torch.manual_seed(seed)


    training_info = data['training']
    if training_info['epochs'] < 1:
        sys.exit("error: Number of epochs must be greater than zero")
    if training_info['learning_rate'] <= 0:
        sys.exit("error: Learning rate must be greater than zero")
    batch_size = training_info.get('batch_size', 128)
    if batch_size < 1:
        sys.exit("error: Training batch size must be greater than zero")
    loss_func = training_info.get('loss')
    if loss_func is not None and loss_func.lower() not in LOSSES:
        sys.exit(f"error: Unknown loss function ({loss_func})")
    optimizer = training_info.get('optimizer')
    if optimizer is not None and optimizer.lower() not in OPTIMIZERS:
        sys.exit(f"error: Unknown optimizer ({optimizer})")
    
    
    inference_data = data.get('inference', {})
    batch_size = inference_data.get('batch_size', 1)
    if batch_size < 1:
        sys.exit("error: Inference batch size must be greater than zero")
    warmup = inference_data.get('warmup', 10)
    if warmup < 0:
        sys.exit("error: Warmup iterations cannot be negative")
    iterations = inference_data.get('iterations', 100)
    if iterations < 1:
        sys.exit("error: Benchmark iterations must be greater than zero")
    

    output_info = data.get('output', {})
    save_path = output_info.get('directory', f'results/{data['experiment']['name']}')
    os.makedirs(save_path, exist_ok=True)


    for i in data['experiment']['models']:
        model_name, model = load_model(i)
        if model_name in models:
            sys.exit(f"error: Duplicate model name '{model_name}'")
        models[model_name] = model

    X, Y = load_dataset(data['experiment']['dataset'])

    return data, models, X, Y