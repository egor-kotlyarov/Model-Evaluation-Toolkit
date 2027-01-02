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

    task = data['dataset']['task']
    if task not in ('binary_classification', 'regression'):
        sys.exit(f"error: Unknown dataset task '{task}'. Expected binary_classification or regression")

    X_train = torch.tensor(data['data']['X_train'], dtype=torch.float32)
    Y_train = torch.tensor(data['data']['Y_train'], dtype=torch.float32)
    X_validate = torch.tensor(data['data']['X_validate'], dtype=torch.float32)
    Y_validate = torch.tensor(data['data']['Y_validate'], dtype=torch.float32)
    X_test = torch.tensor(data['data']['X_test'], dtype=torch.float32)
    Y_test = torch.tensor(data['data']['Y_test'], dtype=torch.float32)

    if len(X_train) == 0 or len(Y_train) == 0:
        sys.exit("error: Train dataset cannot be empty")
    if len(X_validate) == 0 or len(Y_validate) == 0:
        sys.exit("error: Validate dataset cannot be empty")
    if len(X_test) == 0 or len(Y_test) == 0:
        sys.exit("error: Test dataset cannot be empty")
    if len(X_train) != len(Y_train) or len(X_validate) != len(Y_validate) or len(X_test) != len(Y_test):
        sys.exit("error: X and Y must have the same number of samples")
    return {
        'name': data['dataset']['name'],
        'task': task,
        'train': (X_train, Y_train),
        'validate': (X_validate, Y_validate),
        'test': (X_test, Y_test)
    }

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

    dataset = load_dataset(data['experiment']['dataset'])

    if data.get('metrics', {}).get('accuracy', False) and dataset['task'] != 'binary_classification':
        sys.exit("error: Accuracy requires binary classification")

    return data, models, dataset