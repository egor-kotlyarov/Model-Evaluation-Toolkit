import sys
import time
import copy
import torch
import torch.nn as nn
from metrics import METRICS
from torch.utils.data import TensorDataset, DataLoader

OPTIMIZERS = {
    'sgd': torch.optim.SGD,
    'adam': torch.optim.Adam,
    'adamw': torch.optim.AdamW
}

LOSSES = {
    'mse': nn.MSELoss,
    'mae': nn.L1Loss,
    'bce': nn.BCEWithLogitsLoss
}

def get_optimizer(model, config):
    name = config['training'].get('optimizer', 'sgd').lower()
    lr = config['training']['learning_rate']
    if name not in OPTIMIZERS:
        sys.exit(f"error: Unknown optimizer '{config['training']['optimizer']}'")
    optim = OPTIMIZERS[name](model.parameters(), lr=lr)
    return optim

def get_loss(config):
    name = config['training'].get('loss', 'mse').lower()
    if name not in LOSSES:
        sys.exit(f"error: Unknown loss '{config['training']['loss']}'")
    loss = LOSSES[name]()
    return loss

def train(model, dataset, config):
    model.train()

    initialization_start = time.perf_counter()

    X_train, Y_train = dataset['train']
    X_validate, Y_validate = dataset['validate']
    X_test, Y_test = dataset['test']

    train_batch_size = config['training'].get('batch_size', 128)
    inference_batch_size = config.get('inference', {}).get('batch_size', 1)

    train_dataset = TensorDataset(X_train, Y_train)
    validate_dataset = TensorDataset(X_validate, Y_validate)
    test_dataset = TensorDataset(X_test, Y_test)

    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True)
    validate_loader = DataLoader(validate_dataset, batch_size=inference_batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=inference_batch_size, shuffle=False)

    optimizer = get_optimizer(model, config)
    loss_func = get_loss(config)

    epochs = config['training']['epochs']

    initialization_elapsed = time.perf_counter() - initialization_start

    warmup_start = time.perf_counter()
    warmup(model, train_loader, loss_func)
    warmup_elapsed = time.perf_counter() - warmup_start

    history_loss = {'train': [], 'validate': [], 'test': None, 'best_epoch': None, 'best_loss': None}
    history_time = {'initialization': initialization_elapsed, 'warmup': warmup_elapsed, 'train': [], 'validate': [], 'test': 0}

    best_loss = float('inf')
    best_epoch = 0
    best_weights = None

    for epoch in range(epochs):
        model.train()
        start = time.perf_counter()

        epoch_loss = 0
        samples = 0
        for X_batch, Y_batch in train_loader:
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = loss_func(pred, Y_batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * len(X_batch)
            samples += len(X_batch)

        elapsed = time.perf_counter() - start

        validate_start = time.perf_counter()
        validate_loss = 0
        validate_samples = 0
        model.eval()
        with torch.inference_mode():
            for X_batch, Y_batch in validate_loader:
                pred = model(X_batch)
                loss = loss_func(pred, Y_batch)

                validate_loss += loss.item() * len(X_batch)
                validate_samples += len(X_batch)

        validate_elapsed = time.perf_counter() - validate_start

        validate_loss /= validate_samples
        if validate_loss < best_loss:
            best_loss = validate_loss
            best_epoch = epoch + 1
            best_weights = copy.deepcopy(model.state_dict())

        history_loss['best_loss'] = best_loss
        history_loss['best_epoch'] = best_epoch
        history_loss['train'].append(epoch_loss / samples)
        history_loss['validate'].append(validate_loss)
        history_time['train'].append(elapsed)
        history_time['validate'].append(validate_elapsed)

    if best_weights is None:
        sys.exit("error: No valid checkpoint found during training")

    model.load_state_dict(best_weights)

    test_start = time.perf_counter()
    test_loss = 0
    samples = 0

    metrics = {}

    for key in METRICS:
        if config.get('metrics', {}).get(key, False):
            metrics[key] = 0

    model.eval()
    with torch.inference_mode():
        for X_batch, Y_batch in test_loader:
            pred = model(X_batch)
            loss = loss_func(pred, Y_batch)

            test_loss += loss.item() * len(X_batch)
            samples += len(X_batch)

            for key in metrics:
                if isinstance(loss_func, nn.BCEWithLogitsLoss):
                    if key == 'accuracy':
                        value = METRICS[key](pred, Y_batch)
                    else:
                        value = METRICS[key](torch.sigmoid(pred), Y_batch)
                elif key == 'accuracy':
                    value = METRICS[key](pred - 0.5, Y_batch)
                else:
                    value = METRICS[key](pred, Y_batch)

                metrics[key] += value.item() * len(X_batch)

    for key in metrics:
        metrics[key] /= samples

    history_loss['metrics'] = metrics
    history_loss['test'] = test_loss / samples

    test_elapsed = time.perf_counter() - test_start
    history_time['test'] = test_elapsed

    return history_loss, history_time

def warmup(model, loader, loss_func):
    model.train()
    for X_batch, Y_batch in loader:
            model.zero_grad()
            pred = model(X_batch)
            loss = loss_func(pred, Y_batch)
            loss.backward()
    model.zero_grad()