import sys
import time
import torch
import torch.nn as nn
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

def train(model, X, Y, config):
    model.train()

    batch_size = config['training'].get('batch_size', 128)
    dataset = TensorDataset(X, Y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = get_optimizer(model, config)
    loss_func = get_loss(config)

    epochs = config['training']['epochs']

    warmup(model, loader, loss_func)

    start_time = time.perf_counter()
    history = {'loss': [], 'epoch_time': []}
    
    for epoch in range(epochs):
        start = time.perf_counter()

        epoch_loss = 0
        samples = 0

        for X_batch, Y_batch in loader:
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = loss_func(pred, Y_batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * len(X_batch)
            samples += len(X_batch)

        elapsed = time.perf_counter() - start

        history['epoch_time'].append(elapsed)
        history['loss'].append(epoch_loss / samples)

    training_time = time.perf_counter() - start_time
    return history, training_time

def warmup(model, loader, loss_func):
    model.train()
    for X_batch, Y_batch in loader:
            model.zero_grad()
            pred = model(X_batch)
            loss = loss_func(pred, Y_batch)
            loss.backward()
    model.zero_grad()