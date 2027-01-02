import time
import statistics
import torch
import torch.nn as nn

def accuracy(y_pred, y_true):
    if y_pred.shape != y_true.shape:
        raise ValueError("Predictions and targets must have the same shape")
    return ((y_pred >= 0) == y_true).float().mean()

METRICS = {
    'accuracy': accuracy,
    'mse': nn.MSELoss(),
    'mae': nn.L1Loss()
}


def model_info(model):
    cnt_params = 0
    cnt_train_params = 0
    memory = 0
    
    for param in model.parameters():
        num_elements = param.numel()
        cnt_params += num_elements
        memory += num_elements * param.element_size()
        
        if param.requires_grad:
            cnt_train_params += num_elements
            
    return {
        'parameters': cnt_params,
        'trainable_parameters': cnt_train_params,
        'parameter_memory': memory
    }


def benchmark_inference(model, X, config):
    was_training = model.training
    times = []
    model.eval()

    warmup = config.get('inference', {}).get('warmup', 10)
    iterations = config.get('inference', {}).get('iterations', 100)

    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(X)
        for i in range(iterations):
            start = time.perf_counter()
            Y = model(X)
            times.append(time.perf_counter() - start)

    model.train(was_training)

    mean = statistics.mean(times)
    percentiles = statistics.quantiles(times, n=100, method='inclusive')
    throughput = len(X) * iterations / sum(times)
    
    return {
        'mean_latency': mean,
        'median_latency': percentiles[49],
        'p95_latency': percentiles[94],
        'throughput': throughput
    }