MODEL_SCHEMA = {
    'model': {
        'name': str,
        'version': str
    },
    'input': {
        'shape': list
    },
    '@dimensions': dict,
    'layers': list
}

EXPERIMENT_SCHEMA = {
    'experiment': {
        'name': str,
        'models': list,
        'dataset': str
    },
    'training': {
        'epochs': int,
        'learning_rate': float,
        '@batch_size': int,
        '@optimizer': str,
        '@loss': str
    },
    '@inference': {
        '@batch_size': int,
        '@warmup': int,
        '@iterations': int
    },
    '@reproducibility': {
        '@seed': int
    },
    '@metrics': {
        '@accuracy': bool,
        '@mse': bool,
        '@mae': bool,
        '@training_time': bool,
        '@parameters': bool,
        '@target_loss': float
    },
    '@output': {
        '@directory': str,
        '@plots': bool,
        '@log_scale': bool
    }
}

DATASET_SCHEMA = {
    'dataset': {
        'name': str,
        'task': str
    },
    'data': {
        'X_train': list,
        'Y_train': list,
        'X_validate': list,
        'Y_validate': list,
        'X_test': list,
        'Y_test': list
    }
}