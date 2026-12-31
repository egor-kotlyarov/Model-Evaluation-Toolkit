import csv

def save_history(history, directory):
    with open(f"{directory}/history.csv", "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow(['model', 'epoch', 'train_loss', 'validation_loss', 'train_time', 'validation_time'])
        for name in history:
            loss_info = history[name]['loss']
            time_info = history[name]['time']
            for i in range(len(history[name]['loss']['train'])):
                writer.writerow([name, i+1, loss_info['train'][i], loss_info['validate'][i], time_info['train'][i], time_info['validate'][i]])


def save_metrics(history, models_info, inference_results, directory):
    with open(f"{directory}/metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow([
            'model', 'parameters', 'trainable_parameters',
            'parameter_memory', 'training_time', 'best_epoch',
            'train_loss', 'validation_loss', 'test_loss',
            'mean_latency', 'median_latency', 'p95_latency',
            'throughput'
        ])

        for name, h in history.items():
            loss_info = h['loss']
            time_info = h['time']
            info = models_info[name]
            inference = inference_results[name]
            epoch = loss_info['best_epoch']

            writer.writerow([
                name,
                info['parameters'],
                info['trainable_parameters'],
                info['parameter_memory'],
                sum(time_info['train']),
                epoch,
                loss_info['train'][epoch - 1],
                loss_info['best_loss'],
                loss_info['test'],
                inference['mean_latency'],
                inference['median_latency'],
                inference['p95_latency'],
                inference['throughput']
            ])