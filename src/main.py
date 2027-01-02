from itertools import accumulate
import optparse
from pathlib import Path
from report import save_history, save_metrics, save_config, gen_report
import matplotlib.pyplot as plt
from metrics import model_info, benchmark_inference
from trainer import get_loss, train
from experiment import load_experiment

def main(path):
    config, models, dataset = load_experiment(path)
    loss = get_loss(config)

    history = {}
    models_info = {}
    inference_results = {}

    inference_config = config.get('inference', {})
    batch_size = inference_config.get('batch_size', 1)

    X_validate, _ = dataset['validate']
    if batch_size > len(X_validate):
        print(f"warning: Inference batch size ({batch_size}) exceeds validation size ({len(X_validate)}). Using {len(X_validate)} samples instead.")
        batch_size = len(X_validate)

    width = max(14, max(len(name) for name in models))

    print("\nTraining\n")
    print(
        f"{'Model':<{width}}"
        f"{'Parameters':>14}"
        f"{'Trainable':>14}"
        f"{'Memory (MiB)':>16}"
        f"{'Training (s)':>16}"
    )
    print("-" * (width + 60))

    for name, model in models.items():
        loss_history, time_history = train(model, dataset, config)
        history[name] = {
            'loss': loss_history,
            'time': time_history
        }

        results = benchmark_inference(model, X_validate[:batch_size], config)
        inference_results[name] = results

        info = model_info(model)
        models_info[name] = info

        print(
            f"{name:<{width}}"
            f"{info['parameters']:>14,}"
            f"{info['trainable_parameters']:>14,}"
            f"{info['parameter_memory'] / 1024**2:>16.6f}"
            f"{sum(time_history['train']):>16.6f}"
        )

    metric_names = [key for key in ('accuracy', 'mse', 'mae') if config.get('metrics', {}).get(key, False)]
    print("\nEvaluation\n")
    print(
        f"{'Model':<{width}}"
        f"{'Best Epoch':>14}"
        f"{'Train Loss':>14}"
        f"{'Val Loss':>14}"
        f"{'Test Loss':>14}",
        end=""
    )
    for key in metric_names:
        print(f"{key.upper():>14}", end="")
    print()
    print("-" * (width + 56 + 14 * len(metric_names)))

    for name, h in history.items():
        losses = h['loss']
        epoch = losses['best_epoch']

        print(
            f"{name:<{width}}"
            f"{epoch:>14}"
            f"{losses['train'][epoch - 1]:>14.6f}"
            f"{losses['best_loss']:>14.6f}"
            f"{losses['test']:>14.6f}",
            end=""
        )
        for key in metric_names:
            print(f"{losses['metrics'][key]:>14.6f}", end="")
        print()

    print(f"\nInference benchmark (batch size: {batch_size})\n")
    print(
        f"{'Model':<{width}}"
        f"{'Mean (μs)':>14}"
        f"{'Median (μs)':>14}"
        f"{'P95 (μs)':>14}"
        f"{'Samples/s':>16}"
    )
    print("-" * (width + 58))

    for name, result in inference_results.items():
        print(
            f"{name:<{width}}"
            f"{result['mean_latency'] * 1e6:>14.2f}"
            f"{result['median_latency'] * 1e6:>14.2f}"
            f"{result['p95_latency'] * 1e6:>14.2f}"
            f"{result['throughput']:>16,.0f}"
        )

    directory = Path(config.get('output', {}).get('directory', 'results'))
    directory.mkdir(parents=True, exist_ok=True)

    save_history(history, directory)
    save_metrics(history, models_info, inference_results, directory)
    save_config(path, directory)
    gen_report(config, directory)

    if not config.get('output', {}).get('plots', True):
        return

    epochs = range(1, config['training']['epochs'] + 1)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), layout='constrained')
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.01, hspace=0.01)
    ax_train, ax_validate, ax_time, ax_loss_time = axes.flat
    fig.suptitle(config['experiment']['name'], fontsize=14)

    for name, h in history.items():
        epoch_time = h['time']['train']
        cumulative_time = list(accumulate(epoch_time))

        ax_train.plot(epochs, h['loss']['train'], label=name)
        ax_validate.plot(epochs, h['loss']['validate'], label=name)
        ax_time.plot(epochs, epoch_time, label=name)
        ax_loss_time.plot(cumulative_time, h['loss']['validate'], label=name)

    ax_train.set_title("Training loss", fontsize=12, pad=3)
    ax_validate.set_title("Validation loss", fontsize=12, pad=3)
    ax_time.set_title("Training time per epoch", fontsize=12, pad=3)
    ax_loss_time.set_title("Validation loss over time", fontsize=12, pad=3)

    for ax in (ax_train, ax_validate, ax_loss_time):
        ax.set_ylabel(loss.__class__.__name__, fontsize=10, labelpad=2)
        if config.get('output', {}).get('log_scale', False):
            ax.set_yscale("log")

    for ax in (ax_train, ax_validate, ax_time):
        ax.set_xlabel("Epoch", fontsize=10, labelpad=2)
    ax_loss_time.set_xlabel("Cumulative training time, s", fontsize=10, labelpad=2)
    ax_time.set_ylabel("Epoch time, s", fontsize=10, labelpad=2)
    ax_time.set_yscale("log")

    for ax in axes.flat:
        ax.margins(x=0.015)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=9, pad=2)
        ax.legend(loc='best', fontsize=8, handlelength=1.5, labelspacing=0.2, borderpad=0.35)

    fig.savefig(directory / 'convergence.png', dpi=300)
    if config.get('output', {}).get('show_plots', True):
        plt.show()


if __name__ == '__main__':
    parser = optparse.OptionParser()
    parser.add_option('-p', '--path')
    args = parser.parse_args()
    if args[0].path is None:
        parser.error("Path is required")
    else:
        main(args[0].path)