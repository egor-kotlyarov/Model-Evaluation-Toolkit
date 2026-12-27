import torch
import optparse
from pathlib import Path
import matplotlib.pyplot as plt
from metrics import model_info, benchmark_inference
from trainer import get_loss, train
from experiment import load_experiment

def main(path):
    config, models, X, Y = load_experiment(path)
    loss = get_loss(config)

    history = {}
    inference_results = {}

    inference_config = config.get('inference', {})
    batch_size = inference_config.get('batch_size', 1)

    if batch_size > len(X):
        print(f"warning: Inference batch size ({len(X)}) exceeds dataset size ({batch_size}). Using {batch_size} samples instead.")
        batch_size = len(X)

    print(f"{'Model':<12} {'Parameters':>12} {'Trainable':>12} {'Memory (MiB)':>15} {'Training (s)':>15}")
    print("-" * 70)

    for name, model in models.items():
        h, training_time = train(model, X, Y, config)
        history[name] = h

        results = benchmark_inference(model, X[:batch_size], config)
        inference_results[name] = results

        info = model_info(model)

        print(
            f"{name:<12} "
            f"{info['parameters']:>12,} "
            f"{info['trainable_parameters']:>12,} "
            f"{info['parameter_memory'] / 1024**2:>15.6f} "
            f"{training_time:>15.6f}"
        )
    print(f"\nInference benchmark (batch size: {batch_size})\n")
    print(
        f"{'Model':<14}"
        f"{'Mean (μs)':>14}"
        f"{'Median (μs)':>14}"
        f"{'P95 (μs)':>14}"
        f"{'Samples/s':>16}"
    )
    print("-" * 72)

    for name, result in inference_results.items():
        print(
            f"{name:<14}"
            f"{result['mean_latency'] * 1e6:>14.2f}"
            f"{result['median_latency'] * 1e6:>14.2f}"
            f"{result['p95_latency'] * 1e6:>14.2f}"
            f"{result['throughput']:>16,.0f}"
        )

    x = torch.arange(1, config['training']['epochs'] + 1)

    fig, (ax_loss, ax_time, ax_loss_time) = plt.subplots(3, 1, figsize=(8, 9))
    for key, h in history.items():
        cumulative_time = torch.tensor(h['epoch_time'], dtype=torch.float64).cumsum(dim=0)
        
        ax_loss.plot(x, h['loss'], label=f"Model {key}")
        ax_time.plot(x, h['epoch_time'], label=f"Model {key}")
        ax_loss_time.plot(cumulative_time, h['loss'], label=f"Model {key}")

    ax_loss.set_title(config['experiment']['name'])
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel(loss.__class__.__name__)
    ax_loss.grid(alpha=0.3)
    ax_loss.legend()

    ax_loss_time.set_xlabel("Cumulative time, s")
    ax_loss_time.set_ylabel(loss.__class__.__name__)
    ax_loss_time.grid(alpha=0.3)
    ax_loss_time.legend()

    log_scale = config.get('output', {}).get('log_scale', False)
    if log_scale:
        ax_loss.set_yscale("log")
        ax_loss_time.set_yscale("log")

    ax_time.set_xlabel("Epoch")
    ax_time.set_ylabel("Epoch time, s")
    ax_time.set_yscale("log")
    ax_time.grid(alpha=0.3)
    ax_time.legend()

    fig.tight_layout()

    directory = config.get('output', {}).get('directory', 'results')
    Path(directory).mkdir(parents=True, exist_ok=True)
    plt.savefig(f'{directory}/convergence.png', dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == '__main__':
    parser = optparse.OptionParser()
    parser.add_option('-p', '--path')
    args = parser.parse_args()
    if args[0].path is None:
        parser.error("Path is required")
    else:
        main(args[0].path)