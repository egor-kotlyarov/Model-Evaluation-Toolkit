import torch
import optparse
from pathlib import Path
import matplotlib.pyplot as plt
from metrics import model_info
from trainer import get_loss, train
from experiment import load_experiment

def main(path):
    config, models, X, Y = load_experiment(path)
    loss = get_loss(config)
    history = {}

    for name, model in models.items():
        h, training_time = train(model, X, Y, config)
        history[name] = h

        info = model_info(model)
        
        print(f"{name} | parameters: {info['parameters']} | trainable parameters: {info['trainable_parameters']} | parameter memory: {info['parameter_memory'] / 1024**2:.6f} MiB | training time: {training_time:.8f} s")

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