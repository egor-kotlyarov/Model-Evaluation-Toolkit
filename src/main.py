import torch
import optparse
from pathlib import Path
import matplotlib.pyplot as plt
from trainer import get_loss, train
from experiment import load_experiment

def main(path):
    config, models, X, Y = load_experiment(path)
    loss = get_loss(config)
    history = {}


    for name, model in models.items():
        history[name] = train(model, X, Y, config)

    x = torch.arange(config['training']['epochs'])

    plt.title(config['experiment']['name'])
    plt.xlabel("Epoch")
    plt.ylabel(f"{loss.__class__.__name__}")
    plt.grid(alpha=0.3)
    for key, h in history.items():
        plt.plot(x, history[key], label=f"Model {key}")
    plt.legend()
    log_scale = config.get('output', {}).get('log_scale', False)
    if log_scale:
        plt.yscale("log")

    directory = f"{config.get('output', {}).get('directory', 'results')}"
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