<p align="center">
  <img src="met.png" width="250" alt="MET">
</p>

<h1 align="center">Model Evaluation Toolkit</h1>

<p align="center">
  A command-line toolkit for training, evaluating, and comparing machine learning models.
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#noisy-spirals">Example results</a> ·
  <a href="docs/experiments.md">Configuration</a> ·
  <a href="docs/metrics.md">Metrics</a>
</p>

How much does a larger network improve validation loss, and what does that improvement cost at inference time? MET runs several PyTorch models on the same data splits and records both sides of that trade-off.

Define the architectures, dataset and training settings in TOML. MET trains each model, restores the weights with the lowest validation loss, evaluates them on the test split and benchmarks inference. The current implementation supports sequential networks built from `Linear`, `ReLU` and `Flatten` on CPU.

## Quick start

Install Git and [uv](https://docs.astral.sh/uv/). The project uses Python 3.14 and includes a lockfile.

```sh
git clone https://github.com/egor-kotlyarov/Model-Evaluation-Toolkit.git
cd Model-Evaluation-Toolkit
uv sync --locked
uv run src/main.py -p experiments/spirals.toml
```

Run commands from the repository root. MET prints training, evaluation and inference tables, writes the reports and saves `results/spirals/convergence.png`. This example sets `show_plots = false` to keep the plot window closed.

Start with `report.md` for a summary. Use `metrics.csv` to compare models and `history.csv` to inspect individual epochs. MET also saves the experiment TOML and, when enabled, `convergence.png`. **Running the same configuration again overwrites files in the output directory.**

## Noisy Spirals

The [example experiment](experiments/spirals.toml) compares five networks on 1,200 points from two noisy spirals. Each model trains for 300 epochs with Adam, a learning rate of 0.003 and batches of 64. Lower binary cross-entropy is better. The example also reports test accuracy and MSE. To include MAE, change `mae` to `true` in the existing `[metrics]` block.

| Model | Parameters | Best epoch | Validation loss | Test loss | Median latency per batch |
|:---|---:|---:|---:|---:|---:|
| Spiral-Linear | 3 | 249 | 0.6670 | 0.6807 | 1.96 µs |
| Spiral-Small | 33 | 297 | 0.6477 | 0.6420 | 4.67 µs |
| Spiral-Wide | 513 | 299 | 0.3584 | 0.3475 | 8.92 µs |
| Spiral-Deep | 2,241 | 219 | 0.2913 | 0.2676 | 15.60 µs |
| Spiral-Large | 33,537 | 258 | **0.2885** | 0.2606 | 22.50 µs |

In this run, [Spiral-Deep](models/spirals-deep.toml) came within 0.003 validation loss of [Spiral-Large](models/spirals-large.toml) with about one fifteenth as many parameters. Its median forward pass was 6.9 µs faster per batch of 32. These timings depend on the machine and its workload.

![Training and validation loss, training time per epoch and validation loss over cumulative training time for five networks](results/spirals/convergence.png)

## Run your own comparison

For a first experiment, follow the [three-file walkthrough](docs/experiments.md#your-first-experiment). It includes a complete model, a small dataset and a run configuration you can copy directly.

To compare two widths on the existing Noisy Spirals split instead:

1. Copy [a model](models/spirals-deep.toml) into `models/`. Change its name and try a different hidden width.
2. Copy [the experiment](experiments/spirals.toml) to `experiments/width.toml`. List the original and modified model paths in `experiment.models`.
3. Set `output.directory` to `"results/width"` and run `uv run src/main.py -p experiments/width.toml`.

Use validation loss to choose an architecture. Reserve test loss for reporting the final result.

## Documentation

| Guide | What it covers |
|:---|:---|
| [Models](docs/models.md) | Layer options, input shapes and shared dimensions |
| [Datasets](docs/datasets.md) | Split format, labels and tensor shapes |
| [Experiments](docs/experiments.md) | Complete example, required fields, defaults, test metrics and plots |
| [Metrics](docs/metrics.md) | Checkpoint selection, timing, memory and CSV columns |

## Development

Run the test suite from the repository root.

```sh
uv run python -m pytest -q
```

## Citation

If you use MET in your research, please consider citing it using the metadata in [CITATION.cff](CITATION.cff). Include the version or commit you used so others can reproduce your experiment.

## License

MET is licensed under the [MIT License](LICENSE).

Copyright © 2026–2027 Egor Kotlyarov
