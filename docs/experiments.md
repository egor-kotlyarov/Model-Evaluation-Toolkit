[MET](../README.md) / Experiments

# Experiments

An experiment lists the models to compare, one shared dataset and the settings for training and evaluation. Run the CLI from the repository root. MET resolves relative paths against the **working directory**, including paths inside TOML files.

## A small end-to-end run

Save the [example model](models.md) and [example dataset](datasets.md) at the paths shown in those guides. Save this file as `experiments/sign.toml`.

```toml
[experiment]
name = "Sign"
models = ["models/spirals-linear.toml", "models/spirals-32.toml"]
dataset = "datasets/sign.toml"

[training]
epochs = 50
learning_rate = 0.01
batch_size = 4
optimizer = "adam"
loss = "bce"

[reproducibility]
seed = 42

[inference]
batch_size = 2
warmup = 10
iterations = 100

[output]
directory = "results/sign"
plots = false
log_scale = false
```

```sh
uv run src/main.py --path experiments/sign.toml
```

`-p` and `--path` accept the same experiment path. Open `results/sign/report.md` to compare the two models. For an example that requires no new files, run `uv run src/main.py -p experiments/spirals.toml`.

## Required settings

| Key | Type | Meaning |
|:---|:---|:---|
| `experiment.name` | String | Report and figure title |
| `experiment.models` | Array | List one or more paths to model TOML files with unique model names |
| `experiment.dataset` | String | Path to the dataset TOML file |
| `training.epochs` | Integer | Number of full training passes, at least 1 |
| `training.learning_rate` | Float | Positive optimizer step size. Write `1.0` for a learning rate of one |

## Optional settings

| Key | Default | Meaning |
|:---|:---|:---|
| `training.batch_size` | `128` | Samples per training batch, at least 1 |
| `training.optimizer` | `"sgd"` | `sgd`, `adam` or `adamw` |
| `training.loss` | `"mse"` | `mse`, `mae` or `bce` |
| `reproducibility.seed` | Unset | Integer passed to `torch.manual_seed` before model creation |
| `inference.batch_size` | `1` | Batch size for validation, test and inference, at least 1 |
| `inference.warmup` | `10` | Untimed inference calls, zero or more |
| `inference.iterations` | `100` | Timed inference calls, at least 1 |
| `output.directory` | `"results"` | Destination for CLI reports and plots |
| `output.plots` | `true` | Save the figure and open a plot window |
| `output.log_scale` | `false` | Use logarithmic loss axes. Epoch time always uses a logarithmic axis |

Optimizer and loss names are case-insensitive. MET passes the learning rate to the optimizer and uses PyTorch defaults for its other options. The inference warmup setting affects only the benchmark. Training has its own warmup pass.

The schema also accepts `[metrics]` with boolean keys `accuracy`, `mse`, `mae`, `training_time` and `parameters`, plus a float `target_loss`. The current CLI ignores these switches. The reported loss comes from `training.loss`.

## Repeating a run

Keep the seed, model order, software versions and data fixed when comparing repeated runs. MET seeds PyTorch once per experiment. Changing the model order can change initial weights and batch order. Timing varies even when losses match.

Set a different `output.directory` for each run you want to keep. Without this setting the loader also creates `results/<experiment name>/`, while the CLI writes files directly into `results/`. Disabling plots leaves any previous PNG in place.

## Common errors

| Message or symptom | What to check |
|:---|:---|
| `File not found` | Run from the repository root and check all paths in `[experiment]`. |
| `Unknown field` | Check spelling and the most recent TOML section header. Use plain keys such as `seed` without an `@` prefix. |
| `Duplicate model name` | Give each file a distinct `model.name`. |
| `Unknown dimension` | Define the referenced name in the model's `[dimensions]` table. |
| Matrix multiplication or target size error | Compare the input and target shapes with the first and last layers of each model. |

[Next: reading the results](metrics.md)
