[MET](../README.md) / Experiments

# Experiments

An experiment lists the models to compare, one shared dataset and the settings for training and evaluation. Run the CLI from the repository root. MET resolves relative paths against the **working directory**, including paths inside TOML files.

## Your first experiment

Create three files in the repository. This example predicts whether the first coordinate of a point is positive. It uses eight points so you can check the input format and the resulting files quickly. For a larger comparison, run the [Noisy Spirals example](../README.md#quick-start).

| File | Required sections | Optional sections |
|:---|:---|:---|
| `models/sign.toml` | `[model]`, `[input]`, one or more `[[layers]]` | `[dimensions]` |
| `datasets/sign.toml` | `[dataset]`, `[data]` | None |
| `experiments/sign.toml` | `[experiment]`, `[training]` | `[reproducibility]`, `[inference]`, `[metrics]`, `[output]` |

Each key belongs to the most recent section header. Write `epochs = 50` under `[training]`. In the reference tables below, `training.epochs` means that same field. Use lowercase `true` and `false` without quotes. Lines beginning with `#` are comments.

### 1. Model · `models/sign.toml`

```toml
[model]
name = "Sign-MLP"
version = "1.0.0"

[input]
shape = [2]

[dimensions]  # Optional. Replace "$width" below with 8 to omit this block.
width = 8

[[layers]]
type = "linear"
out = "$width"
bias = true  # Optional, defaults to true.

[[layers]]
type = "relu"

[[layers]]
type = "linear"
out = 1
```

Each point has two coordinates, so `shape = [2]`. The final linear layer produces one logit. The network has 33 parameters including biases. See [models](models.md) for all supported layers.

### 2. Dataset · `datasets/sign.toml`

```toml
[dataset]
name = "Sign"
task = "binary_classification"

[data]
X_train = [[-2, 1], [-1, 0], [1, 0], [2, 1]]
Y_train = [[0], [0], [1], [1]]

X_validate = [[-1, 1], [1, 1]]
Y_validate = [[0], [1]]

X_test = [[-2, 0], [2, 0]]
Y_test = [[0], [1]]
```

Each row in `X_train` has two numbers and each row in `Y_train` has one. The four training rows form one batch with the settings below. See [datasets](datasets.md) for a regression variant.

### 3. Experiment · `experiments/sign.toml`

This file shows every supported experiment key. Only the first five fields across `[experiment]` and `[training]` are required. Keep `loss = "bce"` to train this example with binary cross-entropy.

```toml
[experiment]
name = "Sign"
models = ["models/sign.toml"]
dataset = "datasets/sign.toml"

[training]
epochs = 50
learning_rate = 0.01

# Optional training settings
batch_size = 4
optimizer = "adam"
loss = "bce"

# All sections below are optional.
[reproducibility]
seed = 42

[inference]
batch_size = 2
warmup = 10
iterations = 100

[metrics]
accuracy = true
mse = true
mae = false

[output]
directory = "results/sign"
plots = true
show_plots = false
log_scale = false
```

### 4. Run and check the output

```sh
uv sync --locked
uv run src/main.py -p experiments/sign.toml
```

`--path` is the long form of `-p`. Pass the experiment file to the CLI. MET loads the model and dataset paths from `[experiment]`.

- Open `results/sign/report.md`. Look for `Sign-MLP` with 33 parameters and a best epoch between 1 and 50.
- `metrics.csv` should have one model row with `accuracy` and `mse`. The disabled `mae` column should be absent.
- `history.csv` should contain 50 data rows. `experiment.toml` should match the file you ran.
- `convergence.png` should be saved without opening a plot window.

To compare a second architecture, replace the `models` line inside the existing `[experiment]` section with the following line. The repository includes this [linear baseline](../models/spirals-linear.toml), which also takes two inputs and returns one logit.

```toml
models = ["models/sign.toml", "models/spirals-linear.toml"]
```

Give each model a unique `[model]` name. Set `directory = "results/sign-comparison"` under `[output]` before rerunning to keep the first report.

## Minimal experiment

This shorter file uses the same inputs and all defaults, including SGD and MSE. It illustrates the required fields. The training objective and output location differ from the full example.

```toml
[experiment]
name = "Sign defaults"
models = ["models/sign.toml"]
dataset = "datasets/sign.toml"

[training]
epochs = 50
learning_rate = 0.01
```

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
| `metrics.accuracy` | `false` | Include binary test accuracy. Enabling this for regression stops the run. |
| `metrics.mse` | `false` | Include test mean squared error |
| `metrics.mae` | `false` | Include test mean absolute error |
| `output.plots` | `true` | Generate and save `convergence.png` |
| `output.show_plots` | `true` | Open the plot window after saving if plots are enabled |
| `output.log_scale` | `false` | Use logarithmic loss axes. Epoch time always uses a logarithmic axis |

Optimizer and loss names are case-insensitive. MET passes the learning rate to the optimizer and uses PyTorch defaults for its other options. The inference warmup setting affects only the benchmark. Training has its own warmup pass.

### Choosing metrics and plots

`training.loss` controls optimization and selection of the best epoch. The three `[metrics]` switches add [test scores](metrics.md#optional-test-metrics) to the report. Parameter counts, training time and inference results are always included. Remove the obsolete keys `parameters`, `training_time` and `target_loss` from older `[metrics]` sections. They now cause an unknown-field error.

| `plots` | `show_plots` | Result |
|:---|:---|:---|
| `true` | `true` or omitted | Save the PNG and request a plot window |
| `true` | `false` | Save the PNG only |
| `false` | Either value | Skip both saving and display |

## Repeating a run

Keep the seed, model order, software versions and data fixed when comparing repeated runs. MET seeds PyTorch once per experiment. Changing the model order can change initial weights and batch order. Timing varies even when losses match.

Set a different `output.directory` for each run you want to keep. Without this setting the loader also creates `results/<experiment name>/`, while the CLI writes files directly into `results/`. Disabling plots leaves any previous PNG in place.

## Common errors

| Message or symptom | What to check |
|:---|:---|
| `File not found` | Run from the repository root and check all paths in `[experiment]`. |
| `Accuracy requires binary classification` | Set `accuracy = false` or omit it when using a regression dataset. |
| `Field … must be of type float` | Write a decimal learning rate such as `1.0`. TOML parses `1` as an integer. |
| `Unknown field` | Check spelling and the most recent TOML section header. Use plain keys such as `seed` without an `@` prefix. |
| `Duplicate model name` | Give each file a distinct `model.name`. |
| `Unknown dimension` | Define the referenced name in the model's `[dimensions]` table. |
| Matrix multiplication or target size error | Compare the input and target shapes with the first and last layers of each model. |

[Next: reading the results](metrics.md)
