[MET](../README.md) / Metrics

# Reading the results

Start with `report.md`. Each row describes one model. Use **validation loss** to compare checkpoints, **test loss** to report held-out performance and **median latency** to compare typical forward-pass times at a fixed batch size.

## Which weights are evaluated?

1. MET runs a training warmup pass with forward and backward operations, clears gradients and skips the optimizer step.
2. Each epoch updates weights on shuffled training batches. MET then evaluates the full validation split with gradient tracking disabled.
3. When validation loss strictly improves, MET copies the model state. An exact tie keeps the earlier epoch. Training continues for all configured epochs.
4. MET restores the best state, evaluates the test split once and benchmarks inference with the same weights.

The checkpoint stays in memory. MET saves the experiment settings and measurements, but does not export a weights file.

## Loss

| Setting | PyTorch loss | Interpretation |
|:---|:---|:---|
| `mse` | `MSELoss` | Mean squared error |
| `mae` | `L1Loss` | Mean absolute error |
| `bce` | `BCEWithLogitsLoss` | Binary cross-entropy computed from raw logits |

MET multiplies each batch mean by its sample count and divides the total by the number of samples. This gives a short final batch the correct weight.

Training loss uses predictions made before each optimizer step. Validation loss uses one fixed set of weights at the end of the epoch. This difference can make validation loss lower than training loss.

## Optional test metrics

Set these booleans in the experiment’s `[metrics]` section. They default to `false`. MET always reports the training objective on the test split as `test_loss`. Selecting extra metrics leaves training and checkpoint selection unchanged.

| Setting | What MET reports |
|:---|:---|
| `accuracy` | Fraction of correct binary predictions. A value of `0.925` means 92.5% correct. Use labels 0 and 1. |
| `mse` | Mean squared difference between predictions and targets |
| `mae` | Mean absolute difference between predictions and targets |

The value passed to each metric depends on the training loss.

| Task and loss | Class 1 threshold | Values used for MSE and MAE |
|:---|:---|:---|
| Binary classification, `bce` | Logit ≥ 0 | Probabilities after sigmoid |
| Binary classification, `mse` or `mae` | Output ≥ 0.5 | Raw outputs |
| Regression, `mse` or `mae` | Accuracy unavailable | Raw outputs |

For example, a logit of zero gives probability 0.5. If the true label is 1, the prediction counts as correct and contributes 0.25 to the squared error. The BCE loss for that example is about 0.693. This is why `test_loss` and `mse` can differ for the same model.

MET calculates the selected scores in the same pass as test loss. Look for them in the terminal’s Evaluation table, the Evaluation section of `report.md` and the final columns of `metrics.csv`. The per-epoch history contains no test scores.

## Output files

| File | Contents |
|:---|:---|
| `report.md` | Readable summary with configuration, tables and optional plot |
| `experiment.toml` | Copy of the input experiment file. Keep the referenced model and dataset files separately. |
| `metrics.csv` | One row per model |
| `history.csv` | One row per model per epoch |
| `convergence.png` | Four plots, generated when `output.plots` is enabled |

### metrics.csv

| Column | Meaning |
|:---|:---|
| `model` | Model name |
| `parameters` | Total number of scalar parameters |
| `trainable_parameters` | Parameters with `requires_grad=True`, counted by scalar elements |
| `parameter_memory` | Parameter storage in bytes, including frozen parameters |
| `training_time` | Sum of training batch-loop times across epochs, in seconds |
| `best_epoch` | First epoch with the minimum validation loss, counting from 1 |
| `train_loss` | Average training loss during that epoch |
| `validation_loss` | Minimum validation loss |
| `test_loss` | Test loss after restoring the selected weights |
| `mean_latency` | Arithmetic mean of timed forward passes, in seconds per batch |
| `median_latency` | Median duration in seconds per batch |
| `p95_latency` | 95th percentile of batch durations in seconds, using inclusive interpolation |
| `throughput` | Samples processed per second across timed calls |

Optional CSV columns `accuracy`, `mse` and `mae` follow `throughput` in that order. Disabled columns are omitted.

The terminal and Markdown report display memory in MiB and latency in microseconds. Divide bytes by 1,048,576 to get MiB. Multiply seconds by 1,000,000 to get microseconds. Parameter memory excludes activations, gradients, optimizer state and other process memory.

### history.csv

Each row contains `model`, `epoch`, `train_loss`, `validation_loss`, `train_time` and `validation_time`. Both times are in seconds for that epoch. Training time includes batch loading and optimizer updates. Initialization, warmup, validation, testing and benchmarking are excluded from the training total.

## Inference benchmark

MET takes the first batch of validation inputs and reuses it for every forward pass in evaluation mode under `torch.inference_mode()`. If the requested batch exceeds the validation set, MET prints a warning and uses the available samples.

Warmup calls are excluded. Each timed call measures `model(X)` on the prepared batch. Throughput equals the actual batch size times the number of timed calls divided by their total duration. For example, 100 calls with 32 samples each in 0.2 seconds yield 16,000 samples/s.

Compare runs with the same batch size and hardware. A larger batch can increase throughput while also increasing latency per call.

## Plots

The top row shows training and validation loss by epoch. The lower left shows training time per epoch. The lower right plots validation loss against cumulative training time, excluding validation overhead. Use this last panel to compare how much training time each model needs to reach a chosen validation loss.
