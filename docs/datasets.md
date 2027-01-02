[MET](../README.md) / Datasets

# Datasets

MET reads one TOML file containing three pre-split sets of examples. It loads all six arrays into memory as `torch.float32` tensors. Prepare the split before running the experiment.

| Split | When MET uses it |
|:---|:---|
| `train` | Shuffled batches for training and a warmup pass |
| `validate` | Evaluation after every epoch, checkpoint selection and inputs for the inference benchmark |
| `test` | One evaluation per model after restoring its best validation checkpoint |

Keep the splits disjoint. If you normalize features, estimate the normalization parameters on the training set and apply them to all three splits.

## Required fields

Both sections and all eight fields are required. Keep the capitalization of `X` and `Y` and use the suffix `_validate`.

| Section | Keys | Type and purpose |
|:---|:---|:---|
| `[dataset]` | `name` | String identifying the dataset |
| `[dataset]` | `task` | Exactly `"binary_classification"` or `"regression"` |
| `[data]` | `X_train`, `Y_train` | Arrays of training inputs and targets |
| `[data]` | `X_validate`, `Y_validate` | Arrays used to select the best epoch |
| `[data]` | `X_test`, `Y_test` | Arrays used for the final scores |

## Minimal example

Save this as `datasets/sign.toml`. The label is 1 when the first coordinate is positive. The tiny sample is useful for checking the file format.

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

In the [experiment configuration](experiments.md), set `experiment.dataset` to `"datasets/sign.toml"`. For this binary example, set `loss = "bce"` under `[training]`. Omitting `loss` selects MSE for either task.

## Check the shapes

- Each split needs at least one sample and the same number of inputs and targets.
- Use rectangular numeric arrays. Row `i` of `X_train` pairs with row `i` of `Y_train`, and the same rule applies to the other splits.
- Match the dimensions of each input to `input.shape` in every model. The example uses `[2]`.
- Match targets to the model output. With one output per sample, use `[[0], [1]]` for shape `[2, 1]`. A flat `[0, 1]` has shape `[2]` and can cause broadcasting errors or incorrect losses.
- For `bce` use targets between 0 and 1. For regression use numeric targets with `mse` or `mae`.

The bundled [Noisy Spirals dataset](../datasets/spirals.toml) has 840 training, 180 validation and 180 test samples. Changing the experiment seed leaves this split intact.

## Switching to regression

For a scalar target such as the sum of the two coordinates, keep `shape = [2]` and the last layer’s `out = 1`. Change `task` to `"regression"` and replace the three target arrays in the example with the sums below.

```toml
# Replace these lines inside the existing [data] section.
Y_train = [[-1], [-1], [1], [3]]
Y_validate = [[0], [2]]
Y_test = [[-2], [2]]
```

Choose `loss = "mse"` or `loss = "mae"` under `[training]`. Remove `accuracy` or set it to `false` under `[metrics]`. Use a fresh output directory to keep the classification results.
