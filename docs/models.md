[MET](../README.md) / Models

# Models

Each model file describes one PyTorch `Sequential` network. MET creates fresh weights when it loads the file. The order of the `[[layers]]` tables determines the forward pass.

Save this example as `models/spirals-32.toml`. It accepts two coordinates and returns one logit per point for the [spirals dataset](../datasets/spirals.toml).

```toml
[model]
name = "Spiral-32"
version = "1.0.0"

[input]
shape = [2]

[dimensions]
width = 32

[[layers]]
type = "linear"
out = "$width"

[[layers]]
type = "relu"

[[layers]]
type = "linear"
out = 1
```

Add the path to `experiment.models` in your [experiment file](experiments.md). Give every model a unique name, even if versions differ. The report uses the name as its identifier.

## Fields

`[model]`, `[input]` and at least one `[[layers]]` entry are required. Each double-bracket header starts a new layer. Put `type`, `out` and `bias` inside the layer they describe. Only `linear` accepts `out` and `bias`.

The example uses `[dimensions]` to name the hidden width. To omit that section, replace `out = "$width"` with `out = 32`. To disable the bias for just that layer, add `bias = false` below its `out` line.

| Field | Type | Meaning |
|:---|:---|:---|
| `model.name` | String | Unique name within the experiment |
| `model.version` | String | Version label, for example `"1.0.0"` |
| `input.shape` | Array | Dimensions of one sample, excluding the batch axis |
| `dimensions` | Optional table | Named values for layer parameters |
| `layers` | Array of tables | Ordered layers, each with a string `type` |

Use positive integer dimensions. Layer names are case-insensitive. Use lowercase parameter keys.

## Layers

| Type | Parameters | Effect on a batch |
|:---|:---|:---|
| `linear` | Required positive integer `out`, optional boolean `bias` (default `true`) | Replaces the last dimension with `out` |
| `relu` | None | Replaces negative values with zero and preserves shape |
| `flatten` | None | Combines all dimensions after the batch axis |

MET infers each linear layer's input width. For the example above, a batch of 64 follows `[64, 2] → [64, 32] → [64, 32] → [64, 1]`. The two linear layers have 96 and 33 parameters respectively.

For images with `shape = [1, 28, 28]`, place `flatten` before the first linear layer to give it 784 inputs. Without flattening, a linear layer operates on the last axis of size 28 independently at every other position.

## Shared dimensions

Both `"$width"` and `"&width"` look up `width` in `[dimensions]`. Use the same reference on several layers to change their widths together. References work in individual layer values only. Write `input.shape` as literal integers and `type` as a layer name.

For binary classification with `loss = "bce"`, finish with a linear layer of width 1. Leave its output unrestricted because the loss expects raw logits.

[Next: dataset format](datasets.md)
