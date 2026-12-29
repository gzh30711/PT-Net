# PT-Net

Standalone evaluation tools for binary retinal vessel segmentation.

This partial release evaluates existing probability maps. The model, training
pipeline, checkpoints and research datasets are outside the scope of this
release. It cannot generate predictions or reproduce the full paper results.

## Components withheld for confidentiality

To protect unpublished research, we have temporarily withheld the following
files and directories from this public release.

| File or directory | Confidential research details |
| --- | --- |
| `model.py` | The core PT-Net architecture and how its modules interact |
| `prior.py` | Methods for processing prior information |
| `structure.py` | Novel methods for modeling structural information |
| `perturb.py` | The design and implementation of the perturbation mechanism |
| `losses.py` | The design of the loss functions used during training |
| `configs/` | Experimental settings and training hyperparameters |
| `experiments/` | Experimental results, model comparisons and ablation studies |

## Quick start

Use Python 3.10 or newer in a fresh virtual environment. From the repository
root, install NumPy and run the synthetic tests.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
```

Create a synthetic example and evaluate it without downloading any data.

```sh
python -c "import numpy as np; np.savez('demo.npz', prob=[[0.9,0.1],[0.4,0.8]], target=[[1,0],[1,0]], valid=[[1,1],[1,0]])"
python evaluate.py demo.npz --threshold 0.5
```

The bottom-right pixel is excluded. The three remaining pixels give one true
positive, one true negative and one false negative. Expect Dice near 0.667
and IoU near 0.5.

## Evaluate your own predictions

Store one image per NumPy archive. All arrays must have the same 2D shape.

| Key | Required | Values |
| --- | --- | --- |
| prob | Yes | Foreground probabilities in [0, 1] |
| target | Yes | 0 for background, 1 or 255 for foreground |
| valid | No | 0 to exclude, 1 or 255 to include. Defaults to all pixels. |

Include at least one valid pixel per image. Convert logits to probabilities
before evaluation. The CLI accepts multiple archives in input order.

```sh
python evaluate.py first.npz second.npz --threshold 0.5 > scores.json
```

The JSON output contains the threshold, per-image scores and an unweighted
summary across images. Scores are fractions, with positive predictions
defined by probability greater than or equal to the threshold.

| Metric | Formula before smoothing |
| --- | --- |
| Dice | 2TP / (2TP + FP + FN) |
| IoU | TP / (TP + FP + FN) |
| Sensitivity | TP / (TP + FN) |
| Specificity | TN / (TN + FP) |
| Precision | TP / (TP + FP) |
| Accuracy | (TP + TN) / (TP + TN + FP + FN) |

Each ratio adds 1e-8 to both numerator and denominator. A zero denominator
therefore yields 1, including Dice for two empty masks. Summary fields
ending in _mean and _std report the arithmetic mean and sample standard
deviation respectively. A single image gives a standard deviation of zero.

## Files

- `metrics.py` implements per-image scores and aggregation.
- `evaluate.py` validates archives and writes JSON to standard output.
- `test_metrics.py` checks scoring, masking, aggregation and input validation.
- `requirements.txt` lists runtime dependencies.
