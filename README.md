# AlexNet on Imagenette: Reproducing Krizhevsky et al. (2012)

This project implements a single-GPU version of **AlexNet** (`96-256-384-384-256` channels) in PyTorch along with a series of ablation experiments on **Imagenette** (10 classes instead of the full ImageNet). The goal is to inspect and compare the core design choices from *ImageNet Classification with Deep Convolutional Neural Networks* (2012).

---

## Project Contents

The notebook runs **6 experiments**, each across multiple seeds (`SEEDS = [0, 1]`) for more reliable comparison:

1. **Baseline (`base`)** — ReLU, Dropout (0.5), data augmentation, overlapping pooling, no LRN.
2. **No Dropout (`no_dropout`)** — evaluates classifier regularization (`dropout=0.0`).
3. **Tanh instead of ReLU (`tanh`)** — compares activation convergence speed (inspired by *Figure 1* in the original paper).
4. **No Augmentation (`no_aug`)** — training without random crops and horizontal flips.
5. **With LRN (`lrn`)** — adds *Local Response Normalization* (`size=5, alpha=1e-4, beta=0.75, k=2.0`).
6. **No Overlapping Pooling (`no_overlap`)** — uses `MaxPool2d(2, 2)` instead of `MaxPool2d(3, 2)`.

In addition to training and logging metrics, the notebook generates:
* training and validation curves (`val_acc`, `train_acc`, `train_loss`, and `train - val` gap);
* ReLU vs. Tanh comparison plots (log-scale loss and validation accuracy);
* a summary results table (`results.csv` and `results_table.png`);
* a confusion matrix, sample predictions, feature maps, filters, and an architecture diagram.

---

## Architecture & Dataset

* **Dataset:** [Imagenette](https://github.com/fastai/imagenette) (`size="160px"`, resized to `224×224` as in the original paper) — 9,469 training and 3,925 validation images across 10 classes.
* **Model:** AlexNet (~58.3M parameters) with `AdaptiveAvgPool2d((6, 6))` before the classifier.
* **Training Augmentation:** `RandomResizedCrop(224, scale=(0.5, 1.0))`, `RandomHorizontalFlip()`, and standard ImageNet normalization.

---

## Training Configuration

| Parameter | Value |
| :--- | :--- |
| Image size (`IMG`) | `224 × 224` |
| Epochs (`EPOCHS`) | `15` |
| Batch size (`BS`) | `64` |
| Initial learning rate (`LR`) | `0.01` |
| Optimizer | `SGD` (`momentum=0.9`, `weight_decay=5e-4`) |
| LR scheduler | 1-epoch warmup (`LinearLR`, `start_factor=0.1`) + `CosineAnnealingLR` |
| Mixed precision | `torch.amp.autocast("cuda")` + `GradScaler` |
| Gradient clipping | `clip_grad_norm_(..., 5.0)` |
| Seeds | `[0, 1]` |

---

## How to Run

Designed for **Google Colab**:

1. Open the notebook in Google Colab.
2. Select a GPU: **Runtime → Change runtime type → T4 GPU**.
3. Run all cells: **Runtime → Run all**.

Running all 6 experiments (2 seeds each) takes roughly **30–40 minutes on a Tesla T4**.

### Checkpointing & Resume
On startup, Google Drive is mounted and results are saved to `MyDrive/alexnet_project` (`.json` logs, plus `base.pt` for the baseline weights). If the Colab session disconnects, re-running the notebook automatically skips completed runs.

---

## Results (After 15 Epochs)

Mean values across 2 seeds (`s0`, `s1`) from the Colab test run (Tesla T4, `torch 2.14.1`, `torchvision 0.29.1`):

| Experiment | Train Acc | Val Acc | Epoch Reaching 60% Val Acc |
| :--- | :---: | :---: | :---: |
| **Baseline (ReLU)** | `0.782` | `0.751` | 6–7 |
| **No Dropout** | `0.881` | `0.773` | 5 |
| **Tanh vs. ReLU** | `0.574` | `0.608` | 13 (not reached for `s1`) |
| **No Augmentation** | `0.883` | `0.764` | 6 |
| **With LRN** | `0.803` | `0.771` | 5 |
| **No Overlapping Pooling** | `0.766` | `0.743` | 7 |

---

## Key Dependencies

* `torch` / `torchvision`
* `numpy`
* `pandas`
* `matplotlib`
