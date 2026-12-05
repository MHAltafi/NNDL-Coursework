# CIFAR-10 Robustness: FGSM, PGD, and Adversarial Training

This project compares a three-layer CNN and an ImageNet-pretrained ResNet-18 on CIFAR-10. It measures how each classifier holds up against FGSM and PGD, then trains fresh instances of both architectures on a mix of clean and adversarial images. The results show a trade-off: **mixed adversarial training improves accuracy under both attacks at every tested nonzero perturbation budget, but lowers clean accuracy in both runs.**

## Highlights

- Compares a three-layer SimpleCNN with an ImageNet-pretrained ResNet-18 fine-tuned on CIFAR-10.
- Evaluates both models on clean images and under FGSM, PGD-5, and PGD-10 at three nonzero perturbation budgets.
- Trains fresh instances of both architectures on batches that mix clean images with PGD-generated examples.
- Tracks clean and PGD validation loss and accuracy throughout adversarial training.
- Visualizes how architecture, perturbation budget, and training method affect test accuracy.
- Finds that adversarial training improves accuracy under both FGSM and PGD at every tested nonzero budget, while reducing clean accuracy for both models.

## Project Structure

```text
.
├── configs/
│   └── config.yaml              # Experiment configuration
│
├── data/                        # Dataset files (ignored by Git)
│
├── figs/                        # Experiment visualizations for README
│
├── models/                      # Model checkpoints (ignored by Git)
├── notebooks/                   # Exploratory notebook
├── reports/                     # Generated reports (ignored by Git)
│
├── scripts/
│   ├── evaluate.py              # Evaluation entry point
│   ├── train.py                 # Training entry point
│   └── __init__.py
│
├── src/
│   ├── config.py                # Configuration handling
│   ├── data.py                  # Dataset loading and preprocessing
│   ├── models.py                # Model architectures
│   ├── training.py              # Training
│   ├── utils.py                 # Supporting utilities
│   └── __init__.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Dataset and Preprocessing

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) contains 32 × 32 RGB images from ten classes. The notebook trains on the official 50,000-image training split and uses the official 10,000-image test split both for per-epoch validation and for the final comparisons. There is no separate validation split.

Training images receive a random 32 × 32 crop with 4 pixels of padding and a random horizontal flip. Evaluation and visualization use only `ToTensor()`. Both models receive native-resolution images in `[0, 1]` without per-channel mean or standard-deviation normalization, so ε is measured directly on that pixel scale.

**Four labeled CIFAR-10 training samples**
![Four labeled CIFAR-10 training samples: dog, car, truck, and frog](figs/cifar10-samples.png)

## Model Architectures

| Model | Architecture | Initialization |
|---|---|---|
| SimpleCNN | Three padded 3 × 3 convolutions (`3 → 32 → 64 → 64`) with ReLU, 2 × 2 max pooling after the first two, and a `4096 → 512 → 10` classifier with a hidden ReLU. The notebook reports **2,159,114** trainable parameters. | Random |
| ResNet-18 | Torchvision ResNet-18 with its original stem and residual stages. The final fully connected layer is replaced with a 10-class head. All layers are fine-tuned. | ImageNet-pretrained backbone, fresh classifier head |

## Training and Evaluation

All runs use Adam at `0.001`, cross-entropy, and a loader batch size of `128`. Device selection is CUDA if available, otherwise CPU. Each standard model trains for **20 epochs** on clean augmented images. Each adversarial model trains for **10 epochs**, starting from a fresh initialization of the same kind as its standard counterpart—not from its standard CIFAR-10 checkpoint.

For adversarial training, the model temporarily switches to evaluation mode to generate one PGD example for each image in a batch (ε = `0.03`, step size = `0.008`, 7 steps). It then returns to training mode and makes one optimizer update on the concatenated clean and adversarial batch, with both versions keeping the original labels. The training curves therefore describe the **mixed batch**. Each epoch logs clean validation loss and accuracy as well as a separate PGD validation result (ε = `0.05`, step size = `0.01`, 5 steps). That validation setup differs from the final sweep, so its accuracy is not directly comparable to the PGD-5 column below.

Standard runs save a checkpoint when clean validation loss improves; adversarial runs use PGD validation loss for checkpointing. The reported final sweep uses each model as it stands at the end of training, without reloading the best checkpoint. The sweep reports top-1 accuracy over the full test set; losses in the training curves are averages of batch cross-entropies.

### FGSM and PGD settings

Both are untargeted, white-box tests: model gradients are available, and the objective is to increase the true-label cross-entropy. FGSM uses a single signed-gradient step; PGD starts with a random perturbation and recomputes the gradient at each step, keeping the result within the original image’s ℓ∞ budget and the valid pixel range. The same sweep is used for every model: ε = `0.01`, `0.05`, and `0.10`, plus ε = `0` as the clean reference. There is one random start per PGD evaluation, with no restart sweep.

For PGD, the final sweep uses α = 2.5ε/k. With 10 iterations the step is half as large as with 5, while the nominal total step length stays the same. Scaling α with ε keeps the step size proportional to the budget. A large step can repeatedly hit the projection boundary; a small step allows finer adjustments but can explore too little if there are not enough iterations. The comparison changes both the iteration count and the step size, so it does not isolate the effect of either alone.

## Results

### Standard training

| Model | Final train loss | Final train accuracy | Final clean validation loss | Final clean accuracy |
|---|---:|---:|---:|---:|
| SimpleCNN | 0.558 | 80.2% | 0.6494 | 77.87% |
| ResNet-18 | 0.307 | 89.4% | 0.4714 | 85.18% |

**SimpleCNN: Training and validation curves under standard training**

![Standard SimpleCNN training and validation loss and accuracy](figs/cnn-standard-training.png)

**ResNet-18: Training and validation curves under standard training**

![Standard ResNet-18 training and validation loss and accuracy](figs/resnet18-standard-training.png)

**Standard SimpleCNN: Clean and adversarial accuracy versus ε**

![Clean, FGSM, PGD-5, and PGD-10 accuracy for the standard SimpleCNN](figs/cnn-robustness.png)

**Standard training: Robustness comparison of SimpleCNN and ResNet-18**

![Eight curves comparing standard SimpleCNN and ResNet-18 across clean, FGSM, PGD-5, and PGD-10 evaluation](figs/standard-robustness-comparison.png)

**PGD was at least as damaging as FGSM at every nonzero budget in the saved results.** Iterative updates can follow changes in the local gradient that a single step misses. PGD-10 generally lowered accuracy relative to PGD-5, with several ties at the reported precision. Increasing ε generally reduced accuracy by allowing larger changes to each pixel, but the observed accuracy of a particular attack need not decline monotonically: standard ResNet-18's FGSM accuracy rose from 2.7% at ε = 0.05 to 4.3% at ε = 0.10.

**Higher clean accuracy did not imply higher robustness.** Standard ResNet-18 led SimpleCNN by 7.31 percentage points on clean data, yet at ε = 0.01 its PGD-10 accuracy was 11.8%, versus 21.7% for SimpleCNN. Both had near-zero PGD accuracy at the two larger budgets. Depth can help learn richer features, and skip connections help gradients propagate through the network, but neither guarantees a locally smooth decision function around an input. The notebook does not directly measure smoothness or isolate depth, skip connections, and pretraining, so the accuracy gaps cannot be attributed to any one of them.

### Adversarial training

| Model | Final mixed train loss | Final mixed train accuracy | Final clean validation loss | Final clean accuracy | Final PGD validation loss | Final PGD validation accuracy |
|---|---:|---:|---:|---:|---:|---:|
| SimpleCNN | 1.53 | 44.3% | 1.103 | 62.54% | 2.086 | 23.73% |
| ResNet-18 | 1.28 | 53.8% | 0.8294 | 73.02% | 2.029 | 26.21% |

**SimpleCNN: Adversarial training with clean and PGD validation**

![SimpleCNN mixed-batch training curves with clean and PGD validation](figs/cnn-adversarial-training.png)

**ResNet-18: Adversarial training with clean and PGD validation**

![ResNet-18 mixed-batch training curves with clean and PGD validation](figs/resnet18-adversarial-training.png)

### Final accuracy sweep

All values below are percentages from the saved notebook output. The clean result is constant across ε; at ε = 0 all attack curves coincide with their corresponding clean baseline. A reported `0.0` is shown at the notebook’s print precision, not treated as proof of exactly zero correct predictions.

| Model | Training | ε | Clean | FGSM | PGD-5 | PGD-10 |
|---|---|---:|---:|---:|---:|---:|
| SimpleCNN | Standard | 0.01 | 77.87 | 31.5 | 22.9 | 21.7 |
| SimpleCNN | Standard | 0.05 | 77.87 | 1.5 | 0.0 | 0.0 |
| SimpleCNN | Standard | 0.10 | 77.87 | 1.3 | 0.0 | 0.0 |
| SimpleCNN | Adversarial | 0.01 | 62.54 | 51.6 | 51.1 | 51.0 |
| SimpleCNN | Adversarial | 0.05 | 62.54 | 20.5 | 13.8 | 13.1 |
| SimpleCNN | Adversarial | 0.10 | 62.54 | 7.5 | 1.3 | 1.0 |
| ResNet-18 | Standard | 0.01 | 85.18 | 28.3 | 13.3 | 11.8 |
| ResNet-18 | Standard | 0.05 | 85.18 | 2.7 | 0.3 | 0.1 |
| ResNet-18 | Standard | 0.10 | 85.18 | 4.3 | 0.1 | 0.1 |
| ResNet-18 | Adversarial | 0.01 | 73.02 | 60.9 | 60.2 | 60.1 |
| ResNet-18 | Adversarial | 0.05 | 73.02 | 23.2 | 12.9 | 12.0 |
| ResNet-18 | Adversarial | 0.10 | 73.02 | 7.2 | 0.5 | 0.4 |

**Clean, FGSM, and PGD-10 accuracy before and after adversarial training**

![Notebook comparison of clean, FGSM, and PGD-10 accuracy before and after adversarial training](figs/before-after-comparison.png)

**PGD-5 and PGD-10 accuracy before and after adversarial training**

![Before-and-after comparison for PGD with 5 and 10 steps](figs/pgd-before-after.png)

The two-panel PGD figure was generated from the saved, rounded notebook results to show **both** iteration counts. No training or evaluation was rerun to create it.

### What changed after adversarial training?

- **Clean accuracy fell:** by **15.33 percentage points** for SimpleCNN and **12.16 points** for ResNet-18. Training on hard perturbed inputs can shift the model away from features that are useful on clean images but fragile under perturbation. Keeping clean images in the batch can help preserve clean accuracy, but did not eliminate the drop here. The adversarial runs also lasted half as many epochs, so the clean drop cannot be attributed to adversarial training alone.
- **Robustness improved most at the smallest budget:** at ε = 0.01, PGD-10 rose from **21.7% to 51.0%** for SimpleCNN and from **11.8% to 60.1%** for ResNet-18. After adversarial training, ResNet-18 led at ε = 0.01, but SimpleCNN retained slightly more PGD accuracy at ε = 0.05 and 0.10. At ε = 0.10, both remained at or below **1.0%** under PGD-10. Robustness at one budget does not imply robustness well beyond the training budget.
- **The gains carried over to FGSM:** at ε = 0.05, FGSM accuracy rose from **1.5% to 20.5%** for SimpleCNN and from **2.7% to 23.2%** for ResNet-18. In this experiment, PGD acted as model-dependent data augmentation: the added examples targeted the current model’s weaknesses rather than applying a fixed transform like cropping. FGSM and PGD share the same perturbation constraint and loss objective, which helps explain why training with one can help against the other. This is empirical evidence for the tested settings, not a robustness guarantee.

## Modular Implementation

The modular implementation separates the workflow into reusable components:

- `config.py` loads the YAML configuration and resolves project paths and the compute device.
- `data.py` downloads or caches CIFAR-10, applies the notebook’s training and evaluation transforms, and creates the DataLoaders.
- `models.py` defines the SimpleCNN and ResNet-18 architectures and provides the model factory.
- `training.py` implements standard and PGD adversarial training and validation loops, tracks clean and adversarial metrics, and saves the best checkpoint.
- `utils.py` provides reproducibility helpers, FGSM and PGD attacks, and checkpoint serialization.

The `scripts/` directory contains separate training and evaluation entry points, while `configs/config.yaml` stores experiment settings. Checkpoints are written to `models/`; the dataset and generated reports are ignored by Git.

## Installation and Usage

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run training for both architectures with both standard and adversarial training:

```bash
python scripts/train.py --config configs/config.yaml
```

Run only one model or training mode when needed:

```bash
python scripts/train.py --config configs/config.yaml --model simple_cnn --mode standard
```

Evaluate a saved checkpoint against clean, FGSM, and PGD attacks:

```bash
python scripts/evaluate.py --config configs/config.yaml --model simple_cnn --mode standard
```

The exploratory notebook in `notebooks/` contains the original experiments, including preprocessing, architecture definitions, training, and evaluation.

## Notes

- **Last epoch vs. best checkpoint:** The notebook saves checkpoints when validation loss improves, but the final accuracy sweep evaluates the last-epoch models without reloading the best checkpoints.
- **Single-start PGD:** Each PGD evaluation uses one random start per image. The reported accuracies reflect that setup; evaluating multiple restarts and keeping the worst result per image could reveal lower robust accuracy.

---

**Part of my Neural Networks & Deep Learning coursework.**
