# UC Merced Scene Classification with PyTorch

This project classifies aerial scene images from the UC Merced Land Use dataset into 21 land-use categories. It compares a frozen ImageNet-pretrained Xception backbone with a trainable MLP head, a head-only Xception classifier, and fine-tuned Xception models.

The project uses the [UC Merced Land Use Dataset on Kaggle](https://www.kaggle.com/datasets/abdulhasibuddin/uc-merced-land-use-dataset), which contains aerial images from 21 scene categories. The CNN-MLP approach is based on the paper *Remote Sensing Image Scene Classification Using CNN-MLP with Data Augmentation* by Osama A. Shawky et al.

The project includes an exploratory Jupyter notebook and a modular Python implementation for dataset preparation, augmentation, model construction, training, checkpointing, and validation.

## Highlights

- Classification of 21 aerial scene categories.
- Reproducible 80/20 train-validation split with seed 0.
- 299 × 299 image preprocessing with ImageNet normalization.
- Flips, fixed-angle rotations, and random resized crops for training augmentation.
- Transfer learning with an ImageNet-pretrained Xception backbone through timm.
- CNN-MLP, head-only Xception, and fine-tuned Xception experiments.
- Adagrad and Adam optimizer comparisons.
- Training curves, model comparisons, classification reports, and confusion matrices.

## Project Structure

```text
.
├── configs/
│   └── config.yaml              # Experiment configuration
├── data/                        # Dataset files (ignored by Git)
├── figs/                        # Tracked experiment visualizations for README
├── models/                      # Model checkpoints (ignored by Git)
├── notebooks/
│   └── UC-Merced-Scene-Classification.ipynb
├── reports/                     # Training histories and results (ignored by Git)
├── scripts/
│   ├── evaluate.py              # Validation entry point
│   ├── train.py                 # Training entry point
│   └── __init__.py
├── src/
│   ├── config.py                # Configuration loading
│   ├── data.py                  # Dataset loading and transforms
│   ├── models.py                # Xception model definitions
│   ├── training.py              # Training and validation loops
│   ├── utils.py                 # Metrics and checkpoint utilities
│   └── __init__.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Dataset and Preprocessing

The UC Merced Land Use dataset contains 2,100 RGB aerial images across 21 classes: agricultural, airplane, baseballdiamond, beach, buildings, chaparral, denseresidential, forest, freeway, golfcourse, harbor, intersection, mediumresidential, mobilehomepark, overpass, parkinglot, river, runway, sparseresidential, storagetanks, and tenniscourt.

Images are resized to 299 × 299 pixels, converted to floating-point tensors, and normalized with ImageNet statistics. The data is split into 80% training and 20% validation data using seed 0: 1,680 training images and 420 validation images.

Training images use:

- Random horizontal flip with p = 0.5.
- Random vertical flip with p = 0.5.
- A random rotation from 0°, 90°, and 180°.
- Random resized crop with scale 0.8–1.0 and square aspect ratio.

## Model Architectures

### CNN-MLP

CNN-MLP uses a frozen ImageNet-pretrained Xception feature extractor. Its 2,048-dimensional feature vector passes through batch normalization, sigmoid, dropout with p = 0.4, and a 21-class linear layer. Only 47,125 parameters are trainable.

### Xception Classifier

XceptionClassifier uses Xception with a new 21-class classifier. The head-only variant trains only the classifier. The fine-tuning variant unfreezes the final ten child layers so high-level features can adapt to aerial scenes.

## Training Configuration

| Configuration | Value |
|---|---:|
| Framework | PyTorch |
| Backbone | Xception, ImageNet pretrained |
| Input size | 299 × 299 |
| Classes | 21 |
| Train/validation split | 80/20 |
| Train batch size | 32 |
| Evaluation batch size | 128 |
| Loss function | Cross Entropy |
| Random seed | 0 |
| Device | CUDA when available |

Notebook experiments use Adagrad with learning rate 0.01 for CNN-MLP and head-only Xception. Fine-tuning is evaluated with Adagrad at 0.01 and Adam at 0.0001. The modular training script defaults to 10 epochs and saves the checkpoint with the best validation loss.

## Evaluation Metrics

Performance is evaluated with validation accuracy, loss, precision, recall, F1-score, and confusion matrices. The notebook also compares augmentation strategies and optimizers through recorded training histories.

## Experimental Results

These are the best validation accuracies observed in the notebook:

| Model / experiment | Optimizer | Best validation accuracy |
|---|---|---:|
| CNN-MLP with augmentation | Adagrad, lr = 0.01 | 90.48% |
| Head-only Xception | Adagrad, lr = 0.01 | 90.00% |
| Fine-tuned Xception | Adagrad, lr = 0.01 | **98.10%** |
| Fine-tuned Xception | Adam, lr = 0.0001 | 97.62% |

Fine-tuning the final Xception layers substantially improves performance over training only a new classifier head.

![Model comparison](figs/model_comparison.png)

### Training Figures

**CNN-MLP**

![CNN-MLP training curves](figs/cnn_mlp_training.png)

**Dataset samples and augmentation**

The notebook additionally generates inline augmentation examples, per-model training curves, confusion matrices, and classification reports.

Sample training images:

![Sample batch](figs/sample_batch.png)

## Modular Implementation

- config.py — loads YAML settings and resolves project paths.
- data.py — seeds experiments, creates transforms, splits ImageFolder data, and builds loaders.
- models.py — defines CNN-MLP and Xception variants through timm.
- training.py — provides epoch execution and best-validation-loss checkpointing.
- utils.py — provides accuracy, parameter counting, and checkpoint utilities.

The scripts/ directory provides command-line entry points, while configs/config.yaml stores dataset paths, image size, batch sizes, class count, and seed.

## Installation and Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the dataset under the configured path:

```text
data/raw/UCMerced_LandUse/Images/
```

Each class must be a subdirectory in the format expected by torchvision.datasets.ImageFolder.

Run modular training:

```bash
python scripts/train.py --model cnn_mlp --optimizer adagrad --lr 0.01 --epochs 10
```

Supported model names are cnn_mlp, xception, and xception_finetune; supported optimizers are adagrad and adam.

Evaluate a saved checkpoint:

```bash
python scripts/evaluate.py models/cnn_mlp_adagrad_best.pt --model cnn_mlp
```

The notebook contains the original experiments, including dataset analysis, augmentation visualization, learning-rate and optimizer comparisons, fine-tuning, classification reports, and confusion matrices.

## Notes

- The modular evaluator reports validation performance because the project uses a reproducible train-validation split rather than a separate held-out test directory.
- Pretrained Xception weights may be downloaded by timm on the first run.
- Dataset files, checkpoints, and generated reports are excluded from Git through .gitignore.

---

**Part of my Neural Networks & Deep Learning coursework.**
