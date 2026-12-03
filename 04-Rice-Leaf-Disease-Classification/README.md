# Rice Leaf Disease Classification with PyTorch

This project focuses on classifying rice leaf images into four categories using deep learning. Two architectures are implemented and compared: a custom AlexNet model trained from scratch and INC-VGGN, a transfer-learning architecture based on pretrained VGG-19 with additional Inception modules.

The dataset is obtained from the [Rice Disease Dataset on Kaggle](https://www.kaggle.com/datasets/anshulm257/rice-disease-dataset). The proposed INC-VGGN architecture is inspired by the paper *Using Deep Transfer Learning for Image-Based Plant Disease Identification* by Junde Chen et al., adapting its transfer-learning approach to rice leaf disease classification.

The project includes an exploratory Jupyter notebook and a modular Python implementation covering dataset preprocessing, model construction, training, and evaluation.

## Highlights

- Classification of four rice leaf categories.
- Image preprocessing and data augmentation.
- Custom AlexNet implementation.
- Transfer learning using pretrained VGG-19.
- Two Inception-style modules for multi-scale feature extraction.
- Training with Adam optimizer and Cross Entropy Loss.
- Evaluation using accuracy, classification reports, and confusion matrices.
- Training curves and model comparison visualizations.

## Project Structure

```text
.
├── configs/
│   └── config.yaml              # Experiment configuration
│
├── data/                        # Dataset files (ignored by Git)
│
├── figs/                        # Experiment visualizations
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
│   ├── model.py                # Model architectures
│   ├── training.py             # Training
│   ├── utils.py                 # Supporting utilities
│   └── __init__.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Dataset and Preprocessing

The dataset contains four classes:

1. Bacterial Leaf Blight
2. Healthy Rice Leaf
3. Leaf Blast
4. Sheath Blight

Images are resized to 224 × 224 pixels and converted to tensors with pixel values scaled to [0, 1].

Training images are augmented using:
- Random horizontal flipping (p = 0.5).
- Random vertical flipping (p = 0.5).
- Random rotation (±20 degrees).

Validation and test images are resized without random augmentation. For INC-VGGN, ImageNet normalization is also applied to match the pretrained VGG-19 input distribution.

The data is split 70/15/15, with random seed 0.

![Class distribution](figs/class_distribution.png)

![Data augmentation examples](figs/data_augmentation.png)

## Model Architectures

### AlexNet

A custom AlexNet architecture is implemented from scratch. It contains five convolutional layers with ReLU activations and max-pooling, followed by a fully connected classifier with dropout. The final layer produces four class scores.

### INC-VGGN

The second architecture combines pretrained VGG-19 feature extraction with additional layers:

- Frozen VGG-19 feature layers initialized with ImageNet weights.
- An additional convolutional block with batch normalization and SiLU.
- Two Inception-style modules with parallel convolutional branches.
- Adaptive average pooling and a final four-class linear classifier.

This architecture combines pretrained visual features with multi-scale feature extraction for rice leaf classification.

## Training Configuration

| Configuration | AlexNet | INC-VGGN |
|---|---:|---:|
| Framework | PyTorch | PyTorch |
| Batch size | 64 | 64 |
| Optimizer | Adam | Adam |
| Learning rate | 0.0001 | 0.001 |
| Loss function | Cross Entropy | Cross Entropy |
| Epochs | 30 | 30 |
| Random seed | 0 | 0 |
| Device | CUDA | CUDA |

The best checkpoint is selected based on validation loss. Training and validation loss and accuracy are recorded throughout the experiments.

## Evaluation Metrics

Model performance is evaluated using accuracy, precision, recall (sensitivity), F1-score, and confusion matrices. Specificity is also calculated per class to examine how effectively each model rejects samples belonging to other categories.

## Experimental Results

| Metric | AlexNet | INC-VGGN |
|---|---:|---:|
| Test Accuracy | 92% | **97%** |

INC-VGGN achieves a five-percentage-point improvement in test accuracy compared with AlexNet. The results indicate that transfer learning and the additional Inception modules improve overall classification performance.

![Model comparison](figs/model_comparison.png)

### Training and Evaluation Figures

**AlexNet**

![AlexNet training curves](figs/alexnet_training_curves.png)

![AlexNet confusion matrix](figs/alexnet_confusion_matrix.png)

**INC-VGGN**

![INC-VGGN training curves](figs/inc_vggn_training_curves.png)

![INC-VGGN confusion matrix](figs/inc_vggn_confusion_matrix.png)

## Modular Implementation

The project separates its main components into reusable modules:

- `config.py` — configuration handling.
- `data.py` — dataset loading and preprocessing.
- `model.py` — model architecture definitions.
- `training.py` — training utilities.
- `utils.py` — supporting functions.

The `scripts/` directory contains separate training and evaluation entry points, while `configs/config.yaml` stores experiment settings.

## Installation and Usage

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run training:

```bash
python scripts/train.py --config configs/config.yaml
```

Evaluate a checkpoint:

```bash
python scripts/evaluate.py --config configs/config.yaml --checkpoint models/inc_vggn_best.pt
```

The exploratory notebook contains the original experiments, including preprocessing, architecture definitions, training, and evaluation.

## Notes

- The original `Others` directory is retained locally for provenance but is not used in classification.
- Dataset files, model checkpoints, and reports are excluded from Git through `.gitignore`. Experiment figures are tracked.

---

**Part of my Neural Networks & Deep Learning coursework.**