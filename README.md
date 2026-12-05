# Neural Networks & Deep Learning — University of Tehran

This repository contains my coursework and implementations for the **Neural Networks & Deep Learning** course at the **University of Tehran (Semester 4041)**.

The coursework covers a broad range of neural network architectures and deep learning applications, combining foundational learning algorithms with modern approaches to computer vision, natural language processing, time-series forecasting, and generative modeling. Through 14 projects, it explores model design, training strategies, transfer learning, representation learning, and performance evaluation across diverse real-world tasks.

Each project includes a Jupyter notebook documenting the original experiments and a project-specific README covering the dataset, implementation details, and results. Most projects also provide modular Python implementations with separate training and evaluation scripts.

## Table of Contents

- [Projects](#projects)
  - [01 — Adaline, Madaline, and GMadaline](#01--adaline-madaline-and-gmadaline)
  - [02 — California Housing Price Regression](#02--california-housing-price-regression)
  - [03 — Fashion-MNIST Autoencoder](#03--fashion-mnist-autoencoder)
  - [04 — Rice Leaf Disease Classification](#04--rice-leaf-disease-classification)
  - [05 — UC Merced Aerial Scene Classification](#05--uc-merced-aerial-scene-classification)
  - [06 — Brain MRI Tissue Segmentation](#06--brain-mri-tissue-segmentation)
  - [07 — Vehicle Detection with Faster R-CNN](#07--vehicle-detection-with-faster-r-cnn)
  - [08 — ATIS Intent Detection and Slot Filling](#08--atis-intent-detection-and-slot-filling)
  - [09 — S&P 500 Forecasting](#09--sp-500-forecasting)
  - [10 — Cattle Re-Identification with BoTNet and CAL](#10--cattle-re-identification-with-botnet-and-cal)
  - [11 — Text-to-SQL with LLaDA](#11--text-to-sql-with-llada)
  - [12 — Variational Autoencoders with VampPrior](#12--variational-autoencoders-with-vampprior)
  - [13 — GAN-Based Data Augmentation for Fashion-MNIST](#13--gan-based-data-augmentation-for-fashion-mnist)
  - [14 — CIFAR-10 Robustness and Adversarial Training](#14--cifar-10-robustness-and-adversarial-training)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Technologies](#technologies)
- [Topics Covered](#topics-covered)

---

## Projects

### 01 — Adaline, Madaline, and GMadaline

Implements three adaptive neural classifiers and compares their decision boundaries on the Breast Cancer Wisconsin dataset and the synthetic Moons and Circles datasets. The experiments explore the Widrow–Hoff learning rule, learning-rate selection, L2 regularization, and the effects of hidden-layer configurations on nonlinear classification.

**[Project README](01-Adaline-Madaline/README.md)** · [Jupyter Notebook](01-Adaline-Madaline/Adaline-Madaline.ipynb)

### 02 — California Housing Price Regression

Compares a baseline multilayer perceptron (MLP) with a deeper MLP for predicting California housing prices. The preprocessing pipeline includes KNN imputation, one-hot encoding, feature and target standardization, and evaluation using regression metrics and actual-versus-predicted visualizations.

**[Project README](02-MLP-Regression-Housing/README.md)** · [Jupyter Notebook](02-MLP-Regression-Housing/notebooks/MLP-Regression.ipynb)

### 03 — Fashion-MNIST Autoencoder

Trains a fully connected autoencoder to reconstruct Fashion-MNIST images using 16-dimensional latent representations. It compares the learned representations with raw pixel features using K-means clustering, clustering evaluation metrics, and t-SNE visualizations.

**[Project README](03-AutoEncoder-Fashion-MNIST/README.md)** · [Jupyter Notebook](03-AutoEncoder-Fashion-MNIST/notebooks/AutoEncoder-Fashion-MNIST.ipynb)

### 04 — Rice Leaf Disease Classification

Compares a custom AlexNet trained from scratch with INC-VGGN, a transfer-learning architecture that incorporates Inception-style modules into a pretrained VGG-19 backbone. Training curves, classification reports, and confusion matrices are used to evaluate performance across four rice leaf categories.

**[Project README](04-Rice-Leaf-Disease-Classification/README.md)** · [Jupyter Notebook](04-Rice-Leaf-Disease-Classification/notebooks/Rice-Leaf-Disease-Classification.ipynb)

### 05 — UC Merced Aerial Scene Classification

Classifies aerial images into 21 land-use categories using an ImageNet-pretrained Xception backbone. The experiments compare frozen-feature extraction with an MLP head, head-only training, and fine-tuning, alongside image augmentation and optimizer comparisons.

**[Project README](05-UC-Merced-Scene-Classification/README.md)** · [Jupyter Notebook](05-UC-Merced-Scene-Classification/notebooks/UC-Merced-Scene-Classification.ipynb)

### 06 — Brain MRI Tissue Segmentation

Uses a patch-based, 2D M-Net-style CNN to segment brain MRI volumes from the IBSR dataset. The pipeline extracts image slices from three anatomical planes and predicts four classes: background, cerebrospinal fluid (CSF), gray matter (GM), and white matter (WM). Evaluation includes class-wise Dice and Jaccard scores.

**[Project README](06-Brain-MRI-Segmentation/README.md)** · [Jupyter Notebook](06-Brain-MRI-Segmentation/notebooks/Brain-MRI-Segmentation.ipynb)

### 07 — Vehicle Detection with Faster R-CNN

Implements an improved Faster R-CNN architecture with a MobileNetV2 backbone, Soft-NMS, and context-aware RoI pooling. Cars, vans, and buses are grouped into a single vehicle class using the LSVH dataset. Detection performance is evaluated using mean Average Precision (mAP) at an IoU threshold of 0.5.

**[Project README](07-Vehicle-Detection-Improved-Faster-R-CNN/README.md)** · [Jupyter Notebook](07-Vehicle-Detection-Improved-Faster-R-CNN/notebooks/Vehicle-Detection-Improved-Faster-R-CNN.ipynb)

### 08 — ATIS Intent Detection and Slot Filling

Compares separate bidirectional RNNs, a joint bidirectional LSTM, and a joint encoder-decoder architecture for intent detection and slot filling on the ATIS dataset. The experiments evaluate utterance-level intent classification accuracy and slot-filling F1-score using BIO-labeled sequences.

**[Project README](08-ATIS-Intent-Slot-RNN/README.md)** · [Jupyter Notebook](08-ATIS-Intent-Slot-RNN/notebooks/ATIS-Intent-Slot-RNN.ipynb)

### 09 — S&P 500 Forecasting

Compares MLP, CNN, CNN-LSTM, and CNN-GRU architectures for predicting next-day open, high, low, and close log returns. The experiments use chronological data splits and investigate both one-step-ahead evaluation and recursive multi-day forecasting.

**[Project README](09-SP500-CNN-LSTM-GRU-Forecasting/README.md)** · [Jupyter Notebook](09-SP500-CNN-LSTM-GRU-Forecasting/notebooks/SP500-CNN-LSTM-GRU-Forecasting.ipynb)

### 10 — Cattle Re-Identification with BoTNet and CAL

Compares ResNet-50, BoTNet-50, and BoTNet-50 with Counterfactual Attention Learning (CAL) on the FriesianCattle2017 dataset. This project focuses on closed-set cattle identity classification rather than retrieval or recognition of previously unseen animals. Although CAL produced sharper attention overlays in the presented examples, standard BoTNet achieved the highest accuracy on the shared held-out split.

**[Project README](10-BotNet-CAL-Reidentification/README.md)** · [Jupyter Notebook](10-BotNet-CAL-Reidentification/notebooks/BotNet-CAL-Reidentification.ipynb)

### 11 — Text-to-SQL with LLaDA

Fine-tunes LLaDA-8B-Instruct using 4-bit NF4 quantization and LoRA to generate SQL queries from database schemas and natural-language questions. The implementation includes response-only loss masking and blockwise denoising. Generated queries are evaluated using normalized exact match rather than execution accuracy.

**[Project README](11-Text-to-SQL-LLaDa/README.md)** · [Jupyter Notebook](11-Text-to-SQL-LLaDa/Text-to-SQL-LLaDa.ipynb)

### 12 — Variational Autoencoders with VampPrior

Compares a standard Gaussian prior with a learned Variational Mixture of Posteriors (VampPrior) on dynamically binarized MNIST. The experiments investigate 2D and 40D latent spaces, including reconstruction quality, prior samples, latent-unit activity, and estimated likelihood. The VampPrior experiment uses a higher-dimensional latent space; therefore, differences in architecture and learning rate mean that the comparison does not isolate the effect of the prior alone.

**[Project README](12-VAE-VampPrior/README.md)** · [Jupyter Notebook](12-VAE-VampPrior/notebooks/VAE-VampPrior.ipynb)

### 13 — GAN-Based Data Augmentation for Fashion-MNIST

Trains a class-conditional WGAN-GP with combined spatial and channel attention and a projection critic to generate synthetic Fashion-MNIST images. Two LeNet-5 classifiers compare training on real data alone against training on real and synthetic data combined, using the same real-data holdout set. Synthetic augmentation improved accuracy and macro F1-score in the recorded experiments, although the augmented training setup also involved more optimizer updates.

**[Project README](13-GAN-Data-Augmentation-Fashion-MNIST/README.md)** · [Jupyter Notebook](13-GAN-Data-Augmentation-Fashion-MNIST/notebooks/GAN-Data-Augmentation-Fashion-MNIST.ipynb)

### 14 — CIFAR-10 Robustness and Adversarial Training

Compares a small CNN with a fine-tuned ResNet-18 on clean CIFAR-10 images and under FGSM and PGD adversarial attacks. The experiments investigate adversarial robustness through mixed training on clean and perturbed images. Adversarial training improved accuracy at every tested nonzero perturbation budget but reduced clean accuracy for both architectures.

**[Project README](14-FGSM-PGD-Adversarial-Training/README.md)** · [Jupyter Notebook](14-FGSM-PGD-Adversarial-Training/notebooks/FGSM-PGD-Adversarial-Training.ipynb)

---

## Repository Structure

```text
NNDL-Coursework/
├── 01-Adaline-Madaline/
├── 02-MLP-Regression-Housing/
├── 03-AutoEncoder-Fashion-MNIST/
├── 04-Rice-Leaf-Disease-Classification/
├── 05-UC-Merced-Scene-Classification/
├── 06-Brain-MRI-Segmentation/
├── 07-Vehicle-Detection-Improved-Faster-R-CNN/
├── 08-ATIS-Intent-Slot-RNN/
├── 09-SP500-CNN-LSTM-GRU-Forecasting/
├── 10-BotNet-CAL-Reidentification/
├── 11-Text-to-SQL-LLaDa/
├── 12-VAE-VampPrior/
├── 13-GAN-Data-Augmentation-Fashion-MNIST/
├── 14-FGSM-PGD-Adversarial-Training/
└── README.md
```

Projects **01** and **11** store their Jupyter notebooks directly in their respective project folders, alongside their READMEs. The remaining projects store their notebooks in a `notebooks/` directory.

Most projects follow a modular directory structure similar to the following:

```text
<project>/
├── configs/           # YAML experiment configurations
├── data/              # Local datasets (not committed)
├── figs/               # Figures used in project documentation
├── models/             # Saved model checkpoints (not committed)
├── notebooks/          # Jupyter notebooks
├── reports/            # Generated metrics and reports (not committed)
├── scripts/            # Training and evaluation entry points
├── src/                # Reusable Python modules
├── .gitignore
├── README.md
└── requirements.txt
```

## Getting Started

To explore the coursework, open a project's Jupyter notebook to review the original experiments or start with its README for dataset setup, dependencies, implementation details, and training and evaluation instructions.

For projects with modular Python implementations:

1. Navigate to the desired project directory.
2. Install the dependencies listed in its `requirements.txt`.
3. Follow the project-specific README for dataset preparation and configuration.
4. Run the provided training or evaluation scripts as needed.

Projects **01** and **11** document their notebook setup and execution requirements separately.

## Technologies

The repository uses a range of Python libraries and frameworks, including:

- **Python and Jupyter Notebook** — Implementation, experimentation, and interactive development.
- **NumPy and pandas** — Numerical computing and data manipulation.
- **scikit-learn** — Classical machine learning, preprocessing, and evaluation.
- **PyTorch and torchvision** — Deep learning model development and training.
- **timm** — Pretrained models and computer vision architectures.
- **Matplotlib and Seaborn** — Data visualization and experimental analysis.
- **TorchMetrics** — Computing evaluation metrics for deep learning models.
- **seqeval** — Sequence labeling evaluation.
- **PyYAML** — YAML-based experiment configuration.
- **NiBabel** — Loading and processing medical imaging data.
- **yfinance** — Financial market data retrieval.
- **Hugging Face Transformers and Datasets** — Language model fine-tuning and dataset handling.
- **PEFT and bitsandbytes** — Parameter-efficient fine-tuning and quantized model training.

Individual projects may use additional dependencies documented in their respective `requirements.txt` files.

## Topics Covered

| Project | Concepts and Methods |
|---|---|
| **01 — Adaline, Madaline, and GMadaline** | Widrow–Hoff learning, L2 regularization, adaptive linear neurons, and linear versus nonlinear decision boundaries |
| **02 — California Housing Regression** | KNN imputation, one-hot encoding, feature and target scaling, and baseline versus deeper MLP architectures for tabular regression |
| **03 — Fashion-MNIST Autoencoder** | Bottleneck representations, image reconstruction, and comparison of learned features with raw pixels using K-means and t-SNE |
| **04 — Rice Leaf Disease Classification** | Training AlexNet from scratch versus transfer learning with VGG-19 and Inception-style modules |
| **05 — UC Merced Scene Classification** | ImageNet-pretrained Xception, frozen-feature classification, fine-tuning, and image augmentation |
| **06 — Brain MRI Segmentation** | Patch-based segmentation across three anatomical planes and tissue-level evaluation using Dice and Jaccard scores |
| **07 — Faster R-CNN Vehicle Detection** | Two-stage object detection, MobileNetV2 backbones, context-aware RoI pooling, Soft-NMS, and mAP evaluation |
| **08 — ATIS Intent Detection and Slot Filling** | Separate versus joint sequence models, bidirectional RNNs, encoder-decoder architectures, and BIO tagging |
| **09 — S&P 500 Forecasting** | Next-day log-return prediction using MLPs, CNNs, and recurrent hybrids; chronological splits and recursive forecasting |
| **10 — Cattle Re-Identification** | Closed-set identity classification using ResNet and BoTNet, Counterfactual Attention Learning, and attention visualization |
| **11 — Text-to-SQL with LLaDA** | Schema-conditioned SQL generation, 4-bit LoRA fine-tuning, response-only masking, and blockwise denoising |
| **12 — VAE with VampPrior** | Fixed Gaussian versus learned mixture priors, latent-space activity, and likelihood estimation |
| **13 — GAN-Based Data Augmentation** | Class-conditional WGAN-GP, attention mechanisms, projection conditioning, and real-only versus real-plus-synthetic classifier training |
| **14 — CIFAR-10 Adversarial Training** | Robustness evaluation under FGSM and PGD, mixed clean and adversarial training, and the trade-off between clean and robust accuracy |

---

*Coursework completed as part of the Neural Networks & Deep Learning course at the University of Tehran.*