# Fashion-MNIST Autoencoder with PyTorch

A deep learning project for learning compact representations of Fashion-MNIST images using a fully connected **Autoencoder** implemented with PyTorch. The project explores image reconstruction, dimensionality reduction, feature extraction, and unsupervised clustering.

The repository includes both an exploratory Jupyter notebook and a modular Python implementation of the training and evaluation pipeline.

## Highlights

- End-to-end Autoencoder implementation using PyTorch.
- Fashion-MNIST image preprocessing and normalization.
- Fully connected encoder and decoder architectures.
- 16-dimensional latent feature representation.
- Image reconstruction using Mean Squared Error (MSE).
- AdamW optimization with two training phases.
- Training and test reconstruction loss visualization.
- Original vs. reconstructed image comparisons.
- K-Means clustering with 10 clusters.
- Confusion matrix visualization for clustering results.
- t-SNE visualization of learned and raw feature spaces.
- Comparison between Autoencoder features and raw pixels.
- Custom implementations of clustering evaluation metrics.
- Configurable experiments using YAML.
- Modular implementation with reusable data, model, training, and utility modules.
- Complete exploratory notebook included.

## Project Structure

```text
.
├── configs/
│   └── config.yaml                       # Experiment configuration
│
├── data/                                 # Dataset files (ignored by Git)
│   ├── fashion-mnist_train.csv           # Training dataset
│   └── fashion-mnist_test.csv            # Test dataset
│
├── figs/                                 # Experiment visualizations for README
│
├── models/                               # Saved model checkpoints (ignored by Git)
│   └── Autoencoder.pt                   # Trained Autoencoder checkpoint
│
├── notebooks/
│   └── AutoEncoder-Fashion-MNIST.ipynb  # Complete exploratory notebook
│
├── reports/                              # Generated reports (ignored by Git)
│
├── scripts/
│   ├── evaluate.py                       # Evaluation entry point
│   ├── train.py                          # Training entry point
│   └── __init__.py
│
├── src/
│   ├── config.py                         # Configuration handling
│   ├── data.py                           # Dataset loading and preprocessing
│   ├── model.py                          # Autoencoder architecture
│   ├── training.py                       # Training and validation
│   ├── utils.py                          # Supporting utilities
│   └── __init__.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Dataset and Preprocessing

The project uses the **Fashion-MNIST** dataset, consisting of 28 × 28 grayscale images belonging to ten different clothing categories.

The dataset is provided as two CSV files:

- `fashion-mnist_train.csv`
- `fashion-mnist_test.csv`

Each CSV contains a `label` column followed by 784 pixel columns representing the image.

The following preprocessing steps are applied:

### 1. Image Loading

The training and test datasets are loaded separately using Pandas.

The first column contains the original class labels, while the remaining columns contain the image pixel values.

### 2. Pixel Normalization

Pixel values originally range from 0 to 255. They are divided by 255 to normalize them to the `[0, 1]` range.

Normalization is important because it keeps the input values within a consistent range, helps stabilize gradient-based optimization, and makes training more effective.

The same normalization procedure is applied to both training and test images.

### 3. Dataset Preparation

A custom PyTorch `Dataset` class is implemented to prepare the images as floating-point tensors.

The labels are retained separately for later clustering evaluation and visualization, but they are not used as training targets.

The Autoencoder learns to reconstruct its input images without requiring class labels.

## Autoencoder Architecture

The project implements a fully connected Autoencoder consisting of two main components: an encoder and a decoder.

The encoder compresses the original image into a lower-dimensional latent representation, while the decoder reconstructs the image from that representation.

### 1. Encoder

The encoder consists of three fully connected layers:

| Layer | Configuration |
|---|---|
| Linear | `784 → 256` |
| ReLU | Activation function |
| Linear | `256 → 64` |
| ReLU | Activation function |
| Linear | `64 → 16` |

The encoder reduces the original 784-dimensional input into a compact 16-dimensional representation.

### 2. Decoder

The decoder reconstructs the original image from the latent representation.

| Layer | Configuration |
|---|---|
| Linear | `16 → 64` |
| ReLU | Activation function |
| Linear | `64 → 256` |
| ReLU | Activation function |
| Linear | `256 → 784` |
| Sigmoid | Output activation |

The final Sigmoid activation constrains the reconstructed pixel values to the `[0, 1]` range.

The 16-dimensional latent space provides a compressed representation of each image, which is subsequently used for clustering and visualization.

## Training Configuration

The Autoencoder is trained using Mean Squared Error (MSE) as the reconstruction loss and AdamW as the optimization algorithm.

The notebook uses the following configuration:

| Hyperparameter | Value |
|---|---|
| Framework | PyTorch |
| Input dimension | 784 |
| Latent dimension | 16 |
| Batch size | 64 |
| Optimizer | AdamW |
| First learning rate | 0.001 |
| Second learning rate | 0.0001 |
| Loss function | Mean Squared Error (MSE) |
| First training phase | 30 epochs |
| Second training phase | 20 epochs |
| Total epochs | 50 |
| Random seed | 0 |
| Device | CUDA if available, otherwise CPU |

Training is performed in two consecutive phases.

The first phase uses a learning rate of `0.001` for 30 epochs. The second phase continues training for another 20 epochs with a reduced learning rate of `0.0001`.

This allows the model to continue optimizing its reconstruction performance with smaller parameter updates.

The checkpoint with the lowest observed test reconstruction loss is saved as `Autoencoder.pt`.

### Training Loss

Training and test reconstruction losses are recorded after each epoch to monitor the model's learning progress.

![Training and test reconstruction loss](figs/loss_history.png)

### Image Reconstruction

To evaluate reconstruction quality, five test images are selected and passed through the trained Autoencoder.

The original images are displayed alongside their reconstructed versions, allowing visual comparison of the information preserved by the 16-dimensional latent representation.

![Original and reconstructed Fashion-MNIST images](figs/reconstructions.png)

## Evaluation Metrics

The learned latent representations are evaluated using unsupervised clustering.

The evaluation process consists of encoding the test images, applying K-Means, visualizing the resulting clusters, and comparing clustering performance against the original pixel space.

Two clustering metrics are implemented in the notebook:

- **Adjusted Rand Index (ARI):** Measures the agreement between predicted clusters and true labels, adjusted for chance. Higher values indicate better agreement.
- **Adjusted Mutual Information (AMI):** Measures the shared information between predicted clusters and true labels, adjusted for chance. Higher values indicate better agreement.

These metrics are used to compare the Autoencoder representation with the original raw pixel representation.

## Experimental Results

### 1. Latent Feature Extraction

After training, the encoder is used to transform all test images into 16-dimensional feature vectors.

Instead of clustering the original 784 pixel values, K-Means operates on the compressed representations learned by the Autoencoder.

### 2. K-Means Clustering

K-Means is applied with `K = 10`, corresponding to the ten Fashion-MNIST classes.

The predicted cluster assignments are compared with the original class labels using confusion matrices.

**Autoencoder latent representations**

![Autoencoder clustering confusion matrix](figs/confusion_autoencoder.png)

**Raw pixel representations**

![Raw pixel clustering confusion matrix](figs/confusion_raw_pixels.png)

The confusion matrices help analyze how the predicted clusters correspond to the original classes and which classes are more frequently grouped together.

### 3. t-SNE Visualization

t-SNE is used to reduce the feature representations to two dimensions for visualization.

The resulting plots are displayed using two different color schemes:

- Original Fashion-MNIST class labels.
- K-Means predicted cluster assignments.

**Autoencoder latent representations**

![Autoencoder latent space colored by true labels](figs/tsne_labels_autoencoder.png)

![Autoencoder latent space colored by predicted clusters](figs/tsne_clusters_autoencoder.png)

**Raw pixel representations**

![Raw pixel space colored by true labels](figs/tsne_labels_raw_pixels.png)

![Raw pixel space colored by predicted clusters](figs/tsne_clusters_raw_pixels.png)

These visualizations provide a qualitative comparison of the structures captured in the learned latent space and the original pixel space.

### 4. Clustering Performance Comparison

The following table compares the clustering results obtained from the Autoencoder latent representations and the original raw pixel values.

| Metric | With Autoencoder | Without Autoencoder |
|---|---:|---:|
| Adjusted Rand Index (ARI) | **0.3542** | 0.3426 |
| Adjusted Mutual Information (AMI) | **0.5366** | 0.5021 |

The results show that clustering in the Autoencoder latent space achieves better scores for both reported metrics.

The ARI improves from `0.3426` to `0.3542`, while the AMI increases from `0.5021` to `0.5366`.

These results suggest that the Autoencoder learns a representation that is more suitable for the clustering experiment than the original raw pixel space.

## Modular Implementation

In addition to the notebook, the project provides a modular implementation designed to separate the different responsibilities of the Autoencoder pipeline.

The `src/` directory contains:

- `config.py` — loading and managing experiment configurations.
- `data.py` — dataset loading and preprocessing.
- `model.py` — Autoencoder architecture definition.
- `training.py` — model training and validation routines.
- `utils.py` — supporting utility functions.

The `scripts/` directory contains:

- `train.py` — entry point for training the Autoencoder.
- `evaluate.py` — entry point for evaluating the trained model.

The experiment settings are managed through `configs/config.yaml`, allowing training and evaluation settings to be adjusted without modifying the main implementation.

## Installation and Usage

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Place the Fashion-MNIST CSV files in the following locations:

```text
data/fashion-mnist_train.csv
data/fashion-mnist_test.csv
```

Run the modular training pipeline:

```bash
python scripts/train.py
```

Evaluate the trained model:

```bash
python scripts/evaluate.py
```

Alternatively, open the complete exploratory notebook:

```text
notebooks/AutoEncoder-Fashion-MNIST.ipynb
```

using Jupyter Notebook, JupyterLab, or another compatible notebook environment.

## Notes

- The project is an educational implementation developed as part of a Neural Networks and Deep Learning course.
- The Autoencoder is trained without using class labels.
- The learned latent representation has 16 dimensions, compared with the original 784-dimensional pixel input.
- K-Means clustering uses ten clusters for both the Autoencoder and raw pixel experiments.
- t-SNE is used for visualization and does not participate in the clustering process.
- The notebook includes custom implementations of clustering evaluation metrics.
- The dataset, saved model checkpoints, and generated reports are excluded from version control through `.gitignore`.
- The notebook and modular implementation are both included in the repository.

---

**Part of my Neural Networks & Deep Learning coursework.**