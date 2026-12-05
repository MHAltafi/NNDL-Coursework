# GAN Data Augmentation for Fashion-MNIST Classification

This project tests whether synthetic images help a classifier when labeled training data is scarce. A single class-conditional GAN is trained on a balanced subset of Fashion-MNIST. Two fresh LeNet-5 classifiers are then trained: one on real images only and one on the same real images plus GAN-generated images. Both are evaluated on the same 1,500 real images.

The experiment is inspired by Yang et al., [*Data Augmentation Based on Generative Adversarial Network with Mixed Attention Mechanism*](https://doi.org/10.3390/electronics11111718) (2022). This notebook adapts the mixed-attention approach to Fashion-MNIST using a conditional generator, a projection critic, and a Wasserstein objective with gradient penalty.

## Highlights

- Creates two disjoint, class-balanced Fashion-MNIST subsets of 5,000 images each.
- Trains one conditional GAN to generate images for all ten classes.
- Combines spatial self-attention and squeeze-and-excitation channel attention.
- Uses a spectrally normalized projection critic with 256-dimensional class embeddings.
- Trains with WGAN-GP, a critic-score drift penalty, and an explicit critic embedding penalty.
- Tracks losses, critic scores, penalties, and learning rates over 4,000 critic updates.
- Compares generator progress using the same noise and labels at five steps.
- Adds 14,000 synthetic images to the 3,500-image classifier training set.
- Compares final accuracy, macro F1, per-class F1, and row-normalized confusion matrices.
- Keeps the data pipeline, models, training settings, and visualizations in one notebook.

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

Fashion-MNIST contains 28 × 28 grayscale images from ten clothing and accessory classes. The notebook loads the official 60,000-image **training** split through torchvision. It takes the first 500 examples encountered per class for the GAN and the next 500 per class for the classifier. The two resulting pools are disjoint, and their training loaders shuffle batches.

| Partition | Images | How it is used |
|---|---:|---|
| GAN training subset | 5,000 | 500 real images per class |
| Baseline classifier training set | 3,500 | Seeded random split of the classifier pool |
| Shared classifier test set | 1,500 | Rest of the classifier pool; real images only |
| Synthetic augmentation | 14,000 | 1,400 generated images per class |
| Augmented classifier training set | 17,500 | Same 3,500 real images plus all 14,000 synthetic images |

The classifier split uses `random_split` with seed 42; it is not stratified. The official Fashion-MNIST test split is not used. Real images are transformed with `ToTensor()` and `Normalize((0.5,), (0.5,))` to map pixel values to `[-1, 1]`. The generator's `Tanh` output is already in that range. Synthetic images are generated in evaluation mode from fresh standard-normal noise, assigned the conditioning label, and concatenated with the same real training images.

**Real samples — five per class, in label order**

![Fashion-MNIST training grid with five real images per class](figs/real-fashion-mnist.png)

## Model Architectures

### Mixed attention

- **Self-attention:** Three 1 × 1 convolutions produce queries, keys, and values. Queries and keys use `C/8` channels; values use `C`. With `N = H × W`, a softmax over the `N × N` spatial score matrix supplies the weights used to mix values. The result enters a residual connection through a learned scalar initialized to zero.
- **Channel attention:** Global average pooling produces one value per channel. A `C → C/8 → C` MLP with ReLU and sigmoid produces the channel gates inside each mixed block. The gated feature map also enters a residual connection through a learned scalar initialized to zero.
- Each mixed block applies **self-attention first**, then **channel attention**, preserving the feature-map shape.

### Conditional generator

The generator concatenates 100-dimensional standard-normal noise with a learned 100-dimensional class embedding. A linear layer maps the resulting vector to a `256 × 7 × 7` feature map.

| Stage | Operation | Output shape (C × H × W) |
|---|---|---|
| Upsampling 1 | Transposed convolution `(k=4, s=2, p=1)`, BatchNorm, ReLU, mixed attention | `128 × 14 × 14` |
| Upsampling 2 | Transposed convolution `(k=4, s=2, p=1)`, BatchNorm, ReLU | `64 × 28 × 28` |
| Image head | Convolution `(k=3, s=1, p=1)`, Tanh | `1 × 28 × 28` |

### Projection discriminator (critic)

The critic uses three `4 × 4` convolutions with stride 2 and padding 1, progressing through `64 × 14 × 14`, `128 × 7 × 7`, and `256 × 3 × 3`. Each convolution is followed by LeakyReLU with slope `0.2`; mixed attention follows the first activation. Spectral normalization is applied to the three main critic convolutions, the class embedding, and the scalar output layer. It controls the scale of these weights by normalizing them by an estimate of their largest singular value.

Spatial sum pooling gives a 256-dimensional image feature vector. The final raw score is a label-independent linear score from that vector plus its dot product with the matching 256-dimensional class embedding. The score is not a probability.

### LeNet-5 classifier

The classifier uses `1 → 6 → 16` channels in two `5 × 5` convolutions with stride 1 and padding 2 and 0, respectively. Each is followed by ReLU and `2 × 2` average pooling with stride 2. The resulting `16 × 5 × 5` feature map is flattened and passed through `400 → 120 → 84 → 10` fully connected layers, with ReLU between layers. The output is ten raw logits. Both runs use the same architecture (61,706 trainable parameters).

## Training Configuration

| Configuration | Value |
|---|---|
| Framework | PyTorch and torchvision |
| Seed | `42` |
| Device | CUDA if available; otherwise CPU |
| Batch size | 64 for GAN and classifier loaders |
| GAN optimizer | Adam, betas `(0.0, 0.9)` |
| Initial learning rates | Generator `0.0002`; critic `0.0004` |
| GAN learning-rate schedule | `ExponentialLR`, gamma `0.95`, applied every 100 critic steps |
| GAN update budget | 4,000 critic steps; one generator update every five critic steps (800 generator updates) |
| GAN monitoring | 8 fixed samples per class; shown at steps 0, 1,000, 2,000, 3,000, and 4,000 |
| Classifier training | Adam at `0.001`, cross-entropy, 15 epochs per run |

The GAN optimizers use one parameter group per model, with no optimizer weight decay. The critic training loss adds a separate embedding penalty. During each critic update, generated images use the real batch labels and are detached from the generator. The generator's own update uses fresh noise and randomly sampled labels.

### GAN objective

The critic minimizes the mean fake score minus the mean real score, plus three regularizers:

- **Gradient penalty (`10.0`):** interpolates between real and generated images and penalizes squared deviation of the critic's input-gradient norm from 1. Interpolates use the real labels.
- **Drift (`0.001`):** applies to the average of the mean squared real and fake scores. The score gap alone is unchanged if both sets of scores shift by the same constant; drift penalizes large absolute scores and discourages that shift.
- **Embedding L2 (`0.001`):** multiplies the mean squared values of the critic class embedding weights.

The generator minimizes only the negative mean critic score on its generated images.

## Evaluation Metrics

- **Cross-entropy:** per-image mean loss, reported for training and the shared real test set. Augmented training loss includes synthetic samples.
- **Accuracy:** fraction of predictions whose highest-logit class matches the label.
- **Per-class F1:** harmonic mean of precision and recall for each class. **Macro F1** gives each of the ten classes equal weight by averaging their F1 scores.
- **Row-normalized confusion matrix:** each row describes the distribution of predictions for one true class. Diagonal values represent class recall, not precision or F1.
- **GAN diagnostics:** the notebook logs the batch mean real score minus the mean fake score as a Wasserstein estimate, alongside raw gradient penalty, weighted drift, losses, and learning rates. The generator loss trace carries the most recent value between generator updates. The score gap is a training diagnostic, not an independent measure of image quality.

## Experimental Results

### Classifier performance

| Training data | Images | Final train loss ↓ | Final train accuracy ↑ | Final test loss ↓ | Final test accuracy ↑ | Macro F1 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Real only | 3,500 | 0.4353 | 83.77% | **0.5314** | 79.67% | 0.7885 |
| Real + GAN-generated | 17,500 | 0.0946 | 96.86% | 0.5711 | **82.93%** | **0.8338** |

Synthetic augmentation improved final test accuracy by **3.27 percentage points** (**49 more correct predictions out of 1,500**, a **4.10% relative increase**) and raised macro F1 by **0.0453**. Test cross-entropy increased despite better accuracy: the augmented model got more top predictions right but assigned lower probability to the true labels on average in the cross-entropy sense. Training metrics are not directly comparable because the augmented training set includes synthetic images. Both classifiers ran for 15 epochs, so the larger training set also received more optimizer updates. This single run does not isolate the effect of synthetic data from the effect of the larger update budget.

**Real-only training curves**

![LeNet-5 training and test accuracy and loss for real-only training](figs/classifier-baseline-curves.png)

**Real + synthetic training curves**

![LeNet-5 training and test accuracy and loss for augmented training](figs/classifier-augmented-curves.png)

### Class-level effects

The largest F1 gains were for **Shirt (6)**, **Pullover (2)**, and **Coat (4)**. From the rounded row-normalized matrices, the proportion of true Shirts predicted as Pullovers fell from **41% to 6%**, Coats predicted as Pullovers fell from **39% to 8%**, and Shirts predicted as T-shirts/tops fell from **30% to 11%**. Shirt recall rose from **23% to 66%**. These gains were not uniform: more true Pullovers and T-shirts/tops were predicted as Shirts, and Pullover recall fell even as its F1 rose.

![Baseline and augmented row-normalized confusion matrices, alongside per-class F1](figs/classifier-comparison.png)

### GAN training diagnostics

The largest early jumps in the score gap coincide with spikes in gradient penalty, when the critic's gradients on interpolated inputs differ more from the target norm. Those early gap values are less reliable as distance estimates; a small penalty later does not prove that the critic is globally 1-Lipschitz. The initial gap follows the real-score spike more closely than the fake score. Later, both scores fluctuate and sometimes move together, so neither score alone can establish generator improvement. The declining gap and more recognizable images at fixed inputs together give a clearer picture than either signal alone.

A large gap alongside visibly poor images could reflect a critic that genuinely separates real and fake samples, or a critic whose input-gradient norms are poorly controlled. The gradient-penalty trace helps distinguish these possibilities. Later in training, scores vary less overall as both learning rates decay, but the gap and penalty still fluctuate. With no constant-learning-rate or no-drift comparison, the plots do not establish which setting caused the stabilization.

![GAN losses, score gap, stability penalties, critic scores, and learning-rate schedules](figs/gan-training-diagnostics.png)

### Generator progress at fixed inputs

Each grid uses the same 80 noise vectors and labels, with one row per class and eight samples per row. Rows follow Fashion-MNIST label order: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, and Ankle boot.

<details>
<summary>View the five fixed-input grids</summary>

**Step 0 —** Untrained outputs are nearly uniform gray, with no recognizable class structure.

![Fixed-input samples before training](figs/gan-step-0.png)

**Step 1,000 —** Trouser and ankle-boot silhouettes are recognizable; many sandals and bags still look noisy.

![Fixed-input samples at step 1000](figs/gan-step-1000.png)

**Step 2,000 —** Several garments have clearer silhouettes, though tops still look similar and some footwear is fragmentary.

![Fixed-input samples at step 2000](figs/gan-step-2000.png)

**Step 3,000 —** Sneakers and ankle boots show more coherent outlines; some shirt and coat examples remain difficult to distinguish.

![Fixed-input samples at step 3000](figs/gan-step-3000.png)

**Step 4,000 —** Trousers, sneakers, and boots are mostly recognizable, while several sandals and tops still have rough textures or unclear boundaries.

![Fixed-input samples at step 4000](figs/gan-step-4000.png)

</details>

## Modular Implementation

The modular implementation separates the workflow into reusable components:

- `config.py` loads the YAML configuration and resolves project paths.
- `data.py` downloads Fashion-MNIST, applies normalization, creates disjoint GAN and classifier subsets, and builds DataLoaders.
- `models.py` defines the conditional generator, projection discriminator, attention blocks, and LeNet-5 classifier.
- `training.py` implements WGAN-GP and classifier training loops, including gradient penalties, learning-rate scheduling, and metric tracking.
- `utils.py` provides reproducibility helpers, weight initialization, figure output, and checkpoint serialization.

The `scripts/` directory contains separate training and evaluation entry points, while `configs/config.yaml` stores experiment settings and checkpoint paths.

## Installation and Usage

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run training:

```bash
python scripts/train.py --config configs/config.yaml
```

Evaluate the saved classifier checkpoints:

```bash
python scripts/evaluate.py --config configs/config.yaml
```

The exploratory notebook contains the original experiments, including preprocessing, architecture definitions, training, and evaluation.

## Notes

- The reported comparison uses a held-out subset of the official training data, not the official Fashion-MNIST test benchmark.
- No conventional augmentation or matched-update control was run; the result compares only the two configurations shown above.
- Dataset files under `data/`, model checkpoints under `models/`, generated reports under `reports/`, Python caches, and other generated artifacts are ignored by Git. Source code, notebooks, configuration, requirements, README content, and `figs/` remain tracked.

---

**Part of my Neural Networks & Deep Learning coursework.**
