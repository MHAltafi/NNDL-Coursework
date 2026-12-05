# Improving VAE Performance with VampPrior

This project compares a standard Gaussian variational autoencoder (VAE) with a VAE that learns its latent prior on **Dynamic MNIST**. Both models are trained with 2- and 40-dimensional latent spaces. The 2D runs make the latent geometry visible; the 40D runs are used to compare generation, latent activity, and estimated likelihood.

The learnable prior is inspired by Jakub M. Tomczak and Max Welling, [*VAE with a VampPrior*](https://proceedings.mlr.press/v84/tomczak18a.html) (AISTATS 2018). This implementation uses a single stochastic latent layer and learns a mixture prior from encoded pseudo-inputs.

## Highlights

- Models handwritten digits using dynamically binarized MNIST.
- Compares a fixed standard Gaussian prior with a learned VampPrior.
- Builds the mixture prior from 500 trainable pseudo-inputs.
- Trains both variants with 2D and 40D latent spaces.
- Tracks reconstruction BCE, KL divergence, and total loss over 50 epochs.
- Visualizes class-colored posterior means and prior locations in 2D.
- Compares eight prior-generated images per 40D model.
- Measures latent activity and estimates negative log-likelihood with 100 importance samples per image.
- Uses PCA traversals and decoded pseudo-input prototypes to inspect the latent space.
- Keeps experiment settings, diagnostics, and plots in one notebook.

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

The notebook uses the standard `torchvision.datasets.MNIST` split: **60,000 training images** and **10,000 test images**, each a 28 × 28 grayscale handwritten digit. It does not create a separate validation split. The official test loader is used for per-epoch validation, checkpoint selection, and post-training evaluation.

`ToTensor()` converts grayscale intensities to values in `[0, 1]`. Each time an image is loaded, `torch.bernoulli` draws a fresh binary value for each pixel using its intensity as the probability. The same transform is applied to both splits. This retains grayscale information as sampling probabilities and exposes the model to multiple binary realizations of each digit, rather than fixing one binarization per image. The binary targets also match the decoder's Bernoulli likelihood. Images are flattened to 784 features for the fully connected models. Labels are used for visualization, not training.

**Example dynamically binarized digits**

![Ten dynamically binarized MNIST images with digit labels](figs/dynamic-mnist.png)

## Model Architectures

Both models use a diagonal Gaussian encoder, reparameterized latent samples, and a sigmoid decoder that outputs one Bernoulli probability per pixel. Hidden layers use ReLU. In the layer sizes below, `d` is the latent dimension.

### Simple VAE

- **Encoder:** `784 → 400`, then separate `400 → d` heads for the mean and log-variance.
- **Decoder:** `d → 400 → 784`.
- **Prior:** fixed standard Gaussian, $p(z)=\mathcal{N}(0,I)$.

### VampPrior VAE

- **Encoder:** `784 → 400 → 400`, then separate `400 → d` heads for the mean and log-variance.
- **Decoder:** `d → 400 → 400 → 784`.
- **Prior:** an equally weighted mixture of 500 diagonal Gaussians. Each component is the encoder posterior of a learned pseudo-input. The pseudo-inputs are produced by a bias-free linear layer applied to one-hot vectors, followed by a sigmoid; they are optimized jointly with the encoder and decoder.

$$
p_\phi(z)=\frac{1}{500}\sum_{k=1}^{500}q_\phi(z\mid u_k)
$$

### Training objective

Both models minimize the negative evidence lower bound (negative ELBO): a reconstruction term plus a KL regularizer. The reconstruction term rewards assigning high probability to the observed binary pixels. The KL term discourages each image's approximate posterior from moving too far from the prior used to generate new samples.

$$
\mathcal{L}(x)=-\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]
+ D_{\mathrm{KL}}\!\left(q_\phi(z\mid x)\,\Vert\,p(z)\right)
$$

The Simple VAE uses a closed-form Gaussian KL. VampPrior estimates the KL using the reparameterized sample for each image: it evaluates `log q(z|x) - log p(z)` and uses `logsumexp` to evaluate the mixture density. A mixture can place probability mass in several regions of latent space, giving it more flexibility to follow the aggregate posterior than a fixed Gaussian.

## Training Configuration

| Configuration | Value |
|---|---|
| Framework | PyTorch and torchvision |
| Batch size | 256 |
| Optimizer | Adam |
| Learning rate | `0.01` for Simple VAE; `0.001` for VampPrior VAE |
| Epochs | 50 per run |
| Seed | `0`, reset before each run |
| Device | CUDA if available, otherwise CPU |
| Latent dimensions | 2 and 40 |
| Checkpoint selection | Lowest total loss on the loader used for validation |

## Evaluation Metrics

- **Reconstruction BCE:** binary cross-entropy summed over all 784 pixels and averaged across images.
- **KL divergence:** closed-form for the Gaussian baseline; estimated from sampled latent codes for VampPrior. The notebook tracks this separately from reconstruction BCE.
- **Total loss:** the sum of reconstruction BCE and KL divergence, reported per image for training and validation.
- **Active latent dimensions:** number of coordinates whose encoder means have variance greater than `0.01` across evaluation images. This is a threshold-based proxy for latent usage, not a direct test of collapse or disentanglement.
- **Estimated negative log-likelihood (NLL):** draws 100 latent samples per image from the encoder posterior. It computes each importance weight as $p_\theta(x\mid z)p(z)/q_\phi(z\mid x)$, takes the log of the mean weight using `logsumexp`, and reports the negative average across images in nats per image. Lower is better. The notebook trains on the ELBO because the marginal likelihood requires integrating over the latent space and is not available in closed form here. Prior-sample Monte Carlo and annealed importance sampling are other ways to estimate it; the notebook uses posterior-proposal importance sampling.

## Experimental Results

| Model | Latent dim. | Trainable params | Best validation loss ↓ | Estimated NLL ↓ | Active dimensions |
|---|---:|---:|---:|---:|---:|
| Simple VAE | 2 | 631,188 | 151.2 | — | — |
| VampPrior VAE | 2 | 1,343,988 | 137.1 | — | — |
| Simple VAE | 40 | 676,864 | 108.7 | 101.36 | 14 / 40 |
| VampPrior VAE | 40 | 1,389,664 | 94.34 | 90.05 | 40 / 40 |

Validation losses are the minima from the notebook's printed epoch logs. NLL and activity were computed only for the 40D models, using the in-memory models after training. In this run, moving from 2D to 40D lowered the total loss for both variants. The VampPrior variant reached lower losses at both sizes and had an estimated NLL **11.31 nats per image lower** than the baseline at 40D.

These are single-seed results. The VampPrior model also has deeper networks and uses a different learning rate, so the comparison does not isolate the effect of the prior. The same data split was used for checkpoint selection and evaluation, and fresh binarization on each pass makes the metrics stochastic.

### Loss curves

In 2D, VampPrior achieves lower reconstruction and total losses even though its KL term ends higher than the baseline's. In 40D, VampPrior starts with a higher total loss, then overtakes the baseline as its reconstruction loss continues to fall.

**2D latent space**

![2D comparison of total loss, reconstruction BCE, and KL divergence](figs/loss-comparison-2d.png)

**40D latent space**

![40D comparison of total loss, reconstruction BCE, and KL divergence](figs/loss-comparison-40d.png)

### 2D latent space and prior alignment

Each point is an encoder posterior **mean**, colored by digit class. Both models show class-related structure with overlap. The VampPrior codes occupy a wider coordinate range, and some of its component centers extend into regions occupied by digit groups away from the origin. The overlays show only locations: the baseline circle is a radius-2 reference for the fixed Gaussian, while the crosses mark VampPrior component means. They are not density contours and do not quantify prior–posterior agreement.

![Class-colored posterior means for the two 2D models](figs/latent-means-2d.png)

![Posterior means overlaid with a Gaussian reference circle and learned mixture centers](figs/prior-posterior-2d.png)

### Samples from the 40D priors

The baseline samples directly from the standard Gaussian. VampPrior chooses a mixture component uniformly and samples from its Gaussian. The grids show decoded pixel probabilities. In these eight-image grids, the VampPrior digits are generally more recognizable, while several baseline outputs are more ambiguous. This is a qualitative comparison of a small sample, not a quantitative image-quality score.

![Eight samples from the 40D Simple VAE](figs/samples-simple-40d.png)

![Eight samples from the 40D VampPrior VAE](figs/samples-vampprior-40d.png)

### Posterior collapse and latent activity

Posterior collapse occurs when the encoder carries little or no input-specific information in some or all latent coordinates. If the decoder can reconstruct adequately without using those coordinates, minimizing the KL penalty can favor posteriors that are close to the prior and barely change with the input. In the 40D runs, **14 of 40** Simple VAE coordinates and **40 of 40** VampPrior coordinates pass the notebook's variance threshold. This suggests broader latent usage in the VampPrior run; it does not establish that every coordinate encodes distinct or useful information.

### PCA latent traversals

For each model, PCA is fitted to the encoder means on the evaluation split. Starting from the mean code, the notebook decodes ten equally spaced points along each of the top two principal directions, from −2 to +2 standard deviations along that direction. The traversals show changes in stroke shape and apparent digit identity. For example, the second 40D VampPrior direction moves from 3-like forms toward 9-like forms. A principal direction can mix several changes, so smooth transitions are not evidence of disentanglement.

<details>
<summary>View PCA traversals for all four runs</summary>

**Simple VAE · 2D**

![2D Simple VAE traversal along PC1](figs/traversal-simple-2d-pc1.png)
![2D Simple VAE traversal along PC2](figs/traversal-simple-2d-pc2.png)

**VampPrior VAE · 2D**

![2D VampPrior traversal along PC1](figs/traversal-vampprior-2d-pc1.png)
![2D VampPrior traversal along PC2](figs/traversal-vampprior-2d-pc2.png)

**Simple VAE · 40D**

![40D Simple VAE traversal along PC1](figs/traversal-simple-40d-pc1.png)
![40D Simple VAE traversal along PC2](figs/traversal-simple-40d-pc2.png)

**VampPrior VAE · 40D**

![40D VampPrior traversal along PC1](figs/traversal-vampprior-40d-pc1.png)
![40D VampPrior traversal along PC2](figs/traversal-vampprior-40d-pc2.png)

</details>

### Pseudo-inputs and decoded prototypes

The top row shows the first ten learned pseudo-inputs from the 40D VampPrior. The bottom row shows the decoder output at the latent mean obtained by encoding each pseudo-input. The raw pseudo-inputs look noisy, but their decoded means often resemble recognizable digits. The pseudo-inputs are not meant to be generated images; their job is to position and shape the Gaussian components of the latent prior through the encoder.

![Ten learned pseudo-inputs above their decoded latent-mean prototypes](figs/pseudo-inputs-40d.png)

## Modular Implementation

The modular implementation separates the workflow into reusable components:

- `config.py` loads the YAML configuration and resolves project paths.
- `data.py` downloads or caches MNIST, applies dynamic binarization, and creates the training and test DataLoaders.
- `models.py` defines the Simple VAE and VampPrior VAE architectures, including configurable latent dimensions, and provides the model factory.
- `training.py` implements the training and validation loops, tracks reconstruction and KL losses, and saves the best validation checkpoint.
- `utils.py` provides reproducibility helpers, device selection, metric tracking, and checkpoint serialization.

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
python scripts/evaluate.py models/simple_vae.pt --config configs/config.yaml
```

The exploratory notebook contains the original experiments, including preprocessing, architecture definitions, training, and evaluation.

## Notes

- The dataset download, model checkpoints, and CSV histories are generated artifacts, not required to view this README or its figures.
- The notebook uses the official MNIST test split for validation as well as evaluation; the reported metrics are not from an independent holdout.
- The `.gitignore` ignores generated data, model checkpoints, reports, Python cache files, and notebook checkpoints. The configuration, source code, scripts, notebook, README, requirements file, and `figs/` visualizations remain trackable.

---

**Part of my Neural Networks & Deep Learning coursework.**
