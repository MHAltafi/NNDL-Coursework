# Cattle Re-Identification using ResNet-50, BoTNet-50, and BoTNet with Counterfactual Attention

This project tests whether counterfactual attention improves identification of individual Holstein-Friesian cattle from overhead images. It trains three models from scratch on FriesianCattle2017: a convolutional ResNet-50 baseline, a standard BoTNet-50, and a BoTNet-50 with Counterfactual Attention Learning (CAL). All three are evaluated on the same held-out images, and the two BoTNet variants are compared using attention overlays on the same examples.

The experiment is inspired by Zhihao Xu et al., [*Optimized BottleNet Transformer model with Graph Sampling and Counterfactual Attention for cow individual identification*](https://doi.org/10.1016/j.compag.2024.108703) (2024). This notebook adapts the BoTNet and counterfactual attention approach to **closed-set classification**: it predicts the identity from a fixed set of known cattle rather than retrieving matches or recognizing unseen identities. It uses a stratified 80/20 image split and cross-entropy training without Graph Sampling.

## Highlights

- Uses 851 images of 57 cattle from FriesianCattle2017 after filtering out identities with fewer than five JPEGs.
- Uses a stratified 80/20 image split and training-only crop and flip augmentation.
- Trains ResNet-50 and both BoTNet-50 variants from scratch, without ImageNet weights.
- Replaces the final ResNet stage’s spatial convolutions with four-head self-attention and learned relative position embeddings.
- Compares attention overlays for the same three test images before and after introducing CAL.
- Reports **85.96%** held-out accuracy for ResNet-50, **89.47%** for standard BoTNet, and **88.89%** for BoTNet+CAL at their lowest-loss checkpoints.
- Finds more localized CAL overlays in the examples shown, but no overall accuracy gain over standard BoTNet. Also compares the two BoTNet variants on identities with few held-out images.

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

[FriesianCattle2017](https://data.bris.ac.uk/data/dataset/2yizcfbkuv4352pzc32n54371r) contains overhead images of individual cattle. Coat markings are potential identity cues, but the images also contain pen infrastructure and sometimes other cows. The notebook first counts files in each raw identity folder, then uses only `.jpg` files and retains identities with at least five JPEGs. The raw chart counts all regular files, not just the JPEGs used for training.

**Raw file counts by cattle identity**

![Bar chart of raw file counts by FriesianCattle2017 identity](figs/raw-class-distribution.png)

**Overhead images from six cattle identities**

![Six example images showing cattle, coat markings, and their surroundings](figs/cattle-samples.png)

All images are converted to RGB and resized to **192 × 384** (height × width). Training images are padded by 10 pixels and randomly cropped back to the target size, then randomly flipped horizontally and vertically. The crop shifts the framing; the flips vary image orientation. Evaluation images are resized but not randomly augmented. Both splits use the same channel normalization: mean `[0.3490, 0.3520, 0.3349]`, standard deviation `[0.3106, 0.3135, 0.3148]`. The notebook estimates moments from training images resized to 224 × 224; these are the hard-coded values actually used, not a recomputation at the final resolution.

Filtering removes the sparsest identities, but does not balance the remaining classes. A class-balanced sampler or a weighted loss could give rare identities more influence, and collecting additional images across different sessions would be more informative than repeating the same frames. The notebook does not test these alternatives.

### Train and test split

The notebook uses `train_test_split` with `test_size=0.2`, `stratify=labels`, and `random_state=0`. The same **57 identities** appear in both partitions: **680 training images** and **171 test images**. Training batches contain up to 32 shuffled images; test batches contain up to 64 images without shuffling.

**Train and test counts for the 57 retained identities**

![Stacked bars showing how each retained identity is represented in the train and test splits](figs/split-class-distribution.png)

This notebook uses neither Graph Sampling nor a metric-learning objective; it uses a stratified image split and cross-entropy classification.

## Model Architectures

| Model | Architecture and inference |
|---|---|
| **ResNet-50** | Torchvision’s convolutional bottleneck network with a 57-class linear head. Residual shortcuts let blocks learn changes to their inputs, making deep networks easier to optimize. ResNet is commonly used for classification and as a backbone for detection and segmentation. |
| **BoTNet-50** | Keeps the ResNet stem and first three residual stages. In all three bottlenecks of the final stage, four-head global self-attention replaces the middle 3 × 3 convolution. Learned relative row and column embeddings add position information. The first attention block downsamples before attention, producing a **6 × 12** feature grid. Global average pooling and a linear layer predict the identity. |
| **BoTNet-50 + CAL** | Uses the same backbone and classifier but gates the final feature map with spatial attention before pooling. Only the learned, or *factual*, gate is used for the main inference path. |

### Counterfactual attention

The final attention block stores its attention tensor during the forward pass. To build the factual gate, the notebook averages over heads and query positions to obtain the attention **received** at each spatial location, then min–max scales the result per image. It multiplies the final features by this gate. A second branch instead scales the same features with an independent uniform random spatial gate.

The same classifier processes both feature maps. With λ = 1, the training objective is `CE(factual_logits, labels) + CE(factual_logits - counterfactual_logits, labels)`. The second term scores the difference in logits against the true labels; it is not an entropy computed between two probability distributions. The plotted loss for CAL is factual cross-entropy, not the combined training objective.

## Training Configuration

| Configuration | Value |
|---|---|
| Framework | PyTorch and torchvision |
| Device | CUDA if available; otherwise CPU |
| Initialization | No pretrained weights |
| Optimizer | Adam at `1e-4` |
| Batch size | 32 for training; 64 for evaluation |
| Epochs | 30 per model |
| Standard objective | Cross-entropy over the 57 identities |
| CAL objective | Factual cross-entropy plus counterfactual logit-difference cross-entropy, with `λ = 1` |
| Checkpoint selection | Lowest cross-entropy on the held-out split |

## Evaluation Metrics

- **Cross-entropy:** Mean classification loss over images. For CAL, the reported loss uses factual logits only, unless the factual gate is explicitly bypassed. It is not the combined training objective.
- **Top-1 accuracy:** Fraction of images whose highest-logit identity matches the label.
- **Per-identity accuracy:** The diagonal count divided by the row total in the confusion matrix. This is class recall; identities with only one or two held-out images are especially sensitive to a single prediction.
- **Attention overlays:** Qualitative comparisons of spatial attention on the same images. The overlays do not measure localization accuracy or prove that a highlighted region caused a prediction.

## Experimental Results

### Held-out identity classification

| Model or inference path | Epoch | Held-out cross-entropy | Top-1 accuracy |
|---|---:|---:|---:|
| ResNet-50, lowest-loss checkpoint | 29 | 0.4766 | 85.96% |
| ResNet-50, last epoch | 30 | 0.5858 | 84.21% |
| Standard BoTNet-50, lowest-loss checkpoint and final epoch | 30 | 0.3943 | **89.47%** |
| BoTNet-50 + CAL, lowest-loss checkpoint with factual gate | 29 | 0.4065 | **88.89%** |
| Same CAL checkpoint, factual gate bypassed | 29 | 0.4289 | 88.30% |
| BoTNet-50 + CAL, last epoch with factual gate | 30 | 0.4248 | 88.89% |

**ResNet-50 training and held-out loss and accuracy**

![Loss and accuracy curves for the 30-epoch ResNet-50 baseline](figs/resnet-training.png)

**Standard BoTNet-50 training and held-out loss and accuracy**

![Loss and accuracy curves for the standard BoTNet-50 run](figs/botnet-training.png)

**BoTNet-50 + CAL factual-path training and held-out metrics**

![Factual cross-entropy and top-1 accuracy over 30 CAL training epochs](figs/cal-training.png)

Standard BoTNet finished **3.51 percentage points** ahead of ResNet-50 when comparing their lowest-loss checkpoints (**153 vs. 147 correct out of 171**). At epoch 30 for both models, the gap was **5.26 percentage points** (**153 vs. 144 correct**). Standard BoTNet also led CAL by **one correct image**. Within the selected CAL checkpoint, using the factual gate gained one correct prediction in aggregate over bypassing it. These results describe one run on a shared split; they do not establish that either architecture is consistently better across seeds or capture settings.

### What the attention overlays show

The visualizer selects the same three images from the first test batch, reverses normalization, and bilinearly upsamples the 6 × 12 attention grid to image size. For standard BoTNet the overlay is a visualization of received attention only; it is not a gate in that model’s classification path. For CAL the overlay visualizes the factual gate that weights features before classification.

**Standard BoTNet-50 received-attention overlays**

![Standard BoTNet attention overlays for test identities 56, 40, and 9](figs/botnet-attention.png)

**BoTNet-50 + CAL factual gates at the last epoch**

![Last-epoch CAL factual gates over the same three test images](figs/cal-last-epoch-attention.png)

**BoTNet-50 + CAL factual gates at the lowest-loss checkpoint**

![CAL factual gates over the same test images at the lowest-loss checkpoint](figs/cal-best-checkpoint-attention.png)

CAL produced sharper hotspots in these examples, including on the cow’s body for identity 9. It did not remove background attention: for identity 56, a bright response falls on the pale barrier as well as on part of the cow near the lower-left edge. That makes identity 56 a useful candidate for a background-reliance test, but the overlay alone cannot show that the barrier drove the prediction. Comparing predictions after masking or replacing the background would test that claim more directly. All three displayed images are classified correctly by the shown models.

### Identities with scarce test data

The notebook uses confusion-matrix rows to compare standard BoTNet and factual-path CAL on **32 identities with only one or two test images**. CAL was more accurate on **4** identities, standard BoTNet on **2**, and they tied on **26**. A single image changes per-class accuracy by 50 or 100 percentage points in this subset, so these differences are descriptive, not evidence of statistical significance. This comparison does not include ResNet-50 and uses low **test** support as its criterion, not a threshold on training counts.

## Modular Implementation

The modular implementation separates the workflow into reusable components:

- `config.py` loads the YAML configuration from `configs/config.yaml`.
- `data.py` filters the cattle identities, creates the stratified train/test split, applies the configured transforms, and creates the DataLoaders.
- `models.py` defines the ResNet-50, BoTNet-50, MHSA, and Counterfactual Attention architectures, and provides the model factory.
- `training.py` implements standard and CAL training/validation loops and saves the best validation-loss checkpoint in `models/`.
- `utils.py` provides reproducibility helpers, device selection, and checkpoint serialization.

The `scripts/` directory contains separate training and evaluation entry points, while `configs/config.yaml` stores experiment settings.

## Installation and Usage

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run training:

```bash
python scripts/train.py --config configs/config.yaml --model botnet
```

Run ResNet-50 training:

```bash
python scripts/train.py --config configs/config.yaml --model resnet50
```

Run BoTNet-50 with Counterfactual Attention training:

```bash
python scripts/train.py --config configs/config.yaml --model botnet --cal
```

Evaluate a checkpoint:

```bash
python scripts/evaluate.py --config configs/config.yaml --checkpoint BotNet50.pt
```

For a CAL checkpoint, add `--cal`:

```bash
python scripts/evaluate.py --config configs/config.yaml --checkpoint BotNet50CAL_effect_state.pt --cal
```

Training saves the best checkpoint selected by validation loss in `models/`. Evaluation writes the confusion matrix to `reports/confusion_matrix.csv`.

## Notes

- **Checkpoint selection and held-out evaluation share the same split.** The notebook calls the 20% partition both test and validation. It selects checkpoints by the lowest held-out loss and reports accuracy on those same images, so these are not results from an untouched final test set.
- **Last epoch vs. best checkpoint.** ResNet-50 and BoTNet+CAL reach their lowest held-out loss at epoch 29; standard BoTNet does so at epoch 30. ResNet-50’s accuracy drops at epoch 30. CAL’s factual-path accuracy is unchanged to the reported precision, but its loss and attention maps differ.
- **Image-level split.** Stratification balances identity proportions approximately, but does not isolate capture sessions, cameras, or correlated frames. The results do not establish generalization to new settings or unseen cows.
- **Attention is not a causal explanation.** Each overlay is scaled per image, so its colors show relative spatial contrast, not directly comparable raw attention strength. The notebook prints the raw attention range above each image.
- **Curve indexing.** The ResNet-50 and standard BoTNet plots label the first epoch as `0`, while their training logs and the table above use one-based epoch numbers.
- **ResNet warm-up.** The separate one-epoch ResNet warm-up does not supply weights to either BoTNet run. BoTNet training was observed to be faster in wall-clock time afterward, but no weights are transferred, so this is a timing observation, not a shared initialization.

---

**Part of my Neural Networks & Deep Learning coursework.**
