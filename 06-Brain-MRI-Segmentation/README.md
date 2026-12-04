# Brain MRI Tissue Segmentation with PyTorch

This project performs multi-class tissue segmentation on brain MRI volumes from the IBSR dataset. It contains the original exploratory notebook and a modular PyTorch implementation of a two-dimensional M-Net-style convolutional neural network.

The workflow loads NIfTI MRI volumes and segmentation masks, extracts rotated slices along all three anatomical axes, pads them to a common size, divides them into patches, and predicts four segmentation classes: background, cerebrospinal fluid (CSF), gray matter (GM), and white matter (WM).

The dataset is available from the [Internet Brain Segmentation Repository (IBSR)](https://www.nitrc.org/projects/ibsr). The project is based on the paper *Using a patch-wise M-net convolutional neural network for tissue segmentation in brain MRI images* by Nagaraj Yamanakkanavar and Bumshik Lee.

The project includes an exploratory Jupyter notebook and a modular Python implementation for dataset preparation, augmentation, model construction, training, checkpointing, and validation.

## Highlights

- Multi-class brain MRI tissue segmentation.
- NIfTI volume and segmentation-mask loading with NiBabel.
- Slice extraction along axial, coronal, and sagittal axes.
- Rotation, padding, and patch extraction preprocessing.
- Four-class M-Net-style segmentation model.
- LeCun-style initialization for convolutional layers.
- Cross Entropy loss with SGD optimization.
- Mean foreground Dice and class-wise Dice monitoring.
- Evaluation using Dice, Jaccard, precision, and recall.
- Separate modular training and evaluation entry points.

## Project Structure

```text
.
├── configs/
│   └── config.yaml              # Experiment configuration
│
├── data/                        # IBSR NIfTI data (ignored by Git)
│
├── figs/                        # Figures for README
│
├── models/                      # Saved checkpoints (ignored by Git)
├── notebooks/
│   └── Brain-MRI-Segmentation.ipynb
├── reports/                     # Generated reports (ignored by Git)
│
├── scripts/
│   ├── evaluate.py              # Evaluation entry point
│   ├── train.py                 # Training entry point
│   └── __init__.py
│
├── src/
│   ├── config.py                # Configuration loading and path resolution
│   ├── data.py                  # NIfTI loading and patch preprocessing
│   ├── models.py                # M-Net model definition
│   ├── training.py              # Training and validation loops
│   ├── utils.py                 # Reproducibility and metrics
│   └── __init__.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Dataset

The modular loader searches for 18 IBSR patient directories under:

```text
data/IBSR_nifti_stripped/
├── IBSR_01/
├── IBSR_02/
└── ...
└── IBSR_18/
```

Each patient directory is expected to contain:

- `IBSR_XX_ana_strip.nii.gz` — stripped anatomical MRI volume.
- `IBSR_XX_segTRI_*ill_ana.nii.gz` — corresponding tissue segmentation mask.

The notebook workflow uses four patients for validation and the remaining patients for training. The patient ordering is shuffled reproducibly using seed 0.

## Preprocessing

For each available patient:

1. MRI volumes and masks are loaded from NIfTI files.
2. Slices are extracted along all three axes.
3. Slice indices begin at 10, use a stride of 3, and keep at most 48 slices per axis.
4. Slices are rotated with `numpy.rot90`.
5. Slices and masks are padded or cropped to 256 × 256.
6. Each slice is divided into four 128 × 128 patches.
7. Training patches with completely empty masks are skipped.
8. Validation slices with empty masks are skipped.
9. Image patches are converted to single-channel float tensors, and masks are converted to integer label tensors.

The preprocessing settings are stored in [configs/config.yaml](configs/config.yaml).

![Example patient slices](figs/patient_slices_1.png)

![Patch examples](figs/patch_examples.png)

## Model Architecture

The model is an M-Net-style two-dimensional segmentation network implemented in [src/models.py](src/models.py).

Its main components are:

- Single-channel input and four output classes.
- Parallel multi-scale feature paths created from pooled versions of the input.
- Encoder blocks with 1 × 1 convolutions and skip connections.
- Decoder blocks with 3 × 3 convolutions and transposed convolutions.
- Additional multi-scale reconstruction paths.
- A final 1 × 1 convolution producing per-pixel class logits.
- ReLU activations and LeCun-style convolutional initialization.

The model operates on 128 × 128 patches and returns a four-channel segmentation map.

## Training Configuration

| Configuration | Value |
|---|---:|
| Framework | PyTorch |
| Input channels | 1 |
| Output classes | 4 |
| Patch size | 128 × 128 |
| Padded slice size | 256 × 256 |
| Training batch size | 1 |
| Validation batch size | 32 |
| Optimizer | SGD |
| Learning rate | 0.0001 |
| Loss function | Cross Entropy |
| Epochs | 10 |
| Random seed | 0 |
| Validation patients | 4 |

Training and validation statistics include loss, mean foreground Dice, and class-wise Dice scores.

![Training curves](figs/training_curves.png)

![Class-wise Dice curves](figs/class_dice_curves.png)

## Evaluation Metrics

The modular evaluation code computes the following metrics for each class and as a mean across classes:

- Dice coefficient.
- Jaccard index.
- Precision.
- Recall.

The background class is included in the confusion-matrix-based evaluation. The evaluation script loads a saved checkpoint and evaluates the validation patients using the same patch preprocessing configuration.

![Prediction comparison](figs/prediction_comparison.png)

## Experimental Results

The following results were obtained on the validation dataset.

### Class-wise Dice Scores

| Tissue Class | Dice Coefficient |
|---|---:|
| CSF | 0.5103 |
| GM | 0.7484 |
| WM | 0.7229 |
| **Mean Foreground Dice (CSF, GM, WM)** | **0.6605** |

### Overall Evaluation Metrics

The Dice row reports the mean over the three foreground classes only. Jaccard, precision, and recall are means over all four classes, including background, since the confusion-matrix evaluation includes the background class.

| Metric | Mean Score |
|---|---:|
| Dice Coefficient (foreground only) | 0.6605 |
| Jaccard Index (all four classes) | 0.6423 |
| Precision (all four classes) | 0.8022 |
| Recall (all four classes) | 0.7522 |

### Class-wise Jaccard, Precision, and Recall

The following metrics are reported in the output for all four classes, including background.

| Class | Jaccard Index | Precision | Recall |
|---|---:|---:|---:|
| Background | 0.9986 | 0.9988 | 0.9997 |
| CSF | 0.3491 | 0.7245 | 0.4026 |
| GM | 0.6092 | 0.8357 | 0.6921 |
| WM | 0.6123 | 0.6496 | 0.9144 |

The model achieves a mean foreground Dice coefficient of **0.6605** across the three brain tissue classes. Among the foreground classes, GM obtains the highest Dice score, followed by WM and CSF.

## Modular Implementation

The project separates the notebook workflow into reusable modules:

- `src/config.py` — loads YAML configuration and resolves project-relative paths.
- `src/data.py` — finds IBSR files, extracts slices, pads data, and builds patch datasets.
- `src/models.py` — defines the M-Net-style architecture.
- `src/training.py` — provides training, validation, and checkpoint-saving utilities.
- `src/utils.py` — provides random seeding, Dice calculations, and evaluation metrics.
- `scripts/train.py` — training entry point.
- `scripts/evaluate.py` — checkpoint evaluation entry point.

## Installation

Install the dependencies listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

The pinned PyTorch packages target CUDA 11.8. Adjust the PyTorch installation if a different CUDA version or a CPU-only environment is required.

## Usage

Place the IBSR data under `data/IBSR_nifti_stripped/`, then run training from the project root:

```bash
python scripts/train.py
```

Checkpoints are saved under `models/` using names such as:

```text
models/mnet_epoch_01.pt
models/mnet_epoch_10.pt
```

Evaluate the configured checkpoint:

```bash
python scripts/evaluate.py
```

Evaluate a different checkpoint:

```bash
python scripts/evaluate.py --checkpoint mnet_epoch_05.pt
```

The exploratory notebook contains the original data inspection, visualization, model, training, and evaluation workflow. The modular scripts use the settings in `configs/config.yaml`.

## Notes

- Dataset files, model checkpoints, and generated reports are excluded from Git through `.gitignore`.
- Reported metrics depend on the available IBSR files, hardware, software versions, and trained checkpoint.
- The notebook and modular implementation should be treated as related representations of the same experiment, with the modular configuration serving as the source for script execution.

---

**Part of my Neural Networks & Deep Learning coursework.**
