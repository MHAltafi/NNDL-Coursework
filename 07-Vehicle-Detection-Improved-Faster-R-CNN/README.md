# Vehicle Detection Using an Improved Faster R-CNN

This project implements an improved Faster R-CNN detector for locating vehicles in road images. It uses MobileNetV2 as the backbone and includes Soft-NMS and context-aware RoI Pooling components.

It uses the [LSVH vehicle detection dataset](https://drive.google.com/file/d/1yHeuZia3pbcbn8OLkotJGJGhczI7gM3e/view) and follows *Improving Faster R-CNN Framework for Fast Vehicle Detection* by Hoanh Nguyen. 

The project includes an exploratory Jupyter notebook with a modular PyTorch implementation for dataset preparation, model construction, training, checkpointing, and evaluation.

## Highlights

- Single-class vehicle detection for cars, vans, and buses.
- Removal of `don't care` and non-vehicle annotations during preprocessing.
- MobileNetV2 backbone initialized with ImageNet weights.
- Custom Soft-NMS region proposal filtering.
- Context-aware RoI Pooling implementation.
- Adam optimization with Faster R-CNN detection losses.
- mAP@0.5 evaluation using TorchMetrics.
- Notebook examples for ground-truth boxes, training curves, and predictions.
- YAML-based configuration shared by the training and evaluation scripts.

## Project Structure

```text
.
├── configs/
│   └── config.yaml              # Experiment configuration
├── data/                        # LSVH dataset, ignored by Git
│   └── LSVH/
├── figs/                        # Tracked experiment visualizations for README
├── models/                      # Checkpoints, ignored by Git
├── notebooks/                   # Exploratory notebook
├── reports/                     # Generated metrics, ignored by Git
├── scripts/
│   ├── evaluate.py              # Evaluation entry point
│   ├── train.py                 # Training entry point
│   └── __init__.py
├── src/
│   ├── config.py                # YAML loading and path handling
│   ├── data.py                  # LSVH parsing and dataset splits
│   ├── model.py                 # Improved Faster R-CNN components
│   ├── training.py              # Training and checkpoint utilities
│   ├── utils.py                 # Seeds, meters, and helpers
│   └── __init__.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Dataset and Preprocessing

The LSVH annotations contain vehicle-related classes including car, bus, and van, as well as `don't care` and other labels. The notebook maps the vehicle classes to one `vehicle` class, removes invalid boxes, ignores `don't care` and unrelated classes, and excludes images without valid vehicle annotations.

The original dataset lists contain 10,078 training images and 4,310 test images. After filtering for images containing vehicles and applying maximum-target setting of fewer than five objects per image, 4,935 training-source images and 2,171 test-source images remain.

For the demonstrated run, 20% of the filtered training source was sampled as a train/validation pool. Ten percent of that pool was used for validation, producing 889 training images and 98 validation images. Twenty percent of the filtered test source was sampled for testing, producing 434 test images. The split uses a fixed random seed of 42.

![Vehicle samples with ground-truth boxes](figs/dataset_samples.png)

Images are converted to RGB tensors. Bounding boxes are represented as `[xmin, ymin, xmax, ymax]`, and all retained annotations use the single vehicle label.

## Model Architecture

The detector is based on Faster R-CNN with the following modifications:

- MobileNetV2 feature layers provide a lightweight backbone.
- A 1 × 1 convolution maps the backbone output to 512 channels.
- The RPN uses anchors with sizes 128, 256, and 512 and aspect ratios 0.5, 1.0, and 2.0.
- Soft-NMS decays scores of overlapping proposals instead of immediately suppressing them.
- Context-aware RoI Pooling produces fixed 14 × 14 RoI features while retaining additional spatial context.
- The box head uses depthwise-separable convolutions and produces two outputs: background and vehicle.

The notebook reports 4,562,551 trainable parameters and 4,578,679 total parameters. The difference is the 16,128 frozen BatchNorm parameters, which are kept fixed as in the reference paper.

## Training Configuration

| Configuration | Value |
|---|---:|
| Framework | PyTorch |
| Backbone | MobileNetV2 |
| Batch size | 8 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Weight decay | 0.0005 |
| Loss | Faster R-CNN detection losses |
| Epochs | 5 |
| Random seed | 42 |
| Evaluation metric | mAP@0.5 |

The notebook run was intentionally limited to five epochs and a small subset of the available data. Object detection training is computationally expensive on the available hardware, so this run was performed to demonstrate that the complete pipeline works rather than to obtain a fully optimized final detector.

## Results

The stored notebook output shows the following training and validation values:

| Epoch | Train loss | Validation loss | Train AP50 | Validation AP50 |
|---:|---:|---:|---:|---:|
| 1 | 0.8122 | 0.5639 | 11.4% | 12.2% |
| 2 | 0.4859 | 0.4491 | 20.3% | 16.7% |
| 3 | 0.4195 | 0.4211 | 26.6% | 24.0% |
| 4 | 0.3910 | 0.4284 | 25.5% | 21.2% |
| 5 | 0.3785 | 0.4139 | 34.0% | 26.3% |

The reported test AP50 after loading the best checkpoint was 31.7%. These values should be interpreted in the context of the reduced data subset and five-epoch demonstration run; they are not intended as a production benchmark.

![Training loss and AP50 curves](figs/training_curves.png)

![Example test predictions](figs/test_predictions.png)

## Modular Implementation

The main reusable components are separated into `src/` modules:

- `config.py` loads the nested YAML configuration and resolves project paths.
- `data.py` parses LSVH labels, filters samples, and creates dataset splits.
- `model.py` defines Soft-NMS, context-aware RoI Pooling, the backbone, and the detector.
- `training.py` contains epoch training, validation-loss calculation, and checkpoint saving.
- `utils.py` contains seed handling, batch collation, meters, and JSON output.

The `scripts/` directory provides independent training and evaluation entry points. The modular training code always saves the best checkpoint to `models/best_vehicle_detector.pt` when validation AP50 improves.

## Installation and Usage

Install the dependencies:

```bash
pip install -r requirements.txt
```

Place the dataset at `data/LSVH/` with the following layout:

```text
data/LSVH/
├── images/
├── labels/
├── train.txt
└── test.txt
```

Run training:

```bash
python scripts/train.py --config configs/config.yaml
```

Evaluate the saved checkpoint:

```bash
python scripts/evaluate.py \
  --config configs/config.yaml \
  --checkpoint models/best_vehicle_detector.pt
```

The exploratory notebook is available at `notebooks/Vehicle-Detection-Improved-Faster-R-CNN.ipynb`. The README figures were extracted from its already-saved PNG outputs; neither the notebook nor the modular code was executed while preparing this README.

## Notes

- The dataset and model checkpoints are excluded from Git through `.gitignore`.
- The modular checkpoint format stores the model state, optimizer state, epoch, and validation score. The evaluator also accepts the original notebook state-dict format.

---

**Part of my Neural Networks & Deep Learning coursework.**
