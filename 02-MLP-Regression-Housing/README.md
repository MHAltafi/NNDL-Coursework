# California Housing Price Regression with PyTorch

A neural network regression project for predicting California housing prices using **PyTorch**. The project implements and compares two fully connected Multi-Layer Perceptron (MLP) architectures, covering data preprocessing, model training, validation, evaluation, and visualization.

The repository includes both an exploratory Jupyter notebook and a modular Python implementation of the complete training pipeline.

## Highlights

- End-to-end tabular regression pipeline using PyTorch.
- Data preprocessing and feature engineering.
- One-hot encoding of categorical features.
- KNN imputation for handling missing values.
- Removal of capped target values as an outlier-handling strategy.
- Feature and target standardization.
- Custom implementations of regression evaluation metrics.
- Baseline and deeper MLP architectures.
- Training and validation loss tracking.
- Actual vs. predicted visualizations.
- Configurable experiments using YAML.
- Modular implementation with reusable data, model, training, metrics, and plotting modules.
- Complete exploratory notebook included.

## Project Structure

```text
.
├── configs/
│   └── config.yaml              # Experiment configuration
│
├── data/
│   └── housing.csv              # California Housing dataset
│
├── figs/                        # Experiment visualizations
│
├── notebooks/
│   └── MLP-Regression.ipynb     # Complete exploratory notebook
│
├── reports/
│   └── results.md               # Experiment results
│
├── scripts/
│   └── train.py                 # Modular training entry point
│
├── src/
│   └── mlp_regression/
│       ├── config.py            # Configuration handling
│       ├── data.py              # Data loading and preprocessing
│       ├── engine.py            # Training and validation
│       ├── metrics.py           # Regression metrics
│       ├── models.py            # MLP architectures
│       ├── plots.py             # Visualization utilities
│       └── __init__.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Dataset and Preprocessing

The project uses the **California Housing Prices** dataset, containing demographic, geographic, and housing-related features for predicting median house values.

The target variable is `median_house_value`.

The following preprocessing steps are applied:

### 1. Target Filtering

Target values equal to `500001` are removed.

This value represents the upper cap in the dataset rather than an ordinary observed house price. Removing these records avoids training the regression models on artificially capped target values.

### 2. Train, Validation, and Test Split

The dataset is divided into three subsets:

| Dataset | Proportion |
|---|---:|
| Training | 80% |
| Validation | 10% |
| Test | 10% |

The split uses `random_state=0`.

The training set is used to fit preprocessing transformations and train the models. The validation set is used to monitor training performance, while the test set is reserved for final evaluation.

### 3. Categorical Feature Encoding

The `ocean_proximity` feature is categorical and cannot be directly used as a numerical input.

It is transformed using `OneHotEncoder`, with `handle_unknown='infrequent_if_exist'` to handle categories that may not be encountered during training.

The encoder is fitted on the training data and then applied to the validation and test sets.

### 4. Missing Value Imputation

Missing numerical values are handled using `KNNImputer` with five neighbors.

KNN imputation estimates missing values using information from similar samples rather than simply replacing them with a global statistic.

The imputer is fitted on the training set and reused for the validation and test sets.

### 5. Feature and Target Standardization

`StandardScaler` is used to standardize the input features.

The target variable is also standardized independently.

Both scalers are fitted exclusively on the training data to prevent information leakage from the validation and test sets.

The target scaler is subsequently used to inverse-transform predictions for visualization in the original house-price scale.

## Model Architectures

Two fully connected neural networks are implemented using PyTorch.

### 1. Baseline MLP

The baseline model follows the architecture specified in the coursework:

| Layer | Configuration |
|---|---|
| Linear | `input_size → 8` |
| ReLU | Activation function |
| Linear | `8 → 1` |

The network uses a single hidden layer with eight neurons and a ReLU activation function.

### 2. Deeper MLP

A deeper architecture is introduced to investigate whether additional hidden layers and neurons can improve regression performance.

| Layer | Configuration |
|---|---|
| Linear | `input_size → 16` |
| ReLU | Activation function |
| Linear | `16 → 32` |
| ReLU | Activation function |
| Linear | `32 → 8` |
| ReLU | Activation function |
| Linear | `8 → 1` |

The deeper architecture provides additional representational capacity to learn more complex relationships between housing features and target values.

## Training Configuration

Both architectures are trained using the following configuration:

| Hyperparameter | Value |
|---|---|
| Framework | PyTorch |
| Batch size | 64 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Mean Squared Error (MSE) |
| Number of epochs | 60 |
| Random seed | 0 |
| Device | CPU |

Training and validation losses are recorded after each epoch to monitor model convergence and generalization.

## Evaluation Metrics

The models are evaluated using four regression metrics implemented directly with PyTorch:

- **R² (Coefficient of Determination):** Measures how much of the target variance is explained by the model. Higher values indicate better predictive performance.
- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted values.
- **MSE (Mean Squared Error):** Measures the average squared prediction error, penalizing larger errors more heavily.
- **RMSE (Root Mean Squared Error):** Square root of MSE, expressing prediction error in the same units as the target variable.

Metrics are calculated separately for the training, validation, and test sets.

## Experimental Results

The deeper MLP achieved better test performance than the baseline architecture across all four reported metrics.

| Model | Test R² | Test MAE | Test MSE | Test RMSE |
|---|---:|---:|---:|---:|
| Baseline MLP | 0.6872 | 0.4019 | 0.3284 | 0.5731 |
| Deeper MLP | **0.7446** | **0.3607** | **0.2681** | **0.5178** |

Metrics are reported in the standardized target space.

The deeper model achieves an R² of approximately 0.74, indicating that it explains a larger proportion of the target variance than the baseline model.

Its lower MAE, MSE, and RMSE also indicate improved prediction accuracy.

### Training Performance

The loss curves show the evolution of training and validation errors throughout the 60 training epochs.

![Baseline training loss](figs/baseline_loss.png)

![Deeper MLP training loss](figs/deeper_loss.png)

### Prediction Visualizations

Actual vs. predicted values are visualized separately for the training, validation, and test sets. Predictions are inverse-transformed to the original target scale for easier interpretation.

**Baseline MLP**

![Baseline training predictions](figs/baseline_train_predictions.png)

![Baseline validation predictions](figs/baseline_validation_predictions.png)

![Baseline test predictions](figs/baseline_test_predictions.png)

**Deeper MLP**

![Deeper training predictions](figs/deeper_train_predictions.png)

![Deeper validation predictions](figs/deeper_validation_predictions.png)

![Deeper test predictions](figs/deeper_test_predictions.png)

### Target Distribution

The target distribution is examined before training to understand the range and distribution of California housing prices.

![Target distribution](figs/target_distribution.png)

## Modular Implementation

In addition to the notebook, the project provides a modular implementation designed to separate different responsibilities of the regression pipeline.

The `src/mlp_regression/` package contains:

- `config.py` — loading and managing experiment configurations.
- `data.py` — dataset loading, preprocessing, and data preparation.
- `engine.py` — model training and validation routines.
- `metrics.py` — regression evaluation metrics.
- `models.py` — neural network architecture definitions.
- `plots.py` — training and prediction visualizations.

The experiment settings are managed through `configs/config.yaml`, while `scripts/train.py` serves as the main entry point for running the modular pipeline.

## Installation and Usage

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Place the California Housing CSV file at:

```text
data/housing.csv
```

Run the modular training pipeline:

```bash
python scripts/train.py --config configs/config.yaml
```

Alternatively, open the complete exploratory notebook:

```text
notebooks/MLP-Regression.ipynb
```

using Jupyter Notebook, JupyterLab, or another compatible notebook environment.

## Notes

- The project is an educational implementation developed as part of a Neural Networks and Deep Learning course.
- Both models use the same preprocessing pipeline and training configuration to make their performance comparable.
- The deeper architecture achieves better test performance in the recorded experiments.
- All preprocessing transformations are fitted on the training data to avoid data leakage.
- The dataset and generated experiment artifacts are excluded from version control through `.gitignore`.

---

**Part of my Neural Networks & Deep Learning coursework.**