# S&P 500 Stock Price Prediction with CNN, LSTM, GRU, and MLP Models

This project investigates next-day prediction of the S&P 500 index using daily market data downloaded with Yahoo Finance. The workflow compares a simple MLP baseline with CNN-LSTM, CNN-GRU, and CNN-only architectures for predicting the next-day Open, Close, High, and Low log returns.

The study is motivated by *Performance analysis of neural network architectures for time series forecasting: A comparative study of RNN, LSTM, GRU, and hybrid models* by Ariana Yunita et al.

The repository includes the original exploratory notebook and a modular PyTorch implementation covering data preparation, model construction, training, checkpointing, and evaluation.

## Highlights

- Daily S&P 500 data from 2000 onward using Yahoo Finance.
- Cyclical month and day features plus normalized year features.
- ACF, PACF, differencing, and Augmented Dickey-Fuller analysis in the notebook.
- Leakage-aware 70% training, 20% validation, and 10% test split.
- Standardized price features and one-step log-return targets.
- MLP baseline with batch normalization and dropout.
- CNN-LSTM and CNN-GRU recurrent sequence models.
- CNN-only model for the convolutional bonus experiment.
- MSE loss with Adam and weight decay.
- RMSE, MAE, MAPE, and R² evaluation metrics.
- Best-validation-loss checkpointing under `models/`.
- Historical prediction plots and recursive multi-day forecasting experiments.

## Project Structure

```text
.
├── configs/
│   └── config.yaml                  # Nested experiment configuration
│
├── data/                            # Downloaded data and cache files (ignored)
├── figs/                            # Tracked experiment visualizations for README
├── models/                          # Checkpoints (ignored)
├── notebooks/
│   └── SP500-CNN-LSTM-GRU-Forecasting.ipynb
├── reports/                         # Generated metrics and histories (ignored)
│
├── scripts/
│   ├── evaluate.py                  # Evaluation entry point
│   ├── train.py                     # Training entry point
│   └── __init__.py
│
├── src/
│   ├── config.py                    # Configuration loading and path handling
│   ├── data.py                      # Downloading, features, windows, and loaders
│   ├── models.py                    # MLP, CNN-LSTM, CNN-GRU, and CNN-only models
│   ├── training.py                  # Epoch loops and checkpointing
│   ├── utils.py                     # Seeds, devices, metrics, and JSON output
│   └── __init__.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Dataset and Preprocessing

The project downloads the S&P 500 index with ticker `^GSPC`, beginning on `2000-01-01`, using `yfinance` with `auto_adjust=False`. The daily market columns are Open, Close, High, Low, and Volume.

Calendar information is represented with cyclical features:

- `Month_Sin` and `Month_Cos`
- `Day_Sin` and `Day_Cos`
- `Year_Normalized`

The four price columns and Volume are standardized using a `StandardScaler` fitted only on the training portion. The validation and test portions are transformed with that same fitted scaler to prevent data leakage.

The target is the next-day log return of Open, Close, High, and Low. A window of 10 daily observations is used as input for one-day-ahead prediction. The data is split chronologically into 70% training, 20% validation, and 10% test data. The training DataLoader shuffles batches, while validation and test loaders preserve ordering.

**Autocorrelation analysis**

ACF and PACF of the Close series before and after first-order differencing. The companion Augmented Dickey–Fuller results are printed in the notebook rather than shown in this figure.

![ACF and PACF analysis](figs/notebook_cell_15.png)

**Input and output distributions**

Distribution of standardized input-window values and log-return targets after the log-return rebuild. The subplot titles in the notebook read "Close Price," but the output values are now log returns centered near zero.

![Input and output distributions](figs/notebook_cell_23.png)

**Train, validation, and test output distributions**

Overlaid distributions of the target log returns across the three chronological splits.

![Train, validation, and test output distributions](figs/notebook_cell_25.png)

## Model Architectures

### MLP Baseline

The baseline flattens the 10-step input window and passes it through two fully connected hidden layers. Each hidden layer uses Batch Normalization, ReLU, and Dropout. The final layer predicts four next-day log returns.

### CNN-LSTM

The CNN-LSTM applies a one-dimensional convolution across the feature channels of the input sequence, followed by two LSTM layers. The final hidden state is passed to a linear output layer that predicts the four target returns.

### CNN-GRU

The CNN-GRU uses the same convolutional front end and recurrent design as the CNN-LSTM, replacing the LSTM layers with two GRU layers. The final GRU hidden state is used for prediction.

### CNN-only

The CNN-only model uses a one-dimensional convolution followed by flattening and fully connected layers. It provides a lighter convolutional comparison without recurrent layers.

## Training Configuration

| Configuration | Value |
|---|---:|
| Framework | PyTorch |
| Input window | 10 trading days |
| Prediction horizon | 1 trading day |
| Batch size | 32 |
| Optimizer | Adam |
| Learning rate | 0.001 for MLP; 0.0001 for CNN-LSTM, CNN-GRU, and CNN-only |
| Weight decay | 0.00001 |
| Loss function | MSE |
| Epochs | 30 for MLP and CNN-only; 50 for CNN-LSTM and CNN-GRU |
| Random seed | 0 |
| Device | CUDA when available, otherwise CPU |

The modular training script saves a checkpoint whenever validation loss improves. Checkpoints include the model state, configuration, epoch, and best validation loss.

## Evaluation Metrics

The project reports:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Percentage Error (MAPE)
- R² score

Models predict log returns, which are then reconstructed into price levels using the previous actual price: `P_t = P_{t-1} · exp(r_t)`. All reported metrics are computed on these reconstructed price levels, not on raw log returns. Because the reconstruction is anchored to the previous actual price, the metrics measure one-step-ahead price reconstruction rather than free-running multi-step forecasting. Price-level R² is expected to be close to 1 for a near-random-walk index and should not be interpreted as evidence of predictive skill on its own.

The reported table values are means across the four target series (Open, Close, High, Low), as produced by the notebook's comparison table.

## Experimental Results

The following values are the comparison table produced by the notebook for the baseline, CNN-LSTM, and CNN-GRU models. All metrics are computed on reconstructed price levels and averaged across the four target series (Open, Close, High, Low). The CNN-only model was also trained and evaluated, but its metrics were computed for the Close target only and were not included in this four-target comparison table.

| Model | Trainable parameters | Average RMSE | Average MAE | Average MAPE (%) | Average R² |
|---|---:|---:|---:|---:|---:|
| Baseline MLP | 30,468 | 74.9880 | 61.7525 | 1.1045 | 0.9888 |
| CNN-LSTM | 68,804 | **47.8721** | **32.8206** | **0.6007** | **0.9960** |
| CNN-GRU | 52,164 | 70.9008 | 54.7340 | 0.9647 | 0.9900 |

Within this notebook run, CNN-LSTM gives the strongest four-target average in the comparison table. Because these metrics are computed on price levels anchored to the previous actual price, they should be read as one-step-ahead reconstruction accuracy rather than multi-step forecasting skill. Price-level R² near 1 is expected for a near-random-walk index and is not, by itself, evidence of genuine predictive advantage. The LSTM–GRU gap is a single-seed result; differences of this magnitude between LSTM and GRU are larger than typically reported and may reflect initialization sensitivity rather than a stable architectural advantage.

CNN-only (Close target only): 22,628 trainable parameters, MAE 153.6196, RMSE 178.9641, MAPE 2.6760%, R² 0.9449.

**Baseline MLP — training curves**

Loss, MAE, MAPE, and R² per epoch (train vs. validation):

![Baseline MLP training curves](figs/notebook_cell_32.png)

**Baseline MLP — price reconstruction (2024–2025)**

Open, Close, High, and Low reconstructed prices vs. actual, from one-step-ahead return predictions:

![Baseline MLP 2024–2025 price reconstruction](figs/notebook_cell_35.png)

**CNN-LSTM — training curves**

Loss, MAE, MAPE, and R² per epoch (train vs. validation):

![CNN-LSTM training curves](figs/notebook_cell_44.png)

**CNN-LSTM — price reconstruction (2024–2025)**

Open, Close, High, and Low reconstructed prices vs. actual:

![CNN-LSTM 2024–2025 price reconstruction](figs/notebook_cell_46.png)

**CNN-GRU — training curves**

Loss, MAE, MAPE, and R² per epoch (train vs. validation):

![CNN-GRU training curves](figs/notebook_cell_55.png)

**CNN-GRU — price reconstruction (2024–2025)**

Open, Close, High, and Low reconstructed prices vs. actual:

![CNN-GRU 2024–2025 price reconstruction](figs/notebook_cell_56.png)

**CNN-only — training curves**

Loss, MAE, MAPE, and R² per epoch (train vs. validation):

![CNN-only training curves](figs/notebook_cell_70.png)

**CNN-only — price reconstruction (2024–2025)**

Close price reconstruction from one-step-ahead return predictions (evaluated on the Close target only):

![CNN-only 2024–2025 price reconstruction](figs/notebook_cell_71.png)

## Comparison and Longer-Horizon Forecasting

The notebook compares all available models over the 2024–2025 period (per-model price plots) and over the full test split (comparison plots), and performs a recursive multi-day forecast experiment for 2026. In the recursive forecast, each predicted return is fed into the next input window. This approach accumulates prediction errors and does not provide the same one-step-ahead conditions as the test evaluation, so long-horizon forecasts should be interpreted cautiously.

**Model comparison over the test split**

Close-price predictions from MLP, CNN-LSTM, and CNN-GRU against the actual series. The plotted series is the full test split; the notebook's 2024–2025 mask is computed but not applied to these lines.

![Model comparison over the test split](figs/notebook_cell_61.png)

**Multi-output model comparison over the test split**

Open, Close, High, and Low predictions from all three models against the actual series.

![Multi-output model comparison over the test split](figs/notebook_cell_62.png)

**Recursive 2026 forecasts**

Each predicted return is fed into the next input window; errors accumulate over the horizon, so these forecasts are not comparable to the one-step-ahead test metrics.

![Recursive 2026 forecasts](figs/notebook_cell_63.png)

## Modular Implementation

The modular implementation separates the workflow into reusable components:

- `config.py` loads the nested YAML configuration and resolves project paths.
- `data.py` downloads or caches data, creates features, builds windows, and creates DataLoaders.
- `models.py` defines all four model architectures and the model factory.
- `training.py` implements training/validation loops and best-checkpoint saving.
- `utils.py` provides reproducibility, device selection, metrics, and report helpers.

The `scripts/` directory provides command-line entry points, while `configs/config.yaml` controls data, features, training, models, and output paths.

## Installation and Usage

Install the dependencies:

```bash
pip install -r requirements.txt
```

Train all models:

```bash
python -m scripts.train --model all
```

Train one model:

```bash
python -m scripts.train --model cnn_lstm
```

Refresh the cached Yahoo Finance data before training:

```bash
python -m scripts.train --model all --refresh-data
```

Evaluate saved checkpoints:

```bash
python -m scripts.evaluate --model all
```

Generated data is cached in `data/`, checkpoints are written to `models/`, and evaluation histories and metrics are written to `reports/`. These generated artifacts are excluded from Git.

## Notes

- The notebook contains the exploratory analysis, plots, model experiments, and the original reported outputs.
- Market prediction is experimental and should not be interpreted as financial advice.

---

**Part of my Neural Networks & Deep Learning coursework.**
