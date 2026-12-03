# AdaLine, MAdaLine, and GMAdaLine

Implementations and experiments with **AdaLine**, **MAdaLine**, and **GMAdaLine** classifiers as part of a Neural Networks and Deep Learning course.

The notebook explores linear and nonlinear binary classification using the Breast Cancer Wisconsin dataset and two synthetic datasets, Moons and Circles. It investigates learning rates, regularization, hidden-layer configurations, training behavior, and decision boundaries.

## Contents

- `Adaline-Madaline.ipynb` — implementations, experiments, evaluation metrics, and visualizations.
- `figs/` — representative PNG figures exported from the notebook outputs.

## Methods

### AdaLine (Adaptive Linear Neuron)

A custom single-layer AdaLine classifier is implemented using the Widrow-Hoff (LMS) learning rule.

Main features:

- Online, sample-by-sample weight updates.
- Configurable learning rate (`alpha`).
- Configurable number of training epochs.
- Optional L2 regularization.
- Tracking of Sum of Squared Errors (SSE), Mean Squared Error (MSE), and training accuracy.
- Sign-based prediction, producing labels `-1` and `+1`.

The learning rate is selected using five-fold cross-validation over:

`[0.001, 0.005, 0.01, 0.02]`

### MAdaLine (Multiple Adaptive Linear Neurons)

MAdaLine extends AdaLine by introducing multiple hidden AdaLine units.

Each hidden unit independently applies a sign activation function. The final classification rule produces `+1` only when all hidden units activate positively; otherwise, it produces `-1`.

The implementation updates the hidden units when a training sample is misclassified. Experiments investigate how the number of hidden units affects the resulting decision regions.

### GMAdaLine (Greedy MAdaLine)

GMAdaLine introduces a greedy hidden-unit update strategy.

For each misclassified training sample:

1. The output of each hidden unit is hypothetically flipped.
2. The resulting classification error is evaluated.
3. The hidden unit producing the greatest reduction in error is selected.
4. Only the selected hidden unit is updated.

The experiments investigate the effect of hidden-layer size and L2 regularization on classification performance.

## Datasets and Preprocessing

### Breast Cancer Wisconsin

- **Source:** `sklearn.datasets.load_breast_cancer`
- **Samples:** 569
- **Features:** 30
- **Task:** Binary classification.
- Labels are converted from `{0, 1}` to `{-1, +1}`.
- Train-test split: 70/30 with `random_state=0`.
- Features are standardized using `StandardScaler`, fitted exclusively on the training data.

### Synthetic Datasets: Moons and Circles

Both datasets are generated using `sklearn.datasets.make_moons` and `sklearn.datasets.make_circles`.

| Parameter | Moons | Circles |
|---|---:|---:|
| Number of samples | 600 | 600 |
| Noise | 0.25 | 0.1 |
| Train-test split | 70/30 | 70/30 |
| Initial random state | 0 | 0 |

Labels are converted to `{-1, +1}`. Each dataset is standardized independently, using statistics calculated from its training set.

Additional experiments use different dataset-generation seeds to investigate the sensitivity of the models to data generation.

![Synthetic Moons and Circles datasets](figs/synthetic_datasets.png)

## Experimental Results

### 1. AdaLine on Breast Cancer

A five-fold cross-validation search was performed to select the learning rate.

The best learning rate was:

- **Selected learning rate:** `alpha = 0.005`
- **Mean validation accuracy:** 0.9498

The final AdaLine model was evaluated on the held-out test set.

| Model | Test Accuracy | Macro F1 |
|---|---:|---:|
| AdaLine | 0.95 | 0.95 |
| Logistic Regression | 0.98 | 0.97 |
| Linear Discriminant Analysis (LDA) | 0.97 | 0.97 |

The AdaLine test set contains 171 samples. Its classification report shows:

- Recall for class `-1`: 0.87
- Recall for class `+1`: 1.00

The training curves illustrate the evolution of SSE, MSE, and accuracy across epochs.

![AdaLine training curves](figs/adaline_training_curves.png)

The following figures provide additional test-set evaluation:

**Confusion Matrix**

![AdaLine confusion matrix](figs/adaline_confusion_matrix.png)

**ROC Curve**

![AdaLine ROC curve](figs/adaline_roc_curve.png)

**Decision Boundary in PCA Space**

The standardized test features are projected onto two principal components using PCA to visualize the AdaLine decision boundary.

![AdaLine decision boundary in PCA space](figs/adaline_pca_boundary.png)

### 2. MAdaLine and GMAdaLine on Synthetic Datasets

The two models are evaluated on Moons and Circles using different hidden-layer sizes.

The experiments investigate:

- Hidden-layer configurations with 3, 4, 5, 6, and 7 units.
- The effect of L2 regularization.
- Decision regions and individual hidden AdaLine boundaries.
- Training and test-set classification performance.

A representative GMAdaLine configuration uses:

- **Hidden units:** 5
- **Learning rate:** `0.001`
- **L2 coefficient:** `0.0005`
- **Dataset generation seed:** 0

The resulting test accuracies are:

| Model | Moons | Circles |
|---|---:|---:|
| GMAdaLine | 0.85 | 0.63 |

The decision-region plots show how the individual linear boundaries of the hidden AdaLine units combine to form the final classification regions.

**GMAdaLine on Moons**

![GMAdaLine decision regions on Moons](figs/gmadaline_moons_boundary.png)

**GMAdaLine on Circles**

![GMAdaLine decision regions on Circles](figs/gmadaline_circles_boundary.png)

The Circles dataset is particularly challenging for these implementations. Across the tested configurations, recorded test accuracies range approximately from 0.50 to 0.72.

### 3. Sensitivity to Dataset Generation

The same GMAdaLine configuration was evaluated using additional dataset-generation seeds.

| Dataset Generation Seed | Moons Accuracy | Circles Accuracy |
|---:|---:|---:|
| 1 | 0.78 | 0.57 |
| 2 | 0.78 | 0.64 |

These experiments illustrate how dataset generation and initialization can influence the performance of the models.

## Requirements

The notebook uses Python and the following packages:

```text
numpy
pandas
matplotlib
scikit-learn
```

## Running the Notebook

To inspect or reproduce the experiments:

1. Clone or download this repository.
2. Install the required Python packages.
3. Open `Adaline-Madaline.ipynb` using Jupyter Notebook, JupyterLab, or another compatible notebook environment.
4. Run the notebook cells sequentially.

The notebook includes saved outputs, allowing the reported experiments and visualizations to be inspected without rerunning the cells.

## Notes

- The implementations are educational examples rather than production-ready machine learning estimators.
- Results can vary depending on initialization, dataset-generation seed, learning rate, number of epochs, hidden-layer size, and regularization.
- Logistic Regression and Linear Discriminant Analysis are included as baseline comparisons for AdaLine.
- The synthetic dataset experiments highlight the challenges of approximating nonlinear decision boundaries using combinations of linear units.

---

**Part of my Neural Networks & Deep Learning coursework.**