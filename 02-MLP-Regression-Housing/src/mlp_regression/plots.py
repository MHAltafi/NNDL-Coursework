from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns


def plot_loss(train_history, valid_history, path: str):
    epochs = range(1, len(train_history) + 1)
    plt.figure(figsize=(6, 4))
    sns.lineplot(x=list(epochs), y=train_history, label="Train", color="r")
    sns.lineplot(x=list(epochs), y=valid_history, label="Validation", color="b")
    plt.title("Loss of Each Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def plot_predicted_vs_actual(y_true, y_pred, dataset_name: str, path: str):
    plt.figure(figsize=(8, 6))
    plt.scatter(y_true, y_pred, alpha=0.5, color="blue")
    min_value = min(min(y_true), min(y_pred))
    max_value = max(max(y_true), max(y_pred))
    plt.plot([min_value, max_value], [min_value, max_value], "r--", lw=2)
    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")
    plt.title(f"{dataset_name} Predicted vs Actual")
    plt.grid(True, linestyle="--", alpha=0.6)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()

