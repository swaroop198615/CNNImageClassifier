"""Evaluation: classification report, confusion matrix and training curves.

These functions only need numpy, scikit-learn and matplotlib (no PyTorch), so
they can be tested on their own.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def save_classification_report(y_true, y_pred, class_names, path):
    """Precision, recall and F1-score per class. Saved to `path` and returned as text."""
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0)
    text = f"Test accuracy: {accuracy_score(y_true, y_pred):.4f}\n\n{report}"
    Path(path).write_text(text)
    return text


def save_confusion_matrix(y_true, y_pred, class_names, path):
    """Heatmap of the confusion matrix: rows are true classes, columns are predictions."""
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Confusion matrix (test set)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return matrix


def save_training_curves(history, path):
    """Loss and accuracy for the training and validation sets, epoch by epoch."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(12, 4.5))

    loss_ax.plot(epochs, history["train_loss"], label="training")
    loss_ax.plot(epochs, history["val_loss"], label="validation")
    loss_ax.set(xlabel="Epoch", ylabel="Loss", title="Loss")
    loss_ax.legend()

    acc_ax.plot(epochs, history["train_acc"], label="training")
    acc_ax.plot(epochs, history["val_acc"], label="validation")
    acc_ax.set(xlabel="Epoch", ylabel="Accuracy", title="Accuracy")
    acc_ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_history(history, path):
    Path(path).write_text(json.dumps(history, indent=2))
