"""Train a CNN image classifier, then evaluate it on the test set.

Examples:
    python train.py                              # CIFAR-10
    python train.py --dataset fashion_mnist      # faster, good for a CPU-only computer
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from data import DATASETS, get_data_loaders
from early_stopping import EarlyStopping
from evaluate import (save_classification_report, save_confusion_matrix,
                      save_history, save_training_curves)
from model import SimpleCNN


def parse_args():
    parser = argparse.ArgumentParser(description="Train a CNN image classifier.")
    parser.add_argument("--dataset", choices=list(DATASETS), default="cifar10")
    parser.add_argument("--epochs", type=int, default=40, help="maximum number of epochs")
    parser.add_argument("--min-epochs", type=int, default=10, help="early stopping cannot trigger before this")
    parser.add_argument("--patience", type=int, default=6, help="epochs without improvement before stopping")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="results")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    """One pass over the data. Trains if an optimizer is given, otherwise only evaluates.

    Returns (average loss, accuracy).
    """
    training = optimizer is not None
    model.train(training)

    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            seen += labels.size(0)

    return total_loss / seen, correct / seen


@torch.no_grad()
def predict(model, loader, device):
    """Return (true labels, predicted labels) for every image in the loader."""
    model.eval()
    targets, predictions = [], []
    for images, labels in loader:
        outputs = model(images.to(device))
        predictions.append(outputs.argmax(dim=1).cpu())
        targets.append(labels)
    return torch.cat(targets).numpy(), torch.cat(predictions).numpy()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = output_dir / "best_model.pt"

    print(f"Dataset: {args.dataset} | device: {device}")
    train_loader, val_loader, test_loader, class_names, info = get_data_loaders(
        args.dataset, args.data_dir, args.batch_size, seed=args.seed,
        num_workers=args.num_workers, pin_memory=device.type == "cuda")
    print(f"Images: {len(train_loader.dataset)} train, {len(val_loader.dataset)} validation, "
          f"{len(test_loader.dataset)} test | classes: {class_names}")

    model = SimpleCNN(info.channels, len(class_names), info.image_size, args.dropout).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # halve the learning rate when the validation loss stops improving
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    early_stopping = EarlyStopping(args.patience, min_epochs=args.min_epochs)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        improved = early_stopping.update(val_loss)
        if improved:
            torch.save(model.state_dict(), best_model_path)   # keep the best version

        current_lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f} | lr {current_lr:.1e}"
              f"{'  <- best' if improved else ''}")

        if early_stopping.should_stop:
            print(f"Early stopping: no improvement in validation loss for {early_stopping.bad_epochs} epochs.")
            break

    # evaluate the best model (not necessarily the last one) on the test set
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    y_true, y_pred = predict(model, test_loader, device)

    report = save_classification_report(y_true, y_pred, class_names, output_dir / "classification_report.txt")
    save_confusion_matrix(y_true, y_pred, class_names, output_dir / "confusion_matrix.png")
    save_training_curves(history, output_dir / "training_curves.png")
    save_history(history, output_dir / "history.json")

    print(f"\nBest validation loss: {early_stopping.best_loss:.4f}")
    print(report)
    print(f"Saved the report, confusion matrix, training curves and model to {output_dir}/")


if __name__ == "__main__":
    main()
