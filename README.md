# CNN Image Classifier

A convolutional neural network, written in PyTorch, that classifies images from CIFAR-10 (10 kinds of
objects, 32x32 colour images) or Fashion-MNIST (10 kinds of clothing, 28x28 grayscale images).

## What it does

| Requirement | Where |
|---|---|
| Public dataset, loaded with a framework | `data.py` – CIFAR-10 or Fashion-MNIST through `torchvision` (downloaded automatically) |
| CNN with 3+ conv layers, each followed by activation and pooling, and a fully connected output layer | `model.py` – `SimpleCNN` |
| Data augmentation | `data.py` – random flip, rotation (up to 15°), shift and zoom (0.85–1.15x) on training images only |
| 10+ epochs, validation loss monitored, early stopping | `train.py`, `early_stopping.py` – up to 40 epochs, never stops before epoch 10, patience of 6 |
| Classification report and confusion matrix | `evaluate.py` – precision, recall, F1-score per class, plus a heatmap |

## The model

```
image  ->  Conv(32) + BatchNorm + ReLU + MaxPool
       ->  Conv(64) + BatchNorm + ReLU + MaxPool
       ->  Conv(128) + BatchNorm + ReLU + MaxPool
       ->  Flatten -> Dropout -> Linear(256) -> ReLU -> Dropout -> Linear(10 classes)
```

Regularization used to limit overfitting: data augmentation, batch normalization, dropout (0.4)
and weight decay. The learning rate is halved whenever the validation loss stops improving.

The images are split into training (90%) and validation (10%) sets. The validation images are
**not** augmented, and the official test set is used only once, at the end, on the best saved model
(the epoch with the lowest validation loss, not necessarily the last).

## How to run

### Easiest: Google Colab (free, no installation, has a GPU)

1. Go to https://colab.research.google.com and create a new notebook.
2. Set the runtime to GPU: **Runtime > Change runtime type > T4 GPU**.
3. Upload the project zip with the folder icon on the left, then run in a cell:
   ```
   !unzip -q cnn_image_classifier.zip
   %cd cnn_image_classifier
   !python train.py
   ```
4. Training takes roughly 5–15 minutes on the GPU. When it finishes, download the results:
   ```
   !zip -r results.zip results
   from google.colab import files
   files.download("results.zip")
   ```

### On your own computer

Needs Python 3.9 or newer.

```
python -m venv venv
venv\Scripts\activate              # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python train.py
```

A computer without a GPU is slow on CIFAR-10. For a faster run use the smaller dataset:
`python train.py --dataset fashion_mnist`

### Options

| Option | Default | Meaning |
|---|---|---|
| `--dataset` | `cifar10` | `cifar10` or `fashion_mnist` |
| `--epochs` | 40 | maximum number of epochs |
| `--min-epochs` | 10 | early stopping cannot trigger before this |
| `--patience` | 6 | epochs without improvement before stopping |
| `--batch-size` | 128 | |
| `--lr` | 0.001 | starting learning rate |
| `--dropout` | 0.4 | |
| `--output-dir` | `results` | where the outputs are saved |

Quick check that everything works: `python train.py --dataset fashion_mnist --epochs 2 --min-epochs 1`

## Output

Running `train.py` creates a `results/` folder with:

- `classification_report.txt` – accuracy, then precision, recall and F1-score for each class
- `confusion_matrix.png` – which classes get mistaken for which
- `training_curves.png` – training and validation loss and accuracy per epoch
- `history.json` – the numbers behind the curves
- `best_model.pt` – the saved weights of the best epoch

## Tests

```
python -m pytest tests
```

The model tests are skipped automatically if PyTorch is not installed.

## Notes

- Results change a little between runs because of random weight initialization and augmentation.
  The random seed is fixed (`--seed 42`), but GPU operations are not perfectly repeatable.
- Cats, dogs and other animals are the classes most often confused with each other in CIFAR-10. Check the
  confusion matrix to see the same in your own run.
