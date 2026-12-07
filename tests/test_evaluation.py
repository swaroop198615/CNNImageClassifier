import numpy as np
import pytest

from early_stopping import EarlyStopping
from evaluate import (save_classification_report, save_confusion_matrix,
                      save_history, save_training_curves)

CLASSES = ["cat", "dog", "bird"]


# ---- early stopping ---------------------------------------------------------

def test_does_not_stop_while_improving():
    stopper = EarlyStopping(patience=3, min_epochs=1)
    for loss in [1.0, 0.9, 0.8, 0.7]:
        assert stopper.update(loss) is True
        assert not stopper.should_stop


def test_stops_after_patience_runs_out():
    stopper = EarlyStopping(patience=3, min_epochs=1)
    stopper.update(0.5)
    for _ in range(2):
        stopper.update(0.6)
        assert not stopper.should_stop
    stopper.update(0.6)
    assert stopper.should_stop


def test_never_stops_before_min_epochs():
    stopper = EarlyStopping(patience=2, min_epochs=10)
    stopper.update(0.5)
    for _ in range(5):                      # patience exhausted, but only 6 epochs so far
        stopper.update(0.9)
    assert stopper.bad_epochs >= 2 and not stopper.should_stop
    for _ in range(4):
        stopper.update(0.9)
    assert stopper.should_stop              # 10 epochs reached


def test_improvement_resets_the_counter():
    stopper = EarlyStopping(patience=3, min_epochs=1)
    stopper.update(0.5)
    stopper.update(0.6)
    stopper.update(0.4)
    assert stopper.bad_epochs == 0


# ---- evaluation outputs -------------------------------------------------------

@pytest.fixture
def predictions():
    y_true = np.array([0, 0, 1, 1, 2, 2, 2, 0])
    y_pred = np.array([0, 1, 1, 1, 2, 0, 2, 0])
    return y_true, y_pred


def test_classification_report_has_all_metrics(tmp_path, predictions):
    text = save_classification_report(*predictions, CLASSES, tmp_path / "report.txt")
    assert (tmp_path / "report.txt").exists()
    for word in ("precision", "recall", "f1-score", "cat", "dog", "bird", "Test accuracy: 0.7500"):
        assert word in text


def test_confusion_matrix_counts_are_right(tmp_path, predictions):
    matrix = save_confusion_matrix(*predictions, CLASSES, tmp_path / "cm.png")
    assert matrix.shape == (3, 3)
    assert matrix[0, 1] == 1                # one cat predicted as dog
    assert matrix.sum() == len(predictions[0])
    assert (tmp_path / "cm.png").stat().st_size > 0


def test_training_curves_and_history_are_saved(tmp_path):
    history = {"train_loss": [1.0, 0.8], "train_acc": [0.5, 0.6],
               "val_loss": [1.1, 0.9], "val_acc": [0.4, 0.55], "lr": [1e-3, 1e-3]}
    save_training_curves(history, tmp_path / "curves.png")
    save_history(history, tmp_path / "history.json")
    assert (tmp_path / "curves.png").stat().st_size > 0
    assert (tmp_path / "history.json").exists()
