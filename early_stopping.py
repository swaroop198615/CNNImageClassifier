"""Early stopping on validation loss."""


class EarlyStopping:
    """Stop training when the validation loss has stopped improving.

    patience   : how many epochs in a row without improvement are tolerated
    min_delta  : how much the loss must drop to count as an improvement
    min_epochs : never stop before this many epochs (the assignment asks for at least 10)
    """

    def __init__(self, patience=6, min_delta=1e-4, min_epochs=10):
        self.patience = patience
        self.min_delta = min_delta
        self.min_epochs = min_epochs
        self.best_loss = float("inf")
        self.bad_epochs = 0
        self.epochs_seen = 0

    def update(self, val_loss):
        """Record one epoch. Returns True if this epoch is the best so far."""
        self.epochs_seen += 1
        improved = val_loss < self.best_loss - self.min_delta
        if improved:
            self.best_loss = val_loss
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return improved

    @property
    def should_stop(self):
        return self.bad_epochs >= self.patience and self.epochs_seen >= self.min_epochs
