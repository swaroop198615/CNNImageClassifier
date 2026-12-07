"""The CNN architecture."""

import torch.nn as nn

NUM_POOLING_LAYERS = 3


def conv_block(in_channels, out_channels):
    """Convolution -> batch norm -> ReLU -> max pooling (halves the image size)."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    """Three convolutional blocks followed by fully connected layers.

        image -> [conv 32 + pool] -> [conv 64 + pool] -> [conv 128 + pool]
              -> flatten -> dropout -> fully connected 256 -> ReLU -> dropout
              -> fully connected output (one score per class)

    Regularization: batch normalization, dropout, and (in the optimizer) weight decay.
    """

    def __init__(self, in_channels, num_classes, image_size, dropout=0.4):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(in_channels, 32),
            conv_block(32, 64),
            conv_block(64, 128),
        )
        # every pooling layer halves the size (rounding down): 32 -> 16 -> 8 -> 4
        final_size = image_size // (2 ** NUM_POOLING_LAYERS)
        flat_features = 128 * final_size * final_size

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(flat_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
