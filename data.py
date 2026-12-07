"""Dataset loading and data augmentation."""

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


@dataclass(frozen=True)
class DatasetInfo:
    dataset_class: type
    channels: int
    image_size: int
    mean: tuple
    std: tuple


DATASETS = {
    "cifar10": DatasetInfo(
        datasets.CIFAR10, channels=3, image_size=32,
        mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616)),
    "fashion_mnist": DatasetInfo(
        datasets.FashionMNIST, channels=1, image_size=28,
        mean=(0.2860,), std=(0.3530,)),
}


def build_transforms(info):
    """Return (training transform, evaluation transform).

    Only the training images are augmented. Validation and test images are
    left untouched so the scores measure real performance.
    """
    normalize = transforms.Normalize(info.mean, info.std)

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),                       # flipping
        transforms.RandomAffine(degrees=15,                      # rotation
                                translate=(0.1, 0.1),            # shifting
                                scale=(0.85, 1.15)),             # zooming
        transforms.ToTensor(),
        normalize,
    ])
    eval_transform = transforms.Compose([transforms.ToTensor(), normalize])
    return train_transform, eval_transform


def get_data_loaders(name, data_dir, batch_size, val_fraction=0.1, seed=42,
                     num_workers=2, pin_memory=False):
    """Download the dataset and return train / validation / test loaders.

    Returns (train_loader, val_loader, test_loader, class_names, info).
    """
    info = DATASETS[name]
    train_transform, eval_transform = build_transforms(info)

    # The same training images are loaded twice: once with augmentation (for
    # training) and once without (for validation). The split below decides which
    # image goes where, so no image is ever in both sets.
    train_full = info.dataset_class(data_dir, train=True, download=True, transform=train_transform)
    val_full = info.dataset_class(data_dir, train=True, download=True, transform=eval_transform)
    test_set = info.dataset_class(data_dir, train=False, download=True, transform=eval_transform)

    n_val = int(len(train_full) * val_fraction)
    order = torch.randperm(len(train_full), generator=torch.Generator().manual_seed(seed)).tolist()
    train_set = Subset(train_full, order[n_val:])
    val_set = Subset(val_full, order[:n_val])

    loader_args = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)
    return (
        DataLoader(train_set, shuffle=True, **loader_args),
        DataLoader(val_set, shuffle=False, **loader_args),
        DataLoader(test_set, shuffle=False, **loader_args),
        list(train_full.classes),
        info,
    )
