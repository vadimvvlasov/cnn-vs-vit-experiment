"""CIFAR10 data loaders and transforms."""

import torch
import torchvision
from torchvision.transforms import v2


def load_cifar10(batch_size: int):
    """Load CIFAR10 train/val/test loaders.

    Args:
        batch_size: batch size for loaders

    Returns:
        (train_loader, val_loader, test_loader) tuple
    """
    transform_train = v2.Compose([
        v2.RandomCrop(32, padding=4),
        v2.RandomHorizontalFlip(),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    transform_test = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    full_train = torchvision.datasets.CIFAR10(root="./data", train=True, download=True)
    test_set = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)

    # 90/10 split for train/val
    total = len(full_train)
    val_size = total // 10
    train_size = total - val_size
    train_set, val_set = torch.utils.data.random_split(
        full_train, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Apply transforms after split (lazy)
    train_set = torch.utils.data.Subset(full_train, range(train_size))
    val_set = torch.utils.data.Subset(full_train, range(train_size, total))

    train_dataset = CIFAR10WithTransform(train_set, transform_train)
    val_dataset = CIFAR10WithTransform(val_set, transform_test)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=2)

    return train_loader, val_loader, test_loader


class CIFAR10WithTransform(torch.utils.data.Dataset):
    """CIFAR10 wrapper to apply transforms lazily."""

    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, idx):
        img, label = self.subset[idx]
        return self.transform(img), label

    def __len__(self):
        return len(self.subset)
