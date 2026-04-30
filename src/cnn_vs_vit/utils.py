"""Utilities for CNN vs ViT experiment."""

import random
import numpy as np
import torch


def img_to_patch(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Reshape image batch into patch sequence.

    Args:
        x: [B, C, H, W] image batch
        patch_size: size of square patches

    Returns:
        [B, N, C*P*P] tensor where N = (H/P)*(W/P)
    """
    B, C, H, W = x.shape
    x = x.reshape(B, C, H // patch_size, patch_size, W // patch_size, patch_size)
    x = x.permute(0, 2, 4, 1, 3, 5)
    x = x.reshape(B, (H // patch_size) * (W // patch_size), C * patch_size * patch_size)
    return x


def set_seed(seed: int) -> None:
    """Set reproducibility seed for all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Detect available device (cuda or cpu)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
