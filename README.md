# CNN vs ViT Experiment

Compare ResNet18 and Vision Transformer on CIFAR10, studying inductive biases and performance.

## Setup

```bash
uv sync
```

## Notebooks

| # | Notebook | Content |
|---|----------|---------|
| 01 | Data Exploration | Load CIFAR10, visualize, statistics |
| 02 | ViT from Scratch | Patch embedding, positional encoding, transformer blocks |
| 03 | CNN Baseline | ResNet18 from scratch |
| 04 | Training Comparison | Train both, log to TensorBoard |
| 05 | Analysis & Conclusions | Accuracy curves, confusion matrices, attention maps |

## Run

```bash
jupyter notebook notebooks/
```

## TensorBoard

```bash
tensorboard --logdir=saved_models/tensorboards
```

## Source Package

```
src/cnn_vs_vit/
├── utils.py      # img_to_patch, set_seed, get_device
├── data.py       # load_cifar10
├── vit.py        # VisionTransformer, PreLNAttentionBlock
├── cnn.py        # ResNet18, ResNetBasicBlock
└── trainer.py    # LightningModule wrappers, train_model
```

## Hyperparameters

| Param | Value |
|-------|-------|
| embed_dim | 256 |
| depth | 6 |
| num_heads | 8 |
| patch_size | 4 |
| batch_size | 128 |
| learning_rate | 3e-4 |
| max_epochs | 180 |

## References

- [An Image is Worth 16x16 Words (ViT paper)](https://arxiv.org/abs/2010.11929)
- [phlippe/uvadlc_notebooks](https://github.com/phlippe/uvadlc_notebooks)
