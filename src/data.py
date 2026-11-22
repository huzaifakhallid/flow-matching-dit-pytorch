"""Fashion-MNIST as in-memory tensors scaled to [-1, 1]."""
import os

import torch
from torchvision.datasets import FashionMNIST

CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
BAG = 8
NULL = 10  # label meaning "no class", used by classifier-free guidance
BASE_CLASSES = [c for c in range(10) if c != BAG]


def load(train=True, classes=range(10), root=None):
    """Return (images, labels) for `classes`, keeping the original 0-9 labels."""
    root = root or os.environ.get("FLOW_DATA", "data")
    ds = FashionMNIST(root, train=train, download=True)
    keep = torch.isin(ds.targets, torch.tensor(list(classes)))
    x = ds.data[keep].float().div(127.5).sub(1).unsqueeze(1)
    return x, ds.targets[keep].clone()


def batches(x, y, size, device):
    """One shuffled epoch, dropping the last partial batch."""
    order = torch.randperm(len(x))
    for i in range(0, len(x) - size + 1, size):
        idx = order[i:i + size]
        yield x[idx].to(device), y[idx].to(device)
