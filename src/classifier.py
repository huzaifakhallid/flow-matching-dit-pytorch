"""Ten-class classifier whose features drive every metric.

Train it with: python -m src.classifier
"""
import argparse
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from src.data import batches, load
from src.utils import get_device


class Classifier(nn.Module):
    def __init__(self, features=128):
        super().__init__()

        def conv(i, o):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]

        self.body = nn.Sequential(
            *conv(1, 32), *conv(32, 32), nn.MaxPool2d(2),
            *conv(32, 64), *conv(64, 64), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(64 * 49, features), nn.ReLU())
        self.head = nn.Linear(features, 10)

    def forward(self, x):
        return self.head(self.body(x))


@torch.no_grad()
def features_and_predictions(clf, x, device, size=500):
    clf.eval()
    feats, preds = [], []
    for chunk in x.split(size):
        f = clf.body(chunk.to(device))
        feats.append(f.cpu())
        preds.append(clf.head(f).argmax(1).cpu())
    return torch.cat(feats), torch.cat(preds)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--out", default="runs/classifier.pt")
    a = p.parse_args()
    torch.manual_seed(0)
    device = get_device()
    x, y = load(train=True)
    xt, yt = load(train=False)
    clf = Classifier().to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=2e-3, weight_decay=1e-2)
    steps = a.epochs * (len(x) // 256)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)
    for epoch in range(a.epochs):
        clf.train()
        for xb, yb in batches(x, y, 256, device):
            loss = F.cross_entropy(clf(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        _, pred = features_and_predictions(clf, xt, device)
        print(f"epoch {epoch + 1}: test accuracy {(pred == yt).float().mean():.4f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(clf.state_dict(), a.out)


if __name__ == "__main__":
    main()
