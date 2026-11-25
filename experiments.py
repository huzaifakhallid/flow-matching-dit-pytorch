"""Run an experiment and write its numbers and image grid to results/.

    python experiments.py check | steps | guidance | lora

Every setting starts from the same noise and labels.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from finetune import METHODS, load_tuned
from src.classifier import Classifier, features_and_predictions
from src.data import BAG, BASE_CLASSES, load
from src.flow import sample
from src.lora import trainable
from src.metrics import accuracy, diversity, fid
from src.model import load_base
from src.utils import autocast, get_device, save_grid, sync

RESULTS = Path("results")


class Lab:
    def __init__(self, a):
        self.a = a
        self.device = get_device()
        self.clf = Classifier().to(self.device)
        self.clf.load_state_dict(torch.load(a.classifier, map_location=self.device))

    def real(self, train, classes):
        x, y = load(train=train, classes=classes)
        f, p = features_and_predictions(self.clf, x, self.device)
        return f, p, y

    def noise(self, classes, per_class, seed=0):
        y = torch.tensor(classes).repeat(per_class)
        g = torch.Generator().manual_seed(seed)
        return torch.randn(len(y), 1, 28, 28, generator=g), y

    def generate(self, model, x0, y, steps, w):
        """Return images and seconds per image."""
        model.eval()
        out = []
        with autocast(self.device):
            n = self.a.batch  # warm up, so compilation is not timed
            sample(model, x0[:n].to(self.device), y[:n].to(self.device), 1, w)
            sync(self.device)
            t0 = time.time()
            for xb, yb in zip(x0.split(n), y.split(n)):
                out.append(sample(model, xb.to(self.device), yb.to(self.device), steps, w).float())
            sync(self.device)
        return torch.cat(out).cpu(), (time.time() - t0) / len(y)

    def score(self, x, y, reference):
        f, p = features_and_predictions(self.clf, x, self.device)
        return {"fid": fid(f, reference), "accuracy": accuracy(p, y),
                "diversity": diversity(f, y)}


def save(name, rows):
    (RESULTS / f"{name}.json").write_text(json.dumps(rows, indent=1))


def check(lab):
    """The metrics on real images: what a perfect generator would score."""
    rows = {}
    for name, classes in (("ten classes", range(10)), ("nine classes", BASE_CLASSES), ("bags", [BAG])):
        ftr, _, _ = lab.real(True, classes)
        fte, pred, y = lab.real(False, classes)
        rows[name] = {"fid": fid(fte, ftr), "accuracy": accuracy(pred, y),
                      "diversity": diversity(fte, y), "n": len(y)}
        print(name, rows[name], flush=True)
    save("real", rows)


def sweep(lab, name, settings):
    model = load_base(lab.a.base, lab.device)
    ref, _, _ = lab.real(True, BASE_CLASSES)
    x0, y = lab.noise(BASE_CLASSES, lab.a.per_class)
    rows, grid = [], []
    for s in settings:
        x, sec = lab.generate(model, x0, y, **s)
        rows.append({**s, **lab.score(x, y, ref), "ms_per_image": 1000 * sec, "n": len(y)})
        print(rows[-1], flush=True)
        grid.append(x[:18])
    save(name, rows)
    save_grid(torch.cat(grid), RESULTS / f"{name}.png", cols=18)


def lora(lab):
    ref9, _, _ = lab.real(True, BASE_CLASSES)
    refb, _, _ = lab.real(True, [BAG])
    x9, y9 = lab.noise(BASE_CLASSES, lab.a.per_class)
    xb, yb = lab.noise([BAG], lab.a.bags, seed=1)
    rows, grid = [], []
    for method in ["base"] + METHODS:
        if method == "base":
            model, count = load_base(lab.a.base, lab.device), 0
        else:
            model = load_tuned(lab.a.base, f"{lab.a.tuned}/{method}.pt", method, lab.device)
            count = sum(p.numel() for p in trainable(model))
        gen9, _ = lab.generate(model, x9, y9, 50, 1)
        genb, _ = lab.generate(model, xb, yb, 50, 1)
        if method == "base":
            base9 = gen9
        rows.append({"method": method, "trainable": count,
                     "bags": {**lab.score(genb, yb, refb), "n": len(yb)},
                     "others": {**lab.score(gen9, y9, ref9), "n": len(y9),
                                "pixel_change": (gen9 - base9).square().mean().sqrt().item()}})
        print(rows[-1], flush=True)
        grid += [genb[:9], gen9[:9]]
    save("lora", rows)
    save_grid(torch.cat(grid), RESULTS / "lora.png", cols=18)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["check", "steps", "guidance", "lora"])
    p.add_argument("--base", default="runs/base/last.pt")
    p.add_argument("--tuned", default="runs/tuned")
    p.add_argument("--classifier", default="runs/classifier.pt")
    p.add_argument("--per-class", type=int, default=300)
    p.add_argument("--bags", type=int, default=1000)
    p.add_argument("--batch", type=int, default=180)
    a = p.parse_args()
    RESULTS.mkdir(exist_ok=True)
    lab = Lab(a)
    if a.name == "check":
        check(lab)
    elif a.name == "steps":
        sweep(lab, "steps", [{"steps": s, "w": 1} for s in (1, 4, 10, 50)])
    elif a.name == "guidance":
        sweep(lab, "guidance", [{"steps": 50, "w": w} for w in (1, 2, 4, 7)])
    else:
        lora(lab)


if __name__ == "__main__":
    main()
