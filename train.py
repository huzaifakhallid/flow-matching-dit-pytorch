"""Train the base model on nine classes. Rerun the same command to resume."""
import argparse
import copy
import time
from pathlib import Path

import torch

from src.data import BASE_CLASSES, batches, load
from src.flow import flow_loss, sample
from src.model import FlowTransformer
from src.utils import autocast, get_device, make_scaler, optimise, save_grid


@torch.no_grad()
def update_ema(ema, model, decay):
    for e, p in zip(ema.parameters(), model.parameters()):
        e.lerp_(p, 1 - decay)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--out", default="runs/base")
    a = p.parse_args()

    torch.manual_seed(0)
    device = get_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    x, y = load(classes=BASE_CLASSES)
    model = FlowTransformer().to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    scaler = make_scaler(device)
    start = 0
    ckpt = out / "last.pt"
    if ckpt.exists():
        s = torch.load(ckpt, map_location=device)
        model.load_state_dict(s["model"])
        ema.load_state_dict(s["ema"])
        opt.load_state_dict(s["opt"])
        scaler.load_state_dict(s["scaler"])
        start = s["epoch"]
        torch.manual_seed(start)

    grid_y = torch.tensor(BASE_CLASSES, device=device).repeat(4)
    grid_x0 = torch.randn(len(grid_y), 1, 28, 28,
                          generator=torch.Generator().manual_seed(0)).to(device)
    print(f"{device}, {sum(q.numel() for q in model.parameters()):,} parameters, "
          f"{len(x):,} images, starting at epoch {start}", flush=True)
    for epoch in range(start, a.epochs):
        t0, total, n = time.time(), 0.0, 0
        for xb, yb in batches(x, y, a.batch, device):
            with autocast(device):
                loss = flow_loss(model, xb, yb)
            optimise(loss, opt, list(model.parameters()), scaler)
            update_ema(ema, model, a.ema)
            total += loss.detach()
            n += 1
        with autocast(device):
            save_grid(sample(ema, grid_x0, grid_y, steps=25, w=2.0),
                      out / f"epoch{epoch + 1:03d}.png", cols=9)
        tmp = out / "last.tmp"
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                    "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch + 1}, tmp)
        tmp.replace(ckpt)
        line = f"epoch {epoch + 1}: loss {total / n:.4f}, {time.time() - t0:.0f}s"
        print(line, flush=True)
        with open(out / "log.txt", "a") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
