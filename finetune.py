"""Teach the base model bags with LoRA, one embedding, or full fine-tuning.

    python finetune.py --method lora4
"""
import argparse
import time
from pathlib import Path

import torch

from src.data import BAG, batches, load
from src.flow import flow_loss
from src.lora import prepare, trainable
from src.model import load_base
from src.utils import autocast, get_device, make_scaler, optimise

METHODS = ["lora2", "lora4", "lora8", "embedding", "full"]
LR = {"lora": 1e-3, "embedding": 1e-2, "full": 1e-4}


def load_tuned(base_path, tuned_path, method, device):
    model = prepare(load_base(base_path, device), method)
    result = model.load_state_dict(torch.load(tuned_path, map_location=device), strict=False)
    assert not result.unexpected_keys
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--base", default="runs/base/last.pt")
    p.add_argument("--out", default="runs/tuned")
    a = p.parse_args()

    torch.manual_seed(0)
    device = get_device()
    model = prepare(load_base(a.base, device), a.method)
    params = trainable(model)
    lr = LR["lora" if a.method.startswith("lora") else a.method]
    # No weight decay: it would shrink base weights that get no gradient.
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0)
    scaler = make_scaler(device)
    x, y = load(classes=[BAG])
    step, total, t0 = 0, 0.0, time.time()
    while step < a.steps:
        for xb, yb in batches(x, y, a.batch, device):
            with autocast(device):
                # No label dropout: it would pull the null prediction to bags.
                loss = flow_loss(model, xb, yb, p_drop=0)
            optimise(loss, opt, params, scaler)
            step += 1
            total += loss.detach()
            if step % 250 == 0:
                print(f"{a.method} step {step}: loss {total / 250:.4f}, "
                      f"{time.time() - t0:.0f}s", flush=True)
                total = 0.0
            if step == a.steps:
                break
    names = {k for k, q in model.named_parameters() if q.requires_grad}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({k: v for k, v in model.state_dict().items() if k in names},
               out / f"{a.method}.pt")


if __name__ == "__main__":
    main()
