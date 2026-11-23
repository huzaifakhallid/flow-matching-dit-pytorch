import torch

from src.data import load
from src.flow import flow_loss, sample
from src.model import FlowTransformer
from src.utils import get_device


def test_model_memorises_one_batch():
    """One image per class, so each label should bring back its own image.

    Noise and t are redrawn each step, so the loss cannot reach zero. The
    samples are the check that matters.
    """
    torch.manual_seed(0)
    device = get_device()
    x, y = load(train=False)
    y1 = torch.arange(10)
    x1 = torch.stack([x[y == c][0] for c in y1]).to(device)
    y1 = y1.to(device)
    model = FlowTransformer(width=128, depth=3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(2000):
        opt.zero_grad()
        flow_loss(model, x1.repeat(4, 1, 1, 1), y1.repeat(4)).backward()
        opt.step()
    out = sample(model, torch.randn_like(x1), y1, steps=25)
    nearest = torch.cdist(out.flatten(1), x1.flatten(1)).argmin(1)
    assert torch.equal(nearest, y1)
    assert (out - x1).square().mean() < 0.1 * x1.var()
