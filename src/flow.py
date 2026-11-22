"""Flow matching: noise lives at t=0, images at t=1, on a straight path."""
import torch
import torch.nn.functional as F

from src.data import NULL


def flow_loss(model, x1, y, p_drop=0.1, x0=None, t=None):
    """MSE between predicted velocity and x1 - x0. Pass x0 and t to fix them."""
    x0 = torch.randn_like(x1) if x0 is None else x0
    t = torch.rand(len(x1), device=x1.device) if t is None else t
    t_ = t.view(-1, 1, 1, 1)
    xt = (1 - t_) * x0 + t_ * x1
    drop = torch.rand(len(y), device=y.device) < p_drop
    y = torch.where(drop, NULL, y)
    return F.mse_loss(model(xt, t, y).float(), x1 - x0)


def guided_velocity(model, x, t, y, w):
    """v_null + w * (v_class - v_null). At w=1 this is v_class, one pass."""
    if w == 1:
        return model(x, t, y)
    v_class, v_null = model(torch.cat([x, x]), torch.cat([t, t]),
                            torch.cat([y, torch.full_like(y, NULL)])).chunk(2)
    return v_null + w * (v_class - v_null)


@torch.no_grad()
def sample(model, x0, y, steps=50, w=1.0):
    """Euler integration from the noise x0 at t=0 to an image at t=1."""
    x = x0
    for i in range(steps):
        t = torch.full((len(x),), i / steps, device=x.device)
        x = x + guided_velocity(model, x, t, y, w) / steps
    return x
