import torch

from src.data import NULL
from src.flow import flow_loss, sample


def test_constant_velocity_lands_on_target():
    x0, x1 = torch.randn(2, 4, 1, 28, 28)
    for steps in (1, 4, 10):
        out = sample(lambda x, t, y: x1 - x0, x0, torch.zeros(4).long(), steps)
        assert torch.allclose(out, x1, atol=1e-5)


def test_sampler_passes_the_right_times():
    # v = 2t: Euler with n left endpoints gives sum(2i/n)/n = (n-1)/n.
    x0 = torch.zeros(2, 1, 28, 28)
    f = lambda x, t, y: (2 * t).view(-1, 1, 1, 1).expand_as(x)
    for steps in (1, 4, 50):
        out = sample(f, x0, torch.zeros(2).long(), steps)
        assert torch.allclose(out, torch.full_like(out, (steps - 1) / steps), atol=1e-5)


def test_guidance_formula():
    # Velocity 1 for null, 3 for a class: 1 + w * (3 - 1).
    f = lambda x, t, y: torch.where(y == NULL, 1.0, 3.0).view(-1, 1, 1, 1).expand_as(x)
    x0 = torch.zeros(2, 1, 28, 28)
    for w in (1, 2, 4):
        out = sample(f, x0, torch.zeros(2).long(), 4, w)
        assert torch.allclose(out, torch.full_like(out, 1 + 2.0 * w))


def test_perfect_model_has_zero_loss_and_labels_drop():
    x0, x1 = torch.randn(2, 2000, 1, 2, 2)
    seen = {}

    def perfect(xt, t, y):
        seen["y"] = y
        assert torch.allclose(xt, x0 + t.view(-1, 1, 1, 1) * (x1 - x0), atol=1e-5)
        return x1 - x0

    assert flow_loss(perfect, x1, torch.zeros(2000).long(), x0=x0) == 0
    assert 0.07 < (seen["y"] == NULL).float().mean() < 0.13
