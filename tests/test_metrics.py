import torch

from src.metrics import diversity, fid


def test_fid():
    a = torch.randn(5000, 8)
    assert abs(fid(a, a)) < 1e-6
    # Shift the mean by 2 in 8 dims: 32. Double the scale: about 8 * (2-1)^2.
    assert abs(fid(a, a + 2) - 32) < 1e-3
    assert abs(fid(a, 2 * a) - 8) < 1


def test_diversity_is_within_class():
    y = torch.tensor([0, 0, 1, 1])
    assert diversity(torch.tensor([[0.0], [0], [9], [9]]), y) == 0
    assert diversity(torch.tensor([[0.0], [2], [9], [13]]), y) == 3
