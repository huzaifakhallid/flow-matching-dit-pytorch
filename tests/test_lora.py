import copy

import pytest
import torch

from src.data import BAG, BASE_CLASSES, NULL
from src.lora import prepare, trainable
from src.model import FlowTransformer
from src.utils import get_device

DEVICE = get_device()


@pytest.fixture
def base():
    torch.manual_seed(0)
    m = FlowTransformer(width=64, depth=2).to(DEVICE)
    for p in m.parameters():  # stand-in for training: opens the zero gates
        torch.nn.init.normal_(p, std=0.05)
    return m


@pytest.mark.parametrize("method", ["lora2", "lora8", "embedding", "full"])
def test_identical_to_base_before_training(base, method):
    y = torch.tensor(BASE_CLASSES + [NULL], device=DEVICE)
    x, t = torch.randn(len(y), 1, 28, 28, device=DEVICE), torch.rand(len(y), device=DEVICE)
    tuned = prepare(copy.deepcopy(base), method)
    assert torch.equal(tuned(x, t, y), base(x, t, y))


def test_only_adapters_train(base):
    m = prepare(base, "lora4")
    before = {k: v.clone() for k, v in m.state_dict().items()}
    opt = torch.optim.SGD(trainable(m), lr=1.0)
    for _ in range(2):  # A has no gradient until B has moved off zero
        opt.zero_grad()
        m(torch.randn(4, 1, 28, 28, device=DEVICE), torch.rand(4, device=DEVICE),
          torch.full((4,), BAG, device=DEVICE)).square().mean().backward()
        opt.step()
    changed = {k for k, v in m.state_dict().items() if not torch.equal(v, before[k])}
    expected = {k for k in before if k.endswith((".A", ".B", ".bag"))}
    assert changed == expected and len(expected) == 2 * 5 * 2 + 1


def test_embedding_method_trains_one_vector(base):
    assert [p.numel() for p in trainable(prepare(base, "embedding"))] == [64]
