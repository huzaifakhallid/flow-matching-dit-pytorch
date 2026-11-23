import torch

from src.model import Block, FlowTransformer


def test_shape_and_size():
    m = FlowTransformer()
    x = torch.randn(3, 1, 28, 28)
    assert m(x, torch.rand(3), torch.tensor([0, 5, 10])).shape == x.shape
    assert m.pos.shape[1] == 196
    assert 6.5e6 < sum(p.numel() for p in m.parameters()) < 8e6


def test_block_is_identity_at_init():
    x = torch.randn(2, 196, 256)
    assert torch.equal(Block(256, 4)(x, torch.randn(2, 256)), x)


def test_patches_return_to_their_own_position():
    # Changing one output token must change exactly that 2x2 patch.
    m = FlowTransformer(depth=0)
    torch.nn.init.normal_(m.out.weight)
    x, t, y = torch.zeros(1, 1, 28, 28), torch.zeros(1), torch.zeros(1).long()
    before = m(x, t, y)
    with torch.no_grad():
        m.pos[0, 14 * 3 + 5] += torch.randn(256)
    rows, cols = (m(x, t, y) != before)[0, 0].nonzero(as_tuple=True)
    assert set(rows.tolist()) == {6, 7} and set(cols.tolist()) == {10, 11}
