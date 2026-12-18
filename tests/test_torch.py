import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from audioshield.attacks.eot import EOT
from audioshield.attacks.pgd import pgd

pytestmark = pytest.mark.torch


def _toy():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv1d(1, 8, 9, padding=4), torch.nn.Tanh(),
                              torch.nn.Conv1d(8, 1, 9, padding=4))
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def test_pgd_respects_eps_and_increases_loss():
    net, x = _toy(), torch.randn(4000) * 0.1
    ref = net(x[None, None])
    loss = lambda a: ((net(a[None, None]) - ref) ** 2).mean()
    # random_start: this residual loss has zero gradient at delta=0, so zero-init PGD can't move
    d, hist = pgd(x, loss, 0.01, steps=20, momentum=0.9, random_start=True)
    assert d.abs().max() <= 0.01 + 1e-7 and ((x + d).abs() <= 1).all()
    assert hist[-1] > hist[0] and loss(x + d) > loss(x)


def test_eot_shape_and_differentiable():
    x = (torch.randn(16000) * 0.1).requires_grad_(True)
    y = EOT(seed=0, p_lowpass=1.0)(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
