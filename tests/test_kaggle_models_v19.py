import pytest
import torch
from experiments.kaggle.models_v19 import (
    MultiscaleForecast,
    build_model,
    interpolation_matrix,
)


@pytest.mark.parametrize("kind", ["mlp", "transformer"])
@pytest.mark.parametrize("L", [30, 60])
@pytest.mark.parametrize("knots", [8, 16, 60])
def test_shape_zero_anchor_gradient_roundtrip(kind, L, knots):
    c = dict(
        model="multiscale_v19",
        L=L,
        H=60,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        dropout=0.0,
        v19_kind=kind,
        v19_knots=knots,
    )
    m = build_model(c).eval()
    x = torch.rand(2, L, 2)
    y = m(x)
    assert y.shape == (2, 60, 2) and torch.equal(y, x[:, -1:].expand_as(y))
    (y - torch.rand_like(y)).square().mean().backward()
    assert m.head.weight.grad.abs().sum() > 0
    with torch.no_grad():
        m.head.weight.normal_(0, 0.01)
    n = build_model(c).eval()
    n.load_state_dict(m.state_dict())
    assert torch.equal(n(x), m(x))


def test_observed_lags_and_extra_channels():
    m = MultiscaleForecast(dict(L=30, H=60, hidden_size=16, num_heads=2))
    x = torch.arange(30).float()[None, :, None].expand(1, 30, 2) / 100
    f = m.features(x)
    for j, lag in enumerate((1, 3, 10)):
        assert torch.equal(f[:, :lag, 4 + 2 * j : 6 + 2 * j], torch.zeros(1, lag, 2))
        assert torch.allclose(
            f[:, lag:, 4 + 2 * j : 6 + 2 * j],
            (0.01 * m.coordinate_scale).expand(1, 30 - lag, 2),
            atol=1e-6,
        )
    assert torch.equal(f, m.features(torch.cat([x, torch.randn(1, 30, 7)], -1)))
    changed = x.clone()
    changed[:, 20:] += 10
    assert (
        torch.equal(m.features(changed)[:, :20, :2], f[:, :20, :2]) is False
    )  # centering uses final observed anchor
    # All motion-rate entries before a changed observed suffix remain identical.
    assert torch.equal(m.features(changed)[:, :20, 4:], f[:, :20, 4:])


def test_basis_endpoints_dense_identity():
    for k in (8, 16, 60):
        b = interpolation_matrix(60, k)
        assert torch.equal(
            b[-1], torch.nn.functional.one_hot(torch.tensor(k - 1), k).float()
        )
        assert torch.all(b >= 0) and torch.all(b.sum(-1) <= 1.000001)
    assert torch.equal(interpolation_matrix(60, 60), torch.eye(60))


def test_exact_control_fallback_same_rng_state_and_weights():
    from experiments.kaggle.models_v15 import build_model as old

    c = dict(
        model="flat_residual_mlp", L=30, H=60, hidden_size=16, num_layers=2, dropout=0.0
    )
    torch.manual_seed(11)
    a = old(c).eval()
    torch.manual_seed(11)
    b = build_model(c).eval()
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    x = torch.rand(2, 30, 2)
    assert torch.equal(a(x), b(torch.cat([x, torch.randn(2, 30, 3)], -1)))
