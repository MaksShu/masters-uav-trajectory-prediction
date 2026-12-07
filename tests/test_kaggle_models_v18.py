import pytest
import torch
from experiments.kaggle.models_v18 import ContextForecast, hypothesis_loss


def cfg(**kw):
    return dict(
        L=6,
        H=12,
        context_dim=5,
        hidden_size=16,
        num_heads=2,
        num_layers=1,
        dropout=0.0,
        **kw,
    )


@pytest.mark.parametrize(
    "encoder,mode",
    [
        ("mlp", "xy"),
        ("mlp", "size"),
        ("mlp", "camera"),
        ("mlp", "all"),
        ("fused", "all"),
        ("dual", "all"),
    ],
)
@pytest.mark.parametrize("decoder", ["direct", "waypoint"])
def test_variants_backward_and_roundtrip(encoder, mode, decoder):
    c = cfg(
        v18_encoder=encoder, v18_context=mode, v18_decoder=decoder, v18_hypotheses=3
    )
    m = ContextForecast(c).eval()
    x, context = torch.rand(2, 6, 2), torch.rand(2, 6, 5)
    aux = m.forward_aux(x, context)
    assert aux["prediction"].shape == (2, 12, 2)
    assert torch.equal(
        aux["prediction"], aux["hypotheses"][torch.arange(2), aux["logits"].argmax(1)]
    )
    hypothesis_loss(aux, torch.rand(2, 12, 2)).backward()
    assert m.coordinate_head.weight.grad.abs().sum() > 0
    restored = ContextForecast(c).eval()
    restored.load_state_dict(m.state_dict())
    assert torch.equal(m(x, context), restored(torch.cat((x, context), -1)))


def test_xy_control_ignores_context():
    m = ContextForecast(cfg(v18_context="xy")).eval()
    x = torch.rand(2, 6, 2)
    assert torch.equal(m(x, torch.zeros(2, 6, 5)), m(x, torch.randn(2, 6, 5)))


def test_size_control_ignores_camera():
    m = ContextForecast(cfg(v18_context="size")).eval()
    x, c = torch.rand(2, 6, 2), torch.rand(2, 6, 5)
    other = c.clone()
    other[:, :, 2:] += 100
    assert torch.equal(m(x, c), m(x, other))


def test_endpoint_matches_predicted_waypoint():
    m = ContextForecast(cfg(v18_decoder="waypoint", v18_hypotheses=3)).eval()
    aux = m.forward_aux(torch.rand(2, 6, 2), torch.rand(2, 6, 5))
    assert torch.equal(aux["hypotheses"][:, :, -1], aux["waypoints"][:, :, -1])


def test_missing_context_rejected():
    with pytest.raises(ValueError):
        ContextForecast(cfg())(torch.rand(2, 6, 2))


def test_exact_prior_control_ignores_context_and_preserves_weights():
    from experiments.kaggle.models_v18 import build_model
    from experiments.kaggle.models_v15 import build_model as previous

    c = dict(
        model="flat_residual_mlp", L=30, H=60, hidden_size=16, num_layers=2, dropout=0.0
    )
    torch.manual_seed(19)
    base = previous(c).eval()
    torch.manual_seed(19)
    wrapped = build_model(dict(c, model="exact_control_v18")).eval()
    assert all(
        torch.equal(v, wrapped.base.state_dict()[k])
        for k, v in base.state_dict().items()
    )
    x = torch.rand(2, 30, 2)
    assert torch.equal(base(x), wrapped(torch.cat((x, torch.rand(2, 30, 25)), -1)))


def test_normalization_buffers_restore_and_transform_context():
    c = cfg(context_mean=[1.0] * 5, context_std=[2.0] * 5)
    m = ContextForecast(c).eval()
    torch.manual_seed(3)
    plain = ContextForecast(cfg()).eval()
    state = m.state_dict()
    state["context_mean"] = torch.zeros(5)
    state["context_std"] = torch.ones(5)
    plain.load_state_dict(state)
    x = torch.rand(2, 6, 2)
    ctx = torch.rand(2, 6, 5)
    assert torch.equal(m(x, ctx), plain(x, (ctx - 1) / 2))
