import io
import pytest
import torch
from experiments.kaggle.models_v20 import build_model


def config(model, **kw):
    result = dict(
        model=model,
        L=30,
        H=6,
        hidden_size=16,
        num_layers=1,
        num_heads=4,
        v20_d_ff=32,
        dropout=0.0,
        v20_fc_dropout=0.0,
        v20_velocity_mean=[0.001, -0.002],
        v20_velocity_std=[0.02, 0.03],
    )
    result.update(kw)
    return result


@pytest.mark.parametrize(
    "name", ["official_dlinear", "official_patchtst", "official_giuliari"]
)
def test_shapes_gradients_and_saved_buffers(name):
    torch.manual_seed(42)
    model = build_model(config(name)).eval()
    x = torch.rand(2, 30, 2)
    y = torch.rand(2, 6, 2)
    prediction = (
        model.forward_teacher_forced(x, y)
        if hasattr(model, "forward_teacher_forced")
        else model(x)
    )
    assert prediction.shape == y.shape and torch.isfinite(prediction).all()
    loss = (prediction - y).square().mean()
    if hasattr(model, "auxiliary_loss"):
        loss = loss + model.auxiliary_loss(x)
    loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()
    )
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    second = build_model(config(name)).eval()
    second.load_state_dict(torch.load(buffer, weights_only=True))
    with torch.no_grad():
        assert torch.equal(model(x), second(x))


@pytest.mark.parametrize("name", ["official_dlinear", "official_patchtst"])
def test_wrapper_does_not_add_anchor_or_change_author_output(name):
    model = build_model(config(name)).eval()
    x = torch.rand(3, 30, 2)
    assert torch.equal(model(x), model.model(x))


def test_giuliari_teacher_prefix_is_causal_and_first_output_matches_rollout():
    model = build_model(config("official_giuliari")).eval()
    x = torch.rand(2, 30, 2)
    y = torch.rand(2, 6, 2)
    with torch.no_grad():
        a = model.forward_teacher_forced(x, y)
        changed = y.clone()
        changed[:, 3:] += 10
        b = model.forward_teacher_forced(x, changed)
        assert torch.allclose(a[:, :4], b[:, :4], atol=1e-6)
        assert torch.allclose(a[:, :1], model(x)[:, :1], atol=1e-6)


def test_giuliari_cached_encoder_matches_author_repeated_full_forward():
    model = build_model(config("official_giuliari")).eval()
    x = torch.rand(2, 30, 2)
    source = model.source(x)
    decoder = model.start(x)
    with torch.no_grad():
        for _ in range(model.pred_len):
            sm, tm = model.masks(source, decoder.shape[1])
            out = model.model(source, decoder, sm, tm)
            decoder = torch.cat((decoder, out[:, -1:]), 1)
        expected = model.positions(x, decoder[:, 1:, :2])
        assert torch.allclose(model(x), expected, atol=1e-6, rtol=1e-6)


def test_giuliari_finite_positive_training_statistics_required():
    with pytest.raises(ValueError):
        build_model(config("official_giuliari", v20_velocity_std=[0.0, 1.0]))
