"""Forward-only checks. These tests never call backward or an optimizer."""

import pytest
import torch
from experiments.kaggle.models import (
    build_model,
    encode_history,
    encode_target,
    decode_prediction,
    trajectory_loss,
)


@pytest.mark.parametrize("representation", ["absolute", "relative", "velocity"])
def test_representation_roundtrip(representation):
    x = torch.tensor([[[1.0, 2.0], [3.0, 5.0]]])
    y = torch.tensor([[[4.0, 7.0], [6.0, 10.0]]])
    assert torch.allclose(
        decode_prediction(x, encode_target(x, y, representation), representation), y
    )
    assert encode_history(x, representation).shape == x.shape


@pytest.mark.parametrize("architecture", ["transformer", "gru", "lstm", "tcn", "mlp"])
@pytest.mark.parametrize("output_mode", ["nar", "ar"])
def test_forward_shape(architecture, output_mode):
    model = build_model(
        {
            "L": 4,
            "H": 3,
            "hidden_size": 8,
            "num_heads": 2,
            "num_layers": 1,
            "architecture": architecture,
            "output_mode": output_mode,
        }
    ).eval()
    with torch.inference_mode():
        result = model(torch.zeros(2, 4, 2))
    assert result.shape == (2, 3, 2)
    assert torch.isfinite(result).all()


@pytest.mark.parametrize("position", ["sinusoidal", "learnable", "none"])
def test_ablation(position):
    model = build_model(
        {
            "L": 4,
            "H": 2,
            "hidden_size": 8,
            "num_layers": 1,
            "attention": False,
            "pooling": "last",
            "positional_encoding": position,
        }
    ).eval()
    with torch.inference_mode():
        assert model(torch.zeros(1, 4, 2)).shape == (1, 2, 2)


def test_losses():
    prediction = torch.tensor([[[3.0, 4.0], [0.0, 0.0]]])
    target = torch.zeros_like(prediction)
    assert trajectory_loss(prediction, target, {"loss": "mse"}).item() == 6.25
    assert (
        trajectory_loss(prediction, target, {"loss": "ade_fde", "fde_lambda": 2}).item()
        == 2.5
    )
    assert trajectory_loss(target, target, {"loss": "smooth_l1"}).item() == 0


def test_exact_baseline_structure():
    from App.predictors.transformer import TransformerTrajectoryPredictor

    original = TransformerTrajectoryPredictor().eval()
    model = build_model({}).eval()
    model.load_state_dict(original.state_dict(), strict=True)
    x = torch.zeros(1, 30, 2)
    with torch.inference_mode():
        assert torch.allclose(model(x), original(x), atol=1e-6)


@pytest.mark.parametrize("representation", ["relative", "velocity"])
def test_ar_representation_rolling_convention(representation):
    model = build_model(
        {
            "L": 3,
            "H": 3,
            "hidden_size": 8,
            "num_layers": 1,
            "output_mode": "ar",
            "representation": representation,
        }
    )

    def one_step(history):
        if representation == "relative":
            assert torch.equal(history[:, -1], torch.zeros_like(history[:, -1]))
        else:
            assert torch.equal(history[:, 0], torch.zeros_like(history[:, 0]))
        return torch.ones(len(history), 1, 2)

    model._forward = one_step
    x = torch.zeros(1, 3, 2)
    with torch.inference_mode():
        predicted = decode_prediction(x, model(x), representation)
    assert torch.equal(predicted, torch.tensor([[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]]))


def test_recurrent_ar_encodes_history_once():
    model = build_model(
        {
            "L": 4,
            "H": 3,
            "hidden_size": 8,
            "num_layers": 1,
            "num_heads": 2,
            "output_mode": "ar",
            "ar_decoder": "gru",
        }
    ).eval()
    calls = []
    hook = model.encoder.register_forward_hook(lambda *args: calls.append(1))
    with torch.inference_mode():
        predicted = model(torch.zeros(2, 4, 2))
    hook.remove()
    assert predicted.shape == (2, 3, 2) and len(calls) == 1
