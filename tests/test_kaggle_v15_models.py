import inspect
import pytest
import torch
from experiments.kaggle.models_v14 import TransformerTrajectoryPredictor
from experiments.kaggle.models_v15 import build_model, ResidualTransformerCore


def cfg(**updates):
    return dict(
        dict(
            model="residual_original_transformer",
            L=30,
            H=60,
            hidden_size=16,
            num_layers=1,
            num_heads=4,
            dropout=0.0,
            v15_center_input=True,
            v15_zero_head=True,
        ),
        **updates,
    )


def test_anchor_only_equals_original_output_plus_last_position():
    torch.manual_seed(11)
    original = TransformerTrajectoryPredictor(30, 60, 16, 1, 4, 0.0).eval()
    residual = build_model(cfg(v15_center_input=False, v15_zero_head=False)).eval()
    residual.base.load_state_dict(original.state_dict(), strict=True)
    x = torch.rand(3, 30, 2)
    with torch.no_grad():
        torch.testing.assert_close(residual(x), original(x) + x[:, -1:], rtol=0, atol=0)
    assert "pos_encoding" not in residual.base.state_dict()
    assert "pos_encoding" in dict(residual.base.named_buffers())


@pytest.mark.parametrize("pooling", ["mean", "last", "flatten"])
@pytest.mark.parametrize("revin", [False, True])
def test_zero_head_initializes_exact_persistence(pooling, revin):
    model = build_model(cfg(v15_pooling=pooling, v15_revin=revin)).eval()
    x = torch.rand(4, 30, 2)
    with torch.no_grad():
        assert torch.equal(model(x), x[:, -1:].expand(-1, 60, -1))


@pytest.mark.parametrize("pooling", ["mean", "last", "flatten"])
@pytest.mark.parametrize("revin", [False, True])
def test_centered_forecast_translation_equivariance(pooling, revin):
    torch.manual_seed(3)
    model = build_model(
        cfg(v15_pooling=pooling, v15_revin=revin, v15_zero_head=False)
    ).eval()
    x = torch.rand(3, 30, 2)
    offset = torch.tensor([0.3, -0.2])[None, None]
    with torch.no_grad():
        a, b = model(x), model(x + offset)
    torch.testing.assert_close(b, a + offset, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("pooling", ["mean", "last", "flatten"])
def test_batch_composition_and_order_do_not_change_predictions(pooling):
    torch.manual_seed(2)
    model = build_model(
        cfg(v15_pooling=pooling, v15_zero_head=False, v15_revin=True)
    ).eval()
    x = torch.rand(4, 30, 2)
    with torch.no_grad():
        batch, single, permuted = model(x), model(x[:1]), model(x[[3, 0, 2, 1]])
    torch.testing.assert_close(single, batch[:1], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(permuted, batch[[3, 0, 2, 1]], atol=1e-6, rtol=1e-5)


def test_reversible_scaling_constant_history_is_finite_and_uses_observed_only():
    model = build_model(cfg(v15_revin=True, v15_zero_head=False)).eval()
    x = torch.full((3, 30, 2), 0.4, requires_grad=True)
    prediction = model(x)
    assert torch.isfinite(prediction).all()
    prediction.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert list(inspect.signature(model.forward).parameters) == ["x"]
    with pytest.raises(TypeError):
        model(x, torch.rand(3, 60, 2))


def test_zero_head_unblocks_encoder_after_first_update():
    torch.manual_seed(5)
    model = build_model(cfg())
    x = torch.rand(3, 30, 2)
    target = x[:, -1:] + 0.01
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    optimizer.zero_grad()
    loss = (model(x) - target).square().mean()
    loss.backward()
    assert model.base.decoder[-1].weight.grad.abs().sum() > 0
    assert model.base.input_proj.weight.grad.abs().sum() == 0
    optimizer.step()
    optimizer.zero_grad()
    (model(x) - target).square().mean().backward()
    assert torch.isfinite(model.base.input_proj.weight.grad).all()
    assert model.base.input_proj.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("stages", [1, 4, 8])
def test_complete_horizon_and_teacher_prefix_are_preserved(stages):
    model = build_model(cfg(v14_stages=stages)).eval()
    x, y = torch.rand(2, 30, 2), torch.rand(2, 60, 2)
    with torch.no_grad():
        assert model(x).shape == (2, 60, 2)
        tf = model.forward_teacher_forced(x, y)
    assert tf.shape == (2, 60, 2)
    start = 0
    for n in model.stage_lengths:
        anchor = torch.cat([x, y[:, :start]], 1)[:, -1:]
        assert torch.equal(tf[:, start : start + n], anchor.expand(-1, n, -1))
        start += n
    assert start == 60


def test_pre_norm_preserves_state_shapes_and_has_finite_gradients():
    model = build_model(cfg(v15_pre_norm=True, v15_zero_head=False))
    assert all(layer.norm_first for layer in model.base.encoder.layers)
    x = torch.rand(2, 30, 2)
    model(x).square().mean().backward()
    assert torch.isfinite(model.base.input_proj.weight.grad).all()


@pytest.mark.parametrize(
    "updates",
    [
        dict(v15_revin="yes"),
        dict(v15_center_input=1),
        dict(v15_pooling="max"),
        dict(v15_std_floor=0),
        dict(v15_revin=True, v15_center_input=False),
        dict(dropout=float("nan")),
    ],
)
def test_invalid_normalization_and_pooling_configs_fail(updates):
    with pytest.raises(ValueError):
        build_model(cfg(**updates))


def test_fixed_pixel_scaling_roundtrip_uses_reference_units():
    torch.manual_seed(6)
    model = build_model(cfg(v15_pixel_scale=True, v15_zero_head=False)).eval()
    x = torch.rand(3, 30, 2)
    with torch.no_grad():
        scaled = (x - x[:, -1:]) * torch.tensor([19.2, 10.8])
        memory = model.base.encoder(
            model.base.input_proj(scaled) + model.base.pos_encoding
        )
        expected = x[:, -1:] + model.base.decoder(memory.mean(1)).reshape(
            3, 60, 2
        ) / torch.tensor([19.2, 10.8])
        torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
        shifted = model(x + torch.tensor([0.2, 0.1]))
        torch.testing.assert_close(
            shifted, model(x) + torch.tensor([0.2, 0.1]), rtol=1e-5, atol=2e-6
        )


@pytest.mark.parametrize(
    "pixel_scale,anchor_context", [(False, True), (True, False), (True, True)]
)
def test_optional_context_and_fixed_scale_keep_zero_initial_persistence(
    pixel_scale, anchor_context
):
    model = build_model(
        cfg(v15_pixel_scale=pixel_scale, v15_anchor_context=anchor_context)
    ).eval()
    x = torch.rand(2, 30, 2)
    with torch.no_grad():
        assert torch.equal(model(x), x[:, -1:].expand(-1, 60, -1))


def test_anchor_context_explicitly_conditions_on_absolute_framing():
    torch.manual_seed(4)
    model = build_model(cfg(v15_anchor_context=True, v15_zero_head=False)).eval()
    x = torch.rand(3, 30, 2)
    offset = torch.tensor([0.2, -0.1])[None, None]
    with torch.no_grad():
        a = model(x)
        b = model(x + offset)
    # This optional branch intentionally breaks translation equivariance.
    assert not torch.allclose(b, a + offset, rtol=1e-5, atol=1e-6)
    assert model.base.anchor_projection is not None


def test_revin_and_fixed_scaling_are_not_silently_combined():
    with pytest.raises(ValueError):
        build_model(cfg(v15_revin=True, v15_pixel_scale=True))


def test_same_seed_anchor_only_has_identical_original_trainable_weights():
    original_cfg = cfg(model="original_window_transformer")
    torch.manual_seed(37)
    original = build_model(original_cfg).eval()
    torch.manual_seed(37)
    residual = build_model(cfg(v15_center_input=False, v15_zero_head=False)).eval()
    for name, value in original.base.state_dict().items():
        assert torch.equal(value, residual.base.state_dict()[name]), name
    x = torch.rand(2, 30, 2)
    with torch.no_grad():
        torch.testing.assert_close(residual(x), original(x) + x[:, -1:], rtol=0, atol=0)


def test_same_seed_centering_and_zero_init_do_not_change_encoder_initialization():
    torch.manual_seed(39)
    raw = build_model(cfg(v15_center_input=False, v15_zero_head=False))
    torch.manual_seed(39)
    centered = build_model(cfg(v15_center_input=True, v15_zero_head=False))
    torch.manual_seed(39)
    zero = build_model(cfg(v15_center_input=True, v15_zero_head=True))
    for name, value in raw.base.state_dict().items():
        assert torch.equal(value, centered.base.state_dict()[name]), name
        if not name.startswith("decoder.7."):
            assert torch.equal(value, zero.base.state_dict()[name]), name


def test_pre_norm_preserves_other_trainable_initial_values_including_flatten_head():
    torch.manual_seed(41)
    plain = build_model(cfg(v15_pooling="flatten", v15_pre_norm=False))
    torch.manual_seed(41)
    pre = build_model(cfg(v15_pooling="flatten", v15_pre_norm=True))
    for name, value in plain.base.state_dict().items():
        assert torch.equal(value, pre.base.state_dict()[name]), name
