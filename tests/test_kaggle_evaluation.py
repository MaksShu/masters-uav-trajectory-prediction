import json
import numpy as np
import pytest
from experiments.kaggle.baselines import predict_baseline, evaluate_baseline
from experiments.kaggle.evaluation import (
    evaluate_predictions,
    save_evaluation,
    corrupt_history,
    paired_cluster_bootstrap,
)


def test_metrics_and_macro_are_analytic():
    actual = np.zeros((3, 2, 2))
    pred = np.array([[[3, 4]] * 2, [[3, 4]] * 2, [[0, 0]] * 2])
    metrics = evaluate_predictions(actual, pred, ["a", "a", "b"])
    assert metrics["ADE"] == pytest.approx(10 / 3)
    assert metrics["FDE"] == pytest.approx(10 / 3)
    assert metrics["RMSE"] == pytest.approx(np.sqrt(25 / 3))
    assert metrics["macro_ADE"] == 2.5
    assert metrics["bootstrap_macro_ADE_95"] is not None


def test_failures_remain_in_coverage(tmp_path):
    y = np.zeros((2, 3, 2))
    p = y.copy()
    p[1] = np.nan
    m = save_evaluation(tmp_path, y, p, ["a", "b"], widths=[100, 100], heights=[50, 50])
    assert m["coverage"] == 0.5
    assert m["n_sources_without_predictions"] == 1
    assert json.loads((tmp_path / "metrics.json").read_text())["ADE"] == 0
    assert np.load(tmp_path / "predictions.npz")["predicted"].shape == y.shape


@pytest.mark.parametrize("name", ["cv", "ca", "ctrv", "imm"])
def test_baselines_constant_velocity(name):
    x = np.column_stack((np.arange(10) * 0.01, np.arange(10) * 0.02))
    pred = predict_baseline(name, x, 5, width=640, height=480)
    assert pred.shape == (5, 2) and np.isfinite(pred).all()
    if name != "imm":
        assert np.allclose(
            pred, x[-1] + np.arange(1, 6)[:, None] * [0.01, 0.02], atol=1e-6
        )


def test_ca_analytic():
    t = np.arange(-9, 1) / 30
    x = np.column_stack((t * t, 2 * t * t))
    future = np.arange(1, 5) / 30
    assert np.allclose(
        predict_baseline("ca", x, 4), np.column_stack((future**2, 2 * future**2))
    )


def test_causal_gap_and_rejection():
    x = np.arange(12, dtype=float).reshape(1, 6, 2)
    x[0, 3:5] = np.nan
    out, valid = corrupt_history(x, max_gap=2)
    assert valid[0] and np.allclose(out, np.arange(12).reshape(1, 6, 2))
    changed = x.copy()
    changed[0, 5] = 1000
    out2, _ = corrupt_history(changed, max_gap=2)
    assert np.array_equal(out[0, 3:5], out2[0, 3:5])
    _, valid = corrupt_history(x, max_gap=1)
    assert not valid[0]
    x[0, 0] = np.nan
    _, valid = corrupt_history(x)
    assert not valid[0]


def test_paired_sources():
    y = np.zeros((3, 2, 2))
    a = y + 1
    b = y.copy()
    result = paired_cluster_bootstrap(y, a, b, ["a", "a", "b"])
    assert result["difference_macro_ADE"] == pytest.approx(np.sqrt(2))
    assert result["ci95"] == pytest.approx([np.sqrt(2)] * 2)


def test_imm_missing_dimensions_explicit_failure(tmp_path):
    x = np.zeros((1, 5, 2))
    y = np.zeros((1, 3, 2))
    result = evaluate_baseline("imm", {"X": x, "Y": y, "groups": ["a"]}, tmp_path)
    assert result["coverage"] == 0


def test_diagonal_bootstrap_summary_and_plots(tmp_path):
    from experiments.kaggle.evaluation import summarize_runs, plot_summary

    actual = np.zeros((2, 3, 2))
    pred = np.ones_like(actual)
    run = tmp_path / "results" / "cv"
    result = save_evaluation(
        run,
        actual,
        pred,
        ["a", "b"],
        metadata={
            "model": "cv",
            "L": 10,
            "H": 3,
            "split": "validation",
            "model_hz": 30,
        },
        widths=[3, 3],
        heights=[4, 4],
    )
    assert result["diagonal"]["macro_ADE"] == pytest.approx(1.0)
    assert result["diagonal"]["p90_euclidean"] == pytest.approx(1.0)
    assert result["diagonal"]["bootstrap_macro_ADE_95"] == pytest.approx([1.0, 1.0])
    (run / "timings.json").write_text(json.dumps({"latency_ms_p50": 2.0}))
    rows = summarize_runs(tmp_path / "results", tmp_path / "comparison.csv")
    assert rows[0]["diagonal_macro_ADE"] == pytest.approx(1.0)
    assert rows[0]["latency_ms_p50"] == 2.0
    pytest.importorskip("matplotlib")
    assert len(plot_summary(tmp_path / "results", tmp_path / "figures")) == 2


def test_ctrv_uses_isotropic_pixel_coordinates():
    t = np.arange(-29, 1) / 30
    xy = np.column_stack((100 + 50 * np.cos(t), 150 + 50 * np.sin(t)))
    scale = np.array([640, 480])
    expected = predict_baseline("ctrv", xy, 12)
    actual = predict_baseline("ctrv", xy / scale, 12, width=640, height=480) * scale
    assert np.allclose(actual, expected)
