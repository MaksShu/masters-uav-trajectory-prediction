from dataclasses import replace
import math
import numpy as np
import pytest
from App.config.settings import AppConfig
from App.predictors.imm import IMMPredictor
from App.predictors.imm_core import (
    ConstantVelocity,
    ConstantAcceleration,
    CTRV_EKF,
    IMM5,
    MultiObjectIMM,
    combine_states,
)


def test_distinct_motion_models():
    state = np.array([0.0, 0.0, 10.0, 0.0, 1.0, 2.0])
    models = [ConstantVelocity(dt=1), ConstantAcceleration(dt=1), CTRV_EKF(dt=1)]
    for model in models:
        model.set_state(state)
        model.predict()
    assert models[0].x == pytest.approx([10, 0, 10, 0, 0, 0])
    assert models[1].x == pytest.approx([11, 0, 12, 0, 0, 2])
    assert models[2].x == pytest.approx(
        [10 * math.sin(1), 10 * (1 - math.cos(1)), 10, 1, 1, 0]
    )


def test_zero_turn_jacobian_includes_position_sensitivity_to_turn():
    model = CTRV_EKF(dt=0.2)
    state = np.array([0.0, 0.0, 10.0, 0.0, 0.0, 0.0])
    assert model._F_jacobian(state)[1, 4] == pytest.approx(0.5 * 10 * 0.2**2, rel=1e-5)
    straight = model._f(state)
    state[4] = 1e-10
    assert model._f(state)[:2] == pytest.approx(straight[:2], abs=1e-8)


def test_heading_mixing_across_branch_cut():
    states = np.zeros((2, 6))
    states[:, 3] = [np.pi - 0.01, -np.pi + 0.01]
    mean, covariance = combine_states(
        states, [np.eye(6), np.eye(6)], np.array([0.5, 0.5])
    )
    assert abs(abs(mean[3]) - np.pi) < 1e-10
    assert covariance[3, 3] == pytest.approx(1.0001)


def test_likelihoods_do_not_collapse_to_equal_weights():
    models = [ConstantVelocity(), ConstantVelocity()]
    models[0].set_state([0, 0, 0, 0, 0, 0])
    models[1].set_state([1, 0, 0, 0, 0, 0])
    imm = IMM5(models, trans_mat=np.eye(2))
    imm.step([1000, 0])
    assert imm.mu[1] > 0.9999
    assert imm.mu.sum() == pytest.approx(1)


def test_forecast_runs_markov_interaction_and_restores_filter():
    models = [ConstantVelocity(dt=0.1), CTRV_EKF(dt=0.1)]
    for model in models:
        model.set_state([0, 0, 10, 0, 0.5, 0])
    imm = IMM5(models, [[0.7, 0.3], [0.1, 0.9]], [0.9, 0.1])
    saved = [model.copy_state() for model in models]
    weights = imm.mu.copy()
    future = imm.predict_future(5)
    assert imm.mu == pytest.approx(weights)
    for model, (state, covariance) in zip(models, saved):
        assert model.x == pytest.approx(state)
        assert model.P == pytest.approx(covariance)
    expected = []
    for _ in range(5):
        imm.step()
        expected.append(imm.estimate()[0])
    assert np.array(future) == pytest.approx(np.array(expected))


def test_unreachable_model_and_single_model_are_valid():
    imm = IMM5([ConstantVelocity(), ConstantVelocity()], np.eye(2), [1, 0])
    imm.initialize_from_detection([2, 3])
    imm.step([2, 3])
    assert imm.mu == pytest.approx([1, 0])
    assert np.isfinite(imm.estimate()[1]).all()
    single = IMM5([ConstantVelocity()])
    single.initialize_from_detection([2, 3])
    single.step()
    assert single.mu == pytest.approx([1])


@pytest.mark.parametrize(
    "transition", [[[0.2, 0.2], [0.1, 0.9]], [[1, -1], [0, 1]], [[np.nan, 0], [0, 1]]]
)
def test_invalid_transitions_are_rejected(transition):
    with pytest.raises(ValueError):
        IMM5([ConstantVelocity(), ConstantVelocity()], transition)


def test_new_detection_not_assimilated_twice_and_tracks_expire():
    manager = MultiObjectIMM(max_missed=1)
    manager.update({"7": [5, 8]})
    state, covariance = manager.get_state(7)
    assert state[:2] == pytest.approx([5, 8])
    assert covariance[:2, :2] == pytest.approx(np.eye(2) * 10)
    assert manager.update({}) == []
    assert manager.update({}) == [7]


@pytest.mark.parametrize("velocity", [[20, 0], [0, 20], [-20, 0], [0, -20], [0, 0]])
def test_history_replay_predicts_straight_motion_in_all_directions(velocity):
    config = replace(AppConfig(), model_hz=30, forecast_points=30)
    velocity = np.array(velocity)
    history = np.array([300, 200]) + np.arange(30)[:, None] / 30 * velocity
    result = IMMPredictor(config).predict(history / [640, 480], 640, 480)
    expected = history[-1] + np.arange(1, 31)[:, None] / 30 * velocity
    assert result == pytest.approx(expected, abs=0.1)


def test_covariance_stays_symmetric_positive_semidefinite_on_turn():
    manager = MultiObjectIMM(dt=0.1)
    for t in np.arange(0, 5, 0.1):
        manager.update({1: [100 + 30 * math.sin(t), 100 + 30 * (1 - math.cos(t))]})
        _, P = manager.get_state(1)
        assert P == pytest.approx(P.T, abs=1e-10)
        assert np.linalg.eigvalsh(P).min() >= -1e-9
        assert manager.tracks[1]["imm"].mu.sum() == pytest.approx(1)


@pytest.mark.parametrize(
    "history", [[], [[1, 2]], [[1, np.nan], [2, 3]], [[1, 2, 3], [4, 5, 6]]]
)
def test_bad_history_is_rejected(history):
    with pytest.raises(ValueError):
        IMMPredictor(AppConfig()).predict(history, 640, 480)


@pytest.mark.parametrize("kind", ["ca", "ctrv"])
def test_acceleration_and_turn_forecasts_follow_their_motion(kind):
    manager = MultiObjectIMM(dt=0.05, create_params={"models": [{"type": kind}]})

    def path(t):
        if kind == "ca":
            return [100 + 10 * t + t * t, 200]
        return [100 + 40 * math.sin(0.5 * t), 200 + 40 * (1 - math.cos(0.5 * t))]

    for t in np.arange(0, 3, 0.05):
        manager.update({1: path(t)})
    future = np.array(manager.predict_track_future(1, 20))
    expected = np.array([path(2.95 + 0.05 * i) for i in range(1, 21)])
    assert np.linalg.norm(future - expected, axis=1).max() < 1.5


def test_forecast_restores_filter_even_when_a_model_raises():
    from unittest.mock import patch

    model = ConstantVelocity()
    imm = IMM5([model])
    imm.initialize_from_detection([2, 3], speed_guess=10)
    saved = model.copy_state()
    probabilities = imm.mu.copy()

    def fail():
        model.x[0] = 999
        raise RuntimeError("forecast failed")

    with patch.object(model, "predict", side_effect=fail):
        with pytest.raises(RuntimeError):
            imm.predict_future(3)
    assert model.x == pytest.approx(saved[0])
    assert model.P == pytest.approx(saved[1])
    assert imm.mu == pytest.approx(probabilities)


def test_fast_mean_forecast_matches_full_imm_rollout():
    models = [ConstantVelocity(), ConstantAcceleration(), CTRV_EKF()]
    for model, rate in zip(models, [0, 0.1, 0.3]):
        model.set_state([20, 40, 10, 3.13, rate, 1])
    imm = IMM5(models, mu0=[0.2, 0.3, 0.5])
    full = np.array(imm.predict_future(20))[:, :2]
    fast = np.array(imm.forecast_positions(20))
    assert fast == pytest.approx(full, abs=1e-8)


def test_incremental_imm_reuses_state_and_handles_irregular_timestamps():
    config = AppConfig()
    predictor = IMMPredictor(config)

    def history(t):
        times = t - np.arange(29, -1, -1) / 30
        return np.column_stack((100 + 20 * times, 200 - 10 * times))

    predictor.predict_track_pixels(1, history(1.0), 1.0)
    model = predictor.tracks[1][0]
    future = predictor.predict_track_pixels(1, history(1.105), 1.105)
    assert predictor.tracks[1][0] is model
    expected = np.array([100 + 20 * 1.105, 200 - 10 * 1.105]) + np.arange(1, 61)[
        :, None
    ] / 30 * [20, -10]
    assert future == pytest.approx(expected, abs=0.2)
    predictor.retain(set())
    assert not predictor.tracks
