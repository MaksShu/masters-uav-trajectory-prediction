"""IMM with distinct CV, CA and coordinated-turn motion models.

Shared state: [x, y, speed, heading, turn_rate, acceleration]. Transition
matrices use rows for the origin model and columns for the destination model.
Position and speed are in pixels and pixels/second; angular rates are radians/s.
"""

import math
import time
import numpy as np


def wrap_angle(value):
    return (value + np.pi) % (2 * np.pi) - np.pi


def gaussian_log_likelihood(innovation, covariance):
    covariance = (covariance + covariance.T) / 2
    factor = np.linalg.cholesky(covariance)
    if len(innovation) == 2:
        first = innovation[0] / factor[0, 0]
        residual = np.array(
            [first, (innovation[1] - factor[1, 0] * first) / factor[1, 1]]
        )
    else:
        residual = np.linalg.solve(factor, innovation)
    return float(
        -0.5
        * (
            len(innovation) * math.log(2 * math.pi)
            + 2 * np.log(np.diag(factor)).sum()
            + residual @ residual
        )
    )


def gaussian_likelihood(y, S):
    return math.exp(gaussian_log_likelihood(y, S))


class MotionFilter:
    kind = "cv"

    def __init__(
        self,
        dt=1 / 30,
        q_v=1.0,
        q_yaw=1e-3,
        q_yaw_rate=1e-3,
        r_pos=4.0,
        q_acceleration=4.0,
    ):
        values = np.array([dt, q_v, q_yaw, q_yaw_rate, r_pos, q_acceleration])
        if (
            not np.isfinite(values).all()
            or dt <= 0
            or r_pos <= 0
            or np.any(values[1:] < 0)
        ):
            raise ValueError("Invalid motion model time step or noise")
        self.dt = float(dt)
        self.x = np.zeros(6)
        self.P = np.eye(6) * 10
        # Noise parameters are variance rates, scaled to the sampling interval.
        self.Q = np.diag([1e-3, 1e-3, q_v, q_yaw, q_yaw_rate, q_acceleration]) * self.dt
        self.R = np.eye(2) * r_pos
        self.log_likelihood = 0.0

    def set_state(self, x_init, P_init=None):
        x = np.asarray(x_init, dtype=float)
        # Accept legacy 5D initial states with zero acceleration.
        if x.shape == (5,):
            x = np.r_[x, 0.0]
        if x.shape != (6,) or not np.isfinite(x).all():
            raise ValueError("State must contain six finite values")
        P = np.eye(6) * 10 if P_init is None else np.asarray(P_init, dtype=float)
        if P.shape == (5, 5):
            expanded = np.eye(6) * 10
            expanded[:5, :5] = P
            P = expanded
        if P.shape != (6, 6) or not np.isfinite(P).all():
            raise ValueError("Invalid state covariance")
        self.x, self.P = x.copy(), (P + P.T) / 2
        self.x[3] = wrap_angle(self.x[3])

    def set_from_state(self, x, P):
        self.set_state(x, P)

    def copy_state(self):
        return self.x.copy(), self.P.copy()

    def _f(self, state):
        x = state.copy()
        dt = self.dt
        speed, heading, rate, acceleration = state[2:]
        if self.kind == "ctrv":
            half_turn = rate * dt / 2
            distance = speed * dt * np.sinc(half_turn / np.pi)
            x[:2] += distance * np.array(
                [math.cos(heading + half_turn), math.sin(heading + half_turn)]
            )
            x[3] += rate * dt
            x[5] = 0
        else:
            distance = speed * dt
            if self.kind == "ca":
                distance += 0.5 * acceleration * dt**2
                x[2] += acceleration * dt
            else:
                x[5] = 0
            x[:2] += distance * np.array([math.cos(heading), math.sin(heading)])
            x[4] = 0
        return x

    def _F_jacobian(self, state):
        dt = self.dt
        speed, heading, rate, acceleration = state[2:]
        F = np.eye(6)
        if self.kind == "ctrv":
            half = rate * dt / 2
            sinc = np.sinc(half / np.pi)
            derivative = (
                (-half / 3 + half**3 / 30)
                if abs(half) < 1e-4
                else (half * math.cos(half) - math.sin(half)) / half**2
            )
            direction = np.array([math.cos(heading + half), math.sin(heading + half)])
            normal = np.array([-direction[1], direction[0]])
            F[:2, 2] = dt * sinc * direction
            F[:2, 3] = speed * dt * sinc * normal
            F[:2, 4] = speed * dt**2 / 2 * (derivative * direction + sinc * normal)
            F[3, 4] = dt
            F[5, :] = 0
        else:
            direction = np.array([math.cos(heading), math.sin(heading)])
            distance = speed * dt + (
                0.5 * acceleration * dt**2 if self.kind == "ca" else 0
            )
            F[:2, 2] = dt * direction
            F[:2, 3] = distance * np.array([-direction[1], direction[0]])
            F[4, :] = 0
            if self.kind == "ca":
                F[:2, 5] = 0.5 * dt**2 * direction
                F[2, 5] = dt
            else:
                F[5, :] = 0
        return F

    def predict(self):
        F = self._F_jacobian(self.x)
        self.x = self._f(self.x)
        self.x[3] = wrap_angle(self.x[3])
        self.P = F @ self.P @ F.T + self.Q
        self.P = (self.P + self.P.T) / 2

    def update(self, z):
        z = np.asarray(z, dtype=float)
        if z.shape != (2,) or not np.isfinite(z).all():
            raise ValueError("Detection must contain two finite coordinates")
        residual = z - self.x[:2]
        covariance = self.P[:2, :2] + self.R
        # Solve the 2D innovation system explicitly through Cholesky. This
        # avoids repeated tiny BLAS solves without determinant cancellation.
        factor = np.linalg.cholesky(covariance)
        first = self.P[:, 0] / factor[0, 0]
        second = (self.P[:, 1] - factor[1, 0] * first) / factor[1, 1]
        right = second / factor[1, 1]
        left = (first - factor[1, 0] * right) / factor[0, 0]
        gain = np.column_stack((left, right))
        self.log_likelihood = gaussian_log_likelihood(residual, covariance)
        self.x += gain @ residual
        self.x[3] = wrap_angle(self.x[3])
        correction = np.eye(6)
        correction[:, :2] -= gain
        self.P = correction @ self.P @ correction.T + gain @ self.R @ gain.T
        self.P = (self.P + self.P.T) / 2
        return math.exp(self.log_likelihood), residual, covariance


class ConstantVelocity(MotionFilter):
    kind = "cv"


class ConstantAcceleration(MotionFilter):
    kind = "ca"


class CTRV_EKF(MotionFilter):
    kind = "ctrv"


# Historical import names retained; all models now use the documented 6D state.
KalmanCV5 = ConstantVelocity
KalmanCA5 = ConstantAcceleration


def combine_states(states, covariances, weights):
    states = np.asarray(states)
    mean = weights @ states
    # Average offsets from one heading so angles near ±π stay close together.
    reference = states[np.argmax(weights), 3]
    mean[3] = wrap_angle(reference + weights @ wrap_angle(states[:, 3] - reference))
    differences = states - mean
    differences[:, 3] = wrap_angle(differences[:, 3])
    covariance = sum(
        weight * (P + np.outer(delta, delta))
        for weight, P, delta in zip(weights, covariances, differences)
    )
    return mean, (covariance + covariance.T) / 2


class IMM5:
    def __init__(self, models, trans_mat=None, mu0=None):
        self.models = list(models)
        self.nm = len(self.models)
        if not self.nm:
            raise ValueError("IMM requires at least one model")
        if trans_mat is None:
            self.trans = (
                np.eye(1)
                if self.nm == 1
                else np.full((self.nm, self.nm), 0.05 / (self.nm - 1))
            )
            np.fill_diagonal(self.trans, 1.0 if self.nm == 1 else 0.95)
        else:
            self.trans = np.asarray(trans_mat, dtype=float).copy()
        if (
            self.trans.shape != (self.nm, self.nm)
            or not np.isfinite(self.trans).all()
            or np.any(self.trans < 0)
            or not np.allclose(self.trans.sum(axis=1), 1.0)
        ):
            raise ValueError(
                "Transition matrix must be finite, nonnegative and row-stochastic"
            )
        weights = np.ones(self.nm) if mu0 is None else np.asarray(mu0, dtype=float)
        if (
            weights.shape != (self.nm,)
            or not np.isfinite(weights).all()
            or np.any(weights < 0)
            or weights.sum() <= 0
        ):
            raise ValueError("Invalid model probabilities")
        self.mu = weights / weights.sum()

    def initialize_from_detection(self, z, speed_guess=0.0, yaw_guess=0.0):
        z = np.asarray(z, dtype=float)
        if z.shape != (2,) or not np.isfinite(z).all():
            raise ValueError("Invalid initial detection")
        for model in self.models:
            model.set_state(np.r_[z, speed_guess, yaw_guess, 0.0, 0.0])

    def _mixing(self):
        prior = self.trans.T @ self.mu
        states, covariances = zip(*(model.copy_state() for model in self.models))
        mixed_states, mixed_covariances = [], []
        for destination in range(self.nm):
            if prior[destination] == 0:
                # Unreachable destinations have no conditional mixing weights.
                mixed_states.append(states[destination].copy())
                mixed_covariances.append(covariances[destination].copy())
            else:
                weights = self.trans[:, destination] * self.mu / prior[destination]
                state, covariance = combine_states(states, covariances, weights)
                mixed_states.append(state)
                mixed_covariances.append(covariance)
        return mixed_states, mixed_covariances, prior

    def step(self, z=None):
        states, covariances, prior = self._mixing()
        for model, state, covariance in zip(self.models, states, covariances):
            model.set_from_state(state, covariance)
            model.predict()
        if z is None:
            self.mu = prior / prior.sum()
            return
        logs = np.full(self.nm, -np.inf)
        for index, model in enumerate(self.models):
            model.update(z)
            if prior[index] > 0:
                logs[index] = math.log(prior[index]) + model.log_likelihood
        weights = np.exp(logs - np.max(logs))
        self.mu = weights / weights.sum()

    def estimate(self):
        states, covariances = zip(*(model.copy_state() for model in self.models))
        return combine_states(states, covariances, self.mu)

    def forecast_positions(self, steps):
        """Mean-only IMM rollout; covariance cannot affect prediction-only means.

        Keep full predict_future for callers needing full states/covariances.
        This fast path neither mutates models nor computes unused covariance.
        """
        if not isinstance(steps, (int, np.integer)) or steps < 0:
            raise ValueError("Forecast steps must be a nonnegative integer")
        states = np.array([model.x for model in self.models])
        probabilities = self.mu.copy()
        dt = np.array([model.dt for model in self.models])
        turning = np.array([model.kind == "ctrv" for model in self.models])
        accelerating = np.array([model.kind == "ca" for model in self.models])
        positions = []
        for _ in range(steps):
            prior = self.trans.T @ probabilities
            mixing = np.divide(
                self.trans * probabilities[:, None],
                prior[None, :],
                out=np.zeros_like(self.trans),
                where=prior[None, :] > 0,
            )
            mixed = mixing.T @ states
            reference = states[np.argmax(mixing, axis=0), 3]
            differences = wrap_angle(states[:, 3, None] - reference[None, :])
            mixed[:, 3] = wrap_angle(reference + np.sum(mixing * differences, axis=0))
            mixed = np.where(prior[:, None] > 0, mixed, states)
            rate = np.where(turning, mixed[:, 4], 0.0)
            acceleration = np.where(accelerating, mixed[:, 5], 0.0)
            half = rate * dt / 2
            distance = (
                mixed[:, 2] * dt * np.sinc(half / np.pi) + 0.5 * acceleration * dt**2
            )
            angle = mixed[:, 3] + half
            states = mixed.copy()
            states[:, 0] += distance * np.cos(angle)
            states[:, 1] += distance * np.sin(angle)
            states[:, 2] += acceleration * dt
            states[:, 3] = wrap_angle(mixed[:, 3] + rate * dt)
            states[:, 4], states[:, 5] = rate, acceleration
            probabilities = prior / prior.sum()
            positions.append(probabilities @ states[:, :2])
        return positions

    def predict_future(self, steps):
        if not isinstance(steps, (int, np.integer)) or steps < 0:
            raise ValueError("Forecast steps must be a nonnegative integer")
        saved = [model.copy_state() for model in self.models]
        probabilities = self.mu.copy()
        likelihoods = [model.log_likelihood for model in self.models]
        future = []
        try:
            for _ in range(steps):
                self.step()
                future.append(self.estimate()[0])
        finally:
            for model, (state, covariance), likelihood in zip(
                self.models, saved, likelihoods
            ):
                model.set_from_state(state, covariance)
                model.log_likelihood = likelihood
            self.mu = probabilities
        return future


class MultiObjectIMM:
    def __init__(self, dt=1 / 60, create_params=None, max_missed=60):
        if not np.isfinite(dt) or dt <= 0 or max_missed < 0:
            raise ValueError("Invalid tracking interval or retention")
        self.dt, self.max_missed = float(dt), int(max_missed)
        self.tracks = {}
        self.create_params = (
            create_params
            if create_params is not None
            else {
                "models": [
                    {"type": "cv", "q_v": 0.1},
                    {"type": "ca", "q_v": 0.1, "q_acceleration": 4.0},
                    {"type": "ctrv", "q_v": 0.1, "q_yaw_rate": 0.01},
                ],
                "mu0": [0.7, 0.2, 0.1],
            }
        )

    def _create_imm_from_params(self, z):
        params = (
            self.create_params() if callable(self.create_params) else self.create_params
        )
        kinds = {"cv": ConstantVelocity, "ca": ConstantAcceleration, "ctrv": CTRV_EKF}
        models = []
        for spec in params["models"]:
            options = dict(spec)
            kind = options.pop("type")
            if kind not in kinds:
                raise ValueError(f"Unknown model type {kind}")
            models.append(kinds[kind](dt=self.dt, **options))
        imm = IMM5(models, params.get("trans_mat"), params.get("mu0"))
        imm.initialize_from_detection(z)
        return imm

    def create_track(self, track_id, z):
        entry = {
            "imm": self._create_imm_from_params(z),
            "missed": 0,
            "last_seen": time.monotonic(),
        }
        self.tracks[int(track_id)] = entry
        return entry

    def update(self, detections, active_ids=None):
        detections = {int(key): value for key, value in detections.items()}
        seen = set(detections)
        for tid, z in detections.items():
            if tid not in self.tracks:
                self.create_track(tid, z)
                continue  # First detection initializes; it is not a second sample.
            entry = self.tracks[tid]
            entry["imm"].step(z)
            entry["missed"], entry["last_seen"] = 0, time.monotonic()
        removed = []
        for tid, entry in list(self.tracks.items()):
            if tid not in seen:
                entry["imm"].step()
                entry["missed"] += 1
                if entry["missed"] > self.max_missed:
                    removed.append(tid)
                    del self.tracks[tid]
        return removed

    def get_state(self, track_id):
        entry = self.tracks.get(int(track_id))
        return None if entry is None else entry["imm"].estimate()

    def predict_track_future(self, track_id, steps):
        entry = self.tracks.get(int(track_id))
        return (
            []
            if entry is None
            else [tuple(point) for point in entry["imm"].forecast_positions(steps)]
        )

    def predict_all(self, steps):
        return {tid: self.predict_track_future(tid, steps) for tid in self.tracks}

    def get_all_states(self):
        return {tid: entry["imm"].estimate() for tid, entry in self.tracks.items()}
