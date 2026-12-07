import numpy as np


def encode(history, future, representation):
    anchor = history[..., -1:, :]
    if representation == "absolute":
        return history, future
    if representation == "relative":
        return history - anchor, future - anchor
    if representation == "velocity":
        past = np.diff(history, axis=-2, prepend=history[..., :1, :])
        target = np.diff(np.concatenate([anchor, future], axis=-2), axis=-2)
        return past, target
    raise ValueError("Unknown representation")


def decode(history, forecast, representation):
    anchor = history[..., -1:, :]
    if representation == "absolute":
        return forecast
    if representation == "relative":
        return forecast + anchor
    if representation == "velocity":
        return np.cumsum(forecast, axis=-2) + anchor
    raise ValueError("Unknown representation")
