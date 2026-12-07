import numpy as np
import pytest
from experiments.kaggle.audit_v18 import error_profile


def test_native_dimensions_and_horizon():
    a = np.zeros((2, 3, 2))
    p = a.copy()
    p[0, :, 0] = 0.1
    p[1, :, 1] = 0.2
    d = error_profile(a, p, np.array([100, 200]), np.array([50, 100]))
    np.testing.assert_allclose(d, [[10] * 3, [20] * 3])


def test_invalid_predictions_rejected():
    a = np.zeros((1, 2, 2))
    p = a.copy()
    p[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        error_profile(a, p, [10], [10])
