"""Regression: ridge regression on the vectors of the train split.

See ``docs/tasks/regression.md``.
"""

import numpy as np

from mtseb.datasets import LabelledData
from mtseb.pipelines._embed import Embed

RIDGE_ALPHAS = tuple(float(alpha) for alpha in np.logspace(-3, 3, 13))


def score_regression(
    train: np.ndarray, y_train: np.ndarray, test: np.ndarray, y_test: np.ndarray
) -> dict[str, float]:
    """Fit ridge regression on standardized vectors and target, alpha chosen by CV on train.

    Returns
    -------
    dict[str, float]
        ``r2`` (main score), ``rmse`` in the target's original units, and the chosen ``alpha``.
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import r2_score, root_mean_squared_error
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(train)
    y_mean, y_std = float(y_train.mean()), float(y_train.std())
    y_scale = y_std if y_std > 0 else 1.0
    model = RidgeCV(alphas=RIDGE_ALPHAS).fit(scaler.transform(train), (y_train - y_mean) / y_scale)
    predicted = model.predict(scaler.transform(test)) * y_scale + y_mean
    return {
        "r2": float(r2_score(y_test, predicted)),
        "rmse": float(root_mean_squared_error(y_test, predicted)),
        "alpha": float(np.asarray(model.alpha_)),
    }


def run_regression(data: LabelledData, embed: Embed) -> dict[str, object]:
    """Encode the official train and test splits and score ridge regression."""
    train, test = embed("train", data.x_train), embed("test", data.x_test)
    y_train, y_test = data.y_train.astype(np.float64), data.y_test.astype(np.float64)
    return dict(score_regression(train, y_train, test, y_test))
