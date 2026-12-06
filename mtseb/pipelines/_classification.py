"""Classification: logistic regression on the vectors of the train split.

See ``docs/tasks/classification.md``.
"""

import numpy as np

from mtseb.datasets import LabelledData
from mtseb.pipelines._embed import Embed


def score_classification(
    train: np.ndarray, y_train: np.ndarray, test: np.ndarray, y_test: np.ndarray
) -> dict[str, float]:
    """Fit logistic regression (C=1, no tuning) on standardized train vectors and score test.

    Returns
    -------
    dict[str, float]
        ``accuracy`` (main score) and ``f1_macro``.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(train)
    classifier = LogisticRegression(C=1.0, max_iter=1000).fit(scaler.transform(train), y_train)
    predicted = classifier.predict(scaler.transform(test))
    return {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "f1_macro": float(f1_score(y_test, predicted, average="macro")),
    }


def run_classification(data: LabelledData, embed: Embed) -> dict[str, object]:
    """Encode the official train and test splits and score logistic regression."""
    train, test = embed("train", data.x_train), embed("test", data.x_test)
    return dict(score_classification(train, data.y_train, test, data.y_test))
