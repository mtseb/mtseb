import numpy as np
import pytest

from mtseb.datasets import LabelledData
from mtseb.pipelines._classification import run_classification, score_classification
from mtseb.pipelines._clustering import score_clustering
from mtseb.pipelines._regression import score_regression


def separable(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    generator = np.random.default_rng(seed)
    labels = np.arange(n) % 3
    centers = np.eye(3)[labels] * 10.0
    return centers + 0.1 * generator.standard_normal((n, 3)), labels


def test_classification_is_perfect_on_separable_vectors() -> None:
    train, y_train = separable(60, 0)
    test, y_test = separable(30, 1)
    scores = score_classification(train, y_train, test, y_test)
    assert scores["accuracy"] == pytest.approx(1.0)
    assert scores["f1_macro"] == pytest.approx(1.0)


def test_classification_is_near_chance_on_noise() -> None:
    generator = np.random.default_rng(0)
    y_train, y_test = generator.integers(0, 2, 2000), generator.integers(0, 2, 2000)
    scores = score_classification(
        generator.standard_normal((2000, 8)), y_train, generator.standard_normal((2000, 8)), y_test
    )
    assert scores["accuracy"] == pytest.approx(0.5, abs=0.05)


def test_classification_accepts_string_labels() -> None:
    train, y_train = separable(60, 0)
    test, y_test = separable(30, 1)
    names = np.array(["a", "b", "c"])
    scores = score_classification(train, names[y_train], test, names[y_test])
    assert scores["accuracy"] == pytest.approx(1.0)


def test_run_classification_embeds_train_and_test_with_their_keys() -> None:
    keys: list[str] = []

    def embed(key: str, x: np.ndarray) -> np.ndarray:
        keys.append(key)
        return x[:, 0, :2]

    x_train, y_train = separable(30, 0)
    x_test, y_test = separable(15, 1)
    data = LabelledData(x_train[:, None, :], y_train, x_test[:, None, :], y_test)
    run_classification(data, embed)
    assert keys == ["train", "test"]


def test_clustering_is_perfect_on_separable_vectors_and_stores_every_seed() -> None:
    vectors, labels = separable(90, 0)
    scores = score_clustering(vectors, labels)
    assert scores["v_measure"] == pytest.approx(1.0)
    assert scores["ari"] == pytest.approx(1.0)
    assert len(scores["v_measure_per_seed"]) == 10  # pyright: ignore[reportArgumentType]


def test_clustering_is_deterministic() -> None:
    vectors = np.random.default_rng(3).standard_normal((100, 4))
    labels = np.arange(100) % 4
    assert score_clustering(vectors, labels) == score_clustering(vectors, labels)


def test_regression_recovers_a_linear_target_in_original_units() -> None:
    generator = np.random.default_rng(0)
    train, test = generator.standard_normal((200, 5)), generator.standard_normal((100, 5))
    weights = np.array([1.0, -2.0, 0.5, 0.0, 3.0])
    scores = score_regression(train, 1000 + 50 * train @ weights, test, 1000 + 50 * test @ weights)
    assert scores["r2"] == pytest.approx(1.0, abs=1e-3)
    assert scores["rmse"] < 1.0
    assert 1e-3 <= scores["alpha"] <= 1e3


def test_regression_scores_noise_near_or_below_zero() -> None:
    generator = np.random.default_rng(0)
    scores = score_regression(
        generator.standard_normal((300, 5)),
        generator.standard_normal(300),
        generator.standard_normal((300, 5)),
        generator.standard_normal(300),
    )
    assert scores["r2"] < 0.05
