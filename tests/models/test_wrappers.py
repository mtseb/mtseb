"""Contract tests for every real model wrapper: the vectors a model returns must be usable.

These tests load real weights, so they are marked ``model`` and run only on the GPU machine,
inside each model's own virtual environment, with the owner's OK:

    MTSEB_VENVS=... python scripts/run.py --test <model>

A model whose venv is not the running one is skipped. They check what can go wrong between
a model and the benchmark without anyone noticing: a wrong shape, NaN, randomness,
batch effects, collapsed vectors, mixed-up channels, and long or short input.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

from mtseb._meta import LongInput, ModelMeta, read_all_models
from mtseb.models import WRAPPERS, Encoder, get_model
from mtseb.models._baselines import Catch22, MiniRocket, Raw

BASELINES = {Raw, Catch22, MiniRocket}
REAL_MODELS = [meta for meta in read_all_models() if WRAPPERS.get(meta.wrapper) not in BASELINES]

pytestmark = [pytest.mark.model, pytest.mark.cuda]


def series(n: int, channels: int, length: int, seed: int = 0) -> np.ndarray:
    generator = np.random.default_rng(seed)
    t = np.arange(length)
    periods = generator.integers(8, 64, size=(n, channels, 1))
    waves = np.sin(2 * np.pi * t / periods) + 0.1 * generator.standard_normal((n, channels, length))
    return (waves + generator.standard_normal((n, channels, 1)).cumsum(axis=-1)).astype(np.float32)


@pytest.fixture(scope="module", params=REAL_MODELS, ids=lambda meta: meta.name)
def encoder(request: pytest.FixtureRequest) -> Encoder:
    meta: ModelMeta = request.param
    if Path(sys.prefix).name != meta.venv:
        pytest.skip(f"{meta.name} runs in venv {meta.venv}, not {Path(sys.prefix).name}")
    return get_model(meta.name)


def test_one_finite_vector_of_the_declared_size_per_series(encoder: Encoder) -> None:
    vectors = encoder.encode(series(6, 1, 256))
    assert vectors.shape == (6, encoder.meta.embed_dim)
    assert vectors.dtype == np.float32
    assert np.isfinite(vectors).all()


def test_the_same_input_gives_the_same_vectors(encoder: Encoder) -> None:
    x = series(4, 1, 256)
    np.testing.assert_allclose(encoder.encode(x), encoder.encode(x), rtol=1e-5, atol=1e-6)


def test_a_series_gets_the_same_vector_alone_or_in_a_batch(encoder: Encoder) -> None:
    x = series(8, 1, 200, seed=1)
    together = encoder.encode(x)
    alone = np.vstack([encoder.encode(x[i : i + 1]) for i in range(len(x))])
    np.testing.assert_allclose(together, alone, rtol=1e-3, atol=1e-4)


def test_different_series_get_different_vectors(encoder: Encoder) -> None:
    vectors = encoder.encode(series(16, 1, 256, seed=2))
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    similarity = unit @ unit.T
    off_diagonal = similarity[~np.eye(len(unit), dtype=bool)]
    assert off_diagonal.max() < 0.99999, "vectors collapsed: different series look identical"
    assert vectors.std(axis=0).max() > 1e-6


def test_univariate_models_join_channels_in_order(encoder: Encoder) -> None:
    if not encoder.meta.is_univariate:
        pytest.skip("multivariate model")
    x = series(3, 2, 128, seed=3)
    joined = encoder.encode(x)
    expected = np.hstack([encoder.encode(x[:, :1]), encoder.encode(x[:, 1:])])
    np.testing.assert_allclose(joined, expected, rtol=1e-3, atol=1e-4)
    assert joined.shape == (3, 2 * encoder.meta.embed_dim)


@pytest.mark.parametrize("length", [16, 96, 512, 3000])
def test_short_and_long_series_are_accepted(encoder: Encoder, length: int) -> None:
    vectors = encoder.encode(series(2, 1, length, seed=4))
    assert vectors.shape == (2, encoder.meta.embed_dim)
    assert np.isfinite(vectors).all()


def test_input_beyond_the_context_follows_the_declared_rule(encoder: Encoder) -> None:
    context = encoder.meta.context_length
    x = series(2, 1, 2 * context, seed=5)
    if encoder.meta.long_input is LongInput.KEEP_LAST:
        np.testing.assert_allclose(
            encoder.encode(x), encoder.encode(x[:, :, -context:]), rtol=1e-3, atol=1e-4
        )
    else:
        assert np.isfinite(encoder.encode(x)).all()


def test_a_constant_series_does_not_produce_nan(encoder: Encoder) -> None:
    vectors = encoder.encode(np.full((2, 1, 256), 3.0, dtype=np.float32))
    assert np.isfinite(vectors).all()
