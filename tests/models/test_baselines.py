import numpy as np
import pytest

from mtseb.errors import EmbeddingError
from mtseb.models import Catch22, MiniRocket, Raw, encode_in_batches, resample, z_normalize
from tests.conftest import make_model_meta

ENCODERS = [Raw, Catch22, MiniRocket]
DIMS = {Raw: 512, Catch22: 22, MiniRocket: 9996}


def series(n: int, channels: int, length: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n, channels, length)).cumsum(axis=-1)


@pytest.mark.parametrize("kind", ENCODERS)
def test_shape_is_channels_times_dim(kind: type) -> None:
    vectors = kind(make_model_meta()).encode(series(5, 3, 100))
    assert vectors.shape == (5, 3 * DIMS[kind])
    assert np.isfinite(vectors).all()


@pytest.mark.parametrize("kind", ENCODERS)
def test_channel_vectors_are_joined_in_channel_order(kind: type) -> None:
    encoder = kind(make_model_meta())
    x = series(4, 2, 96)
    joined = encoder.encode(x)
    first, second = encoder.encode(x[:, :1]), encoder.encode(x[:, 1:])
    np.testing.assert_allclose(joined, np.hstack([first, second]), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("kind", ENCODERS)
def test_a_series_gets_the_same_vector_alone_or_in_a_batch(kind: type) -> None:
    encoder = kind(make_model_meta())
    x = series(7, 1, 80)
    together = encoder.encode(x)
    alone = np.vstack([encoder.encode(x[i : i + 1]) for i in range(len(x))])
    np.testing.assert_allclose(together, alone, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("kind", ENCODERS)
def test_vectors_do_not_depend_on_offset_and_scale(kind: type) -> None:
    encoder = kind(make_model_meta())
    x = series(3, 1, 128)
    np.testing.assert_allclose(
        encoder.encode(x), encoder.encode(5.0 + 3.0 * x), rtol=1e-4, atol=1e-4
    )


def test_minirocket_is_the_same_for_every_new_instance() -> None:
    x = series(3, 1, 64)
    first = MiniRocket(make_model_meta()).encode(x)
    second = MiniRocket(make_model_meta()).encode(x)
    np.testing.assert_array_equal(first, second)


def test_different_series_get_different_vectors() -> None:
    vectors = Raw(make_model_meta()).encode(series(2, 1, 64))
    assert not np.allclose(vectors[0], vectors[1])


def test_constant_channel_becomes_zeros() -> None:
    np.testing.assert_array_equal(z_normalize(np.ones((1, 1, 5))), np.zeros((1, 1, 5)))


def test_resample_keeps_the_ends_and_is_linear() -> None:
    x = np.linspace(0, 1, 7)[np.newaxis, :]
    np.testing.assert_allclose(resample(x, 13), np.linspace(0, 1, 13)[np.newaxis, :])


def test_encode_in_batches_rejects_non_finite_output() -> None:
    with pytest.raises(EmbeddingError, match="NaN"):
        encode_in_batches(
            lambda rows: np.full((len(rows), 2), np.nan),
            np.zeros((2, 1, 4)),
            is_univariate=True,
            batch_size=1,
            name="m",
        )


def test_encode_in_batches_rejects_a_wrong_row_count() -> None:
    with pytest.raises(EmbeddingError, match="shape"):
        encode_in_batches(
            lambda rows: np.zeros((1, 2)),
            np.zeros((3, 1, 4)),
            is_univariate=True,
            batch_size=3,
            name="m",
        )


def test_encode_in_batches_gives_multivariate_models_all_channels() -> None:
    seen: list[tuple[int, ...]] = []

    def embed(rows: np.ndarray) -> np.ndarray:
        seen.append(rows.shape)
        return rows.reshape(len(rows), -1)

    vectors = encode_in_batches(
        embed, np.zeros((5, 3, 4)), is_univariate=False, batch_size=2, name="m"
    )
    assert seen == [(2, 3, 4), (2, 3, 4), (1, 3, 4)]
    assert vectors.shape == (5, 12)


@pytest.mark.parametrize("kind", [Catch22, MiniRocket])
def test_float32_series_of_the_resampled_length_work(kind: type) -> None:
    # Such series skip resampling; aeon's catch22 failed on them while they stayed float32.
    x = np.random.default_rng(0).standard_normal((3, 1, 512)).astype(np.float32)
    x[0, 0, 100] = 25.0
    vectors = kind(make_model_meta()).encode(x)
    assert np.isfinite(vectors).all()
    np.testing.assert_allclose(vectors, kind(make_model_meta()).encode(x.astype(np.float64)))
