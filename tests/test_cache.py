from pathlib import Path

import numpy as np
import pytest

from mtseb._cache import EmbeddingCache
from mtseb.errors import CacheError
from tests.conftest import make_model_meta


class CountingEncoder:
    def __init__(self) -> None:
        self.meta = make_model_meta(name="counter", revision="r1")
        self.device = "cpu"
        self.calls = 0

    def encode(self, x: np.ndarray) -> np.ndarray:
        self.calls += 1
        return x.reshape(len(x), -1).astype(np.float32)


def test_cache_returns_stored_vectors_without_encoding_again(tmp_path: Path) -> None:
    encoder = CountingEncoder()
    cache = EmbeddingCache(encoder, tmp_path, "Toy")
    x = np.arange(12, dtype=np.float32).reshape(3, 1, 4)
    first = cache.embed("train", x)
    second = EmbeddingCache(encoder, tmp_path, "Toy").embed("train", x)
    np.testing.assert_array_equal(first, second)
    assert encoder.calls == 1
    assert (tmp_path / "embeddings" / "counter" / "r1" / "Toy" / "train.npy").exists()


def test_cache_refuses_vectors_of_other_input(tmp_path: Path) -> None:
    cache = EmbeddingCache(CountingEncoder(), tmp_path, "Toy")
    x = np.zeros((2, 1, 4), dtype=np.float32)
    cache.embed("train", x)
    with pytest.raises(CacheError, match="other input"):
        cache.embed("train", x + 1)


def test_no_cache_folder_means_no_files(tmp_path: Path) -> None:
    encoder = CountingEncoder()
    cache = EmbeddingCache(encoder, None, "Toy")
    x = np.zeros((2, 1, 4), dtype=np.float32)
    cache.embed("train", x)
    cache.embed("train", x)
    assert encoder.calls == 2
    assert not any(tmp_path.iterdir())


def test_keys_with_slashes_stay_inside_the_dataset_folder(tmp_path: Path) -> None:
    cache = EmbeddingCache(CountingEncoder(), tmp_path, "Toy")
    cache.embed("a/b", np.zeros((1, 1, 2), dtype=np.float32))
    assert (tmp_path / "embeddings" / "counter" / "r1" / "Toy" / "a_b.npy").exists()
