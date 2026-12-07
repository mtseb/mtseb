"""The embedding cache: one ``.npy`` file per (model, revision, dataset, input).

Path: ``<cache>/embeddings/<model>/<revision>/<dataset>/<key>.npy``, with a ``.json`` file
beside it that records a fingerprint of the input. Reading a cached file whose input
fingerprint differs raises an error, so a changed loader or window rule can never reuse
stale vectors.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from mtseb._files import write_durably
from mtseb.errors import CacheError
from mtseb.models import Encoder


def fingerprint(x: np.ndarray) -> str:
    """Return an MD5 fingerprint of an array's shape, dtype and values."""
    digest = hashlib.md5(usedforsecurity=False)
    digest.update(f"{x.shape}|{x.dtype}|".encode())
    digest.update(np.ascontiguousarray(x).tobytes())
    return digest.hexdigest()


class EmbeddingCache:
    """Embeds inputs with a model and keeps the vectors on disk.

    Parameters
    ----------
    encoder : Encoder
        The model.
    folder : Path | None
        The cache root; ``None`` turns caching off.
    dataset : str
        The dataset name, the last folder level of the cache path.
    """

    def __init__(self, encoder: Encoder, folder: Path | None, dataset: str) -> None:
        self.encoder = encoder
        self.folder = None
        if folder is not None:
            meta = encoder.meta
            self.folder = folder / "embeddings" / meta.name / meta.revision / dataset

    def __repr__(self) -> str:
        return f"EmbeddingCache(model={self.encoder.meta.name!r}, folder={self.folder})"

    def embed(self, key: str, x: np.ndarray) -> np.ndarray:
        """Return the vectors of ``x``, from the cache when they are there.

        Raises
        ------
        CacheError
            If the cache holds vectors under ``key`` for a different input.
        """
        if self.folder is None:
            return self.encoder.encode(x)
        safe_key = key.replace("/", "_")
        vectors_path = self.folder / f"{safe_key}.npy"
        info_path = self.folder / f"{safe_key}.json"
        input_fingerprint = fingerprint(x)
        if vectors_path.exists():
            stored = json.loads(info_path.read_text())["input_fingerprint"]
            if stored != input_fingerprint:
                raise CacheError(
                    f"{vectors_path} was built from other input ({stored}, "
                    f"now {input_fingerprint}); delete it or use a new cache folder"
                )
            return np.load(vectors_path)
        vectors = self.encoder.encode(x)
        self.folder.mkdir(parents=True, exist_ok=True)
        info = json.dumps({"input_fingerprint": input_fingerprint, "shape": list(vectors.shape)})
        # The info file first: the vectors file is what marks an entry as present.
        write_durably(info_path, lambda file: file.write(info.encode()))
        write_durably(vectors_path, lambda file: np.save(file, vectors))
        return vectors
