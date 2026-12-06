"""Model wrappers: each turns a model into an ``Encoder`` (series in, one vector per series out)."""

from collections.abc import Callable

from mtseb._meta import META_FOLDER, ModelMeta, read_model_meta
from mtseb.errors import MetadataError
from mtseb.models._base import Encoder, check_embeddings, encode_in_batches, resample, z_normalize
from mtseb.models._baselines import Catch22, MiniRocket, Raw

WRAPPERS: dict[str, Callable[[ModelMeta], Encoder]] = {
    "raw": Raw,
    "catch22": Catch22,
    "minirocket": MiniRocket,
}


def get_model(name: str) -> Encoder:
    """Build the encoder of a model named in ``meta/models/<name>.toml``.

    The model weights load on the first call to ``encode``, inside the model's own
    virtual environment (``scripts/run.py`` takes care of that).

    Raises
    ------
    MetadataError
        If the metadata file is missing or names an unknown wrapper.
    """
    path = META_FOLDER / "models" / f"{name}.toml"
    if not path.exists():
        raise MetadataError(f"no model metadata {path}; see meta/models/ for the model names")
    meta = read_model_meta(path)
    if meta.wrapper not in WRAPPERS:
        raise MetadataError(
            f"{path.name}: unknown wrapper {meta.wrapper!r}; use one of {sorted(WRAPPERS)}"
        )
    return WRAPPERS[meta.wrapper](meta)


__all__ = [
    "WRAPPERS",
    "Catch22",
    "Encoder",
    "MiniRocket",
    "Raw",
    "check_embeddings",
    "encode_in_batches",
    "get_model",
    "resample",
    "z_normalize",
]
