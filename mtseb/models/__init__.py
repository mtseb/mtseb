"""Model wrappers: each turns a model into an ``Encoder`` (series in, one vector per series out)."""

from collections.abc import Callable

from mtseb._meta import META_FOLDER, ModelMeta, read_model_meta
from mtseb.errors import MetadataError
from mtseb.models._base import Encoder, check_embeddings, encode_in_batches, resample, z_normalize
from mtseb.models._baselines import Catch22, MiniRocket, Raw
from mtseb.models._chronos import Chronos2, Chronos3, ChronosBolt, ChronosT5
from mtseb.models._granite import TTM, FlowState, PatchTSTFM, TSPulse
from mtseb.models._moirai import Moirai1, Moirai2
from mtseb.models._moment import Mantis, Moment
from mtseb.models._others import T0, ExaoneFinance, TimeH2O, Timestral
from mtseb.models._timesfm import FinCast, TimesFM1, TimesFM3, TimesFM25
from mtseb.models._tirex import TiRex, TiRex2
from mtseb.models._torch import TorchEncoder
from mtseb.models._toto import Toto, Toto2

# Rows per GPU batch where the default (64) does not fit the 12 GB GPU or is too slow.
BATCH_SIZES: dict[str, int] = {
    "chronos-t5-large": 32,
    "toto-2.0-1b": 32,
    "moment-large": 32,
    "moment-base": 32,
    "moment-small": 32,
    "fincast": 32,
    "moirai-1.1-small": 128,
    "moirai-1.1-base": 128,
    "moirai-2.0-small": 128,
    "mantis-8m": 256,
    "mantisv2": 256,
    "ttm-r2": 256,
    "tspulse-r1": 256,
    "flowstate-r1": 256,
    "exaone-finance-1.0": 128,
    "chronos-bolt-tiny": 128,
    "chronos-bolt-mini": 128,
    "chronos-bolt-small": 128,
    "chronos-bolt-base": 128,
    "chronos-2": 128,
    "chronos-2-small": 128,
    "chronos-2-synth": 128,
    "chronos-3": 128,
    "tirex": 128,
    "tirex-2": 128,
    "t0-alpha": 128,
    "t0-beta": 128,
    "t0-gamma": 128,
    "timestral-5m": 128,
    "timestral-28m": 128,
    "timestral-123m": 128,
    "timeh2o-v1": 128,
    "timeh2o-v1-tiny": 128,
}


def _batch(meta: ModelMeta) -> int:
    return BATCH_SIZES.get(meta.name, 64)


def _simple(cls: type[TorchEncoder]) -> Callable[[ModelMeta], Encoder]:
    return lambda meta: cls(meta, batch_size=_batch(meta))


WRAPPERS: dict[str, Callable[[ModelMeta], Encoder]] = {
    "raw": Raw,
    "catch22": Catch22,
    "minirocket": MiniRocket,
    "chronos-t5": _simple(ChronosT5),
    "chronos-bolt": _simple(ChronosBolt),
    "chronos-2": _simple(Chronos2),
    "chronos-3": _simple(Chronos3),
    "timesfm-1.0": lambda meta: TimesFM1(meta, batch_size=_batch(meta), layers=20),
    "timesfm-2.0": lambda meta: TimesFM1(
        meta, batch_size=_batch(meta), layers=50, positional=False
    ),
    "timesfm-2.5": _simple(TimesFM25),
    "timesfm-3.0": _simple(TimesFM3),
    "fincast": lambda meta: FinCast(meta, batch_size=_batch(meta)),
    "tirex": _simple(TiRex),
    "tirex-2": _simple(TiRex2),
    "toto": _simple(Toto),
    "toto-2": _simple(Toto2),
    "t0": _simple(T0),
    "timestral": _simple(Timestral),
    "moirai-1": lambda meta: Moirai1(meta, batch_size=_batch(meta)),
    "moirai-moe": lambda meta: Moirai1(meta, batch_size=_batch(meta), moe=True),
    "moirai-2": _simple(Moirai2),
    "moment": _simple(Moment),
    "mantis": lambda meta: Mantis(meta, batch_size=_batch(meta), version=1),
    "mantis-v2": lambda meta: Mantis(meta, batch_size=_batch(meta), version=2),
    "ttm": _simple(TTM),
    "tspulse": _simple(TSPulse),
    "flowstate": _simple(FlowState),
    "patchtst-fm": _simple(PatchTSTFM),
    "exaone-finance": _simple(ExaoneFinance),
    "timeh2o": _simple(TimeH2O),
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
    "BATCH_SIZES",
    "WRAPPERS",
    "Catch22",
    "Encoder",
    "MiniRocket",
    "Raw",
    "TorchEncoder",
    "check_embeddings",
    "encode_in_batches",
    "get_model",
    "resample",
    "z_normalize",
]
