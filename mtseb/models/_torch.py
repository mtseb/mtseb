"""The shared part of every foundation-model wrapper: loading, batching, long input, pooling.

A wrapper subclasses ``TorchEncoder`` and writes two methods: ``load`` (build the model from
its Hugging Face files) and ``states`` (the hidden states of the layer before the model's
forecasting head, one row per context token). Everything else is the same for every model:

- the series values go in raw; each model applies its own scaling, as when it forecasts;
- a series longer than the model's context is linearly resampled to the context length
  (``long_input = "resample"``), so the model sees the whole series;
- the token states are mean-pooled into one vector;
- a univariate model encodes each channel on its own and the vectors are joined in channel
  order (``encode_in_batches``).

Model libraries (torch, chronos, ...) are imported inside ``load``, so ``mtseb`` imports
without them; each model runs in its own virtual environment.
"""

# The model libraries are not installed where the type checker runs; they are typed as Any.
# pyright: reportMissingImports=false, reportMissingModuleSource=false

from pathlib import Path
from typing import Any

import numpy as np

from mtseb._meta import LongInput, ModelMeta, Pooling
from mtseb.errors import EmbeddingError, EnvironmentMismatchError
from mtseb.models._base import encode_in_batches, resample


def capture(module: Any, store: dict[str, Any], key: str, *, inputs: bool = False) -> Any:
    """Register a forward hook that keeps a module's output (or first input) in ``store[key]``."""

    def hook(_module: Any, args: Any, output: Any) -> None:
        store[key] = args[0] if inputs else output

    return module.register_forward_hook(hook)


def left_pad(
    rows: np.ndarray, patch: int, *, edge: bool = False
) -> tuple[np.ndarray, np.ndarray, int]:
    """Left-pad rows to a whole number of patches.

    Returns the padded values (zeros, or the first value when ``edge``), the observed mask
    (false on the padding) and the number of padded steps.
    """
    n_rows, length = rows.shape
    pad = (-length) % patch
    fill = np.repeat(rows[:, :1], pad, axis=1) if edge else np.zeros((n_rows, pad), rows.dtype)
    values = np.concatenate([fill, rows], axis=1)
    observed = np.concatenate([np.zeros((n_rows, pad), bool), np.ones((n_rows, length), bool)], 1)
    return values, observed, pad


def check_tokens(states: Any, expected: int, name: str) -> None:
    """Raise if a model returned a different number of context tokens than expected."""
    if states.shape[1] != expected:
        raise EmbeddingError(
            f"{name}: expected {expected} context tokens, got states of shape {tuple(states.shape)}"
        )


def check_revision(meta: ModelMeta) -> None:
    """Check that the Hugging Face cache holds the revision the metadata pins.

    Raises
    ------
    EnvironmentMismatchError
        If the cached snapshot (``refs/main``) is another commit than ``meta.revision``.
    """
    if not meta.hf_id:
        return
    cache = Path.home() / ".cache" / "huggingface" / "hub"
    ref = cache / ("models--" + meta.hf_id.replace("/", "--")) / "refs" / "main"
    if ref.exists() and ref.read_text().strip() != meta.revision:
        raise EnvironmentMismatchError(
            f"{meta.name}: the cached snapshot of {meta.hf_id} is {ref.read_text().strip()}, "
            f"but meta/models/{meta.name}.toml pins {meta.revision}"
        )


class TorchEncoder:
    """Base class of the foundation-model wrappers (see the module docstring).

    Parameters
    ----------
    meta : ModelMeta
        The model's metadata.
    batch_size : int
        Rows encoded at once on the GPU.
    """

    def __init__(self, meta: ModelMeta, *, batch_size: int = 64) -> None:
        self.meta = meta
        self.device = "cuda"
        self.batch_size = batch_size
        self._is_loaded = False

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.meta.hf_id!r})"

    def load(self) -> None:
        """Build the model; called once, before the first batch."""
        raise NotImplementedError

    def states(self, rows: np.ndarray) -> Any:
        """Return the context-token states, a tensor ``(rows, tokens, dim)``.

        ``rows`` has shape ``(rows, length)`` for a univariate model, float32, with
        ``length`` at most the context length.
        """
        raise NotImplementedError

    def fit_context(self, rows: np.ndarray) -> np.ndarray:
        """Shorten rows longer than the context, by the rule the metadata declares."""
        context = self.meta.context_length
        if rows.shape[-1] <= context:
            return rows
        if self.meta.long_input is LongInput.KEEP_LAST:
            return rows[..., -context:]
        return resample(rows, context).astype(np.float32)

    def _embed(self, rows: np.ndarray) -> np.ndarray:
        import torch

        with torch.inference_mode():
            states = self.states(self.fit_context(rows.astype(np.float32)))
            if self.meta.pooling is Pooling.MEAN:
                states = states.float().mean(dim=1)
            return states.float().cpu().numpy()

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Return one vector per series: ``(n, channels, length)`` to ``(n, dim)``."""
        if not self._is_loaded:
            import torch

            check_revision(self.meta)
            torch.manual_seed(0)
            self.load()
            self._is_loaded = True
        return encode_in_batches(
            self._embed,
            x,
            is_univariate=self.meta.is_univariate,
            batch_size=self.batch_size,
            name=self.meta.name,
        )
