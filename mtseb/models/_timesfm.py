"""TimesFM (Google) 1.0, 2.0, 2.5 and 3.0, and FinCast (a TimesFM-1.0-style MoE decoder)."""

# pyright: reportMissingImports=false, reportMissingModuleSource=false

from typing import Any

import numpy as np

from mtseb.models._torch import TorchEncoder, capture, check_tokens, left_pad


def drop_short_first_patch(rows: np.ndarray, patch: int, minimum: int) -> np.ndarray:
    """Drop the leading steps when the first patch would hold fewer than ``minimum`` of them.

    With one or two real values in the first patch, the running standard deviation of
    RevIN is near 0 and that token blows up; dropping at most ``minimum - 1`` steps avoids it.
    """
    rest = rows.shape[1] % patch
    if 0 < rest < minimum and rows.shape[1] > patch:
        return rows[:, rest:]
    return rows


class TimesFM1(TorchEncoder):
    """TimesFM 1.0 and 2.0: the stacked transformer output, the input of ``horizon_ff_layer``.

    Frequency 0 (high), zero left padding masked out.
    """

    def __init__(
        self,
        meta: Any,
        *,
        batch_size: int = 64,
        layers: int = 20,
        positional: bool = True,
        min_first_patch: int = 0,
    ) -> None:
        super().__init__(meta, batch_size=batch_size)
        self.layers = layers
        self.positional = positional
        self.min_first_patch = min_first_patch

    def load(self) -> None:
        """Load the PyTorch checkpoint and hook its horizon layer."""
        import timesfm

        hparams = timesfm.TimesFmHparams(
            backend="gpu",
            per_core_batch_size=32,
            horizon_len=128,
            num_layers=self.layers,
            use_positional_embedding=self.positional,
            context_len=self.meta.context_length,
        )
        checkpoint = timesfm.TimesFmCheckpoint(huggingface_repo_id=self.meta.hf_id)
        model = timesfm.TimesFm(hparams=hparams, checkpoint=checkpoint)
        self._hook(model._model.eval())

    def _hook(self, module: Any) -> None:
        self.module = module
        self.patch = int(module.config.patch_len)
        self.store: dict[str, Any] = {}
        capture(module.horizon_ff_layer, self.store, "states", inputs=True)

    def states(self, rows: np.ndarray) -> Any:
        """Return one state per context patch."""
        import torch

        rows = drop_short_first_patch(rows, self.patch, self.min_first_patch)
        values, observed, _ = left_pad(rows, self.patch)
        device = next(self.module.parameters()).device
        x = torch.as_tensor(values, dtype=torch.float32, device=device)
        padding = torch.as_tensor(~observed, dtype=torch.float32, device=device)
        frequency = torch.zeros(len(x), 1, dtype=torch.long, device=device)
        self.module(x, padding, frequency)
        states = self.store["states"]
        check_tokens(states, values.shape[1] // self.patch, self.meta.name)
        return states


class FinCast(TimesFM1):
    """FinCast v1 (sparse MoE decoder), with the settings of its inference notebook.

    FinCast normalizes the whole series with the first patch that holds more than three
    values; with 3 to 5 values that patch's standard deviation is tiny, so the leading steps
    are dropped when the first patch would hold fewer than 8.
    """

    def __init__(self, meta: Any, *, batch_size: int = 32) -> None:
        super().__init__(meta, batch_size=batch_size, min_first_patch=8)

    def load(self) -> None:
        """Load the ``v1.pth`` checkpoint."""
        from ffm import FFM, FFmHparams
        from huggingface_hub import hf_hub_download

        hparams = FFmHparams(
            backend="gpu",
            per_core_batch_size=32,
            horizon_len=32,
            context_len=self.meta.context_length,
            use_positional_embedding=False,
            num_experts=4,
            gating_top_n=2,
            load_from_compile=True,
            point_forecast_mode="mean",
        )
        checkpoint = hf_hub_download(self.meta.hf_id, "v1.pth", revision=self.meta.revision)
        model = FFM(hparams=hparams, checkpoint=checkpoint, loading_mode=0)
        self._hook(model._model.eval())


class TimesFM25(TorchEncoder):
    """TimesFM 2.5: the prefill of ``decode``, stopped before the output heads.

    Running-statistics RevIN as in the model's own code; zero left padding masked out.
    """

    def load(self) -> None:
        """Load the 200M PyTorch module."""
        import timesfm

        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(self.meta.hf_id)
        self.module: Any = model.model.eval()
        self.patch = int(self.module.p)

    def states(self, rows: np.ndarray) -> Any:
        """Return one state per context patch."""
        import torch
        from timesfm.timesfm_2p5.timesfm_2p5_torch import revin
        from timesfm.torch import util

        values, observed, _ = left_pad(rows, self.patch)
        n_rows = len(rows)
        device = self.module.device
        inputs = torch.as_tensor(values, dtype=torch.float32, device=device)
        inputs = inputs.reshape(n_rows, -1, self.patch)
        mask = torch.as_tensor(~observed, device=device).reshape(n_rows, -1, self.patch)
        count = torch.zeros(n_rows, device=device)
        mu = torch.zeros(n_rows, device=device)
        sigma = torch.zeros(n_rows, device=device)
        mus: list[Any] = []
        sigmas: list[Any] = []
        for i in range(inputs.shape[1]):
            (count, mu, sigma), _ = util.update_running_stats(
                count, mu, sigma, inputs[:, i], mask[:, i]
            )
            mus.append(mu)
            sigmas.append(sigma)
        normed = revin(inputs, torch.stack(mus, 1), torch.stack(sigmas, 1), reverse=False)
        normed = torch.where(mask, 0.0, normed)
        (_, states, _, _), _ = self.module(normed, mask)
        return states


class TimesFM3(TorchEncoder):
    """TimesFM 3.0: ``TimesFM3Torch.forward``, the transformer output; one target, no covariates.

    The leading one or two steps are dropped when the first patch would hold fewer than 3.
    """

    def load(self) -> None:
        """Load the PyTorch module."""
        from timesfm3.torch.model import TimesFM3Torch

        self.module: Any = TimesFM3Torch.from_pretrained(self.meta.hf_id).to(self.device).eval()
        self.patch = int(self.module.input_patch_len)

    def states(self, rows: np.ndarray) -> Any:
        """Return one state per context patch."""
        import torch

        rows = drop_short_first_patch(rows, self.patch, 3)
        values, observed, _ = left_pad(rows, self.patch)
        n_rows = len(rows)
        n_patches = values.shape[1] // self.patch
        shape = (n_rows, 1, n_patches, self.patch)
        inputs = {
            "values": torch.as_tensor(values, dtype=torch.float32, device=self.device).reshape(
                shape
            ),
            "masks": torch.as_tensor(~observed, device=self.device).reshape(shape),
            "patch_is_target": torch.ones(
                n_rows, 1, n_patches, dtype=torch.bool, device=self.device
            ),
        }
        out = self.module(inputs, return_aux_outputs=True)
        return out["__call__:transformer_output"][:, 0]
