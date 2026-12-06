"""Single-family models: t0, Timestral, EXAONE Forecast for Finance and TimeH2O."""

# pyright: reportMissingImports=false, reportMissingModuleSource=false

import math
from pathlib import Path
from typing import Any

import numpy as np

from mtseb.models._torch import TorchEncoder, capture, check_tokens, left_pad


class T0(TorchEncoder):
    """t0 (The Forecasting Company): the transformer output over the context patches.

    Read during ``predict`` with a one-patch horizon.
    """

    def load(self) -> None:
        """Load the forecaster and hook its transformer."""
        from t0 import T0Forecaster

        self.model: Any = T0Forecaster.from_pretrained(self.meta.hf_id).to(self.device).eval()
        self.patch = int(self.model.patch_size)
        self.store: dict[str, Any] = {}
        capture(self.model.transformer, self.store, "states")

    def states(self, rows: np.ndarray) -> Any:
        """Return one state per context patch."""
        import torch

        context = torch.as_tensor(rows, device=self.device)
        self.model.predict(context, horizon=self.patch, quantile_levels=[0.5])
        tokens = math.ceil(rows.shape[1] / self.patch)
        states = self.store["states"]
        check_tokens(states, tokens + 1, self.meta.name)
        return states[:, :tokens]


class Timestral(TorchEncoder):
    """Timestral (Mistral): the transformer's encoder tokens, before the quantile head.

    Read during ``predict_block`` with one horizon patch.
    """

    def load(self) -> None:
        """Load the model and hook its transformer."""
        from timestral import load_model

        self.model: Any = load_model(self.meta.hf_id, device=self.device).eval()
        self.patch = int(self.model.config.patch_size)
        self.store: dict[str, Any] = {}
        capture(self.model.transformer, self.store, "states")

    def states(self, rows: np.ndarray) -> Any:
        """Return one state per context patch."""
        import torch

        values, observed, _ = left_pad(rows, self.patch)
        self.model.predict_block(
            torch.as_tensor(values, dtype=torch.float32, device=self.device),
            torch.as_tensor(observed, device=self.device),
            torch.arange(len(rows), device=self.device),
            horizon_patches=1,
        )
        tokens = values.shape[1] // self.patch
        states = self.store["states"]
        check_tokens(states, tokens + 1, self.meta.name)
        return states[:, :tokens]


class ExaoneFinance(TorchEncoder):
    """EXAONE Forecast for Finance 1.0 (causal conv + variate MLP): encoder context tokens.

    ``encode`` is called as the model's own ``predict`` calls it: NaN left padding to the
    context, one output patch. Only the tokens that hold the series are kept.
    """

    def load(self) -> None:
        """Load the forecaster; its loader expects ``model.safetensors``, so link the file."""
        from exaone_forecast.finance.forecaster import EXAONEFinanceForecaster
        from huggingface_hub import hf_hub_download

        weights = "exaone-finance-1.0.safetensors"
        source = Path(hf_hub_download(self.meta.hf_id, weights, revision=self.meta.revision))
        config = hf_hub_download(self.meta.hf_id, "config.json", revision=self.meta.revision)
        folder = Path.home() / ".cache" / "mtseb" / "exaone-finance-1.0"
        folder.mkdir(parents=True, exist_ok=True)
        for link, target in (("config.json", Path(config)), ("model.safetensors", source)):
            if not (folder / link).exists():
                (folder / link).symlink_to(target)
        forecaster: Any = EXAONEFinanceForecaster(ckpt_dir=str(folder), device=self.device)
        self.model: Any = forecaster.model.eval()
        self.context = int(forecaster.context_length)
        self.patch = int(self.model.forecasting_config.input_patch_size)

    def states(self, rows: np.ndarray) -> Any:
        """Return the context tokens that hold the series."""
        import torch

        n_rows, length = rows.shape
        x = np.full((n_rows, self.context), np.nan, dtype=np.float32)
        x[:, self.context - length :] = rows
        outputs, _, _, n_context = self.model.encode(
            context=torch.as_tensor(x, device=self.device),
            group_ids=torch.arange(n_rows, device=self.device),
            num_output_patches=1,
        )
        states = outputs[0][:, :n_context]
        return states[:, n_context - math.ceil(length / self.patch) :]


class TimeH2O(TorchEncoder):
    """TimeH2O v1: the ``final_norm`` output (input of the quantile head), context tokens.

    Read during ``forward`` with one output patch; NaN left padding and causal scaling inside.
    """

    def load(self) -> None:
        """Load the model and hook its final norm."""
        from h2ofm.timeh2o import TimeH2O as Api

        api: Any = Api.from_pretrained(self.meta.hf_id, device=self.device)
        self.model: Any = api._pipeline.model.eval()
        self.patch = int(self.model.config.patch_size)
        self.store: dict[str, Any] = {}
        capture(self.model.final_norm, self.store, "states")

    def states(self, rows: np.ndarray) -> Any:
        """Return one state per context patch."""
        import torch

        self.model(torch.as_tensor(rows, device=self.device), num_output_patches=1)
        tokens = math.ceil(rows.shape[1] / self.patch)
        states = self.store["states"]
        check_tokens(states, tokens + 1, self.meta.name)
        return states[:, :tokens]
