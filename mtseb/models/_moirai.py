"""Moirai (Salesforce) 1.1, Moirai-MoE 1.0 and Moirai 2.0, through their forecast modules."""

# pyright: reportMissingImports=false, reportMissingModuleSource=false

import math
from typing import Any

import numpy as np

from mtseb.models._torch import TorchEncoder, capture, check_tokens


def _past(rows: np.ndarray, device: str) -> dict[str, Any]:
    import torch

    target = torch.as_tensor(rows, dtype=torch.float32, device=device)[:, :, None]
    return {
        "past_target": target,
        "past_observed_target": torch.ones_like(target, dtype=torch.bool),
        "past_is_pad": torch.zeros(rows.shape, dtype=torch.bool, device=device),
    }


class Moirai2(TorchEncoder):
    """Moirai 2.0: ``Moirai2Forecast`` with a one-patch horizon; the encoder output, context."""

    def load(self) -> None:
        """Load the module and hook its encoder."""
        from uni2ts.model.moirai2 import Moirai2Module

        self.module: Any = Moirai2Module.from_pretrained(self.meta.hf_id).to(self.device).eval()
        self.patch = int(self.module.patch_size)
        self.store: dict[str, Any] = {}
        capture(self.module.encoder, self.store, "states")

    def states(self, rows: np.ndarray) -> Any:
        """Return one state per context patch."""
        from uni2ts.model.moirai2 import Moirai2Forecast

        forecast = Moirai2Forecast(
            module=self.module,
            prediction_length=self.patch,
            context_length=rows.shape[1],
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=0,
        ).to(self.device)
        forecast(**_past(rows, self.device))
        tokens = math.ceil(rows.shape[1] / self.patch)
        states = self.store["states"]
        check_tokens(states, tokens + 1, self.meta.name)
        return states[:, :tokens]


class Moirai1(TorchEncoder):
    """Moirai 1.1 and Moirai-MoE 1.0: the forecast module with patch size 16 and one sample.

    The encoder output, context tokens.
    """

    patch = 16

    def __init__(self, meta: Any, *, batch_size: int = 128, moe: bool = False) -> None:
        super().__init__(meta, batch_size=batch_size)
        self.moe = moe

    def load(self) -> None:
        """Load the module and hook its encoder."""
        if self.moe:
            from uni2ts.model.moirai_moe import MoiraiMoEModule as Module
        else:
            from uni2ts.model.moirai import MoiraiModule as Module
        self.module: Any = Module.from_pretrained(self.meta.hf_id).to(self.device).eval()
        self.store: dict[str, Any] = {}
        capture(self.module.encoder, self.store, "states")

    def states(self, rows: np.ndarray) -> Any:
        """Return one state per context patch."""
        if self.moe:
            from uni2ts.model.moirai_moe import MoiraiMoEForecast as Forecast
        else:
            from uni2ts.model.moirai import MoiraiForecast as Forecast
        forecast = Forecast(
            module=self.module,
            prediction_length=self.patch,
            context_length=rows.shape[1],
            patch_size=self.patch,
            num_samples=1,
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=0,
        ).to(self.device)
        forecast(**_past(rows, self.device))
        tokens = math.ceil(rows.shape[1] / self.patch)
        states = self.store["states"]
        if states.shape[1] < tokens + 1:
            check_tokens(states, tokens + 1, self.meta.name)
        return states[:, :tokens]
