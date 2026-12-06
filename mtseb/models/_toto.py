"""Toto (Datadog): Toto-Open-Base-1.0 and Toto 2.0."""

# pyright: reportMissingImports=false, reportMissingModuleSource=false

from typing import Any

import numpy as np

from mtseb.models._torch import TorchEncoder, capture, left_pad


class Toto(TorchEncoder):
    """Toto 1.0: the transformer output that ``unembed`` reads, prepended tokens cropped.

    Left padding repeats the first value and is masked out. Toto's own padding is 0, which
    its scaler masks out of the statistics but still scales, so a series far from 0 got a
    first token thousands of times larger than the others.
    """

    def load(self) -> None:
        """Load the model and hook ``unembed``."""
        from toto.model.toto import Toto as TotoModel

        model: Any = TotoModel.from_pretrained(self.meta.hf_id).to(self.device).eval()
        self.backbone: Any = model.model
        self.patch = int(self.backbone.patch_embed.stride)
        self.store: dict[str, Any] = {}
        capture(self.backbone.unembed, self.store, "states", inputs=True)

    def states(self, rows: np.ndarray) -> Any:
        """Return the states of the patches that hold the series."""
        import torch

        values, observed, pad = left_pad(rows, self.patch, edge=True)
        inputs = torch.as_tensor(values, dtype=torch.float32, device=self.device)[:, None, :]
        padding_mask = torch.as_tensor(observed, device=self.device)[:, None, :]
        self.backbone.backbone(inputs, padding_mask, torch.zeros_like(inputs))
        return self.store["states"][:, 0][:, pad // self.patch :]


class Toto2(TorchEncoder):
    """Toto 2.0: ``Toto2Model.forward`` on the context alone; the input of ``output_head``.

    Left padding repeats the first value and is masked out, as for Toto 1.0.
    """

    def load(self) -> None:
        """Load the model and hook its output head."""
        from toto2 import Toto2Model

        self.model: Any = Toto2Model.from_pretrained(self.meta.hf_id).to(self.device).eval()
        self.patch = int(self.model.config.patch_size)
        self.store: dict[str, Any] = {}
        capture(self.model.output_head, self.store, "states", inputs=True)

    def states(self, rows: np.ndarray) -> Any:
        """Return the states of the patches that hold the series."""
        import torch

        values, observed, pad = left_pad(rows, self.patch, edge=True)
        target = torch.as_tensor(values, dtype=torch.float32, device=self.device)[:, None, :]
        mask = torch.as_tensor(observed, device=self.device)[:, None, :]
        self.model(
            target=target,
            target_mask=mask,
            cpm_mask=torch.ones_like(mask),
            series_ids=torch.zeros(len(target), 1, dtype=torch.long, device=self.device),
        )
        return self.store["states"][:, 0][:, pad // self.patch :]
