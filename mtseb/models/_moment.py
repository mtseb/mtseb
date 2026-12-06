"""MOMENT (AutonLab) and Mantis: encoders that read exactly 512 steps.

The series is linearly resampled to 512 evenly spaced points, shorter or longer, as both
models require a fixed input length.
"""

# pyright: reportMissingImports=false, reportMissingModuleSource=false

from typing import Any

import numpy as np

from mtseb.models._base import resample
from mtseb.models._torch import TorchEncoder

INPUT_LENGTH = 512


class Moment(TorchEncoder):
    """MOMENT: ``embed(reduction="none")``, the T5 encoder's last hidden state, 64 patches."""

    def load(self) -> None:
        """Load the pipeline for the embedding task."""
        from momentfm import MOMENTPipeline

        model: Any = MOMENTPipeline.from_pretrained(
            self.meta.hf_id, model_kwargs={"task_name": "embedding"}
        )
        model.init()
        self.model: Any = model.to(self.device).eval()

    def states(self, rows: np.ndarray) -> Any:
        """Return the 64 patch states."""
        import torch

        x = resample(rows, INPUT_LENGTH).astype(np.float32)
        x_enc = torch.as_tensor(x, device=self.device)[:, None, :]
        mask = torch.ones(len(x), INPUT_LENGTH, device=self.device)
        out = self.model.embed(x_enc=x_enc, input_mask=mask, reduction="none")
        return out.embeddings[:, 0]


class Mantis(TorchEncoder):
    """Mantis-8M and MantisV2: the mean of the patch tokens of the last transformer layer."""

    def __init__(self, meta: Any, *, batch_size: int = 256, version: int = 1) -> None:
        super().__init__(meta, batch_size=batch_size)
        self.version = version

    def load(self) -> None:
        """Load the network with the combined (CLS + patch mean) output."""
        from mantis.architecture import MantisV1, MantisV2

        network: Any = MantisV1 if self.version == 1 else MantisV2
        model = network(device=self.device, output_token="combined").from_pretrained(
            self.meta.hf_id
        )
        self.model: Any = model.to(self.device).eval()

    def states(self, rows: np.ndarray) -> Any:
        """Return the patch-token mean as one token."""
        import torch

        x = resample(rows, INPUT_LENGTH).astype(np.float32)
        out = self.model(torch.as_tensor(x, device=self.device)[:, None, :])
        half = out.shape[1] // 2
        return out[:, half:][:, None, :]
