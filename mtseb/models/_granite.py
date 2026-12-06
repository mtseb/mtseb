"""IBM granite-tsfm models: TTM, TSPulse, FlowState and PatchTST-FM (own venv)."""

# pyright: reportMissingImports=false, reportMissingModuleSource=false

import math
from typing import Any

import numpy as np

from mtseb.models._base import resample
from mtseb.models._torch import TorchEncoder, capture

TTM_CONTEXT = 512


class TTM(TorchEncoder):
    """TinyTimeMixer r2 (512-context revision): ``backbone_hidden_state``, the patch tokens.

    The series is left-padded to 512 with zeros, masked out with ``past_observed_mask``
    (TTM's scaler reads only observed values); the tokens that cover the series are kept.
    """

    def load(self) -> None:
        """Load the 512-context model."""
        from tsfm_public.toolkit.get_model import get_model

        model: Any = get_model(self.meta.hf_id, context_length=TTM_CONTEXT, prediction_length=96)
        self.model: Any = model.to(self.device).eval()
        self.patch = int(self.model.config.patch_length)

    def states(self, rows: np.ndarray) -> Any:
        """Return the patch states that cover the series."""
        import torch

        n_rows, length = rows.shape
        x = np.zeros((n_rows, TTM_CONTEXT), dtype=np.float32)
        x[:, TTM_CONTEXT - length :] = rows
        observed = np.zeros((n_rows, TTM_CONTEXT), bool)
        observed[:, TTM_CONTEXT - length :] = True
        out = self.model(
            past_values=torch.as_tensor(x, device=self.device)[:, :, None],
            past_observed_mask=torch.as_tensor(observed, device=self.device)[:, :, None],
        )
        states = out.backbone_hidden_state[:, 0]
        return states[:, -math.ceil(length / self.patch) :]


class TSPulse(TorchEncoder):
    """TSPulse r1: ``backbone_hidden_state`` of ``TSPulseForReconstruction``, one vector.

    Input resampled to 512 points. ``mask_ratio`` is 0: the model otherwise masks 70% of
    the input at random even in eval mode, so the same series gave different vectors.
    """

    def load(self) -> None:
        """Load the reconstruction model without masking."""
        from tsfm_public.models.tspulse import TSPulseForReconstruction

        model: Any = TSPulseForReconstruction.from_pretrained(self.meta.hf_id, mask_ratio=0.0)
        self.model: Any = model.to(self.device).eval()

    def states(self, rows: np.ndarray) -> Any:
        """Return the dual-space embedding as one token."""
        import torch

        x = resample(rows, TTM_CONTEXT).astype(np.float32)
        out = self.model(past_values=torch.as_tensor(x, device=self.device)[:, :, None])
        return out.backbone_hidden_state[:, :1, :]


class FlowState(TorchEncoder):
    """FlowState r1 (S5 state-space encoder): the encoder's final state, one vector.

    ``scale_factor`` 1.0: no seasonal rescaling.
    """

    def load(self) -> None:
        """Load the prediction model."""
        from tsfm_public.models.flowstate import FlowStateForPrediction

        model: Any = FlowStateForPrediction.from_pretrained(self.meta.hf_id)
        self.model: Any = model.to(self.device).eval()

    def states(self, rows: np.ndarray) -> Any:
        """Return the final state as one token."""
        import torch

        x = torch.as_tensor(rows, device=self.device)[:, :, None]
        out = self.model(past_values=x, scale_factor=1.0, prediction_length=32, batch_first=True)
        return out.backbone_hidden_state[0][:, None, :]


class PatchTSTFM(TorchEncoder):
    """PatchTST-FM: the block-stack output (input of ``out_layer``) for the context patches.

    Runs in float32: under the model's own bfloat16 autocast the same series gave vectors
    up to 2.4% apart in different batches.
    """

    def load(self) -> None:
        """Load the model with autocast off and hook its output layer."""
        import contextlib

        from tsfm_public.models.patchtst_fm import PatchTSTFMForPrediction, modeling_patchtst_fm

        def no_autocast(_device: Any) -> Any:
            return contextlib.nullcontext()

        modeling_patchtst_fm.get_autocast_context = no_autocast
        model: Any = PatchTSTFMForPrediction.from_pretrained(self.meta.hf_id)
        self.model: Any = model.to(self.device).eval()
        self.patch = int(self.model.config.d_patch)
        self.store: dict[str, Any] = {}
        capture(self.model.backbone.out_layer, self.store, "states", inputs=True)

    def states(self, rows: np.ndarray) -> Any:
        """Return the states of the patches before the forecast region."""
        import torch

        self.model(
            past_values=torch.as_tensor(rows, device=self.device), prediction_length=self.patch
        )
        tokens = math.ceil(rows.shape[1] / self.patch)
        return self.store["states"][:, -(tokens + 1) : -1]
