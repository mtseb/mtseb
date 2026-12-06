"""TiRex and TiRex-2 (NX-AI), xLSTM forecasters."""

# pyright: reportMissingImports=false, reportMissingModuleSource=false

from typing import Any

import numpy as np

from mtseb.models._torch import TorchEncoder, capture, check_tokens


class TiRex(TorchEncoder):
    """TiRex: ``_embed_context`` (left-pads to the training context), read after ``out_norm``."""

    def load(self) -> None:
        """Load the model and hook its output norm."""
        from tirex import load_model

        self.model: Any = load_model(self.meta.hf_id, device=self.device)
        self.store: dict[str, Any] = {}
        capture(self.model.out_norm, self.store, "states")

    def states(self, rows: np.ndarray) -> Any:
        """Return the states of the patches that hold the series."""
        import torch

        context = torch.as_tensor(rows)
        embeds, padded_token = self.model._prepare_context_for_embedding(context, None)
        self.model._forward_model(embeds)
        return self.store["states"][:, padded_token:]


class TiRex2(TorchEncoder):
    """TiRex-2: the input of ``output_patch_embedding`` (after ``stack_out_norm``).

    CUDA graphs are off so the hook runs; the input is the series with NaN left padding,
    then the model's future window of NaN.
    """

    def load(self) -> None:
        """Load the model and hook its output patch embedding."""
        from tirex2 import load_model

        self.model: Any = load_model(self.meta.hf_id, device=self.device).model.eval()
        self.model.use_cuda_graphs = False
        self.patch = int(self.model.input_patch_size)
        self.store: dict[str, Any] = {}
        capture(self.model.output_patch_embedding, self.store, "states", inputs=True)

    def states(self, rows: np.ndarray) -> Any:
        """Return the states of the context patches."""
        import torch

        n_rows, length = rows.shape
        pad = (-length) % self.patch
        future = int(self.model.future_len)
        x = np.concatenate(
            [np.full((n_rows, pad), np.nan), rows, np.full((n_rows, future), np.nan)], axis=1
        )
        self.model(
            {
                "x": torch.as_tensor(x, dtype=torch.float32, device=self.device),
                "group_vector": torch.arange(n_rows, device=self.device),
                "target_mask": torch.ones(n_rows, dtype=torch.bool, device=self.device),
            }
        )
        states = self.store["states"]
        tokens = (pad + length) // self.patch
        check_tokens(states, tokens + future // self.patch, self.meta.name)
        return states[:, :tokens]
