"""Chronos (Amazon): Chronos-T5, Chronos-Bolt, Chronos-2 and Chronos-3, through ``embed``."""

# pyright: reportMissingImports=false, reportMissingModuleSource=false

import math
from typing import Any

import numpy as np

from mtseb.models._torch import TorchEncoder, check_tokens


class ChronosT5(TorchEncoder):
    """Chronos-T5: ``ChronosPipeline.embed``, the T5 encoder output, one token per step.

    Each row is shifted to start at 0 before it goes in. Chronos-T5 scales by the mean
    absolute value and quantizes into 4096 bins over [-15, 15]; a series far from 0 with
    small moves would fall into 2 or 3 bins, so different series got the same tokens.
    The EOS token is dropped.
    """

    def load(self) -> None:
        """Load the pipeline in float32."""
        import torch
        from chronos import ChronosPipeline

        self.pipeline: Any = ChronosPipeline.from_pretrained(
            self.meta.hf_id, device_map=self.device, torch_dtype=torch.float32
        )
        self.eos = bool(self.pipeline.tokenizer.config.use_eos_token)

    def states(self, rows: np.ndarray) -> Any:
        """Return one state per step, EOS dropped."""
        import torch

        context = torch.as_tensor(rows - rows[:, :1])
        states, _ = self.pipeline.embed(context)
        length = rows.shape[1]
        check_tokens(states, length + int(self.eos), self.meta.name)
        return states[:, :length]


class ChronosBolt(TorchEncoder):
    """Chronos-Bolt: ``embed``, the T5 encoder output per patch; the [REG] token is dropped."""

    def load(self) -> None:
        """Load the pipeline in float32."""
        import torch
        from chronos import BaseChronosPipeline

        self.pipeline: Any = BaseChronosPipeline.from_pretrained(
            self.meta.hf_id, device_map=self.device, torch_dtype=torch.float32
        )
        config = self.pipeline.model.config.chronos_config
        self.patch = int(config["input_patch_size"])
        self.special = 1 if config.get("use_reg_token", False) else 0

    def states(self, rows: np.ndarray) -> Any:
        """Return one state per context patch."""
        import torch

        states, _ = self.pipeline.embed(torch.as_tensor(rows))
        tokens = math.ceil(rows.shape[1] / self.patch)
        check_tokens(states, tokens + self.special, self.meta.name)
        return states[:, :tokens]


class Chronos2(TorchEncoder):
    """Chronos-2: ``Chronos2Pipeline.embed``; the [REG] and output-patch tokens are dropped."""

    def load(self) -> None:
        """Load the pipeline in float32."""
        import torch
        from chronos import Chronos2Pipeline

        self.pipeline: Any = Chronos2Pipeline.from_pretrained(
            self.meta.hf_id, device_map=self.device, torch_dtype=torch.float32
        )
        self.patch = int(self.pipeline.model.chronos_config.input_patch_size)

    def states(self, rows: np.ndarray) -> Any:
        """Return one state per context patch."""
        import torch

        context = torch.as_tensor(rows)[:, None, :]
        states, _ = self.pipeline.embed(context, batch_size=len(context))
        states = torch.stack([item[0] for item in states])
        tokens = math.ceil(rows.shape[1] / self.patch)
        check_tokens(states, tokens + 2, self.meta.name)
        return states[:, :tokens]


class Chronos3(Chronos2):
    """Chronos-3: ``Chronos3Pipeline.embed``; the [REG] and forecast-patch tokens are dropped."""

    def load(self) -> None:
        """Load the pipeline in float32."""
        import torch
        from chronos import Chronos3Pipeline

        self.pipeline = Chronos3Pipeline.from_pretrained(
            self.meta.hf_id, device_map=self.device, torch_dtype=torch.float32
        )
        model = self.pipeline.model
        nested = getattr(getattr(model, "chronos_config", None), "input_patch_size", None)
        self.patch = int(nested or model.config.chronos_config["input_patch_size"])
