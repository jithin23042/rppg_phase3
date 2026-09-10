"""
regression_head.py
------------------
Regression Head module for the rPPG Phase II pipeline (Stage 12).

Maps the attention-weighted context vector to a scalar heart rate prediction.

REGRESSION ARCHITECTURE
========================
  Input  (batch, 256)     -- attention context vector
    |
    +-- Linear(256 -> 128) --> ReLU --> Dropout(0.3)
    |
    +-- Linear(128 -> 64)  --> ReLU --> Dropout(0.3)
    |
    +-- Linear(64 -> 1)
    |
  Output (batch, 1)       -- predicted BPM

Provides
--------
RegressionHead  : nn.Module  -- the 3-layer MLP regression head.
"""

from __future__ import annotations

import logging

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None     # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------

class RegressionHead(nn.Module):
    """3-layer MLP regression head for heart rate prediction.

    Architecture
    ------------
    Linear(256 -> 128) -> ReLU -> Dropout(0.3)
    Linear(128 -> 64)  -> ReLU -> Dropout(0.3)
    Linear(64  -> 1)

    Parameters
    ----------
    input_dim : int
        Input feature dimension (default: 256 from attention context).
    dropout : float
        Dropout probability (default: 0.3).
    """

    def __init__(self, input_dim: int = 256, dropout: float = 0.3) -> None:
        if nn is None:
            raise ImportError(
                "PyTorch is required for the regression head. "
                "Install it with:  pip install torch torchvision"
            )
        super().__init__()

        self.input_dim = input_dim

        self.head = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(batch, input_dim)``.
            Expected: ``(batch, 256)``.

        Returns
        -------
        torch.Tensor
            Predicted BPM of shape ``(batch, 1)``.
        """
        return self.head(x)
