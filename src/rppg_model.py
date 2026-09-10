"""
rppg_model.py
-------------
End-to-end rPPG model for the Phase II pipeline.

Combines all learned components into a single ``nn.Module`` that takes
a raw wavelet-denoised 1D signal and outputs a predicted heart rate.

END-TO-END ARCHITECTURE
========================
  Input  (batch, 1, 224)       -- wavelet-denoised rPPG signal
    |
    +-- RPPGFeatureNet (CNN)    --> (batch, 128, 56)
    |
    +-- Transpose              --> (batch, 56, 128)
    |
    +-- BiLSTMTemporalModel    --> (batch, 56, 256)
    |
    +-- AttentionLayer         --> (batch, 256), weights (batch, 56)
    |
    +-- RegressionHead         --> (batch, 1)
    |
  Output (batch, 1)            -- predicted BPM

Provides
--------
RPPGModel  : nn.Module  -- end-to-end model.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None     # type: ignore[assignment]

from src.cnn_feature_extractor import RPPGFeatureNet
from src.bilstm_temporal import BiLSTMTemporalModel
from src.attention_module import AttentionLayer
from src.regression_head import RegressionHead


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# End-to-end model
# ---------------------------------------------------------------------------

class RPPGModel(nn.Module):
    """End-to-end rPPG heart rate estimation model.

    Composes CNN -> BiLSTM -> Attention -> Regression into a single module.

    Architecture
    ------------
    1. RPPGFeatureNet   : (batch, 1, 224) -> (batch, 128, 56)
    2. Transpose        : (batch, 128, 56) -> (batch, 56, 128)
    3. BiLSTMTemporalModel : (batch, 56, 128) -> (batch, 56, 256)
    4. AttentionLayer   : (batch, 56, 256) -> (batch, 256), weights
    5. RegressionHead   : (batch, 256) -> (batch, 1)

    Parameters
    ----------
    cnn_in_channels : int
        Number of input channels for the CNN (default: 1).
    bilstm_input_size : int
        Input feature size for the BiLSTM (default: 128).
    bilstm_hidden_size : int
        Hidden size per direction for the BiLSTM (default: 128).
    bilstm_num_layers : int
        Number of BiLSTM layers (default: 2).
    bilstm_dropout : float
        Dropout between BiLSTM layers (default: 0.2).
    attention_input_dim : int
        Input dimension for the attention layer (default: 256).
    attention_hidden_dim : int
        Hidden dimension for the attention layer (default: 128).
    regression_input_dim : int
        Input dimension for the regression head (default: 256).
    regression_dropout : float
        Dropout in the regression head (default: 0.3).
    """

    def __init__(
        self,
        cnn_in_channels: int = 1,
        bilstm_input_size: int = 128,
        bilstm_hidden_size: int = 128,
        bilstm_num_layers: int = 2,
        bilstm_dropout: float = 0.2,
        attention_input_dim: int = 256,
        attention_hidden_dim: int = 128,
        regression_input_dim: int = 256,
        regression_dropout: float = 0.3,
    ) -> None:
        if nn is None:
            raise ImportError(
                "PyTorch is required. Install with:  pip install torch torchvision"
            )
        super().__init__()

        # Stage 9: CNN feature extractor
        self.cnn = RPPGFeatureNet(in_channels=cnn_in_channels)

        # Stage 10: BiLSTM temporal learning
        self.bilstm = BiLSTMTemporalModel(
            input_size=bilstm_input_size,
            hidden_size=bilstm_hidden_size,
            num_layers=bilstm_num_layers,
            dropout=bilstm_dropout,
        )

        # Stage 11: Attention mechanism
        self.attention = AttentionLayer(
            input_dim=attention_input_dim,
            hidden_dim=attention_hidden_dim,
        )

        # Stage 12: Regression head
        self.regression = RegressionHead(
            input_dim=regression_input_dim,
            dropout=regression_dropout,
        )

        logger.info("RPPGModel initialised (CNN -> BiLSTM -> Attention -> Regression)")

    def forward(
        self,
        x: "torch.Tensor",
        return_attention: bool = False,
    ) -> "torch.Tensor" | Tuple["torch.Tensor", "torch.Tensor"]:
        """End-to-end forward pass: wavelet signal -> predicted BPM.

        Parameters
        ----------
        x : torch.Tensor
            Input wavelet-denoised signal of shape ``(batch, 1, 224)``.
        return_attention : bool
            If True, also return the attention weights.

        Returns
        -------
        torch.Tensor
            Predicted BPM of shape ``(batch, 1)``.
        torch.Tensor (optional)
            Attention weights of shape ``(batch, 56)`` if ``return_attention=True``.
        """
        # CNN: (batch, 1, 224) -> (batch, 128, 56)
        cnn_out = self.cnn(x)

        # Transpose for BiLSTM: (batch, 128, 56) -> (batch, 56, 128)
        bilstm_in = cnn_out.transpose(1, 2)

        # BiLSTM: (batch, 56, 128) -> (batch, 56, 256)
        bilstm_out = self.bilstm(bilstm_in)

        # Attention: (batch, 56, 256) -> (batch, 256), (batch, 56)
        context, attn_weights = self.attention(bilstm_out)

        # Regression: (batch, 256) -> (batch, 1)
        predicted_bpm = self.regression(context)

        if return_attention:
            return predicted_bpm, attn_weights
        return predicted_bpm

    def forward_with_intermediates(
        self, x: "torch.Tensor"
    ) -> Dict[str, "torch.Tensor"]:
        """Forward pass capturing intermediate layer outputs for validation.

        Parameters
        ----------
        x : torch.Tensor
            Input wavelet-denoised signal of shape ``(batch, 1, 224)``.

        Returns
        -------
        dict
            Dictionary containing:
              - ``'input'``: (batch, 1, 224)
              - ``'cnn'``: (batch, 128, 56)
              - ``'bilstm'``: (batch, 56, 256)
              - ``'attention'``: (batch, 256)
              - ``'attention_weights'``: (batch, 56)
              - ``'regression'``: (batch, 1)
        """
        cnn_out = self.cnn(x)
        bilstm_in = cnn_out.transpose(1, 2)
        bilstm_out = self.bilstm(bilstm_in)
        context, attn_weights = self.attention(bilstm_out)
        regression_out = self.regression(context)

        return {
            "input": x,
            "cnn": cnn_out,
            "bilstm": bilstm_out,
            "attention": context,
            "attention_weights": attn_weights,
            "regression": regression_out,
        }

    def verify_dimensions(self, batch_size: int = 2) -> Dict[str, Tuple[int, ...]]:
        """Verify model stage dimensions against expected architecture specifications.

        Expected shapes:
          - CNN Output        : (batch, 128, 56)
          - BiLSTM Output     : (batch, 56, 256)
          - Attention Output  : (batch, 256)
          - Regression Output : (batch, 1)

        Returns
        -------
        dict
            Mapping of component name to verified output shape.

        Raises
        ------
        RuntimeError
            If any layer output shape does not match expected architecture.
        """
        device = next(self.parameters()).device
        dummy_x = torch.randn(batch_size, 1, 224, device=device)
        self.eval()

        with torch.no_grad():
            intermediates = self.forward_with_intermediates(dummy_x)

        cnn_shape = tuple(intermediates["cnn"].shape)
        bilstm_shape = tuple(intermediates["bilstm"].shape)
        attn_shape = tuple(intermediates["attention"].shape)
        reg_shape = tuple(intermediates["regression"].shape)

        expected_cnn = (batch_size, 128, 56)
        expected_bilstm = (batch_size, 56, 256)
        expected_attn = (batch_size, 256)
        expected_reg = (batch_size, 1)

        print("CNN Output         :", cnn_shape)
        print("BiLSTM Output      :", bilstm_shape)
        print("Attention Output   :", attn_shape)
        print("Regression Output  :", reg_shape)

        if cnn_shape != expected_cnn:
            raise RuntimeError(
                f"Invalid tensor shape: CNN output expected {expected_cnn}, got {cnn_shape}"
            )
        if bilstm_shape != expected_bilstm:
            raise RuntimeError(
                f"Invalid tensor shape: BiLSTM output expected {expected_bilstm}, got {bilstm_shape}"
            )
        if attn_shape != expected_attn:
            raise RuntimeError(
                f"Invalid tensor shape: Attention output expected {expected_attn}, got {attn_shape}"
            )
        if reg_shape != expected_reg:
            raise RuntimeError(
                f"Invalid tensor shape: Regression output expected {expected_reg}, got {reg_shape}"
            )

        return {
            "cnn": cnn_shape,
            "bilstm": bilstm_shape,
            "attention": attn_shape,
            "regression": reg_shape,
        }

    def count_parameters(self) -> int:
        """Count total trainable parameters.

        Returns
        -------
        int
            Number of trainable parameters.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_total_parameters(self) -> int:
        """Count all parameters (trainable and non-trainable).

        Returns
        -------
        int
            Total number of parameters.
        """
        return sum(p.numel() for p in self.parameters())
