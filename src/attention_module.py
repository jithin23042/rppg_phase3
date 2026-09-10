"""
attention_module.py
-------------------
Attention Mechanism module for the rPPG Phase II pipeline (Stage 11).

Computes learnable additive attention over BiLSTM temporal feature sequences,
producing a single weighted context vector per signal.

ATTENTION ARCHITECTURE
=======================
  Input  (batch, 56, 256)    -- BiLSTM output sequence
    |
    +-- Linear(256 -> 128)   -- projection
    +-- Tanh                 -- non-linearity
    +-- Linear(128 -> 1)     -- scoring
    +-- Softmax (dim=1)      -- attention weights  (batch, 56)
    |
    +-- Weighted Sum         -- context = sum(alpha_t * h_t)
    |
  Output (batch, 256)        -- context vector

Mathematical formulation:
    score_t = v^T tanh(W h_t + b)
    alpha_t = softmax(score_t)
    Context = sum(alpha_t * h_t)

The model is used in **inference mode** with random initialisation.
No dense layer, no prediction, no training.

Provides
--------
AttentionLayer       : nn.Module    -- the additive attention model.
AttentionProcessor   : class        -- batch processing with logging.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None     # type: ignore[assignment]
    F = None      # type: ignore[assignment]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------

class AttentionLayer(nn.Module):
    """Learnable additive attention over a temporal feature sequence.

    Architecture
    ------------
    Linear(256 -> 128) -> Tanh -> Linear(128 -> 1) -> Softmax -> Weighted Sum

    Implements the additive attention formulation::

        score_t = v^T tanh(W h_t + b)
        alpha_t = softmax(score_t)
        context = sum(alpha_t * h_t)

    Parameters
    ----------
    input_dim : int
        Feature dimension at each timestep (default: 256 from BiLSTM).
    hidden_dim : int
        Internal projection dimension (default: 128).
    """

    def __init__(self, input_dim: int = 256, hidden_dim: int = 128) -> None:
        if nn is None:
            raise ImportError(
                "PyTorch is required for the attention mechanism. "
                "Install it with:  pip install torch torchvision"
            )
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # W h_t + b  (projection)
        self.projection = nn.Linear(input_dim, hidden_dim)

        # v^T (scoring)
        self.scoring = nn.Linear(hidden_dim, 1, bias=False)

    def forward(
        self, x: "torch.Tensor"
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """Forward pass: compute attention-weighted context vector.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(batch, seq_len, input_dim)``.
            Expected: ``(batch, 56, 256)``.

        Returns
        -------
        context : torch.Tensor
            Weighted context vector of shape ``(batch, input_dim)``.
            Expected: ``(batch, 256)``.
        weights : torch.Tensor
            Attention weights of shape ``(batch, seq_len)``.
            Expected: ``(batch, 56)``.  Sums to 1 along dim=1.
        """
        # score_t = v^T tanh(W h_t + b)
        # projection: (batch, seq_len, input_dim) -> (batch, seq_len, hidden_dim)
        projected = torch.tanh(self.projection(x))

        # scoring: (batch, seq_len, hidden_dim) -> (batch, seq_len, 1)
        scores = self.scoring(projected)

        # squeeze last dim: (batch, seq_len, 1) -> (batch, seq_len)
        scores = scores.squeeze(-1)

        # alpha_t = softmax(score_t) along the temporal dimension
        weights = F.softmax(scores, dim=1)  # (batch, seq_len)

        # context = sum(alpha_t * h_t)
        # weights: (batch, seq_len) -> (batch, seq_len, 1) for broadcasting
        context = torch.sum(weights.unsqueeze(-1) * x, dim=1)  # (batch, input_dim)

        return context, weights


# ---------------------------------------------------------------------------
# AttentionProcessor
# ---------------------------------------------------------------------------

class AttentionProcessor:
    """Batch attention processing from BiLSTM feature sequences.

    Parameters
    ----------
    input_dir : Path
        Directory containing BiLSTM feature ``.npy`` files (shape ``(56, 256)``).
    output_feature_dir : Path
        Directory to save attention context vector ``.npy`` files.
    output_vis_dir : Path
        Directory to save attention weight visualization images.
    device : str
        PyTorch device (``'cpu'`` or ``'cuda'``).
    """

    def __init__(
        self,
        input_dir: Path = Path("outputs/bilstm_features"),
        output_feature_dir: Path = Path("outputs/attention_features"),
        output_vis_dir: Path = Path("outputs/attention_visualizations"),
        device: str = "cpu",
    ) -> None:
        if torch is None:
            raise ImportError(
                "PyTorch is required for the attention mechanism. "
                "Install it with:  pip install torch torchvision"
            )

        self.input_dir = Path(input_dir)
        self.output_feature_dir = Path(output_feature_dir)
        self.output_vis_dir = Path(output_vis_dir)
        self.device = torch.device(device)

        # Build and prepare model (eval mode -- no training)
        self.model = AttentionLayer(input_dim=256, hidden_dim=128).to(self.device)
        self.model.eval()

        logger.info(
            "AttentionProcessor initialised  device=%s  model=AttentionLayer",
            self.device,
        )

    # ------------------------------------------------------------------
    # Feature sequence -> Tensor conversion
    # ------------------------------------------------------------------

    def _to_tensor(self, feature_seq: np.ndarray) -> "torch.Tensor":
        """Convert a BiLSTM feature sequence to an attention-ready tensor.

        Parameters
        ----------
        feature_seq : np.ndarray
            BiLSTM feature sequence of shape ``(T, 256)``.

        Returns
        -------
        torch.Tensor
            Float tensor of shape ``(1, T, 256)`` on ``self.device``.
        """
        tensor = torch.from_numpy(feature_seq.astype(np.float32))
        tensor = tensor.unsqueeze(0)  # (1, T, 256)
        return tensor.to(self.device)

    # ------------------------------------------------------------------
    # Attention feature extraction
    # ------------------------------------------------------------------

    def extract_attention_features(
        self, feature_seq: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract an attention-weighted context vector from a BiLSTM sequence.

        Parameters
        ----------
        feature_seq : np.ndarray
            BiLSTM feature sequence of shape ``(T, 256)``.

        Returns
        -------
        context : np.ndarray
            Attention-weighted context vector of shape ``(256,)``.
        weights : np.ndarray
            Attention weights of shape ``(T,)``.
        """
        x = self._to_tensor(feature_seq)  # (1, T, 256)
        with torch.no_grad():
            context, weights = self.model(x)  # (1, 256), (1, T)
        return (
            context.cpu().numpy().squeeze(0),   # (256,)
            weights.cpu().numpy().squeeze(0),    # (T,)
        )

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------

    @staticmethod
    def plot_attention_weights(
        weights: np.ndarray,
        title: str,
        save_path: Path,
    ) -> None:
        """Visualise attention weights as a heatmap and bar chart.

        Parameters
        ----------
        weights : np.ndarray
            Attention weights of shape ``(T,)``.
        title : str
            Title for the figure.
        save_path : Path
            Output file path for the saved PNG image.
        """
        save_path.parent.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(2, 1, figsize=(14, 6), dpi=120)

        # Top: Heatmap (1 x T)
        im = axes[0].imshow(
            weights.reshape(1, -1),
            aspect="auto",
            cmap="hot",
            interpolation="nearest",
        )
        axes[0].set_title(
            f"{title} -- Attention Weight Heatmap",
            fontsize=11,
            fontweight="bold",
        )
        axes[0].set_xlabel("Time Step", fontsize=10)
        axes[0].set_yticks([])
        fig.colorbar(im, ax=axes[0], shrink=0.8, label="Weight")

        # Bottom: Bar chart
        time_steps = np.arange(len(weights))
        colors = plt.cm.hot(weights / weights.max() if weights.max() > 0 else weights)
        axes[1].bar(time_steps, weights, color=colors, width=1.0, edgecolor="none")
        axes[1].set_title(
            f"{title} -- Attention Weights per Time Step  (sum={weights.sum():.4f})",
            fontsize=11,
            fontweight="bold",
        )
        axes[1].set_xlabel("Time Step", fontsize=10)
        axes[1].set_ylabel("Attention Weight", fontsize=10)
        axes[1].set_xlim(-0.5, len(weights) - 0.5)
        axes[1].grid(True, linestyle="--", alpha=0.4, axis="y")

        fig.tight_layout()
        fig.savefig(str(save_path), bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Batch processing
    # ------------------------------------------------------------------

    def process_all_features(self) -> dict:
        """Process all BiLSTM feature sequences from ``self.input_dir``.

        Creates output directories if they do not exist.

        Returns
        -------
        dict
            Summary with keys:
              ``total_files``, ``successful``, ``failed``,
              ``input_shape``, ``output_shape``, ``attention_sum``,
              ``nan_count``, ``inf_count``,
              ``results`` (list of per-file dicts).
        """
        self.output_feature_dir.mkdir(parents=True, exist_ok=True)
        self.output_vis_dir.mkdir(parents=True, exist_ok=True)

        # Discover BiLSTM feature files
        feature_files = sorted(self.input_dir.glob("*_bilstm_*.npy"))

        if not feature_files:
            print(f"[WARNING] No BiLSTM feature .npy files found in: {self.input_dir}")
            return {
                "total_files": 0,
                "successful": 0,
                "failed": 0,
                "input_shape": None,
                "output_shape": None,
                "attention_sum": None,
                "nan_count": 0,
                "inf_count": 0,
                "results": [],
            }

        print(f"\nFound {len(feature_files)} BiLSTM feature file(s) in: {self.input_dir}")
        print(f"Model            : AttentionLayer  (additive attention, 256->128->1)")
        print(f"Device           : {self.device}")
        print(f"Output features  : {self.output_feature_dir}")
        print(f"Output viz       : {self.output_vis_dir}\n")

        total = len(feature_files)
        successful = 0
        failed = 0
        nan_count = 0
        inf_count = 0
        input_shape_str: Optional[str] = None
        output_shape_str: Optional[str] = None
        attention_sum_str: Optional[str] = None
        results: list[dict] = []

        for feature_path in feature_files:
            file_stem = feature_path.stem  # e.g. "subject1_bilstm_000"
            print(f"  [{file_stem}]")

            try:
                # --- Load BiLSTM feature sequence ---
                feature_seq = np.load(str(feature_path))
                print(f"    [OK] Input loaded  shape={feature_seq.shape}")

                if feature_seq.ndim != 2:
                    raise ValueError(
                        f"Expected 2D feature sequence (T, 256), got shape {feature_seq.shape}"
                    )

                input_shape_str = str(feature_seq.shape)

                # --- Attention forward pass ---
                context, weights = self.extract_attention_features(feature_seq)
                output_shape_str = str(context.shape)
                print(f"    [OK] Forward pass successful")
                print(f"    [OK] Output shape = {context.shape}")

                # --- Validate attention weights sum to 1 ---
                weight_sum = float(weights.sum())
                attention_sum_str = f"{weight_sum:.6f}"
                sum_ok = abs(weight_sum - 1.0) < 1e-4
                if sum_ok:
                    print(f"    [OK] Attention weights sum to {weight_sum:.6f}")
                else:
                    print(f"    [WARNING] Attention weights sum = {weight_sum:.6f} (expected ~1.0)")

                # --- Validate no NaN ---
                has_nan = bool(np.isnan(context).any() or np.isnan(weights).any())
                if has_nan:
                    nan_count += 1
                    print(f"    [WARNING] Output contains NaN values")
                else:
                    print(f"    [OK] No NaN")

                # --- Validate no Inf ---
                has_inf = bool(np.isinf(context).any() or np.isinf(weights).any())
                if has_inf:
                    inf_count += 1
                    print(f"    [WARNING] Output contains Inf values")
                else:
                    print(f"    [OK] No Inf")

                # --- Save attention context vector ---
                # subject1_bilstm_000 -> subject1_attention_000
                out_name = file_stem.replace("_bilstm_", "_attention_") + ".npy"
                out_path = self.output_feature_dir / out_name
                np.save(str(out_path), context)
                print(f"    Saved    -> {out_path.name}")

                # --- Attention weight visualization ---
                vis_name = file_stem.replace("_bilstm_", "_attention_") + ".png"
                vis_path = self.output_vis_dir / vis_name
                plot_title = file_stem.replace("_", " ").title()
                self.plot_attention_weights(weights, plot_title, vis_path)
                print(f"    Viz      -> {vis_name}")

                results.append({
                    "file": feature_path.name,
                    "input_shape": feature_seq.shape,
                    "output_shape": context.shape,
                    "weight_sum": weight_sum,
                    "has_nan": has_nan,
                    "has_inf": has_inf,
                    "success": True,
                })
                successful += 1

            except Exception as e:
                print(f"    [ERROR] {e}")
                logger.exception("Error processing %s", feature_path.name)
                results.append({
                    "file": feature_path.name,
                    "success": False,
                    "error": str(e),
                })
                failed += 1

            print()  # Blank line between files

        summary = {
            "total_files": total,
            "successful": successful,
            "failed": failed,
            "input_shape": input_shape_str,
            "output_shape": output_shape_str,
            "attention_sum": attention_sum_str,
            "nan_count": nan_count,
            "inf_count": inf_count,
            "results": results,
        }
        return summary
