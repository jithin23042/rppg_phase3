"""
bilstm_temporal.py
------------------
BiLSTM Temporal Feature Learning module for the rPPG Phase II pipeline (Stage 10).

Takes CNN temporal feature sequences and learns temporal dependencies using
a 2-layer Bidirectional LSTM.

BiLSTM ARCHITECTURE
====================
  Input  (batch, 56, 128)     -- CNN feature sequence (transposed)
    |
    +-- BiLSTM (input=128, hidden=128, layers=2, bidir=True, dropout=0.2)
    |
  Output (batch, 56, 256)     -- 128 forward + 128 backward = 256

The model is used in **inference mode** with random initialisation for
temporal feature extraction only.  No attention, no dense layer, no prediction.

Provides
--------
BiLSTMTemporalModel      : nn.Module    -- the BiLSTM model.
BiLSTMTemporalProcessor  : class        -- batch processing with logging.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None     # type: ignore[assignment]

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

class BiLSTMTemporalModel(nn.Module):
    """Bidirectional LSTM for temporal feature learning from CNN feature sequences.

    Architecture
    ------------
    BiLSTM(input_size=128, hidden_size=128, num_layers=2,
           bidirectional=True, dropout=0.2, batch_first=True)

    Input : (batch, 56, 128)   -- temporal feature sequence from CNN
    Output: (batch, 56, 256)   -- 128 forward + 128 backward per timestep

    Parameters
    ----------
    input_size : int
        Feature dimension at each timestep (default: 128 from CNN channels).
    hidden_size : int
        Number of LSTM hidden units per direction (default: 128).
    num_layers : int
        Number of stacked LSTM layers (default: 2).
    dropout : float
        Dropout between LSTM layers (default: 0.2). Only applied when
        num_layers > 1.
    """

    def __init__(
        self,
        input_size: int = 128,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        if nn is None:
            raise ImportError(
                "PyTorch is required for BiLSTM temporal feature learning. "
                "Install it with:  pip install torch torchvision"
            )
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = hidden_size * 2  # bidirectional

        self.bilstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """Forward pass through the BiLSTM.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(batch, seq_len, input_size)``.
            Expected: ``(batch, 56, 128)``.

        Returns
        -------
        torch.Tensor
            Output tensor of shape ``(batch, seq_len, hidden_size * 2)``.
            Expected: ``(batch, 56, 256)``.
        """
        # output: (batch, seq_len, num_directions * hidden_size)
        # h_n, c_n are not needed — we want the full sequence output
        output, (h_n, c_n) = self.bilstm(x)
        return output  # (batch, 56, 256)


# ---------------------------------------------------------------------------
# BiLSTMTemporalProcessor
# ---------------------------------------------------------------------------

class BiLSTMTemporalProcessor:
    """Batch BiLSTM temporal feature processing from CNN feature sequences.

    Parameters
    ----------
    input_dir : Path
        Directory containing CNN feature ``.npy`` files (shape ``(128, T)``).
    output_dir : Path
        Directory to save BiLSTM output ``.npy`` files.
    device : str
        PyTorch device (``'cpu'`` or ``'cuda'``).
    """

    def __init__(
        self,
        input_dir: Path = Path("outputs/cnn_features"),
        output_dir: Path = Path("outputs/bilstm_features"),
        device: str = "cpu",
    ) -> None:
        if torch is None:
            raise ImportError(
                "PyTorch is required for BiLSTM temporal feature learning. "
                "Install it with:  pip install torch torchvision"
            )

        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.device = torch.device(device)

        # Build and prepare model (eval mode — no training)
        self.model = BiLSTMTemporalModel(
            input_size=128,
            hidden_size=128,
            num_layers=2,
            dropout=0.2,
        ).to(self.device)
        self.model.eval()

        logger.info(
            "BiLSTMTemporalProcessor initialised  device=%s  model=BiLSTMTemporalModel",
            self.device,
        )

    # ------------------------------------------------------------------
    # Feature sequence -> Tensor conversion
    # ------------------------------------------------------------------

    def _to_tensor(self, feature_seq: np.ndarray) -> "torch.Tensor":
        """Convert a CNN feature sequence to a BiLSTM-ready tensor.

        The CNN outputs ``(128, T)`` which must be transposed to ``(T, 128)``
        and then unsqueezed to ``(1, T, 128)`` for batch processing.

        Parameters
        ----------
        feature_seq : np.ndarray
            CNN feature sequence of shape ``(128, T)``.

        Returns
        -------
        torch.Tensor
            Float tensor of shape ``(1, T, 128)`` on ``self.device``.
        """
        # Transpose from (channels, time) to (time, channels): (128, T) -> (T, 128)
        transposed = feature_seq.T.astype(np.float32)
        tensor = torch.from_numpy(transposed)
        tensor = tensor.unsqueeze(0)  # (1, T, 128)
        return tensor.to(self.device)

    # ------------------------------------------------------------------
    # BiLSTM feature extraction
    # ------------------------------------------------------------------

    def extract_temporal_features(self, feature_seq: np.ndarray) -> np.ndarray:
        """Extract BiLSTM temporal features from a CNN feature sequence.

        Parameters
        ----------
        feature_seq : np.ndarray
            CNN feature sequence of shape ``(128, T)``.

        Returns
        -------
        np.ndarray
            BiLSTM output of shape ``(T, 256)``.
        """
        x = self._to_tensor(feature_seq)  # (1, T, 128)
        with torch.no_grad():
            output = self.model(x)  # (1, T, 256)
        return output.cpu().numpy().squeeze(0)  # (T, 256)

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------

    @staticmethod
    def plot_bilstm_activations(
        activations: np.ndarray,
        title: str,
        save_path: Path,
    ) -> None:
        """Visualise BiLSTM feature activations as a heatmap.

        Parameters
        ----------
        activations : np.ndarray
            BiLSTM output of shape ``(T, 256)``.
        title : str
            Title for the figure.
        save_path : Path
            Output file path for the saved PNG image.
        """
        save_path.parent.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(2, 1, figsize=(14, 8), dpi=120)

        # Top: Heatmap of all 256 features across timesteps
        im = axes[0].imshow(
            activations.T,
            aspect="auto",
            cmap="viridis",
            interpolation="nearest",
        )
        axes[0].set_title(
            f"{title} — BiLSTM Feature Activations (256 features × {activations.shape[0]} timesteps)",
            fontsize=11,
            fontweight="bold",
        )
        axes[0].set_xlabel("Temporal Position", fontsize=10)
        axes[0].set_ylabel("Feature Index", fontsize=10)
        fig.colorbar(im, ax=axes[0], shrink=0.8, label="Activation")

        # Bottom: Line plot of selected features
        n_show = min(8, activations.shape[1])
        colors = plt.cm.plasma(np.linspace(0.1, 0.9, n_show))
        feature_indices = np.linspace(0, activations.shape[1] - 1, n_show, dtype=int)

        for i, feat_idx in enumerate(feature_indices):
            axes[1].plot(
                activations[:, feat_idx],
                color=colors[i],
                linewidth=1.0,
                alpha=0.85,
                label=f"Feat {feat_idx}",
            )

        axes[1].set_title(
            f"{title} — Selected BiLSTM Features Over Time",
            fontsize=11,
            fontweight="bold",
        )
        axes[1].set_xlabel("Temporal Position", fontsize=10)
        axes[1].set_ylabel("Activation Value", fontsize=10)
        axes[1].legend(fontsize=7, ncol=n_show, loc="upper right")
        axes[1].grid(True, linestyle="--", alpha=0.4)

        fig.tight_layout()
        fig.savefig(str(save_path), bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Batch processing
    # ------------------------------------------------------------------

    def process_all_features(self) -> dict:
        """Process all CNN feature sequences from ``self.input_dir``.

        Creates output directories if they do not exist.

        Returns
        -------
        dict
            Summary with keys:
              ``total_files``, ``successful``, ``failed``,
              ``input_shape``, ``output_shape``,
              ``nan_count``, ``inf_count``,
              ``results`` (list of per-file dicts).
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Discover CNN feature files
        feature_files = sorted(self.input_dir.glob("*_features_*.npy"))

        if not feature_files:
            print(f"[WARNING] No CNN feature .npy files found in: {self.input_dir}")
            return {
                "total_files": 0,
                "successful": 0,
                "failed": 0,
                "input_shape": None,
                "output_shape": None,
                "nan_count": 0,
                "inf_count": 0,
                "results": [],
            }

        print(f"\nFound {len(feature_files)} CNN feature file(s) in: {self.input_dir}")
        print(f"Model            : BiLSTMTemporalModel  (2-layer BiLSTM)")
        print(f"Device           : {self.device}")
        print(f"Output features  : {self.output_dir}\n")

        total = len(feature_files)
        successful = 0
        failed = 0
        nan_count = 0
        inf_count = 0
        input_shape_str: Optional[str] = None
        output_shape_str: Optional[str] = None
        results: list[dict] = []
        first_activations: Optional[np.ndarray] = None
        first_stem: Optional[str] = None

        for feature_path in feature_files:
            file_stem = feature_path.stem  # e.g. "subject1_features_000"
            print(f"  [{file_stem}]")

            try:
                # --- Load CNN feature sequence ---
                feature_seq = np.load(str(feature_path))
                print(f"    Loaded CNN features  shape={feature_seq.shape}")

                if feature_seq.ndim != 2:
                    raise ValueError(
                        f"Expected 2D feature sequence (channels, T), got shape {feature_seq.shape}"
                    )

                input_shape_str = str(feature_seq.shape)

                # --- Validate input shape ---
                print(f"    [OK] Input sequence shape verified: {feature_seq.shape}")

                # --- BiLSTM forward pass ---
                bilstm_output = self.extract_temporal_features(feature_seq)
                output_shape_str = str(bilstm_output.shape)
                print(f"    [OK] BiLSTM forward pass completed")
                print(f"    [OK] Output shape: {bilstm_output.shape}")

                # --- Validate ---
                has_nan = bool(np.isnan(bilstm_output).any())
                has_inf = bool(np.isinf(bilstm_output).any())

                if has_nan:
                    nan_count += 1
                    print(f"    [WARNING] Output contains NaN values")
                else:
                    print(f"    [OK] No NaN values")

                if has_inf:
                    inf_count += 1
                    print(f"    [WARNING] Output contains Inf values")
                else:
                    print(f"    [OK] No Inf values")

                # --- Save BiLSTM features ---
                # subject1_features_000 -> subject1_bilstm_000
                out_name = file_stem.replace("_features_", "_bilstm_") + ".npy"
                out_path = self.output_dir / out_name
                np.save(str(out_path), bilstm_output)
                print(f"    Saved    -> {out_path.name}")

                # Store first successful result for visualization
                if first_activations is None:
                    first_activations = bilstm_output
                    first_stem = file_stem

                results.append({
                    "file": feature_path.name,
                    "input_shape": feature_seq.shape,
                    "output_shape": bilstm_output.shape,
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

        # --- Visualization: one heatmap for the first successful signal ---
        if first_activations is not None and first_stem is not None:
            vis_name = first_stem.replace("_features_", "_bilstm_activations_") + ".png"
            vis_path = self.output_dir / vis_name
            plot_title = first_stem.replace("_", " ").title()
            self.plot_bilstm_activations(first_activations, plot_title, vis_path)
            print(f"  Visualization saved -> {vis_path.name}\n")

        summary = {
            "total_files": total,
            "successful": successful,
            "failed": failed,
            "input_shape": input_shape_str,
            "output_shape": output_shape_str,
            "nan_count": nan_count,
            "inf_count": inf_count,
            "results": results,
        }
        return summary
