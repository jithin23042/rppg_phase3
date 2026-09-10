"""
cnn_feature_extractor.py
------------------------
CNN Feature Extraction module for the rPPG Phase II pipeline (Stage 9).

Extracts temporal feature sequences from denoised 1D rPPG signals using a
lightweight 1D Convolutional Neural Network implemented in PyTorch.

CNN ARCHITECTURE
=================
  Input  (1, 1, 224)
    |
    +-- Conv1D(1 -> 32, k=3, pad=1) --> BatchNorm --> ReLU --> MaxPool1D(2)   => (1, 32, 112)
    |
    +-- Conv1D(32 -> 64, k=3, pad=1) --> BatchNorm --> ReLU --> MaxPool1D(2)  => (1, 64, 56)
    |
    +-- Conv1D(64 -> 128, k=3, pad=1) --> BatchNorm --> ReLU                  => (1, 128, 56)
    |
  Output (1, 128, 56)   -- temporal feature sequence (no pooling)

The model is used in **inference mode** with random initialisation for
feature extraction only.  No training, no classifier, no prediction.

Provides
--------
RPPGFeatureNet       : nn.Module    -- the 1D CNN model.
CNNFeatureExtractor  : class        -- batch processing with logging.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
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

class RPPGFeatureNet(nn.Module):
    """Lightweight 1D CNN for extracting temporal feature sequences from rPPG signals.

    Architecture
    ------------
    Conv1D(1->32, k=3, p=1)  -> BN -> ReLU -> MaxPool(2)   => (batch, 32, 112)
    Conv1D(32->64, k=3, p=1) -> BN -> ReLU -> MaxPool(2)   => (batch, 64, 56)
    Conv1D(64->128, k=3, p=1) -> BN -> ReLU                => (batch, 128, 56)

    No Global Average Pooling — the temporal dimension is preserved so the
    output can be fed directly into a downstream BiLSTM as a sequence.

    Parameters
    ----------
    in_channels : int
        Number of input channels (default: 1 for a single rPPG signal).
    """

    def __init__(self, in_channels: int = 1) -> None:
        if nn is None:
            raise ImportError(
                "PyTorch is required for CNN feature extraction. "
                "Install it with:  pip install torch torchvision"
            )
        super().__init__()

        # ---- Block 1 ----
        self.conv1 = nn.Conv1d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool1d(kernel_size=2)

        # ---- Block 2 ----
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool1d(kernel_size=2)

        # ---- Block 3 ----
        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.relu3 = nn.ReLU(inplace=True)

        # No Global Average Pooling — preserve temporal dimension for BiLSTM

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(batch, 1, seq_len)``.
            For a 224-sample signal, seq_len = 224.

        Returns
        -------
        torch.Tensor
            Temporal feature sequence of shape ``(batch, 128, 56)``.
            The temporal dimension (56) is seq_len / 4 after two MaxPool(2) ops.
        """
        # Block 1: (batch, 1, 224) -> (batch, 32, 112)
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        # Block 2: (batch, 32, 112) -> (batch, 64, 56)
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        # Block 3: (batch, 64, 56) -> (batch, 128, 56)
        x = self.relu3(self.bn3(self.conv3(x)))
        return x  # (batch, 128, 56) — temporal feature sequence

    def get_feature_maps(self, x: "torch.Tensor") -> dict[str, "torch.Tensor"]:
        """Run the forward pass and return intermediate feature maps.

        Used for visualization only.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(batch, 1, seq_len)``.

        Returns
        -------
        dict[str, torch.Tensor]
            Dictionary with keys ``'conv1'``, ``'conv2'``, ``'conv3'``
            mapping to the output of each convolutional block
            (after BN + ReLU, before pooling).
        """
        maps: dict[str, torch.Tensor] = {}

        # Block 1
        c1 = self.relu1(self.bn1(self.conv1(x)))
        maps["conv1"] = c1
        p1 = self.pool1(c1)

        # Block 2
        c2 = self.relu2(self.bn2(self.conv2(p1)))
        maps["conv2"] = c2
        p2 = self.pool2(c2)

        # Block 3
        c3 = self.relu3(self.bn3(self.conv3(p2)))
        maps["conv3"] = c3

        return maps


# ---------------------------------------------------------------------------
# CNNFeatureExtractor
# ---------------------------------------------------------------------------

class CNNFeatureExtractor:
    """Batch CNN feature extraction from denoised rPPG signals.

    Parameters
    ----------
    input_dir : Path
        Directory containing the wavelet-denoised ``.npy`` signal files.
    output_feature_dir : Path
        Directory to save extracted feature ``.npy`` files.
    output_map_dir : Path
        Directory to save feature-map visualisation images.
    device : str
        PyTorch device (``'cpu'`` or ``'cuda'``).
    """

    def __init__(
        self,
        input_dir: Path = Path("outputs/wavelet_signals"),
        output_feature_dir: Path = Path("outputs/cnn_features"),
        output_map_dir: Path = Path("outputs/cnn_feature_maps"),
        device: str = "cpu",
    ) -> None:
        if torch is None:
            raise ImportError(
                "PyTorch is required for CNN feature extraction. "
                "Install it with:  pip install torch torchvision"
            )

        self.input_dir = Path(input_dir)
        self.output_feature_dir = Path(output_feature_dir)
        self.output_map_dir = Path(output_map_dir)
        self.device = torch.device(device)

        # Build and prepare model (eval mode — no training)
        self.model = RPPGFeatureNet(in_channels=1).to(self.device)
        self.model.eval()

        logger.info(
            "CNNFeatureExtractor initialised  device=%s  model=RPPGFeatureNet",
            self.device,
        )

    # ------------------------------------------------------------------
    # Signal -> Tensor conversion
    # ------------------------------------------------------------------

    def _to_tensor(self, signal: np.ndarray) -> "torch.Tensor":
        """Convert a 1D NumPy signal to a ``(1, 1, N)`` PyTorch tensor.

        Parameters
        ----------
        signal : np.ndarray
            1D array of shape ``(N,)``.

        Returns
        -------
        torch.Tensor
            Float tensor of shape ``(1, 1, N)`` on ``self.device``.
        """
        tensor = torch.from_numpy(signal.astype(np.float32))
        tensor = tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, N)
        return tensor.to(self.device)

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    def extract_features(self, signal: np.ndarray) -> np.ndarray:
        """Extract a temporal feature sequence from a single 1D signal.

        Parameters
        ----------
        signal : np.ndarray
            Denoised 1D rPPG signal of shape ``(N,)``.

        Returns
        -------
        np.ndarray
            Temporal feature sequence of shape ``(128, T)``.
            For a 224-sample input, T = 56.
        """
        x = self._to_tensor(signal)
        with torch.no_grad():
            features = self.model(x)  # (1, 128, T)
        return features.cpu().numpy().squeeze(0)  # (128, T)

    def extract_feature_maps(
        self, signal: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Extract intermediate feature maps for visualisation.

        Parameters
        ----------
        signal : np.ndarray
            Denoised 1D rPPG signal of shape ``(N,)``.

        Returns
        -------
        dict[str, np.ndarray]
            Feature maps keyed by layer name (``conv1``, ``conv2``, ``conv3``).
        """
        x = self._to_tensor(signal)
        with torch.no_grad():
            maps = self.model.get_feature_maps(x)
        return {k: v.cpu().numpy().squeeze(0) for k, v in maps.items()}

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------

    @staticmethod
    def plot_feature_maps(
        feature_maps: dict[str, np.ndarray],
        title: str,
        save_path: Path,
        max_channels: int = 8,
    ) -> None:
        """Visualise selected channels from each convolutional layer.

        Parameters
        ----------
        feature_maps : dict[str, np.ndarray]
            Feature maps from ``extract_feature_maps``.
            Each value has shape ``(channels, seq_len)``.
        title : str
            Base title for the figure.
        save_path : Path
            Output file path for the saved PNG image.
        max_channels : int
            Maximum number of channels to show per layer.
        """
        save_path.parent.mkdir(parents=True, exist_ok=True)

        layer_names = ["conv1", "conv2", "conv3"]
        num_layers = len(layer_names)

        fig, axes = plt.subplots(
            num_layers, 1, figsize=(14, 3.5 * num_layers), dpi=120
        )
        if num_layers == 1:
            axes = [axes]

        colors = plt.cm.viridis(np.linspace(0.1, 0.9, max_channels))

        for ax, layer_name in zip(axes, layer_names):
            fmap = feature_maps[layer_name]  # (channels, seq_len)
            n_ch = min(fmap.shape[0], max_channels)

            for ch_idx in range(n_ch):
                ax.plot(
                    fmap[ch_idx],
                    color=colors[ch_idx],
                    linewidth=0.8,
                    alpha=0.85,
                    label=f"Ch {ch_idx}",
                )

            ax.set_title(
                f"{title} -- {layer_name}  ({fmap.shape[0]} channels, len={fmap.shape[1]})",
                fontsize=11,
                fontweight="bold",
            )
            ax.set_xlabel("Temporal Position", fontsize=10)
            ax.set_ylabel("Activation", fontsize=10)
            ax.legend(fontsize=7, ncol=n_ch, loc="upper right")
            ax.grid(True, linestyle="--", alpha=0.4)

        fig.tight_layout()
        fig.savefig(str(save_path), bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Batch processing
    # ------------------------------------------------------------------

    def process_all_signals(self) -> dict:
        """Process all wavelet-denoised signals from ``self.input_dir``.

        Creates output directories if they do not exist.

        Returns
        -------
        dict
            Summary with keys:
              ``total_files``, ``successful``, ``failed``,
              ``feature_dim``, ``nan_count``, ``inf_count``,
              ``results`` (list of per-file dicts).
        """
        self.output_feature_dir.mkdir(parents=True, exist_ok=True)
        self.output_map_dir.mkdir(parents=True, exist_ok=True)

        # Discover wavelet signal files
        signal_files = sorted(self.input_dir.glob("*_wavelet_signal_*.npy"))

        if not signal_files:
            print(f"[WARNING] No wavelet signal .npy files found in: {self.input_dir}")
            return {
                "total_files": 0,
                "successful": 0,
                "failed": 0,
                "feature_dim": 0,
                "nan_count": 0,
                "inf_count": 0,
                "results": [],
            }

        print(f"\nFound {len(signal_files)} wavelet signal file(s) in: {self.input_dir}")
        print(f"Model            : RPPGFeatureNet  (3-block 1D CNN)")
        print(f"Device           : {self.device}")
        print(f"Output features  : {self.output_feature_dir}")
        print(f"Output maps      : {self.output_map_dir}\n")

        total = len(signal_files)
        successful = 0
        failed = 0
        nan_count = 0
        inf_count = 0
        feature_dim = 0
        results: list[dict] = []

        for signal_path in signal_files:
            file_stem = signal_path.stem  # e.g. "subject1_wavelet_signal_000"
            print(f"  [{file_stem}]")

            try:
                # --- Load ---
                signal = np.load(str(signal_path))
                print(f"    Loaded signal  shape={signal.shape}")

                if signal.ndim != 1:
                    raise ValueError(f"Expected 1D signal, got shape {signal.shape}")

                # --- Forward pass ---
                features = self.extract_features(signal)
                feature_dim = features.shape
                print(f"    Forward pass completed")
                print(f"    Feature sequence shape = {feature_dim}")

                # --- Validate ---
                has_nan = bool(np.isnan(features).any())
                has_inf = bool(np.isinf(features).any())

                if has_nan:
                    nan_count += 1
                    print(f"    [WARNING] Feature vector contains NaN values")
                if has_inf:
                    inf_count += 1
                    print(f"    [WARNING] Feature vector contains Inf values")

                # --- Save features ---
                # subject1_wavelet_signal_000 -> subject1_features_000
                out_name = file_stem.replace("_wavelet_signal_", "_features_") + ".npy"
                out_path = self.output_feature_dir / out_name
                np.save(str(out_path), features)
                print(f"    Saved    -> {out_path.name}")

                # --- Feature map visualisation ---
                fmaps = self.extract_feature_maps(signal)
                map_name = file_stem.replace("_wavelet_signal_", "_fmaps_") + ".png"
                map_path = self.output_map_dir / map_name
                plot_title = file_stem.replace("_", " ").title()
                self.plot_feature_maps(fmaps, plot_title, map_path)
                print(f"    FMap viz -> {map_path.name}")

                results.append({
                    "file": signal_path.name,
                    "feature_shape": features.shape,
                    "has_nan": has_nan,
                    "has_inf": has_inf,
                    "success": True,
                })
                successful += 1

            except Exception as e:
                print(f"    [ERROR] {e}")
                logger.exception("Error processing %s", signal_path.name)
                results.append({
                    "file": signal_path.name,
                    "success": False,
                    "error": str(e),
                })
                failed += 1

            print()  # Blank line between files

        summary = {
            "total_files": total,
            "successful": successful,
            "failed": failed,
            "feature_dim": feature_dim,
            "nan_count": nan_count,
            "inf_count": inf_count,
            "results": results,
        }
        return summary
