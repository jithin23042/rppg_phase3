"""
evaluate.py
-----------
Evaluation pipeline for the rPPG Phase II project (Stage 14).

Loads the best trained model checkpoint, runs inference on all signal
windows, computes evaluation metrics, and generates diagnostic plots.

Usage
-----
    python evaluate.py

Metrics
-------
    MAE               : Mean Absolute Error
    RMSE              : Root Mean Squared Error
    Pearson r         : Pearson Correlation Coefficient

Plots (saved to outputs/evaluation/)
-----
    prediction_plot.png  : Predicted vs Ground Truth BPM per window
    loss_curve.png       : Training & Validation loss over epochs
    scatter_plot.png     : Scatter plot with identity line
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
except ImportError:
    print("Error: PyTorch is required. Install with: pip install torch torchvision")
    sys.exit(1)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent))
from src.ground_truth_parser import parse_ubfc_ground_truth
from src.rppg_model import RPPGModel


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).parent.resolve()
WAVELET_DIR = BASE_DIR / "outputs" / "wavelet_signals"
GT_PATH = BASE_DIR / "data" / "raw" / "subject1" / "ground_truth.txt"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
EVAL_DIR = BASE_DIR / "outputs" / "evaluation"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_mae(predicted: np.ndarray, actual: np.ndarray) -> float:
    """Mean Absolute Error in BPM."""
    return float(np.mean(np.abs(predicted - actual)))


def compute_rmse(predicted: np.ndarray, actual: np.ndarray) -> float:
    """Root Mean Squared Error in BPM."""
    return float(np.sqrt(np.mean((predicted - actual) ** 2)))


def compute_pearson(predicted: np.ndarray, actual: np.ndarray) -> float:
    """Pearson Correlation Coefficient. Returns 0.0 if variance is negligible."""
    if predicted.std() < 1e-8 or actual.std() < 1e-8:
        return 0.0
    r = np.corrcoef(predicted, actual)[0, 1]
    return float(r) if np.isfinite(r) else 0.0


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_predictions(
    predicted: np.ndarray,
    actual: np.ndarray,
    save_path: Path,
) -> None:
    """Generate Prediction Plot (Bar chart of Predicted vs Ground Truth BPM)."""
    save_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(predicted)
    x = np.arange(n)
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 5), dpi=120)
    ax.bar(x - width / 2, actual, width, label="Ground Truth (BPM)", color="#2196F3", alpha=0.85)
    ax.bar(x + width / 2, predicted, width, label="Predicted (BPM)", color="#FF5722", alpha=0.85)

    ax.set_xlabel("Signal Window", fontsize=11)
    ax.set_ylabel("Heart Rate (BPM)", fontsize=11)
    ax.set_title("Predicted vs Ground Truth Heart Rate (UBFC-rPPG)", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Win {i}" for i in range(n)], fontsize=9)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(str(save_path), bbox_inches="tight")
    plt.close(fig)


def plot_loss_curve(
    train_losses: List[float],
    val_losses: List[float],
    save_path: Path,
) -> None:
    """Generate Training & Validation Loss Curve over epochs."""
    save_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(train_losses) + 1)

    fig, ax = plt.subplots(figsize=(10, 5), dpi=120)
    ax.plot(epochs, train_losses, "o-", label="Train Loss (MSE)", color="#2196F3", linewidth=1.5, markersize=3)
    ax.plot(epochs, val_losses, "s-", label="Validation Loss (MSE)", color="#FF5722", linewidth=1.5, markersize=3)

    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("MSE Loss", fontsize=11)
    ax.set_title("Training & Validation Loss Curve", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(str(save_path), bbox_inches="tight")
    plt.close(fig)


def plot_scatter(
    predicted: np.ndarray,
    actual: np.ndarray,
    save_path: Path,
) -> None:
    """Generate Scatter Plot of Predicted vs Actual with identity reference line."""
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 7), dpi=120)
    ax.scatter(actual, predicted, s=80, c="#2196F3", edgecolors="#1565C0", alpha=0.85, zorder=5, label="Windows")

    all_vals = np.concatenate([predicted, actual])
    lo, hi = float(all_vals.min()) - 5.0, float(all_vals.max()) + 5.0
    ax.plot([lo, hi], [lo, hi], "--", color="#888888", linewidth=1.5, label="Identity (y = x)", zorder=1)

    ax.set_xlabel("Ground Truth BPM", fontsize=11)
    ax.set_ylabel("Predicted BPM", fontsize=11)
    ax.set_title("Predicted vs Actual Heart Rate Scatter", fontsize=13, fontweight="bold")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.legend(fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(str(save_path), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Evaluation Pipeline
# ---------------------------------------------------------------------------

def evaluate(device: str = "cpu") -> Dict:
    """Execute Stage 14 Evaluation on best checkpoint.

    Parameters
    ----------
    device : str
        Target device ('cpu' or 'cuda').

    Returns
    -------
    dict
        Evaluation summary and metrics.
    """
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Checkpoint
    best_ckpt_path = CHECKPOINT_DIR / "best_model.pth"
    if not best_ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint missing: {best_ckpt_path}. Please run train.py first.")

    print(f"Loading checkpoint: {best_ckpt_path.name}")
    checkpoint = torch.load(str(best_ckpt_path), map_location=device, weights_only=False)
    epoch_trained = checkpoint.get("epoch", "N/A")
    val_loss = checkpoint.get("val_loss", 0.0)
    print(f"  Trained Epochs : {epoch_trained}")
    print(f"  Best Val Loss  : {val_loss:.6f}")

    # 2. Model Initialization
    model = RPPGModel().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"  Model Loaded   : {model.count_parameters():,} parameters\n")

    # 3. Load Wavelet Signals & Ground Truth
    if not WAVELET_DIR.exists():
        raise FileNotFoundError(f"Dataset not found: {WAVELET_DIR}")

    signal_files = sorted(WAVELET_DIR.glob("*_wavelet_signal_*.npy"))
    num_windows = len(signal_files)
    if num_windows == 0:
        raise FileNotFoundError(f"Dataset not found: No wavelet signals in {WAVELET_DIR}")

    if not GT_PATH.exists():
        raise FileNotFoundError(f"Ground truth missing: {GT_PATH}")

    gt_bpm, fmt_detected = parse_ubfc_ground_truth(
        GT_PATH, num_windows=num_windows, window_len=224
    )

    print(f"Evaluating {num_windows} signal window(s)...")

    # 4. Inference
    predicted_bpm: List[float] = []
    has_nan = False
    has_inf = False

    for i, sig_path in enumerate(signal_files):
        signal = np.load(str(sig_path)).astype(np.float32)
        x = torch.from_numpy(signal).unsqueeze(0).unsqueeze(0).to(device)  # (1, 1, 224)

        with torch.no_grad():
            pred = model(x)  # (1, 1)

        pred_val = float(pred.item())
        predicted_bpm.append(pred_val)

        if np.isnan(pred_val):
            has_nan = True
        if np.isinf(pred_val):
            has_inf = True

        err = abs(pred_val - gt_bpm[i])
        print(
            f"  Window {i:2d}  |  GT: {gt_bpm[i]:7.2f} BPM  |  "
            f"Pred: {pred_val:7.2f} BPM  |  Error: {err:6.2f} BPM"
        )

    pred_arr = np.array(predicted_bpm, dtype=np.float32)

    # 5. Metrics calculation
    mae = compute_mae(pred_arr, gt_bpm)
    rmse = compute_rmse(pred_arr, gt_bpm)
    pearson_r = compute_pearson(pred_arr, gt_bpm)

    print(f"\nGenerating evaluation plots in {EVAL_DIR} ...")

    # 6. Plots
    plot_predictions(pred_arr, gt_bpm, EVAL_DIR / "prediction_plot.png")
    print("  [OK] prediction_plot.png")

    train_losses = checkpoint.get("train_losses", [])
    val_losses = checkpoint.get("val_losses", [])
    if train_losses and val_losses:
        plot_loss_curve(train_losses, val_losses, EVAL_DIR / "loss_curve.png")
        print("  [OK] loss_curve.png")

    plot_scatter(pred_arr, gt_bpm, EVAL_DIR / "scatter_plot.png")
    print("  [OK] scatter_plot.png")

    summary = {
        "num_windows": num_windows,
        "mae": mae,
        "rmse": rmse,
        "pearson_r": pearson_r,
        "has_nan": has_nan,
        "has_inf": has_inf,
        "predicted_bpm": pred_arr.tolist(),
        "gt_bpm": gt_bpm.tolist(),
    }

    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("\n========== STAGE 14: EVALUATION PIPELINE ==========\n")

    try:
        summary = evaluate(device="cpu")

        print("\n========== EVALUATION SUMMARY ==========")
        print(f"Windows Evaluated  : {summary['num_windows']}")
        print(f"MAE                : {summary['mae']:.4f} BPM")
        print(f"RMSE               : {summary['rmse']:.4f} BPM")
        print(f"Pearson Correlation: {summary['pearson_r']:.4f}")
        print(f"NaN Detected       : {'Yes' if summary['has_nan'] else 'No'}")
        print(f"Inf Detected       : {'Yes' if summary['has_inf'] else 'No'}")
        print("========================================\n")

        print("[Stage 14 complete] Evaluation pipeline validated successfully.")

    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
    except ValueError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Unexpected evaluation error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
