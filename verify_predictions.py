"""
verify_predictions.py
---------------------
Prediction verification for the rPPG Phase II project.

Loads the trained model from checkpoints/best_model.pth, runs inference
on all 10 wavelet signal files, compares against ground truth BPM labels,
and produces metrics, a comparison plot, and a CSV results file.

Usage
-----
    python verify_predictions.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    print("[ERROR] PyTorch is required.  pip install torch torchvision")
    sys.exit(1)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent))
from src.ground_truth_parser import parse_ubfc_ground_truth
from src.rppg_model import RPPGModel


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).parent.resolve()
WAVELET_DIR = BASE_DIR / "outputs" / "wavelet_signals"
GT_PATH = BASE_DIR / "data" / "raw" / "subject1" / "ground_truth.txt"
CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "best_model.pth"
EVAL_DIR = BASE_DIR / "outputs" / "evaluation"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_mae(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - gt)))

def compute_rmse(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - gt) ** 2)))

def compute_pearson(pred: np.ndarray, gt: np.ndarray) -> float:
    if pred.std() < 1e-8 or gt.std() < 1e-8:
        return 0.0
    r = np.corrcoef(pred, gt)[0, 1]
    return float(r) if np.isfinite(r) else 0.0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Load checkpoint ----
    if not CHECKPOINT_PATH.exists():
        print(f"[ERROR] Checkpoint missing: {CHECKPOINT_PATH}")
        print("        Run train.py first.")
        sys.exit(1)

    print(f"Loading checkpoint: {CHECKPOINT_PATH.name}")
    checkpoint = torch.load(str(CHECKPOINT_PATH), map_location="cpu", weights_only=False)
    print(f"  Trained for {checkpoint.get('epoch', 'N/A')} epoch(s)")
    print(f"  Best val loss: {checkpoint.get('val_loss', 0.0):.6f}")

    # ---- Load model ----
    model = RPPGModel()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"  Model loaded: {model.count_parameters():,} parameters\n")

    # ---- Load signals & ground truth ----
    signal_files = sorted(WAVELET_DIR.glob("*_wavelet_signal_*.npy"))
    if not signal_files:
        print(f"[ERROR] No wavelet signal files found in {WAVELET_DIR}")
        sys.exit(1)

    gt_bpm, fmt = parse_ubfc_ground_truth(GT_PATH, num_windows=len(signal_files), window_len=224)

    num_signals = len(signal_files)
    num_labels = len(gt_bpm)

    if num_signals != num_labels:
        print(f"[ERROR] Signal mismatch: {num_signals} signals vs {num_labels} labels")
        sys.exit(1)

    # ---- Inference ----
    predictions = []
    ground_truths = []
    abs_errors = []
    has_nan = False
    has_inf = False

    print("========== PREDICTION VERIFICATION ==========\n")

    for i, sig_path in enumerate(signal_files):
        signal = np.load(str(sig_path)).astype(np.float32)
        x = torch.from_numpy(signal).unsqueeze(0).unsqueeze(0)  # (1, 1, 224)

        with torch.no_grad():
            pred = model(x)

        pred_val = float(pred.item())
        gt_val = float(gt_bpm[i])
        err = abs(pred_val - gt_val)

        predictions.append(pred_val)
        ground_truths.append(gt_val)
        abs_errors.append(err)

        if np.isnan(pred_val):
            has_nan = True
        if np.isinf(pred_val):
            has_inf = True

        print(f"Window {i + 1:02d}")
        print(f"  Ground Truth     : {gt_val:.2f} BPM")
        print(f"  Prediction       : {pred_val:.2f} BPM")
        print(f"  Absolute Error   : {err:.2f} BPM")
        print("--------------------------------------------")

    pred_arr = np.array(predictions, dtype=np.float64)
    gt_arr = np.array(ground_truths, dtype=np.float64)
    err_arr = np.array(abs_errors, dtype=np.float64)

    # ---- Metrics ----
    mae = compute_mae(pred_arr, gt_arr)
    rmse = compute_rmse(pred_arr, gt_arr)
    pearson_r = compute_pearson(pred_arr, gt_arr)
    mean_error = float(np.mean(pred_arr - gt_arr))
    max_error = float(err_arr.max())

    print("\n========== FINAL METRICS ==========")
    print(f"MAE                  : {mae:.4f} BPM")
    print(f"RMSE                 : {rmse:.4f} BPM")
    print(f"Pearson Correlation  : {pearson_r:.4f}")
    print(f"Mean Error           : {mean_error:.4f} BPM")
    print(f"Maximum Error        : {max_error:.4f} BPM")
    print(f"Average Prediction   : {pred_arr.mean():.4f} BPM")
    print(f"Average Ground Truth : {gt_arr.mean():.4f} BPM")
    print("===================================\n")

    # ---- Validation ----
    print("========== VALIDATION ==========")
    print(f"[{'OK' if len(predictions) == 10 else 'FAIL'}] 10 predictions generated ({len(predictions)})")
    print(f"[{'OK' if len(ground_truths) == 10 else 'FAIL'}] 10 labels loaded ({len(ground_truths)})")
    print(f"[{'FAIL' if has_nan else 'OK'}] No NaN in predictions")
    print(f"[{'FAIL' if has_inf else 'OK'}] No Inf in predictions")
    all_finite = all(np.isfinite(p) for p in predictions)
    print(f"[{'OK' if all_finite else 'FAIL'}] All predictions are finite")
    print("================================\n")

    # ---- Plot: Prediction vs Ground Truth ----
    fig, ax = plt.subplots(figsize=(12, 6), dpi=120)
    x_windows = np.arange(1, len(predictions) + 1)

    ax.plot(x_windows, gt_arr, "o-", label="Ground Truth", color="#2196F3",
            linewidth=2, markersize=8, markeredgecolor="#1565C0", zorder=5)
    ax.plot(x_windows, pred_arr, "s--", label="Predicted", color="#FF5722",
            linewidth=2, markersize=8, markeredgecolor="#BF360C", zorder=5)

    # Error shading
    ax.fill_between(x_windows, gt_arr, pred_arr, alpha=0.15, color="#FF5722")

    ax.set_xlabel("Window Number", fontsize=12)
    ax.set_ylabel("Heart Rate (BPM)", fontsize=12)
    ax.set_title("Prediction vs Ground Truth Heart Rate", fontsize=14, fontweight="bold")
    ax.set_xticks(x_windows)
    ax.set_xticklabels([f"Win {i}" for i in x_windows], fontsize=9)
    ax.legend(fontsize=11, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.4)

    # Annotate MAE on chart
    ax.text(0.02, 0.02, f"MAE = {mae:.2f} BPM  |  RMSE = {rmse:.2f} BPM  |  r = {pearson_r:.3f}",
            transform=ax.transAxes, fontsize=10, verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8))

    fig.tight_layout()
    plot_path = EVAL_DIR / "Prediction_vs_GroundTruth.png"
    fig.savefig(str(plot_path), bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Plot saved: {plot_path.name}")

    # ---- CSV: prediction_results.csv ----
    csv_path = EVAL_DIR / "prediction_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Window", "GroundTruth", "Prediction", "AbsoluteError"])
        for i in range(len(predictions)):
            writer.writerow([
                i + 1,
                f"{gt_arr[i]:.4f}",
                f"{pred_arr[i]:.4f}",
                f"{err_arr[i]:.4f}",
            ])
    print(f"[OK] CSV saved: {csv_path.name}\n")

    print("PROJECT VERIFICATION COMPLETE")


if __name__ == "__main__":
    main()
