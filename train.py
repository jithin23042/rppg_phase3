"""
train.py
--------
Training pipeline for the rPPG Phase II project (Stage 13).

Trains the end-to-end RPPGModel (CNN -> BiLSTM -> Attention -> Regression)
on wavelet-denoised rPPG signals with UBFC ground truth BPM targets.

Usage
-----
    python train.py

Features
--------
    - Robust UBFC ground truth parser with format auto-detection
    - Dataset verification (labels, signals, sample counts, NaN, Inf)
    - Full model summary & dimensional verification
    - PyTorch Dataset & DataLoader with train/validation split
    - MSE Loss & Adam Optimizer
    - ReduceLROnPlateau scheduler (PyTorch compatible, no deprecated arguments)
    - Checkpoint saving (best_model.pth, latest_model.pth)
    - Early stopping
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
except ImportError:
    print("Error: PyTorch is required. Install with: pip install torch torchvision")
    sys.exit(1)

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


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class RPPGDataset(Dataset):
    """PyTorch Dataset for rPPG wavelet signals and BPM targets.

    Parameters
    ----------
    signal_files : list of Path
        Paths to the wavelet-denoised ``.npy`` signal files.
    bpm_targets : np.ndarray
        Array of ground truth BPM targets matching signal file order.
    """

    def __init__(self, signal_files: List[Path], bpm_targets: np.ndarray) -> None:
        self.signal_files = signal_files
        self.bpm_targets = bpm_targets.astype(np.float32)

        if len(self.signal_files) != len(self.bpm_targets):
            raise ValueError(
                f"Signal mismatch: {len(self.signal_files)} signals vs "
                f"{len(self.bpm_targets)} ground truth targets."
            )

    def __len__(self) -> int:
        return len(self.signal_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return a (signal, bpm_target) tensor pair.

        Returns
        -------
        signal : torch.Tensor
            Shape ``(1, 224)`` - float32 wavelet signal.
        target : torch.Tensor
            Shape ``(1,)`` - float32 BPM target.
        """
        signal_arr = np.load(str(self.signal_files[idx])).astype(np.float32)
        signal_tensor = torch.from_numpy(signal_arr).unsqueeze(0)  # (1, 224)
        target_tensor = torch.tensor([self.bpm_targets[idx]], dtype=torch.float32)
        return signal_tensor, target_tensor


# ---------------------------------------------------------------------------
# Dataset Validation
# ---------------------------------------------------------------------------

def validate_dataset(
    signal_dir: Path,
    gt_path: Path,
) -> Tuple[List[Path], np.ndarray]:
    """Perform comprehensive validation of dataset files and labels before training.

    Checks:
      - Dataset directory exists and is populated
      - Ground truth file exists and contains valid format
      - Equal number of samples between signals and labels
      - No missing files
      - No NaN or Inf in signals or targets

    Returns
    -------
    signal_files : list of Path
        Validated signal file paths.
    bpm_targets : np.ndarray
        Validated BPM targets.

    Raises
    ------
    FileNotFoundError
        If dataset directory or ground truth file is missing.
    ValueError
        If validation checks fail.
    """
    if not signal_dir.exists():
        raise FileNotFoundError(f"Dataset not found: {signal_dir}")

    signal_files = sorted(signal_dir.glob("*_wavelet_signal_*.npy"))
    if not signal_files:
        raise FileNotFoundError(f"Dataset not found: No wavelet signals in {signal_dir}")

    if not gt_path.exists():
        raise FileNotFoundError(f"Ground truth missing: {gt_path}")

    # Parse UBFC ground truth
    bpm_targets, fmt_detected = parse_ubfc_ground_truth(
        gt_path, num_windows=len(signal_files), window_len=224
    )

    num_signals = len(signal_files)
    num_labels = len(bpm_targets)
    matched = min(num_signals, num_labels)
    missing = abs(num_signals - num_labels)

    nan_count = 0
    inf_count = 0

    for s_path in signal_files:
        try:
            arr = np.load(str(s_path))
            if np.isnan(arr).any():
                nan_count += 1
            if np.isinf(arr).any():
                inf_count += 1
        except Exception:
            missing += 1

    if np.isnan(bpm_targets).any():
        nan_count += 1
    if np.isinf(bpm_targets).any():
        inf_count += 1

    print("========== DATASET VALIDATION ==========")
    print(f"Wavelet Signals     : {num_signals}")
    print(f"Ground Truth Labels : {num_labels}")
    print(f"Matched Samples     : {matched}")
    print(f"Missing Files       : {missing}")
    print(f"NaN                 : {nan_count}")
    print(f"Inf                 : {inf_count}")
    print("========================================\n")

    if missing > 0:
        raise ValueError(f"Signal mismatch: {num_signals} signals vs {num_labels} ground truth labels")
    if nan_count > 0:
        raise ValueError("Dataset contains NaN values")
    if inf_count > 0:
        raise ValueError("Dataset contains Inf values")

    return signal_files, bpm_targets


# ---------------------------------------------------------------------------
# Training Pipeline
# ---------------------------------------------------------------------------

def train(
    epochs: int = 50,
    batch_size: int = 2,
    lr: float = 1e-3,
    train_split: float = 0.8,
    early_stop_patience: int = 10,
    device: str = "cpu",
) -> Dict:
    """Train the end-to-end RPPGModel.

    Parameters
    ----------
    epochs : int
        Maximum training epochs.
    batch_size : int
        Batch size.
    lr : float
        Initial learning rate.
    train_split : float
        Training set fraction (remainder is validation).
    early_stop_patience : int
        Patience for early stopping.
    device : str
        Target device ('cpu' or 'cuda').

    Returns
    -------
    dict
        Training summary.
    """
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Dataset validation
    signal_files, bpm_targets = validate_dataset(WAVELET_DIR, GT_PATH)

    dataset = RPPGDataset(signal_files, bpm_targets)

    # 2. Train / Val Split
    n_train = max(1, int(len(dataset) * train_split))
    n_val = len(dataset) - n_train

    torch.manual_seed(42)
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [n_train, n_val]
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 3. Model creation & dimension verification
    model = RPPGModel().to(device)
    total_params = model.count_total_parameters()
    trainable_params = model.count_parameters()

    # Dimension verification
    print("Verifying model dimensions...")
    model.verify_dimensions(batch_size=batch_size)

    print("\n========== MODEL SUMMARY ==========")
    print(f"Total Parameters     : {total_params:,}")
    print(f"Trainable Parameters : {trainable_params:,}")
    print(f"Input Shape          : (batch, 1, 224)")
    print(f"CNN Output           : (batch, 128, 56)")
    print(f"BiLSTM Output        : (batch, 56, 256)")
    print(f"Attention Output     : (batch, 256)")
    print(f"Regression Output    : (batch, 1)")
    print(f"Device               : {device}")
    print("===================================\n")

    # 4. Loss, Optimizer, Scheduler (compatible with all PyTorch versions)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # ReduceLROnPlateau initialized without deprecated 'verbose' keyword
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
    )

    # 5. Training loop
    best_val_loss = float("inf")
    epochs_no_improve = 0
    train_losses: List[float] = []
    val_losses: List[float] = []
    lr_history: List[float] = []

    print(f"Training started (Epochs={epochs}, BatchSize={batch_size}, LR={lr})\n")
    print(f"{'Epoch':>6s}  {'Train Loss':>12s}  {'Val Loss':>12s}  {'LR':>12s}  {'Best Val Loss':>14s}")
    print("-" * 65)

    for epoch in range(1, epochs + 1):
        # ---- Training phase ----
        model.train()
        train_loss_accum = 0.0
        train_batches = 0

        for signals, targets in train_loader:
            signals = signals.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            predictions = model(signals)
            loss = criterion(predictions, targets)

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"[WARNING] Non-finite loss at epoch {epoch}")
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_loss_accum += loss.item()
            train_batches += 1

        avg_train_loss = train_loss_accum / max(train_batches, 1)
        train_losses.append(avg_train_loss)

        # ---- Validation phase ----
        model.eval()
        val_loss_accum = 0.0
        val_batches = 0

        with torch.no_grad():
            for signals, targets in val_loader:
                signals = signals.to(device)
                targets = targets.to(device)

                predictions = model(signals)
                loss = criterion(predictions, targets)
                val_loss_accum += loss.item()
                val_batches += 1

        avg_val_loss = val_loss_accum / max(val_batches, 1)
        val_losses.append(avg_val_loss)

        current_lr = optimizer.param_groups[0]["lr"]
        lr_history.append(current_lr)

        # Step scheduler on validation loss
        scheduler.step(avg_val_loss)

        # ---- Checkpoint: latest ----
        latest_ckpt = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "best_val_loss": min(best_val_loss, avg_val_loss),
            "train_losses": train_losses,
            "val_losses": val_losses,
            "lr_history": lr_history,
        }
        torch.save(latest_ckpt, str(CHECKPOINT_DIR / "latest_model.pth"))

        # ---- Checkpoint: best ----
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            torch.save(latest_ckpt, str(CHECKPOINT_DIR / "best_model.pth"))
        else:
            epochs_no_improve += 1

        print(
            f"{epoch:6d}  {avg_train_loss:12.6f}  {avg_val_loss:12.6f}  "
            f"{current_lr:12.8f}  {best_val_loss:14.6f}"
        )

        # Early stopping
        if epochs_no_improve >= early_stop_patience:
            print(f"\n[EARLY STOPPING] Validation loss stopped improving for {early_stop_patience} epochs.")
            break

    print("-" * 65)

    summary = {
        "total_epochs": len(train_losses),
        "best_val_loss": best_val_loss,
        "final_train_loss": train_losses[-1] if train_losses else None,
        "final_val_loss": val_losses[-1] if val_losses else None,
        "train_samples": n_train,
        "val_samples": n_val,
        "best_checkpoint": str(CHECKPOINT_DIR / "best_model.pth"),
        "latest_checkpoint": str(CHECKPOINT_DIR / "latest_model.pth"),
        "train_losses": train_losses,
        "val_losses": val_losses,
        "lr_history": lr_history,
    }

    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("\n========== STAGE 13: TRAINING PIPELINE ==========\n")

    try:
        summary = train(
            epochs=50,
            batch_size=2,
            lr=1e-3,
            train_split=0.8,
            early_stop_patience=10,
            device="cpu",
        )

        print("\n========== TRAINING COMPLETE ==========")
        print(f"Total Epochs       : {summary['total_epochs']}")
        print(f"Train Samples      : {summary['train_samples']}")
        print(f"Val Samples        : {summary['val_samples']}")
        print(f"Final Train Loss   : {summary['final_train_loss']:.6f}")
        print(f"Final Val Loss     : {summary['final_val_loss']:.6f}")
        print(f"Best Val Loss      : {summary['best_val_loss']:.6f}")
        print(f"Best Checkpoint    : {summary['best_checkpoint']}")
        print(f"Latest Checkpoint  : {summary['latest_checkpoint']}")
        print("=======================================\n")

    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
    except ValueError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
    except RuntimeError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Unexpected training error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
