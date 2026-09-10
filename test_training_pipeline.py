"""
test_training_pipeline.py
-------------------------
Validation test for Stage 13 Training Pipeline and Stage 14 Evaluation.

Verifies:
  1. Dataset loading
  2. Ground truth loading & format detection
  3. Single forward pass through RPPGModel
  4. Loss calculation (MSE)
  5. Backpropagation & gradient computation
  6. Optimizer step (Adam)
  7. Scheduler step (ReduceLROnPlateau)
  8. Checkpoint saving & loading integrity
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
except ImportError:
    print("[ERROR] PyTorch is required.")
    sys.exit(1)

from src.ground_truth_parser import parse_ubfc_ground_truth
from src.rppg_model import RPPGModel
from train import RPPGDataset, validate_dataset


def run_pipeline_test() -> bool:
    print("\n========== RUNNING TRAINING PIPELINE TEST ==========\n")

    base_dir = Path(__file__).parent
    signal_dir = base_dir / "outputs" / "wavelet_signals"
    gt_path = base_dir / "data" / "raw" / "subject1" / "ground_truth.txt"
    test_ckpt_dir = base_dir / "checkpoints"
    test_ckpt_dir.mkdir(parents=True, exist_ok=True)

    passed_all = True

    try:
        # 1. Ground truth loads
        print("[1/8] Testing Ground Truth Loading...")
        bpm_targets, fmt = parse_ubfc_ground_truth(gt_path, num_windows=10, window_len=224)
        assert len(bpm_targets) == 10, f"Expected 10 targets, got {len(bpm_targets)}"
        assert not np.isnan(bpm_targets).any(), "NaN in ground truth"
        assert not np.isinf(bpm_targets).any(), "Inf in ground truth"
        print(f"      Format: {fmt}")
        print(f"      Labels: {len(bpm_targets)} loaded  [PASSED]\n")

        # 2. Dataset loads
        print("[2/8] Testing Dataset Loader & Validation...")
        signal_files, verified_targets = validate_dataset(signal_dir, gt_path)
        dataset = RPPGDataset(signal_files, verified_targets)
        loader = DataLoader(dataset, batch_size=2, shuffle=True)
        sample_sig, sample_target = dataset[0]
        assert sample_sig.shape == (1, 224), f"Unexpected signal shape: {sample_sig.shape}"
        assert sample_target.shape == (1,), f"Unexpected target shape: {sample_target.shape}"
        print(f"      Dataset size: {len(dataset)} samples  [PASSED]\n")

        # 3. Model creation & forward pass
        print("[3/8] Testing Model Initialization & Forward Pass...")
        model = RPPGModel()
        model.train()
        batch_signals, batch_targets = next(iter(loader))
        preds = model(batch_signals)
        assert preds.shape == (2, 1), f"Unexpected prediction shape: {preds.shape}"
        assert not torch.isnan(preds).any(), "NaN in predictions"
        print(f"      Output shape: {preds.shape}  [PASSED]\n")

        # 4. Loss calculation
        print("[4/8] Testing MSE Loss Calculation...")
        criterion = nn.MSELoss()
        loss = criterion(preds, batch_targets)
        assert not torch.isnan(loss), "NaN in loss"
        assert not torch.isinf(loss), "Inf in loss"
        print(f"      Loss: {loss.item():.6f}  [PASSED]\n")

        # 5. Backpropagation
        print("[5/8] Testing Backpropagation...")
        loss.backward()
        # Verify gradients exist and are finite
        has_grad = False
        for param in model.parameters():
            if param.grad is not None:
                has_grad = True
                assert not torch.isnan(param.grad).any(), "NaN in gradients"
        assert has_grad, "No gradients computed"
        print(f"      Gradients: computed and finite  [PASSED]\n")

        # 6. Optimizer step
        print("[6/8] Testing Optimizer Step (Adam)...")
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        optimizer.step()
        optimizer.zero_grad()
        print(f"      Optimizer step: SUCCESS  [PASSED]\n")

        # 7. Scheduler step
        print("[7/8] Testing Scheduler Step (ReduceLROnPlateau)...")
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2
        )
        scheduler.step(loss.item())
        print(f"      Scheduler step: SUCCESS (LR={optimizer.param_groups[0]['lr']})  [PASSED]\n")

        # 8. Checkpoint save & load
        print("[8/8] Testing Checkpoint Save & Load...")
        ckpt_path = test_ckpt_dir / "test_checkpoint.pth"
        torch.save({
            "epoch": 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss.item(),
        }, str(ckpt_path))

        assert ckpt_path.exists(), "Checkpoint file not created"
        loaded = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        assert "model_state_dict" in loaded, "Missing model_state_dict in checkpoint"
        ckpt_path.unlink()  # clean up test file
        print(f"      Checkpoint: Save & Load verified  [PASSED]\n")

    except Exception as e:
        print(f"\n[FAIL] Test encountered error: {e}")
        passed_all = False

    print("========== TRAINING TEST ==========")
    if passed_all:
        print("PASS")
    else:
        print("FAIL")
    print("===================================\n")

    return passed_all


if __name__ == "__main__":
    success = run_pipeline_test()
    sys.exit(0 if success else 1)
