"""
test_attention.py
-----------------
Standalone test for Stage 11: Attention Mechanism.

Runs only the attention processing on existing BiLSTM feature files
to verify correctness without re-running the full pipeline.
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.attention_module import AttentionLayer, AttentionProcessor

try:
    import torch
except ImportError:
    print("[ERROR] PyTorch is required.  pip install torch torchvision")
    sys.exit(1)


def test_attention_layer_shapes() -> None:
    """Verify AttentionLayer produces correct output shapes."""
    print("--- Test: AttentionLayer shapes ---")

    model = AttentionLayer(input_dim=256, hidden_dim=128)
    model.eval()

    x = torch.randn(1, 56, 256)
    with torch.no_grad():
        context, weights = model(x)

    assert context.shape == (1, 256), f"Expected (1,256), got {context.shape}"
    assert weights.shape == (1, 56), f"Expected (1,56), got {weights.shape}"

    # Weights should sum to 1
    weight_sum = weights.sum().item()
    assert abs(weight_sum - 1.0) < 1e-4, f"Weight sum = {weight_sum}, expected ~1.0"

    # No NaN / Inf
    assert not torch.isnan(context).any(), "Context has NaN"
    assert not torch.isinf(context).any(), "Context has Inf"
    assert not torch.isnan(weights).any(), "Weights have NaN"
    assert not torch.isinf(weights).any(), "Weights have Inf"

    print(f"  Context shape : {context.shape}  [OK]")
    print(f"  Weights shape : {weights.shape}  [OK]")
    print(f"  Weight sum    : {weight_sum:.6f}  [OK]")
    print(f"  NaN/Inf       : None  [OK]")
    print()


def test_attention_batch() -> None:
    """Verify AttentionLayer works with batch_size > 1."""
    print("--- Test: AttentionLayer batch processing ---")

    model = AttentionLayer(input_dim=256, hidden_dim=128)
    model.eval()

    batch_size = 4
    x = torch.randn(batch_size, 56, 256)
    with torch.no_grad():
        context, weights = model(x)

    assert context.shape == (batch_size, 256), f"Expected ({batch_size},256), got {context.shape}"
    assert weights.shape == (batch_size, 56), f"Expected ({batch_size},56), got {weights.shape}"

    # Each sample's weights should sum to 1
    for i in range(batch_size):
        s = weights[i].sum().item()
        assert abs(s - 1.0) < 1e-4, f"Sample {i} weight sum = {s}"

    print(f"  Batch context : {context.shape}  [OK]")
    print(f"  Batch weights : {weights.shape}  [OK]")
    print(f"  All sums ~1   : [OK]")
    print()


def test_processor_on_files() -> None:
    """Run the full AttentionProcessor on existing BiLSTM feature files."""
    print("--- Test: AttentionProcessor on files ---")

    base = Path(__file__).parent
    input_dir = base / "outputs" / "bilstm_features"
    output_feat_dir = base / "outputs" / "attention_features"
    output_vis_dir = base / "outputs" / "attention_visualizations"

    if not input_dir.exists() or not list(input_dir.glob("*.npy")):
        print(f"  [SKIP] No BiLSTM feature files in {input_dir}")
        return

    processor = AttentionProcessor(
        input_dir=input_dir,
        output_feature_dir=output_feat_dir,
        output_vis_dir=output_vis_dir,
    )

    summary = processor.process_all_features()

    print("\n========== ATTENTION SUMMARY ==========")
    print(f"Signals Processed  : {summary['total_files']}")
    print(f"Successful         : {summary['successful']}")
    print(f"Failed             : {summary['failed']}")
    print(f"Input Shape        : {summary['input_shape']}")
    print(f"Output Shape       : {summary['output_shape']}")
    print(f"Attention Sum      : {summary['attention_sum']}")
    print(f"NaN                : {summary['nan_count']}")
    print(f"Inf                : {summary['inf_count']}")
    print("======================================\n")

    assert summary["successful"] == summary["total_files"], (
        f"Failed: {summary['failed']}/{summary['total_files']}"
    )
    assert summary["nan_count"] == 0, "NaN detected"
    assert summary["inf_count"] == 0, "Inf detected"

    # Verify output files exist
    for r in summary["results"]:
        if r["success"]:
            out_name = r["file"].replace("_bilstm_", "_attention_").replace(".npy", ".npy")
            assert (output_feat_dir / out_name).exists(), f"Missing {out_name}"

    print("  All assertions passed  [OK]")


if __name__ == "__main__":
    test_attention_layer_shapes()
    test_attention_batch()
    test_processor_on_files()
    print("\n=== All attention tests passed ===")
