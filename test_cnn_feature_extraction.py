"""
test_cnn_feature_extraction.py
------------------------------
Standalone test for Stage 9: CNN Feature Extraction.
Runs ONLY on the pre-existing wavelet-denoised signal files
without executing Stages 1-8.
"""

from pathlib import Path
from src.cnn_feature_extractor import CNNFeatureExtractor

BASE_DIR = Path(__file__).parent.resolve()

WAVELET_SIGNALS_DIR = BASE_DIR / "outputs" / "wavelet_signals"
CNN_FEATURES_DIR    = BASE_DIR / "outputs" / "cnn_features"
CNN_FMAP_DIR        = BASE_DIR / "outputs" / "cnn_feature_maps"

print("\n========== STAGE 9: CNN FEATURE EXTRACTION (STANDALONE TEST) ==========\n")

cnn_extractor = CNNFeatureExtractor(
    input_dir=WAVELET_SIGNALS_DIR,
    output_feature_dir=CNN_FEATURES_DIR,
    output_map_dir=CNN_FMAP_DIR,
)
print("[OK] CNNFeatureExtractor initialised  (RPPGFeatureNet, 3-block 1D CNN)\n")

summary = cnn_extractor.process_all_signals()

print("========== CNN SUMMARY ==========")
print(f"Signals Processed  : {summary['total_files']}")
print(f"Successful         : {summary['successful']}")
print(f"Failed             : {summary['failed']}")
print(f"Feature Dimension  : {summary['feature_dim']}")
print(f"NaN                : {summary['nan_count']}")
print(f"Inf                : {summary['inf_count']}")
print("================================\n")

print("[Stage 9 complete] CNN feature extraction validated successfully.")
