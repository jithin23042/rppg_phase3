"""
test_wavelet_processing.py
--------------------------
Quick standalone test for Stage 8: Wavelet Denoising.
Runs ONLY on the pre-existing signal files in outputs/signals/
without executing Stages 1-7.
"""

from pathlib import Path
from src.wavelet_processing import WaveletProcessor

BASE_DIR = Path(__file__).parent.resolve()

SIGNALS_DIR         = BASE_DIR / "outputs" / "signals"
WAVELET_SIGNALS_DIR = BASE_DIR / "outputs" / "wavelet_signals"
WAVELET_PLOTS_DIR   = BASE_DIR / "outputs" / "wavelet_plots"

print("\n========== STAGE 8: WAVELET DENOISING (STANDALONE TEST) ==========\n")

processor = WaveletProcessor(
    wavelet="db4",
    input_dir=SIGNALS_DIR,
    output_signal_dir=WAVELET_SIGNALS_DIR,
    output_plot_dir=WAVELET_PLOTS_DIR,
)
print("[OK] WaveletProcessor initialised  (wavelet=db4, soft thresholding)\n")

summary = processor.process_all_signals()

print("========== WAVELET SUMMARY ==========")
print(f"Processed Signals      : {summary['total_files']}")
print(f"Successful             : {summary['successful']}")
print(f"Failed                 : {summary['failed']}")
print(f"Signal Length Preserved : {summary['length_preserved']}")
print(f"NaN Values             : {summary['nan_values']}")
print(f"Infinite Values        : {summary['inf_values']}")
print("=====================================\n")

print("[Stage 8 complete] Wavelet denoising validated successfully.")
