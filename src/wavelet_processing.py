"""
wavelet_processing.py
---------------------
Wavelet Denoising module for the rPPG Phase II pipeline (Stage 8).

Denoises each 1D rPPG signal produced by signal_extraction.py (Stage 7)
using a Discrete Wavelet Transform (DWT) with soft thresholding.

WAVELET DENOISING PROCEDURE
=============================
For each 1D signal of shape (N,):

  1. Decompose using the Discrete Wavelet Transform (db4 wavelet).

  2. Estimate noise standard deviation from the finest-level detail
     coefficients using the Median Absolute Deviation (MAD) estimator:
         σ = MAD(d₁) / 0.6745

  3. Compute the universal (VisuShrink) threshold:
         λ = σ × √(2 × ln(N))

  4. Apply **soft** thresholding to all detail coefficient levels.
     The approximation coefficients are left untouched.

  5. Reconstruct the signal via the inverse DWT.

  6. Trim the reconstructed signal to the original length (DWT
     may pad the signal internally).

Provides
--------
WaveletResult    : dataclass – per-signal denoising result container.
WaveletProcessor : class     – batch wavelet denoising with logging.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import pywt
except ImportError:
    pywt = None  # Handled at runtime with a clear error message

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless rendering
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class WaveletResult:
    """Container for a single wavelet denoising result.

    Attributes
    ----------
    source_file : str
        Name of the input .npy file.
    success : bool
        Whether denoising completed without error.
    original_length : int
        Length of the input signal.
    denoised_length : int
        Length of the output signal (should equal original_length).
    has_nan : bool
        True if the denoised signal contains NaN values.
    has_inf : bool
        True if the denoised signal contains infinite values.
    noise_sigma : float
        Estimated noise standard deviation.
    threshold : float
        Universal threshold applied to detail coefficients.
    failure_reason : str
        Description of any failure (empty string on success).
    """

    source_file: str = ""
    success: bool = False
    original_length: int = 0
    denoised_length: int = 0
    has_nan: bool = False
    has_inf: bool = False
    noise_sigma: float = 0.0
    threshold: float = 0.0
    failure_reason: str = ""


# ---------------------------------------------------------------------------
# WaveletProcessor
# ---------------------------------------------------------------------------

class WaveletProcessor:
    """Wavelet-based denoiser for 1D rPPG signals.

    Parameters
    ----------
    wavelet : str
        Wavelet family to use (default: ``'db4'``).
    mode : str
        Signal extension mode for DWT boundaries (default: ``'symmetric'``).
    level : int or None
        Decomposition level. ``None`` = maximum level determined by
        ``pywt.dwt_max_level``.
    input_dir : Path
        Directory containing the input ``.npy`` signal files.
    output_signal_dir : Path
        Directory to save denoised ``.npy`` signal files.
    output_plot_dir : Path
        Directory to save comparison plots.
    """

    def __init__(
        self,
        wavelet: str = "db4",
        mode: str = "symmetric",
        level: Optional[int] = None,
        input_dir: Path = Path("outputs/signals"),
        output_signal_dir: Path = Path("outputs/wavelet_signals"),
        output_plot_dir: Path = Path("outputs/wavelet_plots"),
    ) -> None:
        # Ensure PyWavelets is available
        if pywt is None:
            raise ImportError(
                "PyWavelets (pywt) is required for wavelet denoising. "
                "Install it with:  pip install PyWavelets"
            )

        self.wavelet = wavelet
        self.mode = mode
        self.level = level
        self.input_dir = Path(input_dir)
        self.output_signal_dir = Path(output_signal_dir)
        self.output_plot_dir = Path(output_plot_dir)

        logger.info(
            "WaveletProcessor initialised  wavelet=%s  mode=%s  level=%s",
            self.wavelet,
            self.mode,
            self.level if self.level is not None else "auto",
        )

    # ------------------------------------------------------------------
    # Core denoising
    # ------------------------------------------------------------------

    def denoise_signal(self, signal: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Denoise a single 1D signal using DWT soft thresholding.

        Parameters
        ----------
        signal : np.ndarray
            1D input signal of shape ``(N,)``.

        Returns
        -------
        denoised : np.ndarray
            Denoised signal trimmed to the original length.
        noise_sigma : float
            Estimated noise σ from finest detail coefficients.
        threshold : float
            Universal threshold λ applied to detail coefficients.
        """
        n = len(signal)

        # Determine decomposition level
        dec_level = self.level
        if dec_level is None:
            dec_level = pywt.dwt_max_level(n, pywt.Wavelet(self.wavelet).dec_len)
        dec_level = max(dec_level, 1)  # At least one level

        # 1. Discrete Wavelet Transform
        coeffs = pywt.wavedec(signal, self.wavelet, mode=self.mode, level=dec_level)

        # 2. Estimate noise σ using MAD of the finest detail coefficients
        detail_finest = coeffs[-1]
        noise_sigma = float(np.median(np.abs(detail_finest)) / 0.6745)

        # 3. Universal (VisuShrink) threshold
        threshold = noise_sigma * np.sqrt(2.0 * np.log(n))

        # 4. Soft thresholding on detail coefficients ONLY
        #    coeffs[0] = approximation (untouched)
        #    coeffs[1:] = detail levels (thresholded)
        thresholded_coeffs = [coeffs[0]]  # Keep approximation as-is
        for detail in coeffs[1:]:
            thresholded_coeffs.append(pywt.threshold(detail, value=threshold, mode="soft"))

        # 5. Inverse DWT
        reconstructed = pywt.waverec(thresholded_coeffs, self.wavelet, mode=self.mode)

        # 6. Trim to original length (DWT padding may add extra samples)
        denoised = reconstructed[:n]

        return denoised, noise_sigma, threshold

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def validate_result(
        original: np.ndarray,
        denoised: np.ndarray,
        source_file: str,
        noise_sigma: float,
        threshold: float,
    ) -> WaveletResult:
        """Validate the denoised signal and return a ``WaveletResult``.

        Checks
        ------
        ✓ Output length equals input length
        ✓ No NaN values
        ✓ No infinite values
        """
        has_nan = bool(np.isnan(denoised).any())
        has_inf = bool(np.isinf(denoised).any())

        issues: list[str] = []
        if denoised.shape[0] != original.shape[0]:
            issues.append(
                f"Length mismatch: input={original.shape[0]}, output={denoised.shape[0]}"
            )
        if has_nan:
            issues.append(f"Denoised signal contains {np.isnan(denoised).sum()} NaN value(s)")
        if has_inf:
            issues.append(f"Denoised signal contains {np.isinf(denoised).sum()} Inf value(s)")

        success = len(issues) == 0

        return WaveletResult(
            source_file=source_file,
            success=success,
            original_length=int(original.shape[0]),
            denoised_length=int(denoised.shape[0]),
            has_nan=has_nan,
            has_inf=has_inf,
            noise_sigma=noise_sigma,
            threshold=threshold,
            failure_reason="; ".join(issues) if issues else "",
        )

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    @staticmethod
    def plot_comparison(
        original: np.ndarray,
        denoised: np.ndarray,
        title: str,
        save_path: Path,
    ) -> None:
        """Generate a two-subplot comparison plot (original vs denoised).

        Parameters
        ----------
        original : np.ndarray
            Original 1D signal.
        denoised : np.ndarray
            Denoised 1D signal.
        title : str
            Base title for the figure.
        save_path : Path
            Output file path for the saved PNG image.
        """
        save_path.parent.mkdir(parents=True, exist_ok=True)

        frames = np.arange(len(original))

        fig, axes = plt.subplots(2, 1, figsize=(12, 6), dpi=120, sharex=True)

        # --- Top subplot: Original ---
        axes[0].plot(frames, original, color="#E53935", linewidth=1.0, alpha=0.9)
        axes[0].set_ylabel("Amplitude", fontsize=11)
        axes[0].set_title(f"{title} — Original Signal", fontsize=12, fontweight="bold")
        axes[0].grid(True, linestyle="--", alpha=0.5)

        # --- Bottom subplot: Denoised ---
        axes[1].plot(frames, denoised, color="#1E88E5", linewidth=1.0, alpha=0.9)
        axes[1].set_xlabel("Frame Number", fontsize=11)
        axes[1].set_ylabel("Amplitude", fontsize=11)
        axes[1].set_title(f"{title} — Wavelet Denoised Signal", fontsize=12, fontweight="bold")
        axes[1].grid(True, linestyle="--", alpha=0.5)

        fig.tight_layout()
        fig.savefig(str(save_path), bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Batch processing
    # ------------------------------------------------------------------

    def process_all_signals(self) -> dict:
        """Process all signal ``.npy`` files from ``self.input_dir``.

        Creates output directories if they do not exist.

        Returns
        -------
        dict
            Summary statistics with keys:
              ``total_files``, ``successful``, ``failed``,
              ``length_preserved``, ``nan_values``, ``inf_values``,
              ``results`` (list[WaveletResult]).
        """
        self.output_signal_dir.mkdir(parents=True, exist_ok=True)
        self.output_plot_dir.mkdir(parents=True, exist_ok=True)

        # Discover signal files
        signal_files = sorted(self.input_dir.glob("*_signal_*.npy"))

        if not signal_files:
            print(f"[WARNING] No signal .npy files found in: {self.input_dir}")
            return {
                "total_files": 0,
                "successful": 0,
                "failed": 0,
                "length_preserved": 0,
                "nan_values": 0,
                "inf_values": 0,
                "results": [],
            }

        print(f"\nFound {len(signal_files)} signal file(s) in: {self.input_dir}")
        print(f"Wavelet          : {self.wavelet}")
        print(f"Thresholding     : soft  (detail coefficients only)")
        print(f"Output signals   : {self.output_signal_dir}")
        print(f"Output plots     : {self.output_plot_dir}\n")

        total = len(signal_files)
        successful = 0
        failed = 0
        length_preserved = 0
        nan_values = 0
        inf_values = 0
        results: list[WaveletResult] = []

        for signal_path in signal_files:
            file_stem = signal_path.stem  # e.g., "subject1_signal_000"
            print(f"  [{file_stem}]")

            try:
                # --- Load ---
                if not signal_path.exists():
                    raise FileNotFoundError(f"Input file not found: {signal_path}")

                original = np.load(str(signal_path))
                logger.info("Loaded %s  shape=%s", signal_path.name, original.shape)
                print(f"    Loaded signal  shape={original.shape}")

                # --- Denoise ---
                denoised, sigma, thresh = self.denoise_signal(original)
                print(f"    DWT decomposition + soft thresholding completed")
                print(f"    Noise sigma = {sigma:.6f}")
                print(f"    Threshold = {thresh:.6f}")

                # --- Validate ---
                result = self.validate_result(
                    original, denoised, signal_path.name, sigma, thresh
                )
                results.append(result)

                if not result.success:
                    print(f"    [WARNING] Validation failed: {result.failure_reason}")
                    logger.warning("Validation failed for %s: %s", signal_path.name, result.failure_reason)
                    failed += 1
                    continue

                # Track metrics
                if result.original_length == result.denoised_length:
                    length_preserved += 1
                if result.has_nan:
                    nan_values += 1
                if result.has_inf:
                    inf_values += 1

                # --- Save denoised signal ---
                out_name = file_stem.replace("_signal_", "_wavelet_signal_") + ".npy"
                out_path = self.output_signal_dir / out_name
                np.save(str(out_path), denoised)
                print(f"    Saved    -> {out_path.name}")

                # --- Save comparison plot ---
                plot_name = file_stem.replace("_signal_", "_wavelet_compare_") + ".png"
                plot_path = self.output_plot_dir / plot_name
                plot_title = file_stem.replace("_", " ").title()
                self.plot_comparison(original, denoised, plot_title, plot_path)
                print(f"    Plot     -> {plot_path.name}")

                successful += 1

            except FileNotFoundError as e:
                print(f"    [ERROR] {e}")
                logger.error("File not found: %s", e)
                results.append(WaveletResult(
                    source_file=signal_path.name,
                    failure_reason=str(e),
                ))
                failed += 1

            except Exception as e:
                print(f"    [ERROR] Unexpected error: {e}")
                logger.exception("Unexpected error processing %s", signal_path.name)
                results.append(WaveletResult(
                    source_file=signal_path.name,
                    failure_reason=str(e),
                ))
                failed += 1

            print()  # Blank line between files

        # --- Summary ---
        summary = {
            "total_files": total,
            "successful": successful,
            "failed": failed,
            "length_preserved": length_preserved,
            "nan_values": nan_values,
            "inf_values": inf_values,
            "results": results,
        }
        return summary
