"""
signal_extraction.py
--------------------
Signal Extraction module for the rPPG Phase II pipeline.

Extracts a 1D raw rPPG signal from each Spatio-Temporal Map (STMap) produced by
the preceding preprocessing stages.

SIGNAL EXTRACTION PROCEDURE
============================
For each STMap of shape (25, 224, 3) with channels [Y, U, V]:

  1. Channel Fusion
     Combine the three YUV channels into a single physiological intensity value
     for every ROI and every frame using a weighted linear combination:
         C(i, t) = α·Y(i,t) + β·U(i,t) + γ·V(i,t)
     Default weights: α = β = γ = 1/3 (equal contribution).

  2. ROI Aggregation
     Average across all 25 ROIs at each time step to produce one scalar per frame:
         r(t) = (1/25) Σ_{i=1..25} C(i, t)
     Result shape: (224,)

  3. Signal Normalization
     Normalize the raw 1D signal. Two methods are provided:
       • Z-score:  (x − μ) / σ
       • Min-Max:  (x − min) / (max − min)
     Default: Z-score.

  4. Output
     Each extracted signal is saved as a (224,) NumPy array (.npy) alongside
     a diagnostic Matplotlib plot.

Provides
--------
fuse_channels          : function – weighted combination of YUV channels.
aggregate_rois         : function – spatial averaging across 25 ROIs.
normalize_signal       : function – z-score or min-max normalization.
validate_signal        : function – NaN/Inf/variance checks.
extract_signal         : function – full single-STMap pipeline.
process_all_stmaps     : function – batch processing with logging.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless rendering
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EXPECTED_NUM_ROIS  = 25
EXPECTED_FRAMES    = 224
EXPECTED_CHANNELS  = 3
EXPECTED_INPUT_SHAPE = (EXPECTED_NUM_ROIS, EXPECTED_FRAMES, EXPECTED_CHANNELS)

# Default equal weights for YUV channel fusion
DEFAULT_WEIGHTS = (1.0 / 3, 1.0 / 3, 1.0 / 3)


# ---------------------------------------------------------------------------
# Step 2 – Channel Fusion
# ---------------------------------------------------------------------------

def fuse_channels(
    stmap: np.ndarray,
    weights: tuple[float, float, float] = DEFAULT_WEIGHTS,
) -> np.ndarray:
    """
    Combine the three YUV channels into a single physiological intensity value
    for every ROI and every frame using a weighted linear combination.

    Formula:
        C(i, t) = α·Y(i,t) + β·U(i,t) + γ·V(i,t)

    Parameters
    ----------
    stmap : np.ndarray
        STMap array of shape (25, 224, 3) with channels [Y, U, V].
    weights : tuple[float, float, float]
        Channel weights (α, β, γ). Default: equal weights (1/3, 1/3, 1/3).

    Returns
    -------
    np.ndarray
        Fused intensity array of shape (25, 224).
    """
    alpha, beta, gamma = weights
    # stmap[:, :, 0] = Y, stmap[:, :, 1] = U, stmap[:, :, 2] = V
    fused = alpha * stmap[:, :, 0] + beta * stmap[:, :, 1] + gamma * stmap[:, :, 2]
    return fused


# ---------------------------------------------------------------------------
# Step 3 – ROI Aggregation
# ---------------------------------------------------------------------------

def aggregate_rois(fused: np.ndarray) -> np.ndarray:
    """
    Compute one signal value per frame by averaging across all 25 ROIs.

    Formula:
        r(t) = (1/25) Σ_{i=1..25} C(i, t)

    Parameters
    ----------
    fused : np.ndarray
        Fused intensity array of shape (25, 224).

    Returns
    -------
    np.ndarray
        Aggregated 1D signal of shape (224,).
    """
    # Average across the ROI axis (axis=0)
    signal = np.mean(fused, axis=0)
    return signal


# ---------------------------------------------------------------------------
# Step 4 – Signal Normalization
# ---------------------------------------------------------------------------

def normalize_signal(
    signal: np.ndarray,
    method: str = "zscore",
) -> np.ndarray:
    """
    Normalize the extracted 1D signal.

    Parameters
    ----------
    signal : np.ndarray
        Raw 1D signal of shape (224,).
    method : str
        Normalization method. Options:
          - "zscore"  : (x − μ) / σ
          - "minmax"  : (x − min) / (max − min)

    Returns
    -------
    np.ndarray
        Normalized 1D signal of shape (224,).

    Raises
    ------
    ValueError
        If the signal has zero variance (for z-score) or zero range (for min-max),
        or if an unknown method is specified.
    """
    method = method.lower().strip()

    if method == "zscore":
        mu = np.mean(signal)
        sigma = np.std(signal)
        if sigma == 0:
            raise ValueError(
                "Cannot apply z-score normalization: signal has zero variance "
                f"(all values = {mu:.6f})."
            )
        return (signal - mu) / sigma

    elif method == "minmax":
        s_min = np.min(signal)
        s_max = np.max(signal)
        if s_max == s_min:
            raise ValueError(
                "Cannot apply min-max normalization: signal has zero range "
                f"(all values = {s_min:.6f})."
            )
        return (signal - s_min) / (s_max - s_min)

    else:
        raise ValueError(
            f"Unknown normalization method '{method}'. "
            "Supported: 'zscore', 'minmax'."
        )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_input_shape(stmap: np.ndarray) -> None:
    """
    Validate that the STMap has the expected shape (25, 224, 3).

    Parameters
    ----------
    stmap : np.ndarray
        The loaded STMap array.

    Raises
    ------
    ValueError
        If the shape does not match the expected dimensions.
    """
    if stmap.shape != EXPECTED_INPUT_SHAPE:
        raise ValueError(
            f"Invalid STMap shape: expected {EXPECTED_INPUT_SHAPE}, "
            f"got {stmap.shape}."
        )


def validate_signal(signal: np.ndarray, label: str = "signal") -> dict:
    """
    Validate the extracted 1D signal for correctness.

    Checks performed:
      - Shape is (224,)
      - No NaN values
      - No Inf values
      - Non-zero variance

    Parameters
    ----------
    signal : np.ndarray
        The extracted 1D signal.
    label : str
        Descriptive label for logging.

    Returns
    -------
    dict
        Validation results with keys:
          "valid"      : bool
          "shape"      : tuple
          "has_nan"    : bool
          "has_inf"    : bool
          "variance"   : float
          "min"        : float
          "max"        : float
          "mean"       : float
          "std"        : float
          "issues"     : list[str]
    """
    issues: list[str] = []

    expected_shape = (EXPECTED_FRAMES,)
    if signal.shape != expected_shape:
        issues.append(f"Shape mismatch: expected {expected_shape}, got {signal.shape}")

    has_nan = bool(np.isnan(signal).any())
    if has_nan:
        issues.append(f"Signal contains {np.isnan(signal).sum()} NaN value(s)")

    has_inf = bool(np.isinf(signal).any())
    if has_inf:
        issues.append(f"Signal contains {np.isinf(signal).sum()} Inf value(s)")

    variance = float(np.var(signal)) if not (has_nan or has_inf) else float("nan")
    if not (has_nan or has_inf) and variance == 0.0:
        issues.append("Signal has zero variance (constant)")

    result = {
        "valid":    len(issues) == 0,
        "shape":    signal.shape,
        "has_nan":  has_nan,
        "has_inf":  has_inf,
        "variance": variance,
        "min":      float(np.nanmin(signal)),
        "max":      float(np.nanmax(signal)),
        "mean":     float(np.nanmean(signal)),
        "std":      float(np.nanstd(signal)),
        "issues":   issues,
    }
    return result


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_signal(
    signal: np.ndarray,
    title: str,
    save_path: Path,
) -> None:
    """
    Generate and save a plot of the extracted rPPG signal.

    Parameters
    ----------
    signal : np.ndarray
        1D signal of shape (224,).
    title : str
        Plot title.
    save_path : Path
        Output file path for the saved plot image (.png).
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 4), dpi=120)

    frames = np.arange(len(signal))
    ax.plot(frames, signal, color="#2196F3", linewidth=1.0, alpha=0.9)

    ax.set_xlabel("Frame Number", fontsize=11)
    ax.set_ylabel("Normalized Signal", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)

    # Add subtle statistics annotation
    stats_text = (
        f"min={signal.min():.4f}  max={signal.max():.4f}  "
        f"mean={signal.mean():.4f}  std={signal.std():.4f}"
    )
    ax.text(
        0.5, -0.18, stats_text,
        transform=ax.transAxes,
        fontsize=8, ha="center", va="top",
        color="gray",
    )

    fig.tight_layout()
    fig.savefig(str(save_path), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Full Single-STMap Extraction Pipeline
# ---------------------------------------------------------------------------

def extract_signal(
    stmap: np.ndarray,
    weights: tuple[float, float, float] = DEFAULT_WEIGHTS,
    normalization: str = "zscore",
    verbose: bool = True,
) -> np.ndarray:
    """
    Extract a normalized 1D rPPG signal from a single STMap.

    Full pipeline:
        STMap (25, 224, 3) → Channel Fusion → ROI Aggregation → Normalization → (224,)

    Parameters
    ----------
    stmap : np.ndarray
        STMap array of shape (25, 224, 3) with channels [Y, U, V].
    weights : tuple[float, float, float]
        Channel fusion weights (α, β, γ). Default: equal weights.
    normalization : str
        Normalization method: "zscore" or "minmax". Default: "zscore".
    verbose : bool
        If True, print step-by-step log messages.

    Returns
    -------
    np.ndarray
        Normalized 1D rPPG signal of shape (224,).

    Raises
    ------
    ValueError
        If input validation fails or normalization encounters zero variance/range.
    """
    # Step 1: Validate input shape
    validate_input_shape(stmap)
    if verbose:
        print(f"    Loaded STMap")
        print(f"    Shape = {stmap.shape}")

    # Step 2: Channel Fusion
    fused = fuse_channels(stmap, weights=weights)
    if verbose:
        print(f"    Channel fusion completed  (weights: a={weights[0]:.4f}, b={weights[1]:.4f}, g={weights[2]:.4f})")

    # Step 3: ROI Aggregation
    raw_signal = aggregate_rois(fused)
    if verbose:
        print(f"    ROI aggregation completed")

    # Step 4: Signal Normalization
    normalized_signal = normalize_signal(raw_signal, method=normalization)
    if verbose:
        print(f"    Signal normalized  (method: {normalization})")
        print(f"    Output shape = {normalized_signal.shape}")

    return normalized_signal


# ---------------------------------------------------------------------------
# Batch Processing
# ---------------------------------------------------------------------------

def process_all_stmaps(
    stmap_dir: Path,
    signal_dir: Path,
    plot_dir: Path,
    weights: tuple[float, float, float] = DEFAULT_WEIGHTS,
    normalization: str = "zscore",
) -> dict:
    """
    Process all STMap .npy files from the input directory and produce:
      - Extracted 1D signal .npy files in signal_dir
      - Signal plots in plot_dir

    Parameters
    ----------
    stmap_dir : Path
        Directory containing STMap .npy files.
    signal_dir : Path
        Output directory for extracted signal .npy files.
    plot_dir : Path
        Output directory for signal plot images.
    weights : tuple[float, float, float]
        Channel fusion weights (α, β, γ). Default: equal weights.
    normalization : str
        Normalization method: "zscore" or "minmax". Default: "zscore".

    Returns
    -------
    dict
        Summary statistics:
          "total_files"      : int
          "successful"       : int
          "failed"           : int
          "failed_files"     : list[str]
          "signal_stats"     : list[dict]  (per-signal validation results)
    """
    signal_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Discover STMap files sorted by name
    stmap_files = sorted(stmap_dir.glob("*_stmap_*.npy"))

    if not stmap_files:
        print(f"[WARNING] No STMap .npy files found in: {stmap_dir}")
        return {
            "total_files": 0,
            "successful": 0,
            "failed": 0,
            "failed_files": [],
            "signal_stats": [],
        }

    print(f"\nFound {len(stmap_files)} STMap file(s) in: {stmap_dir}")
    print(f"Channel fusion weights: a={weights[0]:.4f}, b={weights[1]:.4f}, g={weights[2]:.4f}")
    print(f"Normalization method : {normalization}")
    print(f"Output signals       : {signal_dir}")
    print(f"Output plots         : {plot_dir}\n")

    total = len(stmap_files)
    successful = 0
    failed = 0
    failed_files: list[str] = []
    signal_stats: list[dict] = []

    for stmap_path in stmap_files:
        file_stem = stmap_path.stem  # e.g., "subject1_stmap_000"
        print(f"  [{file_stem}]")

        try:
            # Step 1: Load STMap
            stmap = np.load(str(stmap_path))

            # Extract signal (steps 2-4 with logging)
            normalized_signal = extract_signal(
                stmap,
                weights=weights,
                normalization=normalization,
                verbose=True,
            )

            # Validate the extracted signal
            validation = validate_signal(normalized_signal, label=file_stem)
            signal_stats.append({"file": file_stem, **validation})

            if not validation["valid"]:
                print(f"    [WARNING] Validation issues: {validation['issues']}")
                failed += 1
                failed_files.append(stmap_path.name)
                continue

            # Step 5: Save signal
            signal_name = file_stem.replace("_stmap_", "_signal_") + ".npy"
            signal_path = signal_dir / signal_name
            np.save(str(signal_path), normalized_signal)
            print(f"    Signal saved  -> {signal_path.name}")

            # Step 6: Plot
            plot_name = file_stem.replace("_stmap_", "_signal_") + ".png"
            plot_path = plot_dir / plot_name
            plot_title = f"rPPG Signal — {file_stem.replace('_', ' ').title()}"
            plot_signal(normalized_signal, title=plot_title, save_path=plot_path)
            print(f"    Plot saved    -> {plot_path.name}")

            # Print statistics
            print(f"    Statistics:")
            print(f"      Minimum  = {validation['min']:.6f}")
            print(f"      Maximum  = {validation['max']:.6f}")
            print(f"      Mean     = {validation['mean']:.6f}")
            print(f"      Std Dev  = {validation['std']:.6f}")

            successful += 1

        except FileNotFoundError:
            print(f"    [ERROR] File not found: {stmap_path}")
            failed += 1
            failed_files.append(stmap_path.name)

        except ValueError as e:
            print(f"    [ERROR] Validation failed: {e}")
            failed += 1
            failed_files.append(stmap_path.name)

        except Exception as e:
            print(f"    [ERROR] Unexpected error: {e}")
            failed += 1
            failed_files.append(stmap_path.name)

        print()  # Blank line between files

    summary = {
        "total_files":  total,
        "successful":   successful,
        "failed":       failed,
        "failed_files": failed_files,
        "signal_stats": signal_stats,
    }
    return summary
