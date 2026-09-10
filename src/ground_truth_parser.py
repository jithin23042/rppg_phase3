"""
ground_truth_parser.py
-----------------------
Robust parser for UBFC-rPPG ground_truth.txt files.

Supports multiple UBFC format variants:
  - UBFC Format A: 3-line format (Line 1: BVP trace, Line 2: HR in BPM, Line 3: Timestamps)
  - UBFC Format B: Tabular/column format (rows with BVP, HR, Time separated by space/tab/comma)
  - UBFC Format C: Key-Value / tagged format (e.g., 'HR:', 'BVP:', 'Time:')
  - UBFC Format D: Single-line format (space/comma/tab separated HR values)
  - UBFC Format E: Multi-line single-column format (one HR value per line)
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def parse_ubfc_ground_truth(
    gt_path: Path | str,
    num_windows: int = 10,
    window_len: int = 224,
) -> Tuple[np.ndarray, str]:
    """Parse UBFC ground truth file and compute per-window mean BPM targets.

    Parameters
    ----------
    gt_path : Path or str
        Path to the ground truth file.
    num_windows : int
        Number of windowed samples (STMaps/wavelet signals), default 10.
    window_len : int
        Number of video frames per window, default 224.

    Returns
    -------
    bpm_targets : np.ndarray
        Array of shape ``(num_windows,)`` containing target BPM for each window.
    format_detected : str
        Name/description of the detected UBFC format.

    Raises
    ------
    FileNotFoundError
        If ground truth file does not exist.
    ValueError
        If the file is empty or cannot be parsed.
    """
    path = Path(gt_path)
    if not path.exists():
        raise FileNotFoundError(f"Ground truth missing: {path}")

    if path.stat().st_size == 0:
        raise ValueError(f"Ground truth file is empty (0 bytes): {path}")

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        raw_text = f.read().strip()

    if not raw_text:
        raise ValueError(f"Ground truth file contains no text: {path}")

    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    format_detected = "Unknown"
    hr_trace: Optional[np.ndarray] = None

    # -----------------------------------------------------------------------
    # Check Format C: Tagged / Key-value lines (HR:, BVP:, etc.)
    # -----------------------------------------------------------------------
    hr_line = None
    for line in lines:
        if re.match(r"^(HR|HeartRate|BPM|Pulse)\b", line, re.IGNORECASE):
            # Extract numbers after the tag
            parts = re.split(r"[:=\t, ]+", line)[1:]
            nums = [float(x) for x in parts if _is_float(x)]
            if nums:
                hr_line = nums
                format_detected = "UBFC Format C (Tagged/Key-Value format)"
                break

    if hr_line is not None:
        hr_trace = np.array(hr_line, dtype=np.float32)

    # -----------------------------------------------------------------------
    # Check Format A: Standard 3-line UBFC (BVP, HR, Time)
    # -----------------------------------------------------------------------
    if hr_trace is None and len(lines) == 3:
        parsed_lines = []
        for line in lines:
            # Handle comma, tab, or space separation
            tokens = re.split(r"[,\t\s]+", line.strip())
            nums = [float(t) for t in tokens if _is_float(t)]
            parsed_lines.append(np.array(nums, dtype=np.float32))

        if all(len(p) > 0 for p in parsed_lines):
            # Line 1 (index 1) is typically HR in UBFC
            # Let's verify which line has plausible BPM values (40 - 220)
            hr_idx = 1  # default UBFC standard
            # Verify if line 1 has realistic mean BPM:
            m1 = float(np.mean(parsed_lines[1])) if len(parsed_lines[1]) > 0 else 0.0
            m0 = float(np.mean(parsed_lines[0])) if len(parsed_lines[0]) > 0 else 0.0
            
            if 40.0 <= m1 <= 200.0:
                hr_idx = 1
            elif 40.0 <= m0 <= 200.0:
                hr_idx = 0

            hr_trace = parsed_lines[hr_idx]
            format_detected = f"UBFC Format A (3-line BVP/HR/Time format, HR on line {hr_idx + 1})"

    # -----------------------------------------------------------------------
    # Check Format B: Tabular Multi-row Multi-column (BVP, HR, Time)
    # -----------------------------------------------------------------------
    if hr_trace is None and len(lines) > 3:
        try:
            # Try parsing as a 2D matrix
            matrix_rows = []
            for line in lines:
                tokens = re.split(r"[,\t\s]+", line.strip())
                nums = [float(t) for t in tokens if _is_float(t)]
                if nums:
                    matrix_rows.append(nums)

            # Check if rows have equal number of columns > 1
            col_lens = [len(r) for r in matrix_rows]
            if len(set(col_lens)) == 1 and col_lens[0] > 1:
                matrix = np.array(matrix_rows, dtype=np.float32)  # (N_frames, N_cols)
                # Find column whose values best match HR range (40 - 200)
                best_col = 0
                best_score = -1.0
                for c in range(matrix.shape[1]):
                    col_vals = matrix[:, c]
                    in_range = np.mean((col_vals >= 40.0) & (col_vals <= 200.0))
                    if in_range > best_score:
                        best_score = in_range
                        best_col = c

                hr_trace = matrix[:, best_col]
                format_detected = f"UBFC Format B (Tabular {matrix.shape[1]}-column format, HR in column {best_col + 1})"
            elif len(set(col_lens)) == 1 and col_lens[0] == 1:
                # Format E: Single column of numbers
                hr_trace = np.array([r[0] for r in matrix_rows], dtype=np.float32)
                format_detected = "UBFC Format E (Single column per-line format)"
        except Exception:
            pass

    # -----------------------------------------------------------------------
    # Check Format D: Single line of numbers
    # -----------------------------------------------------------------------
    if hr_trace is None and len(lines) == 1:
        tokens = re.split(r"[,\t\s]+", lines[0].strip())
        nums = [float(t) for t in tokens if _is_float(t)]
        if nums:
            hr_trace = np.array(nums, dtype=np.float32)
            format_detected = "UBFC Format D (Single-line delimited format)"

    # -----------------------------------------------------------------------
    # If still None, try generic whitespace/comma extract of all numbers
    # -----------------------------------------------------------------------
    if hr_trace is None:
        tokens = re.split(r"[,\t\s\n]+", raw_text)
        nums = [float(t) for t in tokens if _is_float(t)]
        if nums:
            hr_trace = np.array(nums, dtype=np.float32)
            format_detected = "UBFC Generic Float Stream Format"

    if hr_trace is None or len(hr_trace) == 0:
        raise ValueError(f"Could not extract heart rate labels from: {path}")

    total_labels_loaded = len(hr_trace)

    # -----------------------------------------------------------------------
    # Aggregate into windowed BPM targets
    # -----------------------------------------------------------------------
    bpm_targets: list[float] = []

    if total_labels_loaded >= num_windows * window_len:
        # Per-frame HR trace matching full video length (e.g. 2362 frames)
        for i in range(num_windows):
            start_f = i * window_len
            end_f = start_f + window_len
            win_hr = float(np.mean(hr_trace[start_f:end_f]))
            bpm_targets.append(win_hr)
    elif total_labels_loaded == num_windows:
        # Pre-windowed BPM targets (exactly one per window)
        bpm_targets = [float(v) for v in hr_trace]
    else:
        # Resample or segment into num_windows chunks
        chunk_size = len(hr_trace) / num_windows
        for i in range(num_windows):
            start_idx = int(round(i * chunk_size))
            end_idx = int(round((i + 1) * chunk_size))
            end_idx = max(end_idx, start_idx + 1)
            win_hr = float(np.mean(hr_trace[start_idx:end_idx]))
            bpm_targets.append(win_hr)

    bpm_array = np.array(bpm_targets, dtype=np.float32)

    # Check for NaN / Inf
    if np.isnan(bpm_array).any() or np.isinf(bpm_array).any():
        raise ValueError(f"Extracted BPM targets contain NaN or Inf values from {path}")

    print("Ground Truth Format Detected:")
    print(f"  {format_detected}")
    print(f"Number of labels loaded:")
    print(f"  {total_labels_loaded} raw values -> {len(bpm_array)} windowed targets")
    print(f"  BPM Range: [{bpm_array.min():.2f}, {bpm_array.max():.2f}] BPM, Mean: {bpm_array.mean():.2f} BPM\n")

    return bpm_array, format_detected


def _is_float(val: str) -> bool:
    """Helper to check if string can be converted to float."""
    try:
        float(val)
        return True
    except ValueError:
        return False
