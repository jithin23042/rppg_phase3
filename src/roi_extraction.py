"""
roi_extraction.py
-----------------
Spatial ROI grid extraction and mean colour computation for the rPPG Phase II pipeline.

METHODOLOGY & GRID SPECIFICATION
================================
Input: 128×128 aligned BGR facial image from Stage 4.
Grid: Fixed 5×5 spatial grid -> exactly 25 ROIs.

Because 128 is not evenly divisible by 5 (128 / 5 = 25.6), we do NOT use
floor division (128 // 5 = 25) which would discard 3 pixels on the right and bottom.
Instead, we compute exact integer boundaries using linear interpolation across [0, 128]:
  x_boundaries = [0, 25, 51, 76, 102, 128]
  y_boundaries = [0, 25, 51, 76, 102, 128]

Properties guaranteed by these boundaries:
  - Every pixel (x, y) in [0, 128) × [0, 128) belongs to exactly one ROI.
  - No pixels are omitted or discarded (Covered Area = 16384 pixels).
  - No ROIs overlap (Overlapping Area = 0 pixels).
  - Every ROI has non-zero width (~25 or 26 px) and height (~25 or 26 px).

ROI ORDERING
============
ROIs are indexed in fixed row-major order (zero-based index 0..24, 1-based ID ROI 1..ROI 25):
  ROI index = row × 5 + column
  
  Row 0: ROI 1  (0,0), ROI 2  (0,1), ROI 3  (0,2), ROI 4  (0,3), ROI 5  (0,4)
  Row 1: ROI 6  (1,0), ROI 7  (1,1), ROI 8  (1,2), ROI 9  (1,3), ROI 10 (1,4)
  Row 2: ROI 11 (2,0), ...                                      ROI 15 (2,4)
  Row 3: ROI 16 (3,0), ...                                      ROI 20 (3,4)
  Row 4: ROI 21 (4,0), ROI 22 (4,1), ROI 23 (4,2), ROI 24 (4,3), ROI 25 (4,4)

COLOUR PRESERVATION & MEAN COMPUTATION
======================================
For each ROI slice `image_array = bgr_face[y1:y2, x1:x2]`, spatial average BGR colours
are computed separately using floating-point precision:
  mean_B = float(image_array[:, :, 0].mean())
  mean_G = float(image_array[:, :, 1].mean())
  mean_R = float(image_array[:, :, 2].mean())

No colour normalization, YUV conversion, histogram equalization, or spatial/temporal
filtering is performed. The 25 ROI mean BGR tuples remain separate and form a (25, 3)
float matrix per frame, preserving original raw colour signals for subsequent STMap generation.

Provides
--------
ROIData             : dataclass – detailed spatial and colour information for one ROI.
ROIExtractionResult : dataclass – complete result for a processed frame.
ROIExtractor        : class     – extracts the 5×5 ROI grid and computes mean colours.
draw_roi_grid       : function  – helper to visualize and label the 25 ROIs on a face image.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GRID_ROWS = 5
GRID_COLS = 5
EXPECTED_SIZE = 128
EXPECTED_ROIS = GRID_ROWS * GRID_COLS  # 25


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class ROIData:
    """
    Data container for a single spatial ROI region.

    Attributes
    ----------
    roi_id      : int
        1-based human-readable label (1 to 25).
    index       : int
        0-based row-major index (0 to 24).
    row         : int
        Grid row (0 to 4).
    col         : int
        Grid column (0 to 4).
    x1          : int
        Left boundary coordinate (inclusive).
    y1          : int
        Top boundary coordinate (inclusive).
    x2          : int
        Right boundary coordinate (exclusive).
    y2          : int
        Bottom boundary coordinate (exclusive).
    image_array : np.ndarray
        The BGR pixel slice corresponding to this ROI.
    mean_B      : float
        Mean Blue channel value across this ROI (floating-point).
    mean_G      : float
        Mean Green channel value across this ROI (floating-point).
    mean_R      : float
        Mean Red channel value across this ROI (floating-point).
    """
    roi_id      : int
    index       : int
    row         : int
    col         : int
    x1          : int
    y1          : int
    x2          : int
    y2          : int
    image_array : np.ndarray
    mean_B      : float
    mean_G      : float
    mean_R      : float


@dataclasses.dataclass
class ROIExtractionResult:
    """
    Complete output from dividing a face image into ROIs.

    Attributes
    ----------
    success        : bool
        True if exactly 25 valid ROIs were generated.
    rois           : list[ROIData]
        List of exactly 25 ROIData objects in row-major order.
    mean_bgr       : np.ndarray
        Array of shape (25, 3) containing [mean_B, mean_G, mean_R] for each ROI.
    x_boundaries   : list[int]
        The 6 integer boundary coordinates along the X axis.
    y_boundaries   : list[int]
        The 6 integer boundary coordinates along the Y axis.
    failure_reason : str
        Human-readable reason for failure if success is False.
    """
    success        : bool               = False
    rois           : list[ROIData]      = dataclasses.field(default_factory=list)
    mean_bgr       : Optional[np.ndarray] = None
    x_boundaries   : list[int]          = dataclasses.field(default_factory=list)
    y_boundaries   : list[int]          = dataclasses.field(default_factory=list)
    failure_reason : str                = ""


# ---------------------------------------------------------------------------
# ROIExtractor Class
# ---------------------------------------------------------------------------

class ROIExtractor:
    """
    Extracts a fixed spatial grid (default 5×5 = 25 ROIs) from a standardized
    aligned face image and computes spatial mean BGR values per region.
    """

    def __init__(
        self,
        grid_rows: int = GRID_ROWS,
        grid_cols: int = GRID_COLS,
    ) -> None:
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols

    @staticmethod
    def _compute_boundaries(size: int, num_splits: int) -> list[int]:
        """
        Compute exactly num_splits + 1 integer boundaries across [0, size]
        using linear interpolation to avoid dropping remainders or overlapping.
        
        For size=128 and num_splits=5, yields: [0, 25, 51, 76, 102, 128]
        """
        return np.linspace(0, size, num_splits + 1).astype(int).tolist()

    def extract(self, bgr_face: np.ndarray) -> ROIExtractionResult:
        """
        Divide the input BGR facial image into the 5×5 grid and calculate
        mean BGR colours for each of the 25 ROIs.

        Parameters
        ----------
        bgr_face : np.ndarray
            Input aligned face image, expected shape (128, 128, 3) in BGR format.

        Returns
        -------
        ROIExtractionResult
        """
        if bgr_face is None or not isinstance(bgr_face, np.ndarray):
            return ROIExtractionResult(success=False, failure_reason="Input image is None or invalid")

        if bgr_face.ndim != 3 or bgr_face.shape[2] != 3:
            return ROIExtractionResult(
                success=False,
                failure_reason=f"Input image must have 3 channels, got shape {bgr_face.shape}"
            )

        h, w = bgr_face.shape[:2]
        if (h, w) != (EXPECTED_SIZE, EXPECTED_SIZE):
            return ROIExtractionResult(
                success=False,
                failure_reason=f"Expected resolution ({EXPECTED_SIZE}, {EXPECTED_SIZE}), got ({h}, {w})"
            )

        x_bounds = self._compute_boundaries(w, self.grid_cols)
        y_bounds = self._compute_boundaries(h, self.grid_rows)

        rois: list[ROIData] = []
        means_list: list[list[float]] = []

        for row in range(self.grid_rows):
            y1, y2 = y_bounds[row], y_bounds[row + 1]
            for col in range(self.grid_cols):
                x1, x2 = x_bounds[col], x_bounds[col + 1]

                roi_slice = bgr_face[y1:y2, x1:x2]
                if roi_slice.size == 0 or (y2 - y1) <= 0 or (x2 - x1) <= 0:
                    return ROIExtractionResult(
                        success=False,
                        failure_reason=f"ROI ({row}, {col}) has zero or negative dimensions: ({y2-y1}x{x2-x1})"
                    )

                # Floating-point mean for B, G, R
                mean_B = float(roi_slice[:, :, 0].mean())
                mean_G = float(roi_slice[:, :, 1].mean())
                mean_R = float(roi_slice[:, :, 2].mean())

                if not (np.isfinite(mean_B) and np.isfinite(mean_G) and np.isfinite(mean_R)):
                    return ROIExtractionResult(
                        success=False,
                        failure_reason=f"Non-finite mean values encountered at ROI ({row}, {col})"
                    )

                index = row * self.grid_cols + col
                roi_id = index + 1

                roi_data = ROIData(
                    roi_id=roi_id,
                    index=index,
                    row=row,
                    col=col,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    image_array=roi_slice,
                    mean_B=mean_B,
                    mean_G=mean_G,
                    mean_R=mean_R,
                )
                rois.append(roi_data)
                means_list.append([mean_B, mean_G, mean_R])

        if len(rois) != EXPECTED_ROIS:
            return ROIExtractionResult(
                success=False,
                failure_reason=f"Expected {EXPECTED_ROIS} ROIs, generated {len(rois)}"
            )

        mean_bgr = np.array(means_list, dtype=np.float64)
        if mean_bgr.shape != (EXPECTED_ROIS, 3):
            return ROIExtractionResult(
                success=False,
                failure_reason=f"Unexpected mean_bgr shape {mean_bgr.shape}"
            )

        return ROIExtractionResult(
            success=True,
            rois=rois,
            mean_bgr=mean_bgr,
            x_boundaries=x_bounds,
            y_boundaries=y_bounds,
        )


# ---------------------------------------------------------------------------
# Visualization Helper
# ---------------------------------------------------------------------------

def draw_roi_grid(
    bgr_face: np.ndarray,
    roi_result: ROIExtractionResult,
    scale_factor: int = 2,
) -> np.ndarray:
    """
    Draw the 5×5 ROI grid and readable region labels on an aligned face image.

    To ensure text labels ('ROI 1' through 'ROI 25') are crisp and clearly legible
    without obstructing the facial features inside each ~25×25 cell, the face image
    can be optionally upscaled (e.g. 2× = 256×256) for the visualization output.

    Parameters
    ----------
    bgr_face     : np.ndarray
        Original 128×128 aligned face image.
    roi_result   : ROIExtractionResult
        Successful ROI extraction result containing boundaries and ROI metadata.
    scale_factor : int
        Upscaling factor for visual clarity of labels (default 2 -> 256×256).

    Returns
    -------
    np.ndarray
        Annotated BGR visualization image.
    """
    if not roi_result.success or bgr_face is None:
        return bgr_face.copy() if bgr_face is not None else np.zeros((128, 128, 3), dtype="uint8")

    h, w = bgr_face.shape[:2]
    vis = cv2.resize(bgr_face, (w * scale_factor, h * scale_factor), interpolation=cv2.INTER_NEAREST)

    x_bounds = [int(x * scale_factor) for x in roi_result.x_boundaries]
    y_bounds = [int(y * scale_factor) for y in roi_result.y_boundaries]

    # Draw grid lines in high-contrast cyan/green
    line_color = (0, 255, 255)  # Cyan in BGR
    line_thick = 1

    for x in x_bounds[1:-1]:
        cv2.line(vis, (x, 0), (x, h * scale_factor), line_color, line_thick)
    for y in y_bounds[1:-1]:
        cv2.line(vis, (0, y), (w * scale_factor, y), line_color, line_thick)

    # Draw labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.32 if scale_factor == 2 else (0.42 if scale_factor == 3 else 0.25)
    font_thick = 1
    text_color = (0, 255, 0)  # Bright Green

    for roi in roi_result.rois:
        rx1 = roi.x1 * scale_factor
        ry1 = roi.y1 * scale_factor
        
        label = f"R{roi.roi_id}" if scale_factor <= 1 else f"ROI {roi.roi_id}"
        # Place label neatly in top-left of each cell with 2px padding
        cv2.putText(
            vis, label, (rx1 + 3, ry1 + int(11 * (scale_factor / 2))),
            font, font_scale, text_color, font_thick, cv2.LINE_AA
        )

    return vis
