"""
face_alignment.py
-----------------
Face alignment, cropping, and resizing for the rPPG Phase II pipeline.

ALIGNMENT METHOD
================
Method chosen: Affine rotation around the eye midpoint, followed by a
landmark-driven crop.

Step-by-step:
  1. Compute the angle of the eye-line:
         angle = atan2(right_eye_y - left_eye_y, right_eye_x - left_eye_x)
  2. Build a 2×3 affine rotation matrix centred on the eye midpoint,
     rotating by exactly -angle (i.e., passing +angle to cv2.getRotationMatrix2D
     which treats positive as counter-clockwise, effectively zeroing the tilt).
  3. Apply warpAffine to the full frame with BORDER_REFLECT_101 so no black
     borders are introduced.
  4. Transform the key face-outline landmarks (forehead top lmk 10, chin lmk 152,
     left cheek lmk 234, right cheek lmk 454) into the rotated frame using the
     same affine matrix.
  5. Compute crop extents:
       - height : chin_y_rotated - forehead_y_rotated, padded by PAD_FRAC on top
                  and bottom.
       - width  : max(face_width, face_height) with symmetric padding.
       - crop_x : horizontally centred on the eye-midpoint x in rotated frame.
       - crop_y : positioned so the padded forehead is at the top of the crop.
  6. Use copyMakeBorder(REFLECT_101) before indexing so the crop never reads
     outside the frame.
  7. Resize the crop to 128×128 with INTER_AREA.

COORDINATE CONVENTIONS
=======================
All intermediate computations use float coordinates.  Only the final crop
indices are rounded to integers.

MediaPipe subject-perspective naming:
  left_eye  = subject's anatomical left  = image RIGHT side
  right_eye = subject's anatomical right = image LEFT  side

LANDMARK INDICES USED FOR ALIGNMENT
====================================
  468 – left  iris centre  (eye-line reference)
  473 – right iris centre  (eye-line reference)
  10  – forehead top       (crop top boundary)
  152 – chin bottom        (crop bottom boundary)
  234 – left  cheekbone    (crop width reference)
  454 – right cheekbone    (crop width reference)

PADDING
=======
PAD_FRAC = 0.15  (15 % of the face extent added above/below and left/right)

OUTPUT SIZE
===========
128 × 128 pixels, BGR colour, original colour information preserved.

Provides
--------
AlignedFaceResult : dataclass – plain-Python result.
FaceAligner       : class     – performs the full alignment pipeline.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.face_detector  import DetectionResult
from src.face_landmarks import LandmarkResult


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OUTPUT_SIZE = 128          # final image side length (pixels)
PAD_FRAC    = 0.15         # padding fraction around face-extent boundaries

# Landmark indices used for crop geometry (documented in module docstring)
_IDX_FOREHEAD  = 10
_IDX_CHIN      = 152
_IDX_L_CHEEK   = 234
_IDX_R_CHEEK   = 454
_IDX_LEFT_EYE  = 468
_IDX_RIGHT_EYE = 473


# ---------------------------------------------------------------------------
# AlignedFaceResult  –  plain-Python result object
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class AlignedFaceResult:
    """
    Result returned by FaceAligner.align().

    Attributes
    ----------
    success          : bool
        True if alignment and cropping completed successfully.
    aligned_face     : np.ndarray | None
        The 128×128 BGR aligned face image.  None on failure.
    left_eye_in_crop  : tuple[float, float] | None
        Left eye position in the 128×128 output (x, y).
    right_eye_in_crop : tuple[float, float] | None
        Right eye position in the 128×128 output (x, y).
    pre_angle_deg    : float
        Eye-line angle in degrees before alignment.
    post_angle_deg   : float
        Eye-line angle in degrees after alignment (should be ~0).
    crop_side_px     : int
        Side length of the intermediate square crop (before 128×128 resize).
    failure_reason   : str
        Human-readable reason for failure when success=False.
    """
    success           : bool                        = False
    aligned_face      : Optional[np.ndarray]        = None
    left_eye_in_crop  : Optional[tuple[float,float]] = None
    right_eye_in_crop : Optional[tuple[float,float]] = None
    pre_angle_deg     : float                       = 0.0
    post_angle_deg    : float                       = 0.0
    crop_side_px      : int                         = 0
    failure_reason    : str                         = ""


# ---------------------------------------------------------------------------
# FaceAligner
# ---------------------------------------------------------------------------

class FaceAligner:
    """
    Aligns a face region into a consistent 128×128 image using eye-based
    affine rotation and landmark-driven cropping.

    This class is stateless (no model to load) and does not need to be
    used as a context manager.  Instantiate once and call align() per frame.

    Parameters
    ----------
    output_size : int
        Side length of the final square output image (default 128).
    pad_frac    : float
        Fractional padding to add around the face-extent boundaries (default
        0.15 = 15 %).  Increase to include more surrounding context.
    """

    def __init__(
        self,
        output_size: int   = OUTPUT_SIZE,
        pad_frac   : float = PAD_FRAC,
    ) -> None:
        self.output_size = output_size
        self.pad_frac    = pad_frac

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_affine(M: np.ndarray, x: float, y: float) -> tuple[float, float]:
        """Apply a 2×3 affine matrix to a single (x, y) point."""
        v = np.array([x, y, 1.0], dtype=np.float64)
        t = M @ v
        return float(t[0]), float(t[1])

    # ------------------------------------------------------------------
    # Core alignment
    # ------------------------------------------------------------------

    def align(
        self,
        bgr_frame      : np.ndarray,
        landmark_result: LandmarkResult,
    ) -> AlignedFaceResult:
        """
        Align the primary face in *bgr_frame* into a 128×128 image.

        Parameters
        ----------
        bgr_frame       : np.ndarray
            Full video frame in BGR channel order.
        landmark_result : LandmarkResult
            The corresponding Stage-3 landmark result for this frame.
            Must have detected=True; returns a failed AlignedFaceResult
            if detected=False.

        Returns
        -------
        AlignedFaceResult
        """
        # ── Guard: landmarks must have been detected ───────────────────────
        if not landmark_result.detected:
            return AlignedFaceResult(
                success=False,
                failure_reason="LandmarkResult.detected is False",
            )

        lms = landmark_result.landmarks_norm   # list of (x_norm, y_norm, z_norm)
        if lms is None or len(lms) <= max(_IDX_FOREHEAD, _IDX_CHIN,
                                           _IDX_L_CHEEK, _IDX_R_CHEEK,
                                           _IDX_LEFT_EYE, _IDX_RIGHT_EYE):
            return AlignedFaceResult(
                success=False,
                failure_reason="Insufficient landmarks returned by detector",
            )

        frame_h, frame_w = bgr_frame.shape[:2]

        # ── 1. Eye centres in original-frame pixel coordinates ─────────────
        lx = lms[_IDX_LEFT_EYE ][0] * frame_w
        ly = lms[_IDX_LEFT_EYE ][1] * frame_h
        rx = lms[_IDX_RIGHT_EYE][0] * frame_w
        ry = lms[_IDX_RIGHT_EYE][1] * frame_h

        # ── 2. Eye-line angle ──────────────────────────────────────────────
        pre_angle_deg = math.degrees(math.atan2(ry - ly, rx - lx))

        # Eye midpoint (rotation centre)
        cx = (lx + rx) / 2.0
        cy = (ly + ry) / 2.0

        # ── 3. Rotation matrix around eye midpoint ─────────────────────────
        # cv2.getRotationMatrix2D(centre, angle, scale):
        #   positive angle → counter-clockwise rotation in image space
        #   passing +pre_angle_deg zeroes the tilt by rotating back
        M = cv2.getRotationMatrix2D(
            (cx, cy),
            pre_angle_deg,   # rotate by +angle to flatten the eye line
            1.0,
        )

        # ── 4. Rotate the full frame ───────────────────────────────────────
        rotated = cv2.warpAffine(
            bgr_frame, M, (frame_w, frame_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

        # ── 5. Transform key landmarks into rotated-frame coordinates ──────
        def tf(norm_x: float, norm_y: float) -> tuple[float, float]:
            return self._apply_affine(M, norm_x * frame_w, norm_y * frame_h)

        fh_x,  fh_y  = tf(*lms[_IDX_FOREHEAD ][:2])   # forehead top
        ch_x,  ch_y  = tf(*lms[_IDX_CHIN      ][:2])   # chin bottom
        lc_x,  lc_y  = tf(*lms[_IDX_L_CHEEK  ][:2])   # left  cheekbone
        rc_x,  rc_y  = tf(*lms[_IDX_R_CHEEK  ][:2])   # right cheekbone
        lx_r,  ly_r  = tf(lms[_IDX_LEFT_EYE  ][0], lms[_IDX_LEFT_EYE ][1])
        rx_r,  ry_r  = tf(lms[_IDX_RIGHT_EYE ][0], lms[_IDX_RIGHT_EYE][1])
        cx_r,  cy_r  = self._apply_affine(M, cx, cy)  # eye midpoint (rotated)

        # ── 6. Compute crop extents ────────────────────────────────────────
        face_height = abs(ch_y - fh_y)
        face_width  = abs(rc_x - lc_x)
        face_extent = max(face_height, face_width)

        # Side length: face extent + padding top + padding bottom
        crop_side = int(face_extent * (1.0 + 2.0 * self.pad_frac))
        if crop_side < 16:
            return AlignedFaceResult(
                success=False,
                failure_reason=f"Crop side too small: {crop_side}px",
            )

        # Horizontal centre: eye midpoint in rotated frame
        crop_x = int(cx_r - crop_side / 2.0)

        # Vertical top: padded forehead position
        crop_y = int(fh_y - self.pad_frac * face_extent)

        # ── 7. Extract the crop (with reflective padding to avoid black) ───
        pad = crop_side  # generous reflective border
        padded = cv2.copyMakeBorder(
            rotated, pad, pad, pad, pad,
            cv2.BORDER_REFLECT_101,
        )
        # Shift indices into the padded coordinate system
        px = crop_x + pad
        py = crop_y + pad

        # Validate indices (should always pass after padding, but guard anyway)
        if (py < 0 or px < 0
                or py + crop_side > padded.shape[0]
                or px + crop_side > padded.shape[1]):
            return AlignedFaceResult(
                success=False,
                failure_reason="Crop indices out of padded frame bounds",
            )

        crop = padded[py : py + crop_side, px : px + crop_side]

        # ── 8. Resize to output_size × output_size ─────────────────────────
        aligned = cv2.resize(
            crop, (self.output_size, self.output_size),
            interpolation=cv2.INTER_AREA,
        )

        if aligned.shape[:2] != (self.output_size, self.output_size):
            return AlignedFaceResult(
                success=False,
                failure_reason=f"Resize produced wrong shape: {aligned.shape}",
            )

        # ── 9. Map eye centres into the 128×128 output space ──────────────
        scale = self.output_size / crop_side
        left_eye_in_crop  = ((lx_r - crop_x) * scale, (ly_r - crop_y) * scale)
        right_eye_in_crop = ((rx_r - crop_x) * scale, (ry_r - crop_y) * scale)

        # Post-alignment angle (should be ~0°)
        post_angle_deg = math.degrees(
            math.atan2(
                right_eye_in_crop[1] - left_eye_in_crop[1],
                right_eye_in_crop[0] - left_eye_in_crop[0],
            )
        )

        return AlignedFaceResult(
            success           = True,
            aligned_face      = aligned,
            left_eye_in_crop  = left_eye_in_crop,
            right_eye_in_crop = right_eye_in_crop,
            pre_angle_deg     = pre_angle_deg,
            post_angle_deg    = post_angle_deg,
            crop_side_px      = crop_side,
        )
