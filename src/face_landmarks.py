"""
face_landmarks.py
-----------------
Facial landmark detection for the rPPG Phase II pipeline.

Uses the MediaPipe FaceLandmarker (Tasks API, mediapipe >= 0.10).
The legacy mp.solutions.face_mesh interface is NOT used; it was removed
in MediaPipe 0.10.x.

Model
-----
  models/face_landmarker.task          (float16, 478-landmark topology)
  Download URL:
    https://storage.googleapis.com/mediapipe-models/face_landmarker/
    face_landmarker/float16/1/face_landmarker.task

Landmark topology
-----------------
The model returns 478 NormalizedLandmark objects per detected face.
Indices 0-467 are the standard FaceMesh 468-point set.
Indices 468-477 are 5 iris landmarks per eye (added in the 478-pt model):
  468 – left  iris centre  (subject's left  = image RIGHT)
  469 – left  iris top
  470 – left  iris bottom
  471 – left  iris right
  472 – left  iris left
  473 – right iris centre  (subject's right = image LEFT)
  474 – right iris top
  475 – right iris bottom
  476 – right iris right
  477 – right iris left

Convention note
---------------
MediaPipe uses the SUBJECT'S perspective:
  "Left eye"  = subject's anatomical left  = appears on the RIGHT of the image.
  "Right eye" = subject's anatomical right = appears on the LEFT  of the image.
All attributes and documentation in this module follow subject-perspective
naming consistently.

Eye centre strategy
-------------------
Primary:  Iris-centre landmarks (468 for left, 473 for right).
          These are the most stable and precise single-point eye references.
Fallback: Mean of the 16 eyelid-corner landmarks if the iris indices are
          absent (model without iris extension).

Reference landmark indices
--------------------------
  LEFT  eye iris centre  : 468   (subject left  / image right)
  RIGHT eye iris centre  : 473   (subject right / image left)

  LEFT  eye region ring  : [33, 7, 163, 144, 145, 153, 154, 155,
                             133, 173, 157, 158, 159, 160, 161, 246]
  RIGHT eye region ring  : [362, 382, 381, 380, 374, 373, 390, 249,
                             263, 466, 388, 387, 386, 385, 384, 398]

  Nose tip               : 4
  Upper lip centre       : 13

All coordinates from the model are normalised [0, 1].
Pixel coordinates are computed by multiplying by frame width / height.

Provides
--------
LandmarkResult       : dataclass – plain-Python result object.
FaceLandmarkDetector : class     – wraps the MediaPipe FaceLandmarker.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp

# ---------------------------------------------------------------------------
# MediaPipe Tasks imports
# ---------------------------------------------------------------------------
BaseOptions           = mp.tasks.BaseOptions
_FaceLandmarker       = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode           = mp.tasks.vision.RunningMode

# Default model filename (inside <project_root>/models/)
_DEFAULT_MODEL_NAME = "face_landmarker.task"

# ---------------------------------------------------------------------------
# Canonical landmark indices
# ---------------------------------------------------------------------------

# Iris centres (478-pt model only; most stable single-point eye references)
LEFT_IRIS_IDX  = 468   # subject left  / image right
RIGHT_IRIS_IDX = 473   # subject right / image left

# 16-point eyelid rings — used when iris indices are absent
LEFT_EYE_RING  = [33, 7, 163, 144, 145, 153, 154, 155,
                  133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_RING = [362, 382, 381, 380, 374, 373, 390, 249,
                  263, 466, 388, 387, 386, 385, 384, 398]

# Named single-point references
NOSE_TIP_IDX   = 4     # tip of nose
UPPER_LIP_IDX  = 13    # upper lip centre


# ---------------------------------------------------------------------------
# LandmarkResult  –  plain-Python result object
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class LandmarkResult:
    """
    Result returned by FaceLandmarkDetector.detect_landmarks().

    Attributes
    ----------
    detected        : bool
        True if landmarks were found for at least one face.
    landmarks_norm  : list[tuple[float, float, float]] | None
        All 478 landmarks as (x_norm, y_norm, z_norm) in [0, 1] range.
        None when detection failed.
    landmarks_px    : list[tuple[int, int]] | None
        All 478 landmarks as (x_px, y_px) in pixel coordinates.
        None when detection failed.
    left_eye_px     : tuple[int, int] | None
        Subject's left eye centre in pixel coordinates (image right side).
    right_eye_px    : tuple[int, int] | None
        Subject's right eye centre in pixel coordinates (image left side).
    nose_px         : tuple[int, int] | None
        Nose tip in pixel coordinates.
    mouth_px        : tuple[int, int] | None
        Upper lip centre in pixel coordinates.
    eye_distance_px : float
        Euclidean distance between the two eye centres in pixels. 0.0 on fail.
    eye_angle_deg   : float
        Angle of the eye-line in degrees.
        Computed as atan2(right_y - left_y, right_x - left_x).
        A perfectly level face gives ~0°.  0.0 on fail.
    used_iris       : bool
        True  → eye centres come from iris-centre landmarks (468, 473).
        False → eye centres come from averaged eyelid-ring landmarks.
    """
    detected        : bool                              = False
    landmarks_norm  : Optional[list[tuple[float,float,float]]] = None
    landmarks_px    : Optional[list[tuple[int, int]]]          = None
    left_eye_px     : Optional[tuple[int, int]]                = None
    right_eye_px    : Optional[tuple[int, int]]                = None
    nose_px         : Optional[tuple[int, int]]                = None
    mouth_px        : Optional[tuple[int, int]]                = None
    eye_distance_px : float                             = 0.0
    eye_angle_deg   : float                             = 0.0
    used_iris       : bool                             = False


# ---------------------------------------------------------------------------
# FaceLandmarkDetector
# ---------------------------------------------------------------------------

class FaceLandmarkDetector:
    """
    MediaPipe-based facial landmark detector for the rPPG pipeline.

    Usage
    -----
    Preferred: use as a context manager so native resources are released
    automatically when leaving the `with` block.

        with FaceLandmarkDetector() as detector:
            result = detector.detect_landmarks(bgr_frame)

    Alternatively, call .close() explicitly when done.

    Parameters
    ----------
    model_path : str | Path | None
        Path to face_landmarker.task.  When None the model is looked up at
        <project_root>/models/face_landmarker.task.
    min_face_detection_confidence : float
        Minimum score for the face-detection step (0–1).
    min_face_presence_confidence : float
        Minimum score for face-presence gating (0–1).
    min_tracking_confidence : float
        Minimum score for temporal tracking (IMAGE mode ignores this).
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence : float = 0.5,
        min_tracking_confidence      : float = 0.5,
    ) -> None:
        if model_path is None:
            project_root = Path(__file__).resolve().parent.parent
            model_path   = project_root / "models" / _DEFAULT_MODEL_NAME

        model_path = Path(model_path).resolve()

        if not model_path.exists():
            raise FileNotFoundError(
                f"Face Landmarker model not found: {model_path}\n"
                "Download with:\n"
                "  Invoke-WebRequest -Uri https://storage.googleapis.com/"
                "mediapipe-models/face_landmarker/face_landmarker/float16/"
                "1/face_landmarker.task -OutFile models/face_landmarker.task"
            )

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.IMAGE,
            num_faces=1,                         # single primary subject
            min_face_detection_confidence=min_face_detection_confidence,
            min_face_presence_confidence=min_face_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )

        self._landmarker = _FaceLandmarker.create_from_options(options)

    # ------------------------------------------------------------------
    # Context-manager support
    # ------------------------------------------------------------------

    def __enter__(self) -> "FaceLandmarkDetector":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        """Release the underlying MediaPipe model resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _avg_px(
        lms: list,
        indices: list[int],
        w: int,
        h: int,
    ) -> tuple[int, int]:
        """Return the average pixel position for a set of landmark indices."""
        x = sum(lms[i].x for i in indices) / len(indices) * w
        y = sum(lms[i].y for i in indices) / len(indices) * h
        return (round(x), round(y))

    @staticmethod
    def _lm_px(lm, w: int, h: int) -> tuple[int, int]:
        """Convert a single NormalizedLandmark to pixel coordinates."""
        return (round(lm.x * w), round(lm.y * h))

    # ------------------------------------------------------------------
    # Core detection
    # ------------------------------------------------------------------

    def detect_landmarks(self, bgr_frame: "cv2.Mat") -> LandmarkResult:
        """
        Detect facial landmarks for the primary face in a BGR frame.

        Behaviour
        ---------
        - Converts BGR → RGB internally; the original frame is not modified.
        - Returns LandmarkResult(detected=False) gracefully when no face
          is found — never raises on a detection miss.
        - Eye centres use the iris-centre landmarks (indices 468, 473) when
          available.  Falls back to averaged eyelid-ring indices otherwise.
        - All coordinates are clamped to frame boundaries.

        Parameters
        ----------
        bgr_frame : np.ndarray
            A single video frame in OpenCV's BGR channel order.

        Returns
        -------
        LandmarkResult
        """
        if self._landmarker is None:
            raise RuntimeError("FaceLandmarkDetector has been closed.")

        frame_h, frame_w = bgr_frame.shape[:2]

        # BGR → RGB, then wrap in MediaPipe Image
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Run landmark detection
        result = self._landmarker.detect(mp_image)

        # No face found → graceful failure
        if not result.face_landmarks:
            return LandmarkResult(detected=False)

        # Take the first (and only) detected face
        lms   = result.face_landmarks[0]
        n_lms = len(lms)

        # --- Build normalised landmark list ---
        landmarks_norm: list[tuple[float, float, float]] = [
            (lm.x, lm.y, lm.z if lm.z is not None else 0.0)
            for lm in lms
        ]

        # --- Build pixel landmark list ---
        landmarks_px: list[tuple[int, int]] = [
            (
                max(0, min(round(lm.x * frame_w), frame_w - 1)),
                max(0, min(round(lm.y * frame_h), frame_h - 1)),
            )
            for lm in lms
        ]

        # --- Eye centres ---
        # Use iris-centre indices when present (478-pt model)
        has_iris   = n_lms > max(LEFT_IRIS_IDX, RIGHT_IRIS_IDX)
        used_iris  = has_iris

        if has_iris:
            left_eye_px  = self._lm_px(lms[LEFT_IRIS_IDX],  frame_w, frame_h)
            right_eye_px = self._lm_px(lms[RIGHT_IRIS_IDX], frame_w, frame_h)
        else:
            # Fallback: average the 16-point eyelid ring
            left_eye_px  = self._avg_px(lms, LEFT_EYE_RING,  frame_w, frame_h)
            right_eye_px = self._avg_px(lms, RIGHT_EYE_RING, frame_w, frame_h)

        # --- Nose and mouth reference points ---
        nose_px  = self._lm_px(lms[NOSE_TIP_IDX],  frame_w, frame_h)
        mouth_px = self._lm_px(lms[UPPER_LIP_IDX], frame_w, frame_h)

        # --- Eye geometry ---
        lx, ly = left_eye_px
        rx, ry = right_eye_px
        eye_distance_px = math.hypot(rx - lx, ry - ly)
        eye_angle_deg   = math.degrees(math.atan2(ry - ly, rx - lx))

        return LandmarkResult(
            detected        = True,
            landmarks_norm  = landmarks_norm,
            landmarks_px    = landmarks_px,
            left_eye_px     = left_eye_px,
            right_eye_px    = right_eye_px,
            nose_px         = nose_px,
            mouth_px        = mouth_px,
            eye_distance_px = eye_distance_px,
            eye_angle_deg   = eye_angle_deg,
            used_iris       = used_iris,
        )
