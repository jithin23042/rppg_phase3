"""
face_detector.py
----------------
Face detection for the rPPG Phase II pipeline using MediaPipe Tasks API.

NOTE ON API VERSION
-------------------
This module targets MediaPipe >= 0.10 (Tasks API).
The legacy mp.solutions.face_detection interface was removed in 0.10.x.
The Tasks API requires an explicit model asset file (.tflite) passed via
BaseOptions.  The default model path is models/blaze_face_short_range.tflite
relative to the project root.

Key differences from the legacy API:
  - Detector created via FaceDetector.create_from_options(options)
  - Bounding boxes are returned in PIXEL coordinates, not normalised [0,1]
  - Confidence is stored in detection.categories[0].score (not in the bbox)
  - The detector must be used as a context manager (or .close() called)

Provides
--------
FaceDetector : class
    Wraps the MediaPipe FaceDetector for single-image (RunningMode.IMAGE) use.

DetectionResult : dataclass
    Plain-Python result returned from FaceDetector.detect_face().
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp

# ---------------------------------------------------------------------------
# MediaPipe Tasks imports
# ---------------------------------------------------------------------------
BaseOptions         = mp.tasks.BaseOptions
_FaceDetector       = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
RunningMode         = mp.tasks.vision.RunningMode

# Default model path (relative to project root, resolved at class-init time)
_DEFAULT_MODEL_NAME = "blaze_face_short_range.tflite"


# ---------------------------------------------------------------------------
# DetectionResult  –  plain-Python result object
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class DetectionResult:
    """Result returned by FaceDetector.detect_face().

    Attributes
    ----------
    detected  : bool
        True if at least one face was found.
    x1, y1    : int
        Top-left corner of the bounding box in pixel coordinates.
    x2, y2    : int
        Bottom-right corner of the bounding box in pixel coordinates.
    confidence: float
        Detection confidence in [0, 1].  0.0 when no face is found.
    """
    detected  : bool  = False
    x1        : int   = 0
    y1        : int   = 0
    x2        : int   = 0
    y2        : int   = 0
    confidence: float = 0.0

    def bbox(self) -> tuple[int, int, int, int]:
        """Return (x1, y1, x2, y2) as a convenience tuple."""
        return (self.x1, self.y1, self.x2, self.y2)


# ---------------------------------------------------------------------------
# FaceDetector
# ---------------------------------------------------------------------------

class FaceDetector:
    """
    MediaPipe-based face detector for the rPPG pipeline.

    Usage
    -----
    Preferred: use as a context manager so the native model is released
    automatically when leaving the `with` block.

        with FaceDetector() as detector:
            result = detector.detect_face(bgr_frame)

    Alternatively, call .close() explicitly when done.

    Parameters
    ----------
    model_path : str | Path | None
        Path to the blaze_face_short_range.tflite model file.
        When None, the class looks for the model at:
            <project_root>/models/blaze_face_short_range.tflite
    min_detection_confidence : float
        Minimum confidence threshold for a detection to be accepted (0–1).
    min_suppression_threshold : float
        IoU threshold used during Non-Maximum Suppression (0–1).
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        min_detection_confidence: float = 0.5,
        min_suppression_threshold: float = 0.3,
    ) -> None:
        # Resolve model path
        if model_path is None:
            # Navigate from this file's directory up one level to project root
            project_root = Path(__file__).resolve().parent.parent
            model_path = project_root / "models" / _DEFAULT_MODEL_NAME

        model_path = Path(model_path).resolve()

        if not model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe face detection model not found: {model_path}\n"
                "Download it with:\n"
                "  Invoke-WebRequest -Uri https://storage.googleapis.com/"
                "mediapipe-models/face_detector/blaze_face_short_range/"
                "float16/1/blaze_face_short_range.tflite "
                "-OutFile models/blaze_face_short_range.tflite"
            )

        options = FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.IMAGE,
            min_detection_confidence=min_detection_confidence,
            min_suppression_threshold=min_suppression_threshold,
        )

        self._detector = _FaceDetector.create_from_options(options)

    # ------------------------------------------------------------------
    # Context-manager support
    # ------------------------------------------------------------------

    def __enter__(self) -> "FaceDetector":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        """Release the underlying MediaPipe model resources."""
        if self._detector is not None:
            self._detector.close()
            self._detector = None

    # ------------------------------------------------------------------
    # Core detection
    # ------------------------------------------------------------------

    def detect_face(self, bgr_frame: "cv2.Mat") -> DetectionResult:
        """
        Detect the primary face in a BGR OpenCV frame.

        Behaviour
        ---------
        - Converts BGR → RGB before passing to MediaPipe.
        - When multiple faces are detected, keeps the one with the highest
          confidence (UBFC-rPPG videos contain a single primary subject).
        - Bounding-box coordinates are clamped to frame boundaries.
        - Never raises an exception on detection failure; returns a
          DetectionResult with detected=False instead.

        Parameters
        ----------
        bgr_frame : np.ndarray
            A single video frame in OpenCV's default BGR channel order.

        Returns
        -------
        DetectionResult
            Populated with (detected, x1, y1, x2, y2, confidence).
        """
        if self._detector is None:
            raise RuntimeError("FaceDetector has been closed.")

        frame_h, frame_w = bgr_frame.shape[:2]

        # --- BGR → RGB conversion required by MediaPipe ---
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

        # Wrap in a MediaPipe Image object
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Run detection
        result = self._detector.detect(mp_image)

        if not result.detections:
            return DetectionResult(detected=False)

        # --- Select highest-confidence detection ---
        # categories[0].score holds the detection confidence
        best = max(result.detections, key=lambda d: d.categories[0].score)

        confidence = float(best.categories[0].score)
        bb         = best.bounding_box

        # The Tasks API already returns pixel coordinates (no denormalisation)
        x1 = bb.origin_x
        y1 = bb.origin_y
        x2 = bb.origin_x + bb.width
        y2 = bb.origin_y + bb.height

        # --- Clamp to frame boundaries ---
        x1 = max(0, min(x1, frame_w - 1))
        y1 = max(0, min(y1, frame_h - 1))
        x2 = max(0, min(x2, frame_w))
        y2 = max(0, min(y2, frame_h))

        return DetectionResult(
            detected   = True,
            x1         = x1,
            y1         = y1,
            x2         = x2,
            y2         = y2,
            confidence = confidence,
        )
