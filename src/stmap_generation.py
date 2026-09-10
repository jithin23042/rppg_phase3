"""
stmap_generation.py
-------------------
Spatio-Temporal Map (STMap) generation, YUV conversion, buffering, metadata
logging, and visualization for the rPPG Phase II pipeline.

METHODOLOGY & DATA FLOW
=======================
For every successfully processed video frame, Stage 5 produces exactly 25 ROI
spatial mean colours with shape (25, 3) and channel order [mean_B, mean_G, mean_R].

To construct STMaps without distorting original colour or temporal variation:
  1. Channel Reordering:
     For each frame, [B, G, R] is explicitly reordered to [R, G, B].
  2. Temporal Buffering (Windowing):
     Mean RGB vectors are accumulated across consecutive video frames in buffers of
     length WINDOW_LEN = 224 frames (non-overlapping, stride = 224).
  3. Spatial & Temporal Transposition:
     The accumulated buffer of shape (224, 25, 3) [Time, ROI, RGB] is transposed to
     shape (25, 224, 3) [ROI, Time, RGB].
  4. RGB-to-YUV Conversion:
     The exact BT.601 linear floating-point transformation is applied to convert
     RGB in [0, 255] to YUV:
         Y =  0.29900 * R + 0.58700 * G + 0.11400 * B
         U = -0.14713 * R - 0.28886 * G + 0.43600 * B
         V =  0.61500 * R - 0.51499 * G - 0.10001 * B
     All calculations operate on 64-bit floating point (np.float64) to maintain
     full numerical precision. No frame normalization, temporal smoothing, or spatial
     averaging across ROIs is performed.
  5. Storage & Persistence:
     Each complete STMap of shape (25, 224, 3) is saved directly to disk as a lossless
     binary NumPy array (.npy) so physiological variations remain pristine.

FRAME CONTINUITY SAFETY
=======================
If any frame within a 224-frame window fails upstream detection or validation, the
generator flags the current window as invalid and clears the buffer rather than
silently dropping the frame and concatenating non-consecutive frames. For Subject 1,
all 2,362 frames succeed, yielding exactly 10 complete STMaps (frames 0 to 2,239) and
122 skipped tail frames (frames 2,240 to 2,361).

Provides
--------
STMapMetadata         : dataclass – temporal range, FPS, shape, and filepath info.
STMapGenerator        : class     – sequential frame buffer and STMap generator.
rgb_to_yuv            : function  – exact BT.601 float conversion for (..., 3) arrays.
save_stmap_visualization : function – renders human-readable Y, U, V, and combined views.
"""

from __future__ import annotations

import csv
import dataclasses
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WINDOW_LEN = 224
NUM_ROIS   = 25
CHANNELS   = 3

# Exact BT.601 linear transformation matrix for RGB -> YUV (floating point [0, 255])
RGB2YUV_MATRIX = np.array([
    [ 0.29900,  0.58700,  0.11400],
    [-0.14713, -0.28886,  0.43600],
    [ 0.61500, -0.51499, -0.10001],
], dtype=np.float64)


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class STMapMetadata:
    """
    Metadata container for a single generated STMap window.

    Attributes
    ----------
    subject_id     : str
        Subject identifier (e.g., 'subject1').
    stmap_index    : int
        Sequential index of the STMap window (0, 1, 2, ...).
    start_frame    : int
        Original start frame index (inclusive).
    end_frame      : int
        Original end frame index (inclusive).
    start_time_sec : float
        Start time in seconds calculated from actual video FPS.
    end_time_sec   : float
        End time in seconds calculated from actual video FPS.
    fps            : float
        Actual video frame rate (e.g., 28.67).
    shape          : tuple[int, int, int]
        Numerical shape of the STMap array, guaranteed (25, 224, 3).
    filepath       : str
        Absolute path to the saved .npy numerical array file.
    """
    subject_id     : str
    stmap_index    : int
    start_frame    : int
    end_frame      : int
    start_time_sec : float
    end_time_sec   : float
    fps            : float
    shape          : tuple[int, int, int]
    filepath       : str


# ---------------------------------------------------------------------------
# RGB to YUV Conversion
# ---------------------------------------------------------------------------

def rgb_to_yuv(rgb_array: np.ndarray) -> np.ndarray:
    """
    Convert floating-point RGB array to YUV using exact BT.601 linear transformation.

    Parameters
    ----------
    rgb_array : np.ndarray
        Array of shape (..., 3) containing [R, G, B] channels in floating-point [0, 255].

    Returns
    -------
    np.ndarray
        Array of exact same shape (..., 3) containing [Y, U, V] channels in float64.
        Y range: [0, 255]
        U range: [-111.18, 111.18]
        V range: [-156.82, 156.82]
    """
    if rgb_array.shape[-1] != 3:
        raise ValueError(f"Expected last dimension = 3 for RGB, got {rgb_array.shape}")
    
    return np.dot(rgb_array.astype(np.float64), RGB2YUV_MATRIX.T)


# ---------------------------------------------------------------------------
# STMapGenerator Class
# ---------------------------------------------------------------------------

class STMapGenerator:
    """
    Sequential buffer that accumulates 25 ROI mean colours across consecutive frames,
    enforces continuity, reorders BGR to RGB, transposes to (25, 224, 3), converts to
    YUV, and emits complete STMap windows.
    """

    def __init__(
        self,
        window_len : int = WINDOW_LEN,
        subject_id : str = "subject1",
        fps        : float = 28.67,
    ) -> None:
        self.window_len = window_len
        self.subject_id = subject_id
        self.fps        = fps

        self._buffer: list[np.ndarray] = []
        self._start_frame_idx: int = 0
        self._last_frame_idx: int = -1
        self._stmap_count: int = 0

        # Statistics
        self.total_frames_seen: int = 0
        self.complete_stmaps: int = 0
        self.skipped_tail_frames: int = 0
        self.invalid_windows_skipped: int = 0

    def add_frame(
        self,
        frame_idx: int,
        mean_bgr: Optional[np.ndarray],
        valid: bool = True,
    ) -> Optional[tuple[np.ndarray, STMapMetadata]]:
        """
        Add a single frame's 25 ROI mean BGR array to the temporal buffer.

        If the buffer reaches WINDOW_LEN (224 consecutive valid frames), generates and
        returns the (YUV STMap array, STMapMetadata tuple) and clears the buffer.

        Parameters
        ----------
        frame_idx : int
            Original sequential frame index (0-based).
        mean_bgr  : Optional[np.ndarray]
            Array of shape (25, 3) in BGR order from Stage 5.
        valid     : bool
            Whether upstream stages (detection, alignment, ROI) succeeded for this frame.

        Returns
        -------
        Optional[tuple[np.ndarray, STMapMetadata]]
            Tuple of (stmap_array, metadata) if a complete 224-frame window is formed; else None.
        """
        self.total_frames_seen += 1

        # Check safety/validity
        if not valid or mean_bgr is None or not isinstance(mean_bgr, np.ndarray):
            self._handle_broken_continuity(frame_idx, reason="Frame marked invalid or None")
            return None

        if mean_bgr.shape != (NUM_ROIS, CHANNELS):
            self._handle_broken_continuity(frame_idx, reason=f"Wrong shape {mean_bgr.shape}")
            return None

        if not np.isfinite(mean_bgr).all():
            self._handle_broken_continuity(frame_idx, reason="Non-finite values in mean_bgr")
            return None

        # Check frame continuity if buffer is not empty
        if len(self._buffer) == 0:
            self._start_frame_idx = frame_idx
        elif frame_idx != self._last_frame_idx + 1:
            self._handle_broken_continuity(frame_idx, reason=f"Gap from frame {self._last_frame_idx} to {frame_idx}")
            self._start_frame_idx = frame_idx

        # Accumulate valid frame
        self._buffer.append(mean_bgr.astype(np.float64))
        self._last_frame_idx = frame_idx

        # Check if window is complete
        if len(self._buffer) == self.window_len:
            stmap, meta = self._emit_stmap()
            self.complete_stmaps += 1
            return stmap, meta

        return None

    def _handle_broken_continuity(self, frame_idx: int, reason: str) -> None:
        """
        Clear buffer and record skipped window if frame continuity is broken.
        """
        if len(self._buffer) > 0:
            print(f"  [WARNING] STMap window aborted at frame {frame_idx} ({reason}). Clearing {len(self._buffer)} buffered frames.")
            self.invalid_windows_skipped += 1
            self._buffer.clear()

    def _emit_stmap(self) -> tuple[np.ndarray, STMapMetadata]:
        """
        Build the STMap from the accumulated 224-frame buffer.
        """
        # 1. Stack temporal buffer: shape (224, 25, 3) [Time, ROI, BGR]
        temporal_bgr = np.array(self._buffer, dtype=np.float64)

        # 2. Reorder BGR -> RGB: shape (224, 25, 3) [Time, ROI, RGB]
        temporal_rgb = temporal_bgr[:, :, [2, 1, 0]]

        # 3. Transpose to (25, 224, 3) [ROI, Time, RGB]
        spatial_temporal_rgb = np.transpose(temporal_rgb, (1, 0, 2))

        # 4. Convert RGB -> YUV using exact BT.601 float formula
        stmap_yuv = rgb_to_yuv(spatial_temporal_rgb)

        # 5. Build metadata
        start_t = self._start_frame_idx / self.fps
        end_t   = self._last_frame_idx / self.fps

        meta = STMapMetadata(
            subject_id=self.subject_id,
            stmap_index=self._stmap_count,
            start_frame=self._start_frame_idx,
            end_frame=self._last_frame_idx,
            start_time_sec=start_t,
            end_time_sec=end_t,
            fps=self.fps,
            shape=(NUM_ROIS, self.window_len, CHANNELS),
            filepath="",  # filled when saved
        )

        self._stmap_count += 1
        self._buffer.clear()
        return stmap_yuv, meta

    def finalize(self) -> int:
        """
        Called when video processing finishes. Reports and discards remaining incomplete tail frames.
        Returns number of skipped tail frames.
        """
        self.skipped_tail_frames = len(self._buffer)
        if self.skipped_tail_frames > 0:
            print(f"  [INFO] Skipping incomplete tail segment: {self.skipped_tail_frames} frames (frames {self._start_frame_idx}–{self._last_frame_idx}).")
            self._buffer.clear()
        return self.skipped_tail_frames


# ---------------------------------------------------------------------------
# Visualization & Metadata Helpers
# ---------------------------------------------------------------------------

def save_stmap_visualization(
    stmap: np.ndarray,
    metadata: STMapMetadata,
    output_dir: Path,
) -> list[Path]:
    """
    Render human-readable visual representations of an STMap (Y, U, V, and combined)
    without modifying the saved numerical .npy data.

    Parameters
    ----------
    stmap      : np.ndarray
        Shape (25, 224, 3) float64 array of [Y, U, V] channels.
    metadata   : STMapMetadata
        Metadata corresponding to this STMap window.
    output_dir : Path
        Directory where visualization JPG images will be saved.

    Returns
    -------
    list[Path]
        Paths of all generated visualization images.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    idx = metadata.stmap_index
    prefix = f"{metadata.subject_id}_stmap_{idx:03d}"

    # We scale up the (25, 224) grid to (896, 300) using INTER_NEAREST so
    # each of the 25 ROI rows and 224 time columns is crisp and clear.
    target_w, target_h = 896, 300
    header_h = 44

    channel_names = ["Y (Luminance)", "U (Chrominance Blue)", "V (Chrominance Red)"]
    colormaps     = [cv2.COLORMAP_VIRIDIS, cv2.COLORMAP_VIRIDIS, cv2.COLORMAP_VIRIDIS]

    # 1. Single channel visualizations
    for c in range(CHANNELS):
        ch_data = stmap[:, :, c]
        c_min, c_max = ch_data.min(), ch_data.max()
        
        # Min-Max normalize to [0, 255] just for display
        if c_max > c_min:
            norm = ((ch_data - c_min) / (c_max - c_min) * 255.0).astype(np.uint8)
        else:
            norm = np.zeros_like(ch_data, dtype=np.uint8)

        color_map = cv2.applyColorMap(norm, colormaps[c])
        resized = cv2.resize(color_map, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

        # Add top header bar
        header = np.zeros((header_h, target_w, 3), dtype=np.uint8)
        title1 = f"STMap {idx} - {channel_names[c]} | Frames: {metadata.start_frame}-{metadata.end_frame} ({metadata.start_time_sec:.2f}s - {metadata.end_time_sec:.2f}s)"
        title2 = f"Vertical: 25 ROIs (Row-Major 1..25) | Horizontal: 224 Frames (Time) | Range: [{c_min:.2f}, {c_max:.2f}]"
        
        cv2.putText(header, title1, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(header, title2, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)

        full_vis = cv2.vconcat([header, resized])
        out_path = output_dir / f"{prefix}_{channel_names[c].split()[0]}.jpg"
        cv2.imwrite(str(out_path), full_vis)
        saved_paths.append(out_path)

    # 2. Combined 3-channel false-color visualization
    # Normalize Y, U, V independently to [0, 255] and place in B, G, R display slots
    norm_channels = []
    for c in range(CHANNELS):
        ch_data = stmap[:, :, c]
        c_min, c_max = ch_data.min(), ch_data.max()
        norm = ((ch_data - c_min) / (c_max - c_min + 1e-8) * 255.0).astype(np.uint8)
        norm_channels.append(norm)

    # Map Y -> Green, U -> Blue, V -> Red for balanced visual inspection
    combined_bgr = cv2.merge([norm_channels[1], norm_channels[0], norm_channels[2]])
    resized_comb = cv2.resize(combined_bgr, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

    header = np.zeros((header_h, target_w, 3), dtype=np.uint8)
    title1 = f"STMap {idx} - Combined YUV | Frames: {metadata.start_frame}-{metadata.end_frame} ({metadata.start_time_sec:.2f}s - {metadata.end_time_sec:.2f}s)"
    title2 = f"Vertical: 25 ROIs | Horizontal: 224 Frames | Color Mapping: Y=Green, U=Blue, V=Red"
    cv2.putText(header, title1, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(header, title2, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 0), 1, cv2.LINE_AA)

    full_comb = cv2.vconcat([header, resized_comb])
    out_comb_path = output_dir / f"{prefix}_combined.jpg"
    cv2.imwrite(str(out_comb_path), full_comb)
    saved_paths.append(out_comb_path)

    return saved_paths


def save_metadata_csv(metadata_list: list[STMapMetadata], csv_path: Path) -> None:
    """
    Save complete metadata for all generated STMaps to CSV format.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Subject_ID", "STMap_Index", "Start_Frame", "End_Frame",
            "Start_Time_Sec", "End_Time_Sec", "FPS", "Shape", "Filepath"
        ])
        for meta in metadata_list:
            writer.writerow([
                meta.subject_id, meta.stmap_index, meta.start_frame, meta.end_frame,
                f"{meta.start_time_sec:.2f}", f"{meta.end_time_sec:.2f}",
                f"{meta.fps:.2f}", str(meta.shape), meta.filepath
            ])
