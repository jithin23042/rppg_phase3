"""
video_reader.py
---------------
Video reading and validation utilities for the rPPG Phase II pipeline.

Provides:
    - get_video_info()     : Opens a video, validates it, and extracts metadata.
    - save_sample_frames() : Saves 5 evenly distributed sample frames to disk.
"""

import cv2
from pathlib import Path


# ---------------------------------------------------------------------------
# get_video_info
# ---------------------------------------------------------------------------

def get_video_info(video_path: str | Path) -> dict:
    """
    Open a video file, validate it, and return metadata.

    Parameters
    ----------
    video_path : str | Path
        Absolute or relative path to the video file.

    Returns
    -------
    dict with keys:
        path          : resolved Path object
        fps           : frames per second (float)
        total_frames  : total frame count (int)
        width         : frame width in pixels (int)
        height        : frame height in pixels (int)
        duration_sec  : duration in seconds (float)
        first_frame_ok: True if the first frame was read successfully (bool)

    Raises
    ------
    FileNotFoundError  : if the file does not exist.
    IOError            : if OpenCV cannot open the file.
    ValueError         : if the first frame cannot be decoded.
    """
    video_path = Path(video_path).resolve()

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))

    try:
        if not cap.isOpened():
            raise IOError(f"OpenCV could not open the video: {video_path}")

        fps          = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_sec = total_frames / fps if fps > 0 else 0.0

        # Validate the first frame
        ret, frame = cap.read()
        first_frame_ok = ret and frame is not None

        if not first_frame_ok:
            raise ValueError(f"Could not decode the first frame of: {video_path}")

    finally:
        cap.release()

    return {
        "path"          : video_path,
        "fps"           : fps,
        "total_frames"  : total_frames,
        "width"         : width,
        "height"        : height,
        "duration_sec"  : duration_sec,
        "first_frame_ok": first_frame_ok,
    }


# ---------------------------------------------------------------------------
# save_sample_frames
# ---------------------------------------------------------------------------

def save_sample_frames(
    video_path : str | Path,
    output_dir : str | Path,
    n_samples  : int = 5,
) -> list[Path]:
    """
    Extract *n_samples* evenly distributed frames from a video and save them.

    Parameters
    ----------
    video_path : str | Path
        Path to the source video file.
    output_dir : str | Path
        Directory where frames will be saved.
        Created automatically if it does not exist.
    n_samples  : int
        Number of sample frames to save (default: 5).

    Returns
    -------
    list[Path]
        Absolute paths to every saved frame image.

    Raises
    ------
    FileNotFoundError : if the video file does not exist.
    IOError           : if OpenCV cannot open the video.
    """
    video_path = Path(video_path).resolve()
    output_dir = Path(output_dir).resolve()

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    try:
        if not cap.isOpened():
            raise IOError(f"OpenCV could not open the video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Compute evenly spaced frame indices (0-based)
        if n_samples >= total_frames:
            sample_indices = list(range(total_frames))
        else:
            step = total_frames / n_samples
            sample_indices = [int(step * i + step / 2) for i in range(n_samples)]

        saved_paths: list[Path] = []

        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()

            if not ret or frame is None:
                print(f"  [WARNING] Could not read frame {idx}, skipping.")
                continue

            filename  = f"frame_{idx:06d}.jpg"
            save_path = output_dir / filename
            cv2.imwrite(str(save_path), frame)
            saved_paths.append(save_path)
            print(f"  Saved: {save_path}")

    finally:
        cap.release()

    return saved_paths
