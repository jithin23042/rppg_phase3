"""
pipeline_runner.py
------------------
Executes the real rPPG pipeline by calling existing src/ modules.

This module does NOT modify any existing pipeline code. It imports and
calls the same functions that main.py uses, routing outputs to a
per-job directory and reporting progress to the JobManager.
"""

from __future__ import annotations

import shutil
import traceback
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from web.backend.job_manager import JobManager, JobStatus, STAGE_NAMES

# ---------------------------------------------------------------------------
# Import existing pipeline modules (unchanged)
# ---------------------------------------------------------------------------
from src.video_reader import get_video_info, save_sample_frames
from src.face_detector import FaceDetector
from src.face_landmarks import FaceLandmarkDetector
from src.face_alignment import FaceAligner
from src.roi_extraction import ROIExtractor, draw_roi_grid
from src.stmap_generation import (
    STMapGenerator,
    save_stmap_visualization,
)
from src.signal_extraction import process_all_stmaps
from src.wavelet_processing import WaveletProcessor
from src.cnn_feature_extractor import CNNFeatureExtractor
from src.bilstm_temporal import BiLSTMTemporalProcessor
from src.attention_module import AttentionProcessor
from src.rppg_model import RPPGModel

try:
    import torch
except ImportError:
    torch = None


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.parent.parent.resolve()
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "best_model.pth"
GT_PATH = PROJECT_ROOT / "data" / "raw" / "subject1" / "ground_truth.txt"


def _detect_ground_truth(video_path: Path) -> Optional[Path]:
    """Find a per-upload ground truth file or a dataset sidecar."""
    gt_candidates = [
        video_path.with_name(f"{video_path.name}.ground_truth.txt"),
        video_path.parent / "ground_truth.txt",
        video_path.parent / "gt.txt",
    ]
    for p in gt_candidates:
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def _calculate_frequency_analysis(
    signal_segments: list[np.ndarray],
    sampling_rate: float,
    model_bpm: float,
) -> Optional[dict]:
    """Calculate a normalized FFT spectrum and cardiac-band peak metrics."""
    nonempty_segments = [
        np.asarray(segment, dtype=np.float64).reshape(-1)
        for segment in signal_segments
        if np.asarray(segment).size > 0
    ]
    if sampling_rate <= 0 or not nonempty_segments:
        return None

    signal = np.concatenate(nonempty_segments)
    if signal.size < 2 or not np.isfinite(signal).all():
        return None

    frequencies = np.fft.rfftfreq(signal.size, d=1.0 / sampling_rate)
    cardiac_min_hz, cardiac_max_hz = 0.7, 3.0
    cardiac_indices = np.flatnonzero(
        (frequencies >= cardiac_min_hz) & (frequencies <= cardiac_max_hz)
    )
    if cardiac_indices.size == 0:
        return None

    sample_positions = np.arange(signal.size, dtype=np.float64)
    detrended_signal = signal - np.polyval(
        np.polyfit(sample_positions, signal, deg=1), sample_positions
    )
    window = np.hanning(signal.size)
    spectrum = np.fft.rfft(detrended_signal * window)
    power = np.square(np.abs(spectrum))
    if not np.isfinite(power).all() or float(power.max()) <= 0:
        return None

    dominant_index = int(cardiac_indices[np.argmax(power[cardiac_indices])])
    dominant_frequency_hz = float(frequencies[dominant_index])
    dominant_frequency_bpm = dominant_frequency_hz * 60.0

    noise_indices = cardiac_indices[np.abs(cardiac_indices - dominant_index) > 1]
    noise_power = float(np.mean(power[noise_indices])) if noise_indices.size else 0.0
    snr_db = (
        float(10.0 * np.log10(power[dominant_index] / noise_power))
        if noise_power > 0
        else 0.0
    )

    secondary_indices = cardiac_indices[
        np.abs(cardiac_indices - dominant_index) > 1
    ]
    secondary_index = (
        int(secondary_indices[np.argmax(power[secondary_indices])])
        if secondary_indices.size
        else None
    )
    secondary_peak_bpm = (
        float(frequencies[secondary_index] * 60.0)
        if secondary_index is not None
        else None
    )
    has_ambiguous_peaks = bool(
        secondary_index is not None
        and power[secondary_index] >= 0.7 * power[dominant_index]
    )

    chart_indices = np.flatnonzero(frequencies <= 4.0)
    max_chart_power = float(power[chart_indices].max())
    normalized_power = power[chart_indices] / max_chart_power

    return {
        "frequencies_hz": [float(value) for value in frequencies[chart_indices]],
        "power_spectrum": [float(value) for value in normalized_power],
        "dominant_frequency_hz": dominant_frequency_hz,
        "dominant_frequency_bpm": dominant_frequency_bpm,
        "snr_db": snr_db,
        "cardiac_band_hz": [cardiac_min_hz, cardiac_max_hz],
        "cardiac_band_bpm": [cardiac_min_hz * 60.0, cardiac_max_hz * 60.0],
        "has_ambiguous_peaks": has_ambiguous_peaks,
        "secondary_peak_bpm": secondary_peak_bpm,
        "model_spectral_diff_bpm": abs(model_bpm - dominant_frequency_bpm),
    }


def run_pipeline(job_id: str, manager: JobManager) -> None:
    """Execute the full rPPG pipeline for a given job.

    This function runs in a background thread. It calls real existing
    pipeline modules and updates the JobManager with progress.
    """
    job = manager.get_job(job_id)
    if not job:
        return

    manager.set_status(job_id, JobStatus.PROCESSING)
    manager.add_log(job_id, "Pipeline execution started")

    video_path = Path(job.video_path)
    out_dir = Path(job.output_dir)

    # Create per-job output subdirectories
    dirs = {}
    for name in [
        "sample_frames", "face_detection", "face_landmarks", "face_alignment",
        "roi_visualization", "stmaps", "stmap_visualizations",
        "signals", "signal_plots", "wavelet_signals", "wavelet_plots",
        "cnn_features", "cnn_feature_maps", "bilstm_features",
        "attention_features", "attention_visualizations", "evaluation",
    ]:
        d = out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        dirs[name] = d

    try:
        # ==================================================================
        # Stage 1: Video Loading
        # ==================================================================
        stage_num = 1
        manager.update_stage(job_id, stage_num, STAGE_NAMES[stage_num - 1], progress=0)
        manager.add_log(job_id, f"Loading video: {video_path.name}")

        info = get_video_info(video_path)
        total_frames = info["total_frames"]
        fps = info["fps"]

        manager.set_video_info(job_id, {
            "fps": fps,
            "total_frames": total_frames,
            "width": info["width"],
            "height": info["height"],
            "duration_sec": round(info["duration_sec"], 2),
        })
        manager.update_stage(
            job_id, stage_num, STAGE_NAMES[stage_num - 1],
            progress=5, total_frames=total_frames,
        )
        manager.add_log(
            job_id,
            f"Video: {total_frames} frames, {info['width']}x{info['height']}, "
            f"{fps:.2f} FPS, {info['duration_sec']:.1f}s",
        )

        # Save sample frames for visualization
        save_sample_frames(video_path, dirs["sample_frames"], n_samples=5)
        manager.add_log(job_id, "5 sample frames saved")

        # ==================================================================
        # Stage 2: Face Detection, Landmarks, Alignment, ROI, STMap
        # (Combined single video pass — same approach as main.py stages 2-6)
        # ==================================================================
        stage_num = 2
        manager.update_stage(
            job_id, stage_num, STAGE_NAMES[stage_num - 1],
            progress=5, total_frames=total_frames,
        )
        manager.add_log(job_id, "Starting face processing pipeline (detection → alignment → ROI → STMap)")

        window_len = 224
        stmap_gen = STMapGenerator(window_len=window_len, subject_id="upload", fps=fps)
        aligner = FaceAligner()
        extractor = ROIExtractor()

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        frame_idx = 0
        pipeline_stage_num = 2
        faces_detected = 0
        faces_failed = 0
        stmaps_generated = []
        sample_face_saved = False
        sample_roi_saved = False
        sample_detection_saved = False

        try:
            with FaceDetector() as detector, FaceLandmarkDetector() as lmk_detector:
                while True:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break

                    # Face Detection
                    det_result = detector.detect_face(frame)

                    if not det_result.detected:
                        faces_failed += 1
                        stmap_gen.add_frame(frame_idx, None, valid=False)
                        frame_idx += 1
                        continue

                    faces_detected += 1

                    # Save one sample detection for visualization
                    if not sample_detection_saved:
                        ann = frame.copy()
                        cv2.rectangle(
                            ann,
                            (det_result.x1, det_result.y1),
                            (det_result.x2, det_result.y2),
                            (0, 255, 0), 2,
                        )
                        cv2.imwrite(
                            str(dirs["face_detection"] / "detected_sample.jpg"), ann,
                        )
                        sample_detection_saved = True

                    # Landmarks
                    lmk_result = lmk_detector.detect_landmarks(frame)
                    if not lmk_result.detected:
                        stmap_gen.add_frame(frame_idx, None, valid=False)
                        frame_idx += 1
                        continue

                    # Save one sample landmark visualization
                    if not sample_face_saved and frame_idx < 10:
                        lmk_ann = frame.copy()
                        for (px, py) in lmk_result.landmarks_px:
                            cv2.circle(lmk_ann, (px, py), 1, (180, 180, 180), -1)
                        cv2.circle(lmk_ann, lmk_result.left_eye_px, 5, (255, 255, 0), -1)
                        cv2.circle(lmk_ann, lmk_result.right_eye_px, 5, (255, 0, 255), -1)
                        cv2.imwrite(
                            str(dirs["face_landmarks"] / "landmarks_sample.jpg"), lmk_ann,
                        )

                    # Alignment
                    align_result = aligner.align(frame, lmk_result)
                    if not align_result.success or align_result.aligned_face is None:
                        stmap_gen.add_frame(frame_idx, None, valid=False)
                        frame_idx += 1
                        continue

                    face = align_result.aligned_face

                    if not sample_face_saved:
                        cv2.imwrite(
                            str(dirs["face_alignment"] / "aligned_sample.jpg"), face,
                        )
                        sample_face_saved = True

                    # ROI Extraction
                    roi_result = extractor.extract(face)
                    if not roi_result.success or roi_result.mean_bgr is None:
                        stmap_gen.add_frame(frame_idx, None, valid=False)
                        frame_idx += 1
                        continue

                    if not sample_roi_saved:
                        vis_img = draw_roi_grid(face, roi_result, scale_factor=2)
                        cv2.imwrite(
                            str(dirs["roi_visualization"] / "roi_grid_sample.jpg"), vis_img,
                        )
                        sample_roi_saved = True

                    # STMap accumulation
                    emitted = stmap_gen.add_frame(frame_idx, roi_result.mean_bgr, valid=True)
                    if emitted is not None:
                        stmap_yuv, meta = emitted
                        pipeline_stage_num = 3
                        manager.update_stage(
                            job_id, pipeline_stage_num, STAGE_NAMES[pipeline_stage_num - 1],
                            progress=46,
                            frames_processed=frame_idx + 1,
                            total_frames=total_frames,
                        )
                        manager.add_log(
                            job_id,
                            f"STMap generation started: window {meta.stmap_index}",
                        )
                        npy_name = f"upload_stmap_{meta.stmap_index:03d}.npy"
                        npy_path = dirs["stmaps"] / npy_name
                        np.save(str(npy_path), stmap_yuv)
                        meta.filepath = str(npy_path.resolve())
                        stmaps_generated.append(meta)

                        # Visualize first, middle, and last STMaps
                        vis_paths = save_stmap_visualization(
                            stmap_yuv, meta, dirs["stmap_visualizations"],
                        )
                        manager.add_log(
                            job_id,
                            f"STMap {meta.stmap_index} generated "
                            f"(frames {meta.start_frame}-{meta.end_frame})",
                        )

                    frame_idx += 1

                    # Update progress every 50 frames
                    if frame_idx % 50 == 0 or frame_idx == total_frames:
                        pct = int(5 + (frame_idx / max(total_frames, 1)) * 40)
                        manager.update_stage(
                            job_id, pipeline_stage_num, STAGE_NAMES[pipeline_stage_num - 1],
                            progress=(
                                min(pct, 45)
                                if pipeline_stage_num == 2
                                else min(pct, 48)
                            ),
                            frames_processed=frame_idx,
                            total_frames=total_frames,
                        )
        finally:
            cap.release()

        stmap_gen.finalize()
        num_stmaps = len(stmaps_generated)

        manager.add_log(
            job_id,
            f"Face processing complete: {faces_detected}/{frame_idx} faces detected, "
            f"{num_stmaps} STMaps generated",
        )

        if num_stmaps == 0:
            raise RuntimeError(
                "No complete STMaps generated. The video may be too short "
                "or face detection failed on too many frames."
            )

        # ==================================================================
        # Stage 3: STMap Generation (already done above, just update stage)
        # ==================================================================
        stage_num = 3
        manager.update_stage(job_id, stage_num, STAGE_NAMES[stage_num - 1], progress=48)
        manager.add_log(job_id, f"{num_stmaps} STMaps validated and saved")

        # ==================================================================
        # Stage 4: Signal Extraction
        # ==================================================================
        stage_num = 4
        manager.update_stage(job_id, stage_num, STAGE_NAMES[stage_num - 1], progress=50)
        manager.add_log(job_id, "Extracting 1D signals from STMaps")

        sig_summary = process_all_stmaps(
            stmap_dir=dirs["stmaps"],
            signal_dir=dirs["signals"],
            plot_dir=dirs["signal_plots"],
        )
        manager.add_log(
            job_id,
            f"Signal extraction: {sig_summary['successful']}/{sig_summary['total_files']} successful",
        )

        # ==================================================================
        # Stage 5: Wavelet Denoising
        # ==================================================================
        stage_num = 5
        manager.update_stage(job_id, stage_num, STAGE_NAMES[stage_num - 1], progress=55)
        manager.add_log(job_id, "Wavelet denoising (db4, soft thresholding)")

        wav_proc = WaveletProcessor(
            wavelet="db4",
            input_dir=dirs["signals"],
            output_signal_dir=dirs["wavelet_signals"],
            output_plot_dir=dirs["wavelet_plots"],
        )
        wav_summary = wav_proc.process_all_signals()
        manager.add_log(
            job_id,
            f"Wavelet denoising: {wav_summary['successful']}/{wav_summary['total_files']} successful",
        )

        # ==================================================================
        # Stage 6: CNN Feature Extraction
        # ==================================================================
        stage_num = 6
        manager.update_stage(job_id, stage_num, STAGE_NAMES[stage_num - 1], progress=62)
        manager.add_log(job_id, "CNN feature extraction (3-block 1D CNN)")

        cnn_ext = CNNFeatureExtractor(
            input_dir=dirs["wavelet_signals"],
            output_feature_dir=dirs["cnn_features"],
            output_map_dir=dirs["cnn_feature_maps"],
        )
        cnn_summary = cnn_ext.process_all_signals()
        manager.add_log(
            job_id,
            f"CNN: {cnn_summary['successful']}/{cnn_summary['total_files']} features extracted",
        )

        # ==================================================================
        # Stage 7: BiLSTM Temporal Learning
        # ==================================================================
        stage_num = 7
        manager.update_stage(job_id, stage_num, STAGE_NAMES[stage_num - 1], progress=70)
        manager.add_log(job_id, "BiLSTM temporal learning (2-layer, bidirectional)")

        bilstm_proc = BiLSTMTemporalProcessor(
            input_dir=dirs["cnn_features"],
            output_dir=dirs["bilstm_features"],
        )
        bilstm_summary = bilstm_proc.process_all_features()
        manager.add_log(
            job_id,
            f"BiLSTM: {bilstm_summary['successful']}/{bilstm_summary['total_files']} processed",
        )

        # ==================================================================
        # Stage 8: Attention Mechanism
        # ==================================================================
        stage_num = 8
        manager.update_stage(job_id, stage_num, STAGE_NAMES[stage_num - 1], progress=77)
        manager.add_log(job_id, "Attention mechanism (additive, 256→128→1)")

        attn_proc = AttentionProcessor(
            input_dir=dirs["bilstm_features"],
            output_feature_dir=dirs["attention_features"],
            output_vis_dir=dirs["attention_visualizations"],
        )
        attn_summary = attn_proc.process_all_features()
        manager.add_log(
            job_id,
            f"Attention: {attn_summary['successful']}/{attn_summary['total_files']} processed",
        )

        # ==================================================================
        # Stage 9: Heart Rate Regression (Model Inference)
        # ==================================================================
        stage_num = 9
        manager.update_stage(job_id, stage_num, STAGE_NAMES[stage_num - 1], progress=83)
        manager.add_log(job_id, "Loading trained model for heart rate prediction")

        if not CHECKPOINT_PATH.exists():
            raise RuntimeError(
                f"Model checkpoint not found: {CHECKPOINT_PATH}. "
                "Run train.py first."
            )

        checkpoint = torch.load(str(CHECKPOINT_PATH), map_location="cpu", weights_only=False)
        model = RPPGModel()
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        manager.add_log(
            job_id,
            f"Model loaded: {model.count_parameters():,} parameters, "
            f"epoch {checkpoint.get('epoch', 'N/A')}",
        )

        # Run inference on each wavelet signal
        wavelet_files = sorted(dirs["wavelet_signals"].glob("*_wavelet_signal_*.npy"))
        predictions = []
        attention_weights_list = []

        for wf in wavelet_files:
            signal = np.load(str(wf)).astype(np.float32)
            x = torch.from_numpy(signal).unsqueeze(0).unsqueeze(0)  # (1, 1, 224)

            with torch.no_grad():
                pred, attn_w = model(x, return_attention=True)

            pred_bpm = float(pred.item())
            predictions.append(pred_bpm)
            attention_weights_list.append(attn_w.numpy().flatten().tolist())

        manager.add_log(
            job_id,
            f"Inference complete: {len(predictions)} windows → "
            f"Mean BPM: {np.mean(predictions):.2f}",
        )

        # ==================================================================
        # Stage 10: Result Generation
        # ==================================================================
        stage_num = 10
        manager.update_stage(job_id, stage_num, STAGE_NAMES[stage_num - 1], progress=90)
        manager.add_log(job_id, "Generating result visualizations")

        pred_arr = np.array(predictions, dtype=np.float64)
        avg_bpm = float(pred_arr.mean())

        # --- Check for ground truth ---
        gt_path = _detect_ground_truth(video_path)
        gt_bpm = None
        metrics = None

        if gt_path:
            try:
                from src.ground_truth_parser import parse_ubfc_ground_truth
                gt_labels, fmt = parse_ubfc_ground_truth(
                    gt_path, num_windows=len(predictions), window_len=window_len,
                )
                gt_bpm = gt_labels.tolist()
                gt_arr = np.array(gt_bpm, dtype=np.float64)

                mae = float(np.mean(np.abs(pred_arr - gt_arr)))
                rmse = float(np.sqrt(np.mean((pred_arr - gt_arr) ** 2)))
                if pred_arr.std() > 1e-8 and gt_arr.std() > 1e-8:
                    pearson = float(np.corrcoef(pred_arr, gt_arr)[0, 1])
                else:
                    pearson = 0.0

                metrics = {
                    "mae": round(mae, 4),
                    "rmse": round(rmse, 4),
                    "pearson": round(pearson, 4),
                    "mean_error": round(float(np.mean(pred_arr - gt_arr)), 4),
                    "max_error": round(float(np.max(np.abs(pred_arr - gt_arr))), 4),
                    "gt_format": fmt,
                }
                manager.add_log(job_id, f"Ground truth loaded: MAE={mae:.2f}, RMSE={rmse:.2f}")
            except (OSError, ValueError) as e:
                manager.add_log(job_id, f"Ground truth parsing failed: {e}", level="warning")

        # --- Generate prediction chart ---
        _generate_prediction_chart(
            predictions, gt_bpm, dirs["evaluation"] / "prediction_chart.png",
        )

        # --- Generate signal comparison chart ---
        _generate_signal_chart(dirs, dirs["evaluation"] / "signal_comparison.png")

        # --- Save CSV ---
        _save_prediction_csv(predictions, gt_bpm, dirs["evaluation"] / "prediction_results.csv")

        # --- Load raw and wavelet signals for frontend chart data ---
        raw_signals = []
        wavelet_signals = []
        for i in range(len(wavelet_files)):
            raw_path = dirs["signals"] / f"upload_signal_{i:03d}.npy"
            wav_path = wavelet_files[i]
            if raw_path.exists():
                raw_signals.append(np.load(str(raw_path)).tolist())
            if wav_path.exists():
                wavelet_signals.append(np.load(str(wav_path)).tolist())

        frequency_analysis = _calculate_frequency_analysis(
            [np.asarray(signal) for signal in wavelet_signals],
            sampling_rate=fps,
            model_bpm=avg_bpm,
        )
        if frequency_analysis is None:
            manager.add_log(
                job_id,
                "FFT analysis unavailable: no valid signal samples in the cardiac band",
                level="warning",
            )

        # --- Build result ---
        result = {
            "estimated_bpm": round(avg_bpm, 2),
            "neural_bpm": round(avg_bpm, 2),
            "selected_bpm": round(avg_bpm, 2),
            "selected_estimator": "neural",
            "selection_rationale": "Final BPM is reported from neural regression; FFT is diagnostic only.",
            "spectral_bpm": (
                round(frequency_analysis["dominant_frequency_bpm"], 2)
                if frequency_analysis
                else 0.0
            ),
            "frequency_analysis": frequency_analysis,
            "predictions_per_window": [round(p, 2) for p in predictions],
            "num_windows": len(predictions),
            "total_frames_processed": frame_idx,
            "faces_detected": faces_detected,
            "faces_failed": faces_failed,
            "stmaps_generated": num_stmaps,
            "processing_time_sec": round(
                (manager.get_job(job_id).end_time or __import__("time").time())
                - (manager.get_job(job_id).start_time or 0),
                1,
            ),
            "model_info": {
                "parameters": model.count_parameters(),
                "epoch": checkpoint.get("epoch", "N/A"),
                "framework": "PyTorch",
                "architecture": "CNN → BiLSTM → Attention → Regression",
                "checkpoint": CHECKPOINT_PATH.name,
            },
            "ground_truth": gt_bpm,
            "metrics": metrics,
            "has_ground_truth": gt_bpm is not None,
            "signal_data": {
                "raw": raw_signals[:3] if raw_signals else [],
                "wavelet": wavelet_signals[:3] if wavelet_signals else [],
            },
            "attention_weights": attention_weights_list[:3] if attention_weights_list else [],
        }

        manager.set_result(job_id, result)
        manager.update_stage(job_id, stage_num, STAGE_NAMES[stage_num - 1], progress=100)
        manager.set_status(job_id, JobStatus.COMPLETED)
        manager.add_log(
            job_id,
            f"Pipeline complete — Estimated heart rate: {avg_bpm:.2f} BPM",
        )

    except Exception as e:
        tb = traceback.format_exc()
        manager.set_error(job_id, str(e))
        manager.add_log(job_id, f"Pipeline failed: {e}", level="error")
        manager.add_log(job_id, tb, level="error")
        manager.set_status(job_id, JobStatus.FAILED)


# ---------------------------------------------------------------------------
# Visualization helpers (generate real outputs, not faked)
# ---------------------------------------------------------------------------

def _generate_prediction_chart(
    predictions: list,
    gt_bpm: list | None,
    save_path: Path,
) -> None:
    """Generate prediction vs ground truth chart."""
    fig, ax = plt.subplots(figsize=(10, 5), dpi=100)
    x = np.arange(1, len(predictions) + 1)

    ax.plot(x, predictions, "s--", label="Predicted", color="#FF5722",
            linewidth=2, markersize=7)

    if gt_bpm:
        ax.plot(x, gt_bpm, "o-", label="Ground Truth", color="#2196F3",
                linewidth=2, markersize=7)
        ax.fill_between(x, predictions, gt_bpm, alpha=0.12, color="#FF5722")

    ax.set_xlabel("Window Number")
    ax.set_ylabel("Heart Rate (BPM)")
    ax.set_title("Heart Rate Estimation Results")
    ax.set_xticks(x)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(str(save_path), bbox_inches="tight")
    plt.close(fig)


def _generate_signal_chart(dirs: dict, save_path: Path) -> None:
    """Generate raw vs wavelet signal comparison for first window."""
    raw_files = sorted(dirs["signals"].glob("*.npy"))
    wav_files = sorted(dirs["wavelet_signals"].glob("*.npy"))

    if not raw_files or not wav_files:
        return

    raw = np.load(str(raw_files[0]))
    wav = np.load(str(wav_files[0]))

    fig, ax = plt.subplots(figsize=(10, 4), dpi=100)
    t = np.arange(len(raw))
    ax.plot(t, raw, alpha=0.5, label="Raw Signal", linewidth=0.8)
    ax.plot(t, wav, label="Wavelet Denoised", linewidth=1.2, color="#FF5722")
    ax.set_xlabel("Sample")
    ax.set_ylabel("Amplitude")
    ax.set_title("Signal Comparison (Window 1)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(save_path), bbox_inches="tight")
    plt.close(fig)


def _save_prediction_csv(
    predictions: list, gt_bpm: list | None, save_path: Path,
) -> None:
    """Save prediction results as CSV."""
    import csv

    with open(save_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["Window", "Prediction"]
        if gt_bpm:
            header.extend(["GroundTruth", "AbsoluteError"])
        writer.writerow(header)

        for i, pred in enumerate(predictions):
            row = [i + 1, f"{pred:.4f}"]
            if gt_bpm and i < len(gt_bpm):
                row.append(f"{gt_bpm[i]:.4f}")
                row.append(f"{abs(pred - gt_bpm[i]):.4f}")
            writer.writerow(row)
