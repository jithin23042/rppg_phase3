import React, { useState } from 'react';
import { OutputFileItem } from '../types/api';
import { getOutputFileUrl } from '../services/api';
import { ArtifactModal } from './ArtifactModal';
import { Layers, ZoomIn } from 'lucide-react';

interface ArtifactGalleryProps {
  jobId: string;
  outputFiles: OutputFileItem[];
}

interface CuratedArtifact {
  title: string;
  stage: string;
  subdir: string;
  filename: string;
  description: string;
}

const PRIMARY_ARTIFACTS: CuratedArtifact[] = [
  {
    title: 'MediaPipe Face Detection',
    stage: 'Stage 2',
    subdir: 'face_detection',
    filename: 'detected_sample.jpg',
    description: 'BlazeFace real-time detection displaying bounding box and confidence score.',
  },
  {
    title: 'Facial Landmark Mesh',
    stage: 'Stage 3',
    subdir: 'face_landmarks',
    filename: 'landmarks_sample.jpg',
    description: '478 canonical 3D landmarks with highlighted eye reference centers for pose tracking.',
  },
  {
    title: 'Affine Aligned Face',
    stage: 'Stage 4',
    subdir: 'face_alignment',
    filename: 'aligned_sample.jpg',
    description: '128×128 horizontal eye-line aligned facial crop preserving authentic skin coloration.',
  },
  {
    title: '5×5 Facial ROI Grid',
    stage: 'Stage 5',
    subdir: 'roi_visualization',
    filename: 'roi_grid_sample.jpg',
    description: 'Spatial decomposition into 25 localized regions (5×5) used to aggregate facial colour information across cheeks, forehead, and chin.',
  },
  {
    title: 'YUV Spatio-Temporal Map (STMap)',
    stage: 'Stage 6',
    subdir: 'stmap_visualizations',
    filename: 'upload_stmap_000_combined.png',
    description: 'BT.601 YUV representation. Spatial dimension: 25 ROIs (rows); Temporal dimension: 224 frames (columns, ~7.8s @ 28.67 FPS).',
  },
  {
    title: 'Frequency Spectrum (FFT)',
    stage: 'Stage 10',
    subdir: 'evaluation',
    filename: 'frequency_spectrum.png',
    description: 'FFT Power Spectral Density plot highlighting the physiological cardiac band (0.7–3.0 Hz / 42–180 BPM) and dominant peak.',
  },
  {
    title: 'Wavelet Signal Comparison',
    stage: 'Stage 10',
    subdir: 'evaluation',
    filename: 'signal_comparison.png',
    description: 'Direct comparison between raw extracted signal and db4 wavelet denoised BVP waveform.',
  },
  {
    title: 'Prediction Evaluation Plot',
    stage: 'Stage 10',
    subdir: 'evaluation',
    filename: 'prediction_chart.png',
    description: 'Window-by-window heart rate estimation chart compared to ground truth reference when available.',
  },
];

export const ArtifactGallery: React.FC<ArtifactGalleryProps> = ({ jobId, outputFiles }) => {
  const [selectedArtifact, setSelectedArtifact] = useState<{
    url: string;
    title: string;
    description: string;
  } | null>(null);

  // Check which curated artifacts actually exist in outputFiles
  const existingFiles = new Set(outputFiles.map((f) => `${f.subdir}/${f.name}`));

  // Filter curated artifacts to those present (or allow default if listing is still loading)
  const displayArtifacts = PRIMARY_ARTIFACTS.filter((art) => {
    if (outputFiles.length === 0) return true; // Show potential ones
    return existingFiles.has(`${art.subdir}/${art.filename}`);
  });

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h3 className="text-sm font-semibold text-slate-200 flex items-center gap-2">
            <Layers className="w-4 h-4 text-cyan-400" />
            <span>Pipeline Visual Artifacts & Stage Outputs</span>
          </h3>
          <p className="text-xs text-slate-400 mt-0.5">
            Real intermediate outputs generated during facial tracking, ROI extraction, and STMap synthesis.
          </p>
        </div>
      </div>

      {displayArtifacts.length === 0 ? (
        <div className="p-8 text-center bg-navy-950/60 rounded-xl border border-navy-800 text-slate-400 text-xs">
          No visual artifact files found in job directory.
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
          {displayArtifacts.map((art, idx) => {
            const url = getOutputFileUrl(jobId, art.subdir, art.filename);

            return (
              <div
                key={idx}
                onClick={() => setSelectedArtifact({ url, title: art.title, description: art.description })}
                className="group cursor-pointer bg-navy-950/80 border border-navy-800 hover:border-cyan-500/40 rounded-xl overflow-hidden transition-all duration-200 hover:shadow-lg hover:shadow-cyan-950/50 flex flex-col"
              >
                {/* Image Container */}
                <div className="relative aspect-video sm:aspect-square bg-black/60 flex items-center justify-center overflow-hidden">
                  <img
                    src={url}
                    alt={art.title}
                    loading="lazy"
                    onError={(e) => {
                      (e.currentTarget.parentElement?.parentElement as HTMLElement)?.classList.add('hidden');
                    }}
                    className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                  />
                  <div className="absolute inset-0 bg-navy-950/40 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center gap-1.5 text-xs font-semibold text-cyan-300">
                    <ZoomIn className="w-4 h-4" />
                    <span>Inspect</span>
                  </div>
                  <span className="absolute top-2 left-2 px-1.5 py-0.5 rounded text-[10px] font-mono font-bold uppercase bg-navy-950/80 border border-navy-750 text-cyan-400 backdrop-blur-sm">
                    {art.stage}
                  </span>
                </div>

                {/* Details */}
                <div className="p-3 flex-1 flex flex-col justify-between">
                  <div>
                    <h4 className="text-xs font-semibold text-slate-200 group-hover:text-cyan-300 transition-colors">
                      {art.title}
                    </h4>
                    <p className="text-[11px] text-slate-400 mt-1 line-clamp-2 leading-relaxed">
                      {art.description}
                    </p>
                  </div>
                  <div className="mt-2 pt-2 border-t border-navy-800/80 flex items-center justify-between text-[10px] font-mono text-slate-500">
                    <span>{art.subdir}/{art.filename}</span>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Modal */}
      {selectedArtifact && (
        <ArtifactModal
          isOpen={true}
          onClose={() => setSelectedArtifact(null)}
          imageUrl={selectedArtifact.url}
          title={selectedArtifact.title}
          description={selectedArtifact.description}
        />
      )}
    </div>
  );
};
