import React, { useState } from 'react';
import { VideoInfo, SampleFrameItem } from '../types/api';
import { getOutputFileUrl } from '../services/api';
import { ArtifactModal } from './ArtifactModal';
import { Film, ZoomIn, Clock, Hash, Video } from 'lucide-react';

interface SampleFramesViewerProps {
  jobId: string;
  videoInfo?: VideoInfo;
}

export const SampleFramesViewer: React.FC<SampleFramesViewerProps> = ({
  jobId,
  videoInfo,
}) => {
  const [selectedImage, setSelectedImage] = useState<{
    url: string;
    title: string;
    description: string;
  } | null>(null);

  const sampleFrames = videoInfo?.sample_frames || [];

  if (sampleFrames.length === 0) {
    return (
      <div className="p-8 text-center bg-navy-950/60 rounded-xl border border-navy-800 text-slate-400 text-xs italic">
        No sampled video frames available for this job.
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
        <div>
          <h4 className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-2">
            <Film className="w-4 h-4 text-cyan-400" />
            <span>Sampled Video Frames Timeline</span>
          </h4>
          <p className="text-xs text-slate-400 mt-0.5">
            5 frames sampled at regular intervals across the video stream to verify illumination, pose, and tracking.
          </p>
        </div>

        {videoInfo && (
          <div className="flex items-center gap-2 text-xs font-mono text-slate-400 bg-navy-950/80 px-3 py-1 rounded-lg border border-navy-800">
            <Video className="w-3.5 h-3.5 text-cyan-400" />
            <span>{videoInfo.width}×{videoInfo.height}</span>
            <span>•</span>
            <span>{videoInfo.fps.toFixed(2)} FPS</span>
            <span>•</span>
            <span>{videoInfo.duration_sec.toFixed(1)}s</span>
          </div>
        )}
      </div>

      {/* Frame cards grid */}
      <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-3">
        {sampleFrames.map((frame: SampleFrameItem, idx: number) => {
          const url = getOutputFileUrl(jobId, frame.subdir, frame.filename);
          const title = `Sample Frame #${frame.frame_index.toString().padStart(6, '0')}`;
          const description = `Captured at t = ${frame.timestamp_sec.toFixed(2)}s (${idx + 1} of ${sampleFrames.length} sampled points).`;

          return (
            <div
              key={idx}
              onClick={() => setSelectedImage({ url, title, description })}
              className="group cursor-pointer bg-navy-950/80 border border-navy-800 hover:border-cyan-500/40 rounded-xl overflow-hidden transition-all duration-200 hover:shadow-lg hover:shadow-cyan-950/50 flex flex-col"
            >
              {/* Image with zoom overlay */}
              <div className="relative aspect-video bg-black/60 flex items-center justify-center overflow-hidden">
                <img
                  src={url}
                  alt={title}
                  loading="lazy"
                  className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                />
                <div className="absolute inset-0 bg-navy-950/40 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center gap-1.5 text-xs font-semibold text-cyan-300">
                  <ZoomIn className="w-4 h-4" />
                  <span>Inspect</span>
                </div>
                <span className="absolute top-1.5 left-1.5 px-1.5 py-0.5 rounded text-[10px] font-mono font-bold bg-navy-950/80 border border-navy-750 text-cyan-400 backdrop-blur-sm">
                  #{idx + 1}
                </span>
              </div>

              {/* Timestamp & index badges */}
              <div className="p-2.5 bg-navy-900/60 flex flex-col justify-between text-xs space-y-1">
                <div className="flex items-center gap-1 text-[11px] font-mono text-slate-300">
                  <Hash className="w-3 h-3 text-cyan-400" />
                  <span>{frame.frame_index}</span>
                </div>
                <div className="flex items-center gap-1 text-[10px] font-mono text-slate-400">
                  <Clock className="w-3 h-3 text-slate-500" />
                  <span>{frame.timestamp_sec.toFixed(2)}s</span>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Modal viewer for inspected frame */}
      {selectedImage && (
        <ArtifactModal
          isOpen={true}
          onClose={() => setSelectedImage(null)}
          title={selectedImage.title}
          imageUrl={selectedImage.url}
          description={selectedImage.description}
        />
      )}
    </div>
  );
};

