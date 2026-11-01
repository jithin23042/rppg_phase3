import React, { useState } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
} from 'recharts';

interface TimelinePoint {
  window_index: number;
  start_sec: number;
  end_sec: number;
  bpm: number;
  snr_db: number;
  quality: string;
  prominence: number;
  is_boundary: boolean;
}

interface SlidingWindowSpectral {
  median_bpm: number;
  mean_bpm: number;
  std_bpm: number;
  mean_snr_db: number;
  overall_quality: string;
  window_count: number;
  timeline: TimelinePoint[];
}

interface PredictionsChartProps {
  predictions: number[];
  groundTruth?: number[] | null;
  averageBpm: number;
  isCollapsed?: boolean;
  variance?: number;
  slidingWindowSpectral?: SlidingWindowSpectral | null;
  selectedEstimator?: string;
}

export const PredictionsChart: React.FC<PredictionsChartProps> = ({
  predictions,
  groundTruth,
  averageBpm,
  isCollapsed,
  variance,
  slidingWindowSpectral,
  selectedEstimator = 'spectral',
}) => {
  const hasSpectralTimeline = Boolean(
    slidingWindowSpectral?.timeline && slidingWindowSpectral.timeline.length > 0
  );

  const [activeView, setActiveView] = useState<'spectral' | 'neural'>(
    hasSpectralTimeline && (selectedEstimator === 'spectral' || isCollapsed)
      ? 'spectral'
      : 'neural'
  );

  // Neural window data (per 224-frame window)
  const neuralData = predictions.map((pred, idx) => {
    const item: Record<string, any> = {
      window: `W${idx + 1}`,
      windowIndex: idx + 1,
      predicted: Number(pred.toFixed(2)),
    };
    if (groundTruth && groundTruth[idx] !== undefined) {
      item.groundTruth = Number(groundTruth[idx].toFixed(2));
      item.error = Number(Math.abs(pred - groundTruth[idx]).toFixed(2));
    }
    return item;
  });

  // Spectral timeline data (8s sliding window, 2s step)
  const spectralData = (slidingWindowSpectral?.timeline || []).map((pt) => ({
    timeLabel: `${pt.start_sec.toFixed(0)}s`,
    window: `T+${pt.start_sec.toFixed(0)}s`,
    bpm: Number(pt.bpm.toFixed(1)),
    snr_db: Number(pt.snr_db.toFixed(1)),
    quality: pt.quality,
    isBoundary: pt.is_boundary,
  }));

  return (
    <div className="w-full space-y-3">
      {/* View Toggle Bar */}
      {hasSpectralTimeline && (
        <div className="flex items-center justify-between bg-navy-950/70 p-2 rounded-xl border border-navy-800">
          <div className="flex items-center gap-2">
            <button
              onClick={() => setActiveView('spectral')}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                activeView === 'spectral'
                  ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/50 shadow-sm'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Optical Spectral Timeline ({spectralData.length} windows)
            </button>
            <button
              onClick={() => setActiveView('neural')}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                activeView === 'neural'
                  ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/50 shadow-sm'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Neural Regression ({predictions.length} windows)
            </button>
          </div>

          <div className="text-[11px] font-mono text-slate-400 pr-2">
            Active view:{' '}
            <span className="text-cyan-400 font-bold">
              {activeView === 'spectral' ? 'Sliding Spectral FFT' : 'Deep Learning Regression'}
            </span>
          </div>
        </div>
      )}

      {/* Model Collapse Warning Banner */}
      {activeView === 'neural' && isCollapsed && (
        <div className="p-2.5 rounded-lg bg-rose-950/40 border border-rose-500/30 flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
          <span className="text-rose-300 flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-rose-500 animate-pulse" />
            <span>Degenerate Model Output:</span>
            <span className="text-rose-200">~72.5 BPM constant across all windows</span>
          </span>
          <span className="text-slate-400">
            Window Variance: {variance !== undefined ? variance.toFixed(6) : '<0.0001'} BPM²
          </span>
        </div>
      )}

      {/* Spectral Timeline Info */}
      {activeView === 'spectral' && slidingWindowSpectral && (
        <div className="p-2.5 rounded-lg bg-cyan-950/40 border border-cyan-500/30 flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
          <span className="text-cyan-300 flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse" />
            <span>Sliding-Window Optical Estimation:</span>
            <span className="text-slate-200">
              Median {slidingWindowSpectral.median_bpm.toFixed(1)} BPM • Mean{' '}
              {slidingWindowSpectral.mean_bpm.toFixed(1)} BPM • SD{' '}
              {slidingWindowSpectral.std_bpm.toFixed(1)} BPM
            </span>
          </span>
          <span className="text-slate-400">
            Mean SNR: {slidingWindowSpectral.mean_snr_db.toFixed(1)} dB ({slidingWindowSpectral.overall_quality})
          </span>
        </div>
      )}

      {/* Chart Canvas */}
      <div className="w-full h-72">
        <ResponsiveContainer width="100%" height="100%">
          {activeView === 'spectral' && hasSpectralTimeline ? (
            <LineChart data={spectralData} margin={{ top: 10, right: 20, left: -10, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#162A4D" opacity={0.6} />
              <XAxis dataKey="window" stroke="#64748b" fontSize={11} tickLine={false} />
              <YAxis stroke="#64748b" fontSize={11} tickLine={false} domain={['auto', 'auto']} unit=" bpm" />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0A111E',
                  borderColor: '#1F3254',
                  borderRadius: '8px',
                  fontSize: '12px',
                  color: '#f8fafc',
                }}
                formatter={(value: any, name: any) => [
                  `${Number(value).toFixed(1)} ${name === 'bpm' ? 'BPM' : 'dB'}`,
                  name === 'bpm' ? 'Spectral Pulse' : 'SNR',
                ]}
              />
              <Legend verticalAlign="top" height={36} wrapperStyle={{ fontSize: '12px', color: '#94a3b8' }} />
              {slidingWindowSpectral && (
                <ReferenceLine
                  y={slidingWindowSpectral.median_bpm}
                  stroke="#22d3ee"
                  strokeDasharray="4 4"
                  strokeOpacity={0.7}
                  label={{
                    value: `Median: ${slidingWindowSpectral.median_bpm.toFixed(1)} BPM`,
                    fill: '#22d3ee',
                    fontSize: 10,
                    position: 'insideTopRight',
                  }}
                />
              )}
              <Line
                type="monotone"
                dataKey="bpm"
                name="Spectral Optical Pulse (BPM)"
                stroke="#22d3ee"
                strokeWidth={2.5}
                dot={{ r: 3, fill: '#22d3ee', stroke: '#070D18', strokeWidth: 1.5 }}
                activeDot={{ r: 5, fill: '#67e8f9' }}
              />
            </LineChart>
          ) : (
            <LineChart data={neuralData} margin={{ top: 10, right: 20, left: -10, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#162A4D" opacity={0.6} />
              <XAxis dataKey="window" stroke="#64748b" fontSize={11} tickLine={false} />
              <YAxis stroke="#64748b" fontSize={11} tickLine={false} domain={['auto', 'auto']} unit=" bpm" />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0A111E',
                  borderColor: '#1F3254',
                  borderRadius: '8px',
                  fontSize: '12px',
                  color: '#f8fafc',
                }}
              />
              <Legend verticalAlign="top" height={36} wrapperStyle={{ fontSize: '12px', color: '#94a3b8' }} />

              <ReferenceLine
                y={averageBpm}
                stroke="#22d3ee"
                strokeDasharray="4 4"
                strokeOpacity={0.6}
                label={{
                  value: `Mean: ${averageBpm.toFixed(1)} BPM`,
                  fill: '#22d3ee',
                  fontSize: 10,
                  position: 'insideTopRight',
                }}
              />

              <Line
                type="monotone"
                dataKey="predicted"
                name="Neural Regression BPM"
                stroke="#22d3ee"
                strokeWidth={2.5}
                dot={{ r: 4, fill: '#22d3ee', stroke: '#070D18', strokeWidth: 2 }}
                activeDot={{ r: 6, fill: '#67e8f9' }}
              />

              {groundTruth && (
                <Line
                  type="monotone"
                  dataKey="groundTruth"
                  name="Ground Truth"
                  stroke="#38bdf8"
                  strokeDasharray="4 4"
                  strokeWidth={2}
                  dot={{ r: 3, fill: '#38bdf8' }}
                />
              )}
            </LineChart>
          )}
        </ResponsiveContainer>
      </div>
    </div>
  );
};

