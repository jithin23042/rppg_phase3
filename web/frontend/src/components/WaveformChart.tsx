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
} from 'recharts';
import { SignalData } from '../types/api';
import { Waves, Sparkles } from 'lucide-react';

interface WaveformChartProps {
  signalData: SignalData;
}

export const WaveformChart: React.FC<WaveformChartProps> = ({ signalData }) => {
  const [selectedWindow, setSelectedWindow] = useState<number>(0);

  const rawWindows = signalData.raw || [];
  const waveletWindows = signalData.wavelet || [];
  const totalWindowsAvailable = Math.min(rawWindows.length, waveletWindows.length);

  if (totalWindowsAvailable === 0) {
    return (
      <div className="h-64 flex items-center justify-center text-xs text-slate-500 italic">
        No waveform sequence data available in result payload.
      </div>
    );
  }

  const rawSignal = rawWindows[selectedWindow] || [];
  const waveletSignal = waveletWindows[selectedWindow] || [];

  const chartData = rawSignal.map((rawVal, idx) => ({
    frame: idx,
    raw: Number(rawVal.toFixed(4)),
    wavelet: waveletSignal[idx] !== undefined ? Number(waveletSignal[idx].toFixed(4)) : null,
  }));

  return (
    <div className="space-y-4">
      {/* Controls & Window selection */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-xs text-slate-400">
          <Waves className="w-4 h-4 text-cyan-400" />
          <span>224-Sample Physiological Blood Volume Pulse (BVP) Waveform</span>
        </div>

        {totalWindowsAvailable > 1 && (
          <div className="flex items-center gap-1.5 bg-navy-950 p-1 rounded-lg border border-navy-800 text-xs">
            <span className="text-slate-400 text-[11px] px-2">Window:</span>
            {Array.from({ length: totalWindowsAvailable }).map((_, idx) => (
              <button
                key={idx}
                onClick={() => setSelectedWindow(idx)}
                className={`px-2.5 py-1 rounded text-xs font-mono font-medium transition-all ${
                  selectedWindow === idx
                    ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                #{idx + 1}
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Chart */}
      <div className="w-full h-64">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={chartData} margin={{ top: 10, right: 15, left: -15, bottom: 5 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#162A4D" opacity={0.6} />
            <XAxis
              dataKey="frame"
              stroke="#64748b"
              fontSize={10}
              tickLine={false}
              unit="f"
            />
            <YAxis
              stroke="#64748b"
              fontSize={10}
              tickLine={false}
              domain={['auto', 'auto']}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: '#0A111E',
                borderColor: '#1F3254',
                borderRadius: '8px',
                fontSize: '11px',
                color: '#f8fafc',
              }}
            />
            <Legend
              verticalAlign="top"
              height={32}
              wrapperStyle={{ fontSize: '11px', color: '#94a3b8' }}
            />

            <Line
              type="monotone"
              dataKey="raw"
              name="Raw Extracted Signal (Stage 7)"
              stroke="#64748b"
              strokeWidth={1}
              dot={false}
              opacity={0.7}
            />

            <Line
              type="monotone"
              dataKey="wavelet"
              name="Wavelet Denoised (Stage 8 db4)"
              stroke="#06b6d4"
              strokeWidth={2}
              dot={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="flex items-center gap-2 text-[11px] text-slate-400 bg-navy-950/60 p-2.5 rounded-lg border border-navy-800">
        <Sparkles className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
        <span>
          Discrete Wavelet Transform (<code className="text-cyan-300 font-mono">db4</code>) attenuates high-frequency sensor noise while preserving the hemodynamic cardiac systolic pulse peak.
        </span>
      </div>
    </div>
  );
};

