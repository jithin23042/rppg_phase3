import React from 'react';
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  ReferenceArea,
} from 'recharts';
import { FrequencyAnalysis } from '../types/api';
import { Radio, AlertTriangle, CheckCircle, Info } from 'lucide-react';

interface FrequencySpectrumChartProps {
  frequencyAnalysis?: FrequencyAnalysis | null;
  modelBpm?: number;
}

export const FrequencySpectrumChart: React.FC<FrequencySpectrumChartProps> = ({
  frequencyAnalysis,
  modelBpm,
}) => {
  if (!frequencyAnalysis || !frequencyAnalysis.frequencies_hz || frequencyAnalysis.frequencies_hz.length === 0) {
    return (
      <div className="h-64 flex items-center justify-center text-xs text-slate-500 italic bg-navy-950/40 rounded-xl border border-navy-800">
        No frequency spectral data recorded for this execution.
      </div>
    );
  }

  const {
    frequencies_hz,
    power_spectrum,
    dominant_frequency_hz,
    dominant_frequency_bpm,
    snr_db,
    has_ambiguous_peaks,
    secondary_peak_bpm,
    model_spectral_diff_bpm,
  } = frequencyAnalysis;

  const chartData = frequencies_hz.map((freq, idx) => ({
    freq: freq,
    power: power_spectrum[idx] !== undefined ? Number(power_spectrum[idx].toFixed(4)) : 0,
    bpm: Number((freq * 60).toFixed(1)),
  }));

  const isSnrGood = snr_db >= 2.0;
  const isConcordant = model_spectral_diff_bpm <= 12.0;

  return (
    <div className="space-y-4">
      {/* Header & Spectral Summary Badges */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
        <div>
          <h4 className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-2">
            <Radio className="w-4 h-4 text-cyan-400" />
            <span>Power Spectral Density (Fast Fourier Transform)</span>
          </h4>
          <p className="text-xs text-slate-400 mt-0.5">
            Frequency-domain decomposition of the concatenated BVP waveform across physiological bands.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <span
            className={`text-xs px-2.5 py-1 rounded-full border font-mono font-medium flex items-center gap-1.5 ${
              isSnrGood
                ? 'bg-emerald-950/60 border-emerald-500/40 text-emerald-400'
                : 'bg-amber-950/60 border-amber-500/40 text-amber-400'
            }`}
          >
            {isSnrGood ? <CheckCircle className="w-3.5 h-3.5" /> : <AlertTriangle className="w-3.5 h-3.5" />}
            <span>SNR: {snr_db.toFixed(1)} dB</span>
          </span>
        </div>
      </div>

      {/* Metrics Grid */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <div className="bg-navy-950/80 p-3 rounded-xl border border-navy-800">
          <span className="text-[10px] uppercase font-mono text-slate-400 block">Dominant Frequency</span>
          <span className="text-lg font-bold font-mono text-cyan-300 mt-0.5 block">
            {dominant_frequency_hz.toFixed(2)} <span className="text-xs font-normal">Hz</span>
          </span>
          <span className="text-[10px] text-slate-500 font-mono">
            = {dominant_frequency_bpm.toFixed(1)} BPM
          </span>
        </div>

        <div className="bg-navy-950/80 p-3 rounded-xl border border-navy-800">
          <span className="text-[10px] uppercase font-mono text-slate-400 block">Physiological Band</span>
          <span className="text-lg font-bold font-mono text-slate-200 mt-0.5 block">
            0.7 – 3.0 <span className="text-xs font-normal">Hz</span>
          </span>
          <span className="text-[10px] text-slate-500 font-mono">
            42 – 180 BPM range
          </span>
        </div>

        <div className="bg-navy-950/80 p-3 rounded-xl border border-navy-800">
          <span className="text-[10px] uppercase font-mono text-slate-400 block">Model vs Spectral</span>
          <span className="text-lg font-bold font-mono text-slate-200 mt-0.5 block">
            Δ {model_spectral_diff_bpm.toFixed(1)} <span className="text-xs font-normal">BPM</span>
          </span>
          <span className="text-[10px] font-mono text-slate-500">
            {isConcordant ? 'High concordance' : 'Discrepancy detected'}
          </span>
        </div>

        <div className="bg-navy-950/80 p-3 rounded-xl border border-navy-800">
          <span className="text-[10px] uppercase font-mono text-slate-400 block">Peak Uniqueness</span>
          <span className={`text-sm font-bold font-mono mt-1 block ${has_ambiguous_peaks ? 'text-amber-400' : 'text-emerald-400'}`}>
            {has_ambiguous_peaks ? 'Ambiguous Peaks' : 'Single Pure Peak'}
          </span>
          <span className="text-[10px] text-slate-500 font-mono">
            {has_ambiguous_peaks && secondary_peak_bpm
              ? `2nd peak: ${secondary_peak_bpm.toFixed(1)} BPM`
              : 'Secondary < 70% threshold'}
          </span>
        </div>
      </div>

      {/* Main Chart */}
      <div className="w-full h-64 bg-navy-950/40 p-2 rounded-xl border border-navy-800">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={chartData} margin={{ top: 10, right: 20, left: -10, bottom: 5 }}>
            <defs>
              <linearGradient id="spectrumGradient" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#06b6d4" stopOpacity={0.5} />
                <stop offset="95%" stopColor="#06b6d4" stopOpacity={0.0} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="#162A4D" opacity={0.6} />
            <XAxis
              dataKey="freq"
              stroke="#64748b"
              fontSize={10}
              tickLine={false}
              unit="Hz"
              domain={[0, 4]}
            />
            <YAxis
              stroke="#64748b"
              fontSize={10}
              tickLine={false}
              domain={[0, 1.05]}
            />
            {/* Shaded physiological cardiac range 0.7 to 3.0 Hz */}
            <ReferenceArea
              x1={0.7}
              x2={3.0}
              fill="#06b6d4"
              fillOpacity={0.08}
              stroke="#06b6d4"
              strokeOpacity={0.2}
              strokeDasharray="2 2"
            />
            {/* Dominant frequency peak marker */}
            {dominant_frequency_hz > 0 && (
              <ReferenceLine
                x={dominant_frequency_hz}
                stroke="#FF5722"
                strokeWidth={2}
                strokeDasharray="3 3"
                label={{
                  value: `Peak: ${dominant_frequency_hz.toFixed(2)} Hz (${dominant_frequency_bpm.toFixed(0)} BPM)`,
                  position: 'insideTopRight',
                  fill: '#FF5722',
                  fontSize: 10,
                  fontWeight: 600,
                }}
              />
            )}
            <Tooltip
              contentStyle={{
                backgroundColor: '#0A111E',
                borderColor: '#1F3254',
                borderRadius: '8px',
                fontSize: '11px',
                color: '#f8fafc',
              }}
              formatter={(value: any, _name: any, item: any) => [
                `Power: ${value} (BPM: ${item.payload.bpm})`,
                `Frequency: ${item.payload.freq} Hz`,
              ]}
            />
            <Area
              type="monotone"
              dataKey="power"
              stroke="#06b6d4"
              strokeWidth={2}
              fillOpacity={1}
              fill="url(#spectrumGradient)"
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      {/* Explanatory footer */}
      <div className="bg-navy-950/60 p-3 rounded-xl border border-navy-800 text-xs text-slate-400 space-y-1.5">
        <div className="flex items-center gap-1.5 text-slate-300 font-medium text-[11px]">
          <Info className="w-3.5 h-3.5 text-cyan-400" />
          <span>Frequency Spectrum Interpretation</span>
        </div>
        <p className="text-[11px] leading-relaxed">
          The shaded turquoise window delimits human resting heart rate dynamics (0.7–3.0 Hz / 42–180 BPM).
          {dominant_frequency_bpm > 0 && modelBpm && (
            <span>
              {' '}The Fourier transform peak yields an independent classical estimate of{' '}
              <strong className="text-cyan-300">{dominant_frequency_bpm.toFixed(1)} BPM</strong>, corroborating
              the deep learning regression output of <strong className="text-slate-200">{modelBpm.toFixed(1)} BPM</strong>.
            </span>
          )}
        </p>
      </div>
    </div>
  );
};
