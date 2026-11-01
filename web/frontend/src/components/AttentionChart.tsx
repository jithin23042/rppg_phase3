import React, { useState } from 'react';
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
} from 'recharts';
import { Eye, Info, ShieldCheck } from 'lucide-react';
import { AttentionInfo } from '../types/api';

interface AttentionChartProps {
  attentionWeights: number[][];
  attentionInfo?: AttentionInfo;
}

export const AttentionChart: React.FC<AttentionChartProps> = ({ attentionWeights, attentionInfo }) => {
  const [selectedWindow, setSelectedWindow] = useState<number>(0);

  if (!attentionWeights || attentionWeights.length === 0) {
    return (
      <div className="h-56 flex items-center justify-center text-xs text-slate-500 italic bg-navy-950/40 rounded-xl border border-navy-800">
        No attention weight vectors recorded in pipeline output.
      </div>
    );
  }

  const weights = attentionWeights[selectedWindow] || [];
  const chartData = weights.map((weight, idx) => ({
    step: idx + 1,
    weight: Number(weight.toFixed(5)),
  }));

  return (
    <div className="space-y-4">
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
        <div>
          <h4 className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-2">
            <Eye className="w-4 h-4 text-cyan-400" />
            <span>Temporal Additive Attention Weights (56 Recurrent Steps)</span>
          </h4>
          <p className="text-xs text-slate-400 mt-0.5">
            Weights assigned by the Bahdanau-style additive attention layer to the BiLSTM temporal representations.
          </p>
        </div>

        {attentionWeights.length > 1 && (
          <div className="flex items-center gap-1 bg-navy-950 p-1 rounded-lg border border-navy-800 text-xs">
            <span className="text-slate-400 text-[10px] px-1.5">Window:</span>
            {attentionWeights.map((_, idx) => (
              <button
                key={idx}
                onClick={() => setSelectedWindow(idx)}
                className={`px-2 py-0.5 rounded text-xs font-mono font-medium transition-all ${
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

      <div className="w-full h-52 bg-navy-950/40 p-2 rounded-xl border border-navy-800">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={chartData} margin={{ top: 10, right: 15, left: -15, bottom: 5 }}>
            <defs>
              <linearGradient id="attentionGradient" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#06b6d4" stopOpacity={0.4} />
                <stop offset="95%" stopColor="#06b6d4" stopOpacity={0.0} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="#162A4D" opacity={0.5} />
            <XAxis
              dataKey="step"
              stroke="#64748b"
              fontSize={10}
              tickLine={false}
              unit="t"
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
              formatter={(value: any) => [`${value}`, 'Attention Weight αₜ']}
            />
            <Area
              type="monotone"
              dataKey="weight"
              stroke="#06b6d4"
              strokeWidth={2}
              fillOpacity={1}
              fill="url(#attentionGradient)"
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-[11px]">
        <div className="flex items-start gap-2 text-slate-400 bg-navy-950/60 p-3 rounded-lg border border-navy-800">
          <Info className="w-4 h-4 text-cyan-400 shrink-0 mt-0.5" />
          <span>
            <strong>Temporal Interpretability:</strong> Higher attention weights indicate sequence sub-intervals where systolic/diastolic blood volume pulse peaks are sharpest and least contaminated by head motion.
          </span>
        </div>

        <div className="flex items-start gap-2 text-slate-400 bg-navy-950/60 p-3 rounded-lg border border-navy-800">
          <ShieldCheck className="w-4 h-4 text-cyan-400 shrink-0 mt-0.5" />
          <span>
            <strong>Architecture Fact:</strong> {attentionInfo?.architecture_explanation || 'This model uses temporal-only attention. Spatial attention maps over the face are not fabricated because the 25 ROIs are averaged in Stage 7 before neural modeling.'}
          </span>
        </div>
      </div>
    </div>
  );
};

