import React, { useEffect, useState } from 'react';
import { fetchHealth } from '../services/api';
import { HealthResponse } from '../types/api';
import { CheckCircle2, AlertTriangle, XCircle, RefreshCw } from 'lucide-react';

interface ConnectionBadgeProps {
  onHealthChange?: (healthy: boolean) => void;
}

export const ConnectionBadge: React.FC<ConnectionBadgeProps> = ({ onHealthChange }) => {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const checkHealth = async () => {
    try {
      setLoading(true);
      setError(null);
      const data = await fetchHealth();
      setHealth(data);
      onHealthChange?.(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Backend unreachable');
      setHealth(null);
      onHealthChange?.(false);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    checkHealth();
    const interval = setInterval(checkHealth, 20000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="flex items-center gap-2 text-xs">
      {loading && !health && !error ? (
        <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-navy-850 border border-slate-700/60 text-slate-400">
          <RefreshCw className="w-3 h-3 animate-spin text-cyan-400" />
          <span>Connecting...</span>
        </div>
      ) : health ? (
        <div className="flex items-center gap-2">
          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-emerald-950/60 border border-emerald-500/30 text-emerald-300">
            <span className="relative flex h-2 w-2">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
              <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
            </span>
            <span className="font-medium">Backend Online</span>
          </div>

          {health.model_available ? (
            <div
              className="hidden sm:flex items-center gap-1 px-2.5 py-1 rounded-full bg-navy-850 border border-cyan-500/30 text-cyan-300 font-mono"
              title={`Model checkpoint: ${health.model_path || 'best_model.pth'}`}
            >
              <CheckCircle2 className="w-3 h-3 text-cyan-400" />
              <span>Model Ready</span>
            </div>
          ) : (
            <div
              className="hidden sm:flex items-center gap-1 px-2.5 py-1 rounded-full bg-amber-950/50 border border-amber-500/30 text-amber-300 font-mono"
              title="Checkpoint not found in checkpoints/best_model.pth"
            >
              <AlertTriangle className="w-3 h-3 text-amber-400" />
              <span>Model Missing</span>
            </div>
          )}
        </div>
      ) : (
        <button
          onClick={checkHealth}
          className="flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-rose-950/60 border border-rose-500/30 text-rose-300 hover:bg-rose-900/40 transition-colors"
          title={error || 'Click to retry connection'}
        >
          <XCircle className="w-3 h-3 text-rose-400" />
          <span>Backend Offline</span>
          <RefreshCw className="w-2.5 h-2.5 ml-0.5 opacity-70" />
        </button>
      )}
    </div>
  );
};
