import React from 'react';
import { Activity, BarChart2, BookOpen, Upload } from 'lucide-react';
import { ConnectionBadge } from './ConnectionBadge';

export type NavTab = 'analysis' | 'results' | 'methodology';

interface NavbarProps {
  activeTab: NavTab;
  onTabChange: (tab: NavTab) => void;
  hasResults: boolean;
}

export const Navbar: React.FC<NavbarProps> = ({ activeTab, onTabChange, hasResults }) => {
  return (
    <header className="sticky top-0 z-40 bg-navy-950/80 backdrop-blur-md border-b border-navy-800/80">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-16">
          {/* Logo & Project Title */}
          <div className="flex items-center gap-3">
            <div className="flex items-center justify-center w-10 h-10 rounded-lg bg-gradient-to-br from-cyan-500/20 to-blue-600/20 border border-cyan-500/30 text-cyan-400 shadow-sm shadow-cyan-950">
              <Activity className="w-5 h-5 animate-pulse-cyan text-cyan-400" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-bold text-lg tracking-tight text-slate-100">
                  Pulse<span className="text-cyan-400 font-extrabold">Vision</span>
                </span>
                <span className="text-[10px] px-1.5 py-0.5 rounded uppercase tracking-wider font-semibold bg-cyan-950/80 border border-cyan-500/30 text-cyan-400">
                  rPPG v2
                </span>
              </div>
              <p className="text-xs text-slate-400 hidden sm:block">
                Contactless Physiological Heart Rate Estimation
              </p>
            </div>
          </div>

          {/* Navigation Tabs */}
          <nav className="flex items-center gap-1 bg-navy-900/90 p-1 rounded-xl border border-navy-800">
            <button
              onClick={() => onTabChange('analysis')}
              className={`flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs sm:text-sm font-medium transition-all ${
                activeTab === 'analysis'
                  ? 'bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 shadow-sm shadow-cyan-950'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-navy-800/50'
              }`}
            >
              <Upload className="w-4 h-4" />
              <span>Analysis</span>
            </button>

            <button
              onClick={() => onTabChange('results')}
              className={`flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs sm:text-sm font-medium transition-all relative ${
                activeTab === 'results'
                  ? 'bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 shadow-sm shadow-cyan-950'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-navy-800/50'
              }`}
            >
              <BarChart2 className="w-4 h-4" />
              <span>Results</span>
              {hasResults && (
                <span className="w-1.5 h-1.5 rounded-full bg-cyan-400 animate-pulse ml-0.5" />
              )}
            </button>

            <button
              onClick={() => onTabChange('methodology')}
              className={`flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs sm:text-sm font-medium transition-all ${
                activeTab === 'methodology'
                  ? 'bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 shadow-sm shadow-cyan-950'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-navy-800/50'
              }`}
            >
              <BookOpen className="w-4 h-4" />
              <span>Methodology</span>
            </button>
          </nav>

          {/* Health Badge */}
          <div className="hidden md:flex items-center">
            <ConnectionBadge />
          </div>
        </div>
      </div>
    </header>
  );
};

