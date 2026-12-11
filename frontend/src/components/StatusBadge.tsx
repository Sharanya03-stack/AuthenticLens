import React from 'react';
import type { ModuleStatus, PredictionLabel, QualityTier } from '../types/api';

export const QualityBadge: React.FC<{ tier: QualityTier }> = ({ tier }) => {
  const styles: Record<QualityTier, string> = {
    'HIGH QUALITY': 'bg-semantic-realBg text-semantic-realText border-semantic-realBorder',
    'MEDIUM QUALITY': 'bg-semantic-infoBg text-semantic-infoText border-semantic-infoBorder',
    'LOW QUALITY': 'bg-semantic-inconclusiveBg text-semantic-inconclusiveText border-semantic-inconclusiveBorder',
  };
  const labelMap: Record<QualityTier, string> = {
    'HIGH QUALITY': 'HIGH',
    'MEDIUM QUALITY': 'MEDIUM',
    'LOW QUALITY': 'LOW',
  };
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-[11px] font-medium tracking-wide ${styles[tier]}`}
      title={tier}
    >
      <span className="h-1.5 w-1.5 rounded-full bg-current" />
      {labelMap[tier]} QUALITY
    </span>
  );
};

export const PredictionBadge: React.FC<{ prediction: PredictionLabel }> = ({ prediction }) => {
  const styles: Record<PredictionLabel, string> = {
    REAL: 'bg-semantic-realBg text-semantic-realText border-semantic-realBorder',
    DEEPFAKE: 'bg-semantic-fakeBg text-semantic-fakeText border-semantic-fakeBorder',
    INCONCLUSIVE: 'bg-semantic-inconclusiveBg text-semantic-inconclusiveText border-semantic-inconclusiveBorder',
    'MODEL NOT CONFIGURED': 'bg-ivory-200 text-muted-600 border-stone-300',
    UNAVAILABLE: 'bg-ivory-200 text-muted-600 border-stone-300',
  };
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-0.5 text-[11.5px] font-semibold tracking-wide ${styles[prediction]}`}
    >
      {prediction}
    </span>
  );
};

export const ModuleStatusBadge: React.FC<{ status: ModuleStatus }> = ({ status }) => {
  const styles: Record<ModuleStatus, string> = {
    EXECUTED: 'bg-semantic-realBg text-semantic-realText border-semantic-realBorder',
    SKIPPED: 'bg-ivory-200 text-muted-600 border-stone-300',
    NOT_AVAILABLE: 'bg-semantic-inconclusiveBg text-semantic-inconclusiveText border-semantic-inconclusiveBorder',
    FAILED: 'bg-semantic-fakeBg text-semantic-fakeText border-semantic-fakeBorder',
  };
  return (
    <span
      className={`inline-flex items-center rounded border px-2 py-0.5 font-mono text-[11px] font-medium ${styles[status]}`}
    >
      {status}
    </span>
  );
};
