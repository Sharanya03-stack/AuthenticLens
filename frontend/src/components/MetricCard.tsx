import React from 'react';
import type { LucideIcon } from 'lucide-react';

interface MetricCardProps {
  title: string;
  value: string | number;
  subtitle?: string;
  icon: LucideIcon;
  tone?: 'neutral' | 'real' | 'fake' | 'inconclusive' | 'copper';
}

const ICON_TONE_MAP = {
  neutral: 'text-graphite-900 bg-ivory-100 border-stone-200',
  real: 'text-semantic-realText bg-semantic-realBg border-semantic-realBorder',
  fake: 'text-semantic-fakeText bg-semantic-fakeBg border-semantic-fakeBorder',
  inconclusive:
    'text-semantic-inconclusiveText bg-semantic-inconclusiveBg border-semantic-inconclusiveBorder',
  copper: 'text-copper-600 bg-copper-50 border-copper-100',
};

export const MetricCard: React.FC<MetricCardProps> = ({
  title,
  value,
  subtitle,
  icon: Icon,
  tone = 'neutral',
}) => {
  return (
    <div className="surface-card flex flex-col justify-between p-5 min-h-[124px]">
      <div className="flex items-start justify-between gap-3">
        <p className="text-[12.5px] font-medium text-muted-500">{title}</p>
        <div className={`rounded-md border p-1.5 ${ICON_TONE_MAP[tone]}`}>
          <Icon className="h-4 w-4" strokeWidth={1.75} />
        </div>
      </div>
      <div className="mt-3">
        <p className="text-[30px] font-semibold leading-none tracking-[-0.02em] tabular-nums text-graphite-900">
          {value}
        </p>
        {subtitle && <p className="mt-2 text-[12px] text-muted-500">{subtitle}</p>}
      </div>
    </div>
  );
};
