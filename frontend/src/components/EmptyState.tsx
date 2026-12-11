import React from 'react';
import type { LucideIcon } from 'lucide-react';

interface EmptyStateProps {
  icon: LucideIcon;
  title: string;
  description: string;
  actions?: React.ReactNode;
}

export const EmptyState: React.FC<EmptyStateProps> = ({
  icon: Icon,
  title,
  description,
  actions,
}) => {
  return (
    <div className="surface-card px-6 py-12 text-center">
      <div className="mx-auto mb-3.5 flex h-11 w-11 items-center justify-center rounded-lg border border-stone-200 bg-ivory-100 text-muted-500">
        <Icon className="h-5 w-5" strokeWidth={1.75} />
      </div>
      <h3 className="text-[15px] font-semibold text-graphite-900">{title}</h3>
      <p className="mx-auto mt-1.5 max-w-md text-[13.5px] text-muted-500 leading-relaxed">
        {description}
      </p>
      {actions && <div className="mt-5 flex flex-wrap items-center justify-center gap-2.5">{actions}</div>}
    </div>
  );
};
