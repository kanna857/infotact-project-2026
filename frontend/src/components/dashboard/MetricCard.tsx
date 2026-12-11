import React from 'react';

interface MetricCardProps {
  label: string;
  value: string | number;
  unit?: string;
  caption?: string;
  tone?: 'default' | 'ok' | 'warn' | 'danger';
}

export const MetricCard: React.FC<MetricCardProps> = ({
  label,
  value,
  unit,
  caption,
  tone = 'default',
}) => {
  const accentColor =
    tone === 'ok'
      ? '#6ee7b7'
      : tone === 'warn'
        ? '#fcd34d'
        : tone === 'danger'
          ? '#fda4af'
          : 'var(--text-primary)';

  return (
    <div className="card">
      <div className="card-subtitle" style={{ textTransform: 'uppercase', letterSpacing: '0.05em', fontSize: 11 }}>
        {label}
      </div>
      <div>
        <span className="metric-value" style={{ color: accentColor }}>
          {value}
        </span>
        {unit && <span className="metric-unit">{unit}</span>}
      </div>
      {caption && <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>{caption}</div>}
    </div>
  );
};
