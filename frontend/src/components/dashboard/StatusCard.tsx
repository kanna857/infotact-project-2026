import React from 'react';
import type { SubsystemStatus } from '../../types/simulation';

interface StatusCardProps {
  subsystem: SubsystemStatus;
}

export const StatusCard: React.FC<StatusCardProps> = ({ subsystem }) => {
  const badgeClass =
    subsystem.status.includes('NOT IMPLEMENTED')
      ? 'danger'
      : subsystem.physically_validated
        ? 'ok'
        : 'warn';

  return (
    <div className="card">
      <div className="card-header">
        <div className="card-title">{subsystem.subsystem}</div>
        <span className={`badge ${badgeClass}`}>{subsystem.status}</span>
      </div>
      <div style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>{subsystem.summary}</div>
      <div style={{ display: 'flex', gap: 10, fontSize: 11.5, color: 'var(--text-muted)' }}>
        <span>Software Ready: {subsystem.software_ready ? 'Yes' : 'No'}</span>
        <span>•</span>
        <span>Physically Validated: {subsystem.physically_validated ? 'Yes' : 'No'}</span>
      </div>
    </div>
  );
};
