import React from 'react';
import { AlertTriangle } from 'lucide-react';

interface GeometryWarningProps {
  message: string;
  dataSourceMode?: 'backend_m3_export' | 'local_fallback';
  variant?: 'warn' | 'danger';
}

export const GeometryWarning: React.FC<GeometryWarningProps> = ({
  message,
  dataSourceMode,
  variant = 'warn',
}) => {
  return (
    <div className={`warning-banner ${variant === 'danger' ? 'danger' : ''}`} role="status">
      <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
      <div>
        <strong>{message}</strong>
        <span>
          {dataSourceMode === 'local_fallback'
            ? 'Backend /api/geometry/mesh is offline; displaying local procedural fallback placeholder geometry only.'
            : 'Loaded M3 procedural surface mesh (synthetic_meters_demo). Not derived from turbine CAD or coupled CHT.'}
        </span>
      </div>
    </div>
  );
};
