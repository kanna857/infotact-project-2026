import React from 'react';
import { StatusCard } from '../dashboard/StatusCard';
import type { HealthStatus, SimulationStatusOverview } from '../../types/simulation';

interface SystemStatusPanelProps {
  health: HealthStatus | null;
  statusOverview: SimulationStatusOverview | null;
  apiOnline: boolean;
  lastError: string | null;
}

export const SystemStatusPanel: React.FC<SystemStatusPanelProps> = ({
  health,
  statusOverview,
  apiOnline,
  lastError,
}) => {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">Backend Connection &amp; Preservation Guardrails</div>
            <div className="card-subtitle">Strict separation between read-only UI inspection and research datasets</div>
          </div>
          <span className={`badge ${apiOnline ? 'ok' : 'warn'}`}>
            {apiOnline ? 'CONNECTED' : 'OFFLINE'}
          </span>
        </div>

        <table className="data-table">
          <thead>
            <tr>
              <th>Property</th>
              <th>Observed State</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>FastAPI Service</td>
              <td className="mono">
                {health ? `${health.application_name} (v${health.api_version})` : 'Unavailable'}
              </td>
            </tr>
            <tr>
              <td>Read-Only Enforcement</td>
              <td className="mono">
                {health?.read_only_mode ? 'TRUE (GET endpoints only; no training/CFD triggers)' : 'Fallback mode'}
              </td>
            </tr>
            <tr>
              <td>Task 18 Test Partition</td>
              <td>Sealed — backend never reads raw test partition rows from naca0012_cell_data.csv</td>
            </tr>
            <tr>
              <td>Last Fetch Diagnostic</td>
              <td className="mono">{lastError ?? 'No fetch errors'}</td>
            </tr>
          </tbody>
        </table>
      </div>

      {statusOverview && (
        <div className="grid-2">
          <StatusCard subsystem={statusOverview.geometry} />
          <StatusCard subsystem={statusOverview.aerodynamics} />
          <StatusCard subsystem={statusOverview.thermal} />
          <StatusCard subsystem={statusOverview.coupling} />
        </div>
      )}
    </div>
  );
};
