import React from 'react';
import { PressureChart } from '../charts/PressureChart';
import { VelocityChart } from '../charts/VelocityChart';
import { MetricCard } from '../dashboard/MetricCard';
import { GeometryWarning } from '../viewer/GeometryWarning';
import type { AerodynamicsStatusData } from '../../types/simulation';

interface AerodynamicsPanelProps {
  aero: AerodynamicsStatusData | null;
}

export const AerodynamicsPanel: React.FC<AerodynamicsPanelProps> = ({ aero }) => {
  if (!aero) {
    return (
      <div className="card">
        <div className="awaiting-box">
          <strong>Awaiting backend aerodynamics metadata</strong>
          <span>Ensure FastAPI backend is reachable on /api/simulation/aerodynamics.</span>
        </div>
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <GeometryWarning message={aero.warning_banner} variant="warn" />

      <div className="grid-4">
        <MetricCard
          label="Reference Geometry"
          value={aero.geometry ?? 'NACA 0012'}
          caption={aero.reference_case}
        />
        <MetricCard
          label="Mach / AoA"
          value={aero.mach_number !== null ? `M ${aero.mach_number}` : '—'}
          unit={aero.angle_of_attack_deg !== null ? `@ ${aero.angle_of_attack_deg}°` : undefined}
          caption={aero.turbulence_model ?? 'Spalart-Allmaras'}
        />
        <MetricCard
          label="Chord Length"
          value={aero.chord_m !== null ? aero.chord_m.toFixed(3) : '—'}
          unit="m"
          caption={`${(aero.cfd_cell_count ?? 593208).toLocaleString()} CFD cells`}
        />
        <MetricCard
          label="Validation Verdict"
          value={aero.status}
          caption="Pilot model; test partition sealed"
          tone="warn"
        />
      </div>

      <PressureChart metrics={aero.historical_metrics} />
      <VelocityChart metrics={aero.historical_metrics} />

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div className="card-title">Task 18 Frozen Historical Metrics</div>
          </div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Metric</th>
                <th>Value</th>
                <th>Unit</th>
                <th>Provenance</th>
              </tr>
            </thead>
            <tbody>
              {aero.historical_metrics.map((m) => (
                <tr key={m.name}>
                  <td>{m.name}</td>
                  <td className="mono">{m.value.toFixed(4)}</td>
                  <td className="mono">{m.unit}</td>
                  <td style={{ color: 'var(--text-secondary)', fontSize: 12 }}>{m.provenance}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">Documented Scientific Limitations</div>
          </div>
          <ul className="bullet-list">
            {aero.limitations.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
};
