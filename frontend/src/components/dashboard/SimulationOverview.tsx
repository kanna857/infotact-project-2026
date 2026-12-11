import React from 'react';
import type { GeometryMetadata } from '../../types/geometry';
import type {
  AerodynamicsStatusData,
  NavTabId,
  SimulationStatusOverview,
  ThermalStatusData,
} from '../../types/simulation';
import { MetricCard } from './MetricCard';
import { StatusCard } from './StatusCard';

interface SimulationOverviewProps {
  statusOverview: SimulationStatusOverview | null;
  geometryMeta: GeometryMetadata | null;
  aero: AerodynamicsStatusData | null;
  thermal: ThermalStatusData | null;
  onNavigate: (tab: NavTabId) => void;
}

export const SimulationOverview: React.FC<SimulationOverviewProps> = ({
  statusOverview,
  geometryMeta,
  aero,
  thermal,
  onNavigate,
}) => {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="grid-4">
        <MetricCard
          label="M3 Geometry Vertices"
          value={geometryMeta ? geometryMeta.vertex_count.toLocaleString() : '—'}
          unit={geometryMeta ? `faces: ${geometryMeta.face_count.toLocaleString()}` : undefined}
          caption="Synthetic twisted blade export"
          tone="warn"
        />
        <MetricCard
          label="Baseline CFD Cells"
          value={aero?.cfd_cell_count ? aero.cfd_cell_count.toLocaleString() : '593,208'}
          caption={aero ? `${aero.geometry} | M=${aero.mach_number} AoA=${aero.angle_of_attack_deg}°` : 'NACA 0012 baseline'}
        />
        <MetricCard
          label="Aero Coupling Status"
          value="NOT IMPLEMENTED"
          caption="Aero and Thermal PINNs run separately"
          tone="danger"
        />
        <MetricCard
          label="M2 Thermal Smoke Steps"
          value={String(thermal?.smoke_test_summary?.steps_completed ?? '5')}
          unit="steps"
          caption={`DeepXDE: ${thermal?.deepxde_status ?? 'PENDING_NOT_INSTALLED'}`}
          tone="warn"
        />
      </div>

      {statusOverview && (
        <div className="grid-2">
          <StatusCard subsystem={statusOverview.geometry} />
          <StatusCard subsystem={statusOverview.aerodynamics} />
          <StatusCard subsystem={statusOverview.thermal} />
          <StatusCard subsystem={statusOverview.coupling} />
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">Platform Readiness &amp; Navigation</div>
            <div className="card-subtitle">
              {statusOverview?.readiness_note ??
                'All subsystem statuses reflect verified software engineering state without unvalidated physical claims.'}
            </div>
          </div>
          <button type="button" className="ctrl-btn active" onClick={() => onNavigate('digital_twin')}>
            Open 3D Digital Twin Viewer
          </button>
        </div>

        <table className="data-table">
          <thead>
            <tr>
              <th>Module</th>
              <th>Current Artifact</th>
              <th>Operational Boundary</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>3D Blade Geometry (M3)</td>
              <td className="mono">{geometryMeta?.source_artifact ?? 'results/geometry/processed/synthetic_blade_frontend.json'}</td>
              <td>Synthetic procedural surface demonstration only — not turbine CAD.</td>
            </tr>
            <tr>
              <td>Aerodynamics (Task 17/18)</td>
              <td className="mono">naca0012_cell_data.csv (Mach 0.3, AoA 10°)</td>
              <td>5-epoch pilot evaluated; test partition sealed; under-predicted Cp &amp; wake.</td>
            </tr>
            <tr>
              <td>Thermal PINN (M2)</td>
              <td className="mono">results/experiments/m2_thermal_smoke/smoke_summary.json</td>
              <td>Analytically verified 3D rectangular conduction; real turbine blade pending.</td>
            </tr>
            <tr>
              <td>Aero-Thermal Coupling</td>
              <td className="mono">N/A (interface/ unimplemented)</td>
              <td>No conjugate heat-transfer (CHT) coupling implemented.</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
};
