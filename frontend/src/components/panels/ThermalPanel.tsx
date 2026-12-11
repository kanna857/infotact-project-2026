import React from 'react';
import { TemperatureChart } from '../charts/TemperatureChart';
import { MetricCard } from '../dashboard/MetricCard';
import { GeometryWarning } from '../viewer/GeometryWarning';
import type { ThermalStatusData } from '../../types/simulation';

interface ThermalPanelProps {
  thermal: ThermalStatusData | null;
}

export const ThermalPanel: React.FC<ThermalPanelProps> = ({ thermal }) => {
  if (!thermal) {
    return (
      <div className="card">
        <div className="awaiting-box">
          <strong>Awaiting backend thermal metadata</strong>
          <span>Ensure FastAPI backend is reachable on /api/simulation/thermal.</span>
        </div>
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <GeometryWarning message={thermal.warning_banner} variant="warn" />

      <div className="grid-4">
        <MetricCard
          label="Thermal Status"
          value={thermal.status}
          caption={thermal.benchmark_verification_status}
          tone="ok"
        />
        <MetricCard
          label="Heat Equation"
          value={thermal.heat_equation_status}
          caption={thermal.governing_equation}
        />
        <MetricCard
          label="Material &amp; BC Config"
          value={thermal.material_configuration_status}
          caption={`BC: ${thermal.boundary_condition_status} | IC: ${thermal.initial_condition_status}`}
          tone="warn"
        />
        <MetricCard
          label="DeepXDE Cross-Check"
          value={thermal.deepxde_status}
          caption="Pure PyTorch engine active"
          tone="warn"
        />
      </div>

      <TemperatureChart smokeSummary={thermal.smoke_test_summary} />

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div className="card-title">Missing Physical Inputs for Real Turbine Blade</div>
          </div>
          <ul className="bullet-list">
            {thermal.missing_physical_inputs.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">Thermal Module Boundaries &amp; Limitations</div>
          </div>
          <ul className="bullet-list">
            {thermal.limitations.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
};
