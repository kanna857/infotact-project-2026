import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { HistoricalMetricItem } from '../../types/simulation';

interface PressureChartProps {
  metrics: HistoricalMetricItem[];
}

export const PressureChart: React.FC<PressureChartProps> = ({ metrics }) => {
  const pressureRows = metrics
    .filter((m) => m.name.toLowerCase().includes('pressure') || m.name.toLowerCase().includes('cp'))
    .map((m) => ({
      name: m.name,
      value: Number(m.value.toFixed(4)),
      unit: m.unit,
    }));

  return (
    <div className="grid-2">
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">Task 18 Pilot Pressure Error (Frozen NACA 0012 Test Audit)</div>
            <div className="card-subtitle">Observed frozen checkpoint metrics — high error indicates training incomplete</div>
          </div>
        </div>
        {pressureRows.length > 0 ? (
          <div style={{ width: '100%', height: 220 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={pressureRows} margin={{ top: 10, right: 16, left: 4, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.16)" />
                <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    background: '#0e1623',
                    border: '1px solid rgba(148,163,184,0.3)',
                    borderRadius: 8,
                    color: '#f1f5f9',
                  }}
                />
                <Bar dataKey="value" fill="#f59e0b" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <div className="awaiting-box">
            <strong>Awaiting validated simulation data</strong>
            <span>Historical pressure error summary unavailable from backend.</span>
          </div>
        )}
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">3D Turbine Blade Surface Pressure Prediction</div>
            <div className="card-subtitle">Future 3D aerodynamic PINN contour readout</div>
          </div>
        </div>
        <div className="awaiting-box">
          <strong>Awaiting validated simulation data</strong>
          <span>
            No 3D turbine pressure prediction is fabricated. Current aerodynamic dataset covers 2D NACA 0012 only.
          </span>
        </div>
      </div>
    </div>
  );
};
