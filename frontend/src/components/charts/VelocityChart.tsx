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

interface VelocityChartProps {
  metrics: HistoricalMetricItem[];
}

export const VelocityChart: React.FC<VelocityChartProps> = ({ metrics }) => {
  const velocityRows = metrics
    .filter((m) => m.name.toLowerCase().includes('velocity'))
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
            <div className="card-title">Task 18 Pilot Velocity Error (m/s &amp; Relative L2)</div>
            <div className="card-subtitle">Historical 5-epoch pilot evaluation; test partition remains sealed</div>
          </div>
        </div>
        {velocityRows.length > 0 ? (
          <div style={{ width: '100%', height: 220 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={velocityRows} margin={{ top: 10, right: 16, left: 4, bottom: 8 }}>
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
                <Bar dataKey="value" fill="#38bdf8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <div className="awaiting-box">
            <strong>Awaiting validated simulation data</strong>
            <span>Historical velocity metrics unavailable from backend.</span>
          </div>
        )}
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">3D Rotor Wake &amp; Velocity Profile</div>
            <div className="card-subtitle">Requires trained 3D aerodynamic surrogate</div>
          </div>
        </div>
        <div className="awaiting-box">
          <strong>Awaiting validated simulation data</strong>
          <span>
            Task 18 pilot under-predicted NACA 0012 wake momentum recovery; 3D rotor velocity field is not yet trained.
          </span>
        </div>
      </div>
    </div>
  );
};
