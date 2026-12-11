import React from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

interface TemperatureChartProps {
  smokeSummary: Record<string, unknown> | null;
}

export const TemperatureChart: React.FC<TemperatureChartProps> = ({ smokeSummary }) => {
  const initStep = smokeSummary?.initial_step as { step?: number; total_loss?: number } | undefined;
  const finalStep = smokeSummary?.final_step as { step?: number; total_loss?: number } | undefined;

  const smokeSeries =
    initStep?.total_loss !== undefined && finalStep?.total_loss !== undefined
      ? [
          { label: `Step ${initStep.step ?? 1}`, total_loss: Number(initStep.total_loss.toFixed(6)) },
          { label: `Step ${finalStep.step ?? 5}`, total_loss: Number(finalStep.total_loss.toFixed(6)) },
        ]
      : [];

  return (
    <div className="grid-2">
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">M2 Thermal Smoke Run Loss (Synthetic Rectangular Domain)</div>
            <div className="card-subtitle">Software convergence smoke check (initial_step to final_step)</div>
          </div>
        </div>
        {smokeSeries.length > 0 ? (
          <div style={{ width: '100%', height: 220 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={smokeSeries} margin={{ top: 10, right: 16, left: 4, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.16)" />
                <XAxis dataKey="label" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} domain={['auto', 'auto']} />
                <Tooltip
                  contentStyle={{
                    background: '#0e1623',
                    border: '1px solid rgba(148,163,184,0.3)',
                    borderRadius: 8,
                    color: '#f1f5f9',
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="total_loss"
                  stroke="#10b981"
                  strokeWidth={2.5}
                  dot={{ r: 4, fill: '#10b981' }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <div className="awaiting-box">
            <strong>Awaiting validated simulation data</strong>
            <span>M2 smoke summary unavailable from backend.</span>
          </div>
        )}
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">Real Turbine Blade Temperature Transient T(x,y,z,t)</div>
            <div className="card-subtitle">Conjugate heat transfer / solid superalloy thermal response</div>
          </div>
        </div>
        <div className="awaiting-box">
          <strong>Awaiting validated simulation data</strong>
          <span>
            Thermal PINN foundation is verified on analytical sinusoidal benchmarks only; real turbine CAD, alloy properties, and cooling boundary conditions are missing.
          </span>
        </div>
      </div>
    </div>
  );
};
