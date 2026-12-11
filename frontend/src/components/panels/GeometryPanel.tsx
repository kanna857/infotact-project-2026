import React from 'react';
import { MetricCard } from '../dashboard/MetricCard';
import { GeometryWarning } from '../viewer/GeometryWarning';
import type { GeometryMeshData, GeometryMetadata } from '../../types/geometry';

interface GeometryPanelProps {
  metadata: GeometryMetadata | null;
  mesh: GeometryMeshData | null;
}

export const GeometryPanel: React.FC<GeometryPanelProps> = ({ metadata, mesh }) => {
  const bb = metadata?.bounding_box ?? mesh?.bounding_box ?? null;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <GeometryWarning
        message={
          metadata?.warning_banner ??
          mesh?.frontend_placeholder_warning ??
          'SYNTHETIC DEMONSTRATION GEOMETRY — NOT REAL TURBINE CAD'
        }
        dataSourceMode={mesh?.dataSourceMode}
      />

      <div className="grid-4">
        <MetricCard
          label="Vertices"
          value={metadata ? metadata.vertex_count.toLocaleString() : mesh?.vertex_count.toLocaleString() ?? '—'}
          caption={`Provenance: ${metadata?.provenance_label ?? mesh?.provenance_label ?? 'UNKNOWN'}`}
        />
        <MetricCard
          label="Surface Faces"
          value={metadata ? metadata.face_count.toLocaleString() : mesh?.face_count.toLocaleString() ?? '—'}
          caption={`Edges: ${metadata?.edge_count?.toLocaleString() ?? 'N/A'}`}
        />
        <MetricCard
          label="Surface Area"
          value={metadata?.surface_area !== null && metadata?.surface_area !== undefined ? metadata.surface_area.toFixed(4) : '—'}
          unit={metadata?.units ?? 'synthetic_meters_demo'}
          caption={
            metadata?.enclosed_volume !== null && metadata?.enclosed_volume !== undefined
              ? `Enclosed vol: ${metadata.enclosed_volume.toFixed(5)}`
              : undefined
          }
        />
        <MetricCard
          label="Topology Checks"
          value={metadata?.is_watertight ? 'Watertight' : 'Surface Only'}
          caption={`Valid: ${String(metadata?.is_valid ?? '—')} | Manifold: ${String(metadata?.is_manifold ?? '—')}`}
          tone={metadata?.is_watertight ? 'ok' : 'warn'}
        />
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div className="card-title">Bounding Box Coordinates ({metadata?.units ?? mesh?.units ?? 'synthetic_meters_demo'})</div>
          </div>
          {bb ? (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Vector</th>
                  <th>X</th>
                  <th>Y</th>
                  <th>Z</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Minimum</td>
                  <td className="mono">{bb.min[0].toFixed(4)}</td>
                  <td className="mono">{bb.min[1].toFixed(4)}</td>
                  <td className="mono">{bb.min[2].toFixed(4)}</td>
                </tr>
                <tr>
                  <td>Maximum</td>
                  <td className="mono">{bb.max[0].toFixed(4)}</td>
                  <td className="mono">{bb.max[1].toFixed(4)}</td>
                  <td className="mono">{bb.max[2].toFixed(4)}</td>
                </tr>
                <tr>
                  <td>Extent</td>
                  <td className="mono">{bb.extent[0].toFixed(4)}</td>
                  <td className="mono">{bb.extent[1].toFixed(4)}</td>
                  <td className="mono">{bb.extent[2].toFixed(4)}</td>
                </tr>
                <tr>
                  <td>Centroid</td>
                  <td className="mono">{bb.centroid[0].toFixed(4)}</td>
                  <td className="mono">{bb.centroid[1].toFixed(4)}</td>
                  <td className="mono">{bb.centroid[2].toFixed(4)}</td>
                </tr>
              </tbody>
            </table>
          ) : (
            <div style={{ color: 'var(--text-muted)' }}>No bounding box data loaded.</div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">Surface Zone Distribution</div>
          </div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Zone Name</th>
                <th>Face Count</th>
                <th>Surface Area</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(metadata?.zone_counts ?? mesh?.surface_zones.zone_counts ?? {}).map(
                ([zone, count]) => (
                  <tr key={zone}>
                    <td style={{ textTransform: 'capitalize' }}>{zone.replace(/_/g, ' ')}</td>
                    <td className="mono">{count}</td>
                    <td className="mono">
                      {metadata?.zone_surface_areas?.[zone] !== undefined
                        ? metadata.zone_surface_areas[zone].toFixed(5)
                        : '—'}
                    </td>
                  </tr>
                ),
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
