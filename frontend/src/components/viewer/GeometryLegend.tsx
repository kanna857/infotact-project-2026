import React from 'react';
import { ZONE_HEX_MAP } from '../../services/geometryService';

interface GeometryLegendProps {
  zoneCounts: Record<string, number>;
  zoneAreas?: Record<string, number> | null;
  visibleZones: Record<string, boolean>;
  selectedZone: string | null;
  onSelectZone: (zone: string | null) => void;
  onToggleZone: (zone: string) => void;
}

export const GeometryLegend: React.FC<GeometryLegendProps> = ({
  zoneCounts,
  zoneAreas,
  visibleZones,
  selectedZone,
  onSelectZone,
  onToggleZone,
}) => {
  const entries = Object.entries(zoneCounts);

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <div className="card-title">Surface Zones &amp; Inspection</div>
          <div className="card-subtitle">Click a zone to highlight &amp; inspect area / faces</div>
        </div>
        {selectedZone && (
          <button
            type="button"
            className="ctrl-btn"
            onClick={() => onSelectZone(null)}
            style={{ fontSize: 11, padding: '4px 8px' }}
          >
            Reset Selection
          </button>
        )}
      </div>

      {selectedZone && (
        <div className="zone-selected-box">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <strong style={{ textTransform: 'capitalize', color: '#7dd3fc' }}>
              {selectedZone.replace(/_/g, ' ')}
            </strong>
            <span className="mono" style={{ fontSize: 11.5 }}>
              {zoneCounts[selectedZone] ?? 0} faces
            </span>
          </div>
          <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginTop: 4 }}>
            Surface Area:{' '}
            <span className="mono">
              {zoneAreas?.[selectedZone] !== undefined
                ? `${zoneAreas[selectedZone].toFixed(5)} (synthetic units²)`
                : 'Available in metadata'}
            </span>
          </div>
        </div>
      )}

      <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
        {entries.length === 0 ? (
          <div style={{ color: 'var(--text-muted)', fontSize: 12 }}>No surface zones reported.</div>
        ) : (
          entries.map(([zone, count]) => {
            const visible = visibleZones[zone] !== false;
            const isSelected = selectedZone === zone;
            const color = ZONE_HEX_MAP[zone] ?? '#7dd3fc';
            const area = zoneAreas?.[zone];
            return (
              <div
                key={zone}
                className={`zone-row ${isSelected ? 'selected' : ''}`}
              >
                <button
                  type="button"
                  className="zone-select-btn"
                  onClick={() => onSelectZone(isSelected ? null : zone)}
                  title="Highlight surface zone"
                >
                  <span className="zone-dot" style={{ backgroundColor: color }} />
                  <span style={{ textTransform: 'capitalize' }}>
                    {zone.replace(/_/g, ' ')}
                  </span>
                </button>
                <span style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <span className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                    {count}f{area !== undefined ? ` | ${area.toFixed(3)}` : ''}
                  </span>
                  <input
                    type="checkbox"
                    checked={visible}
                    onChange={() => onToggleZone(zone)}
                    title={`Toggle ${zone} visibility`}
                  />
                </span>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
};
