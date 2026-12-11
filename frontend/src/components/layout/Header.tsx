import React from 'react';
import { RefreshCw } from 'lucide-react';
import type { HealthStatus, NavTabId } from '../../types/simulation';

interface HeaderProps {
  activeTab: NavTabId;
  health: HealthStatus | null;
  apiOnline: boolean;
  onRefresh: () => void;
  loading: boolean;
}

const TAB_TITLES: Record<NavTabId, { title: string; subtitle: string }> = {
  overview: {
    title: 'Platform Engineering Overview',
    subtitle: 'Unified module readiness across M3 geometry, Task 17/18 aerodynamic pilot, and M2 thermal foundation',
  },
  digital_twin: {
    title: 'Interactive 3D Digital Twin Viewer',
    subtitle: 'Direct rendering of M3 synthetic blade surface export with zone inspection and camera controls',
  },
  aerodynamics: {
    title: 'Aerodynamic PINN Inspection (NACA 0012)',
    subtitle: 'Mach 0.3 | AoA 10° compressible RANS baseline — Task 17 pilot & frozen Task 18 metrics',
  },
  thermal: {
    title: '3D Transient Thermal PINN Foundation (M2)',
    subtitle: 'Verified heat-conduction operators on synthetic rectangular domain; turbine CAD & alloy pending',
  },
  geometry: {
    title: '3D Geometry & Mesh Verification (M3)',
    subtitle: 'Synthetic twisted blade mesh properties, surface zones, and bounding-box audit',
  },
  system_status: {
    title: 'Subsystem Integrity & Scientific Safeguards',
    subtitle: 'Strict provenance tracking, sealed test partition guardrails, and honest capability boundaries',
  },
};

export const Header: React.FC<HeaderProps> = ({
  activeTab,
  health,
  apiOnline,
  onRefresh,
  loading,
}) => {
  const info = TAB_TITLES[activeTab];

  return (
    <header className="top-header">
      <div className="header-meta">
        <h2>{info.title}</h2>
        <p>{info.subtitle}</p>
      </div>

      <div className="header-badges">
        <span className={`badge ${apiOnline ? 'ok' : 'warn'}`}>
          API: {apiOnline ? `v${health?.api_version ?? '0.4.0'} READ-ONLY` : 'OFFLINE FALLBACK'}
        </span>
        <span className="badge warn">SYNTHETIC DEMO GEOMETRY</span>
        <span className="badge info">SEPARATE AERO &amp; THERMAL MODULES</span>
        <button
          type="button"
          className="ctrl-btn"
          onClick={onRefresh}
          disabled={loading}
          style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}
        >
          <RefreshCw size={13} />
          <span>{loading ? 'Refreshing...' : 'Refresh API'}</span>
        </button>
      </div>
    </header>
  );
};
