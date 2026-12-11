import React from 'react';
import {
  Activity,
  Box,
  Cpu,
  Flame,
  LayoutDashboard,
  ShieldAlert,
  Wind,
} from 'lucide-react';
import type { NavTabId } from '../../types/simulation';

interface SidebarProps {
  activeTab: NavTabId;
  onSelectTab: (tab: NavTabId) => void;
  apiOnline: boolean;
}

const NAV_ITEMS: { id: NavTabId; label: string; icon: React.ReactNode }[] = [
  { id: 'overview', label: 'Overview', icon: <LayoutDashboard size={16} /> },
  { id: 'digital_twin', label: 'Digital Twin 3D', icon: <Box size={16} /> },
  { id: 'aerodynamics', label: 'Aerodynamics', icon: <Wind size={16} /> },
  { id: 'thermal', label: 'Thermal Analysis', icon: <Flame size={16} /> },
  { id: 'geometry', label: 'Geometry & Mesh', icon: <Cpu size={16} /> },
  { id: 'system_status', label: 'System Status', icon: <Activity size={16} /> },
];

export const Sidebar: React.FC<SidebarProps> = ({ activeTab, onSelectTab, apiOnline }) => {
  return (
    <aside className="sidebar">
      <div>
        <div className="brand-block">
          <div className="brand-org">Infotact Solutions</div>
          <div className="brand-title">AeroTwin M4</div>
          <div className="brand-sub">Aerodynamic &amp; Thermal Digital Twin Platform</div>
        </div>

        <nav className="nav-list" aria-label="Digital Twin Navigation">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`nav-item ${activeTab === item.id ? 'active' : ''}`}
              onClick={() => onSelectTab(item.id)}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          ))}
        </nav>
      </div>

      <div className="sidebar-footer">
        <div className="sidebar-pill">
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 4 }}>
            <span
              style={{
                width: 8,
                height: 8,
                borderRadius: '50%',
                background: apiOnline ? '#10b981' : '#f59e0b',
                display: 'inline-block',
              }}
            />
            <strong style={{ color: '#f1f5f9', fontSize: 12 }}>
              {apiOnline ? 'FastAPI Backend Online' : 'Backend Offline (Fallback)'}
            </strong>
          </div>
          <div>Read-only scientific inspector. No model training or live CFD execution.</div>
        </div>

        <div className="sidebar-pill" style={{ borderColor: 'rgba(245, 158, 11, 0.35)' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, color: '#fcd34d' }}>
            <ShieldAlert size={14} />
            <strong>M3 Synthetic Geometry</strong>
          </div>
          <div style={{ marginTop: 3 }}>Coupled aero-thermal simulation is not implemented.</div>
        </div>
      </div>
    </aside>
  );
};
