import type { GeometryMeshData, GeometryMetadata } from '../types/geometry';
import type {
  AerodynamicsStatusData,
  HealthStatus,
  SimulationStatusOverview,
  ThermalStatusData,
} from '../types/simulation';

const API_BASE = (import.meta.env?.VITE_API_BASE_URL as string | undefined) ?? '';

async function fetchJson<T>(path: string, timeoutMs = 8000): Promise<T> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${API_BASE}${path}`, {
      method: 'GET',
      headers: { Accept: 'application/json' },
      signal: controller.signal,
    });
    if (!response.ok) {
      let detail = `${response.status} ${response.statusText}`;
      try {
        const errBody = (await response.json()) as { detail?: string };
        if (errBody?.detail) {
          detail = `${detail}: ${errBody.detail}`;
        }
      } catch {
        // Preserve HTTP status fallback if response body is non-JSON.
      }
      throw new Error(detail);
    }
    return (await response.json()) as T;
  } finally {
    window.clearTimeout(timer);
  }
}

export const apiClient = {
  getHealth: () => fetchJson<HealthStatus>('/api/health'),
  getGeometryMetadata: () => fetchJson<GeometryMetadata>('/api/geometry'),
  getGeometryMesh: () => fetchJson<GeometryMeshData>('/api/geometry/mesh', 15000),
  getSimulationStatus: () => fetchJson<SimulationStatusOverview>('/api/simulation/status'),
  getAerodynamicsStatus: () => fetchJson<AerodynamicsStatusData>('/api/simulation/aerodynamics'),
  getThermalStatus: () => fetchJson<ThermalStatusData>('/api/simulation/thermal'),
};
