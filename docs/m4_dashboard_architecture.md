# AeroTwin M4 — Interactive 3D Digital Twin Dashboard Architecture

**Project:** AeroTwin — Unified Aerodynamic and Thermal Digital Twin Platform  
**Organization:** Infotact Solutions  
**Milestone:** M4 — Interactive 3D Digital Twin Dashboard  

---

## 1. Purpose and Architectural Principles

Milestone 4 introduces a decoupled, read-only web inspection platform connecting a Python FastAPI service (`backend/`) with a React + TypeScript + Three.js engineering dashboard (`frontend/`). The platform visualizes verified Milestone 3 synthetic blade geometry exports alongside preserved Milestone 2 thermal foundation summaries and Task 17/18 aerodynamic pilot inspection metrics.

### Mandatory Scientific & Data Integrity Boundaries
1. **Strict Read-Only Operation:** Only `GET` endpoints are exposed (`allow_methods=["GET"]`). The dashboard cannot launch training runs, execute CFD simulations, or mutate model checkpoints.
2. **Sealed Test Partition Protection:** The backend never reads rows from `datasets/processed/naca0012_cell_data.csv` and never computes new predictions on the sealed Task 18 `test` partition. It loads static JSON summaries only.
3. **Explicit Synthetic Geometry Disclosure:** The 3D turbine blade mesh rendered in the UI originates from M3 (`results/geometry/processed/synthetic_blade_frontend.json`) and carries persistent UI warnings (`SYNTHETIC DEMONSTRATION GEOMETRY — NOT REAL TURBINE CAD`).
4. **No Coupled Aero-Thermal Claims:** Aerodynamic and thermal subsystems are tracked independently. Coupled conjugate heat transfer (`coupling`) is explicitly reported as `NOT IMPLEMENTED`.

---

## 2. Backend Architecture (`backend/app/`)

Built with FastAPI (`0.136.1`), Pydantic (`2.14.1`), and Uvicorn (`0.46.0`):

```
backend/
├── requirements.txt
├── app/
│   ├── __init__.py
│   ├── config.py                # BackendSettings paths & CORS configuration
│   ├── main.py                  # FastAPI app factory with read-only GET CORS
│   ├── routes/
│   │   ├── health.py            # GET /api/health
│   │   ├── geometry.py          # GET /api/geometry, GET /api/geometry/mesh
│   │   └── simulation.py        # GET /api/simulation/{status,aerodynamics,thermal}
│   ├── schemas/
│   │   ├── geometry.py          # GeometryMetadataResponse, GeometryMeshResponse
│   │   └── simulation.py        # HealthResponse, SimulationStatusResponse, Aero/Thermal
│   └── services/
│       ├── geometry_service.py  # Loads M3 processed/metadata JSON exports strictly
│       └── simulation_service.py# Aggregates Task 17/18 and M2 JSON summaries
└── tests/
    ├── test_health.py
    ├── test_geometry.py
    └── test_simulation.py
```

### API Endpoints

| Method | Route | Source Artifacts Read | Behavior on Error |
|---|---|---|---|
| `GET` | `/api/health` | Application state | Returns API version (`0.4.0`) and `read_only_mode: true` |
| `GET` | `/api/geometry` | `results/geometry/processed/synthetic_blade_frontend.json`, `results/geometry/metadata/geometry_metrics.json` | `404` if missing; `422` if JSON invalid |
| `GET` | `/api/geometry/mesh` | `results/geometry/processed/synthetic_blade_frontend.json` | Validates vertex/face/normal arrays; `404` or `422` |
| `GET` | `/api/simulation/status` | Dynamic subsystem summary | Returns honest module states (`READY — SYNTHETIC GEOMETRY`, `PILOT — VALIDATION REQUIRED`, `FOUNDATION VERIFIED — REAL CASE PENDING`, `NOT IMPLEMENTED`) |
| `GET` | `/api/simulation/aerodynamics` | `naca0012_m03_aoa10_metadata.json`, Task 17 `post_training_evaluation.json`, Task 18 JSON metrics | Reports Mach 0.3, AoA 10°, Task 18 error figures, and documented limitations |
| `GET` | `/api/simulation/thermal` | `results/experiments/m2_thermal_smoke/smoke_summary.json` | Reports synthetic domain heat-conduction verification and missing blade inputs |

---

## 3. Frontend Architecture (`frontend/src/`)

Built with React (`19.0.0`), TypeScript (`5.7.2`), Vite (`6.4.6`), Three.js (`0.173.0`), `@react-three/fiber` (`9.0.0`), `@react-three/drei` (`10.0.0`), Recharts, and Lucide Icons:

```
frontend/src/
├── App.tsx                                    # 6-tab navigation & backend polling state
├── main.tsx                                   # StrictMode root entrypoint
├── vite-env.d.ts                              # Vite client env types
├── types/
│   ├── geometry.ts                            # GeometryMetadata, GeometryMeshData, ViewerDisplaySettings
│   └── simulation.ts                          # Health, SimulationStatus, Aero/Thermal types
├── services/
│   ├── api.ts                                 # Read-only typed Fetch client (AbortController timeouts)
│   └── geometryService.ts                     # M3 mesh validation, BufferGeometry builders, fallback generator
├── styles/
│   ├── global.css                             # Dark aerospace slate theme tokens & typography
│   └── dashboard.css                          # Responsive workspace grid, sidebar, viewer, cards, banners
└── components/
    ├── layout/{Sidebar,Header}.tsx            # Navigation tabs & live API connectivity badges
    ├── viewer/{TurbineViewer,ViewerControls,GeometryLegend,GeometryWarning}.tsx
    ├── dashboard/{MetricCard,StatusCard,SimulationOverview}.tsx
    ├── charts/{PressureChart,VelocityChart,TemperatureChart}.tsx
    └── panels/{AerodynamicsPanel,ThermalPanel,GeometryPanel,SystemStatusPanel}.tsx
```

### 3D Rendering Pipeline (`geometryService.ts` + `TurbineViewer.tsx`)
1. Fetches the verbatim M3 export via `GET /api/geometry/mesh` (or falls back cleanly with an explicit red `LOCAL FALLBACK — BACKEND API UNAVAILABLE` alert if the API is offline).
2. `validateGeometryMeshPayload` verifies non-empty `vertices_xyz` and in-bounds triangle indices in `face_indices`.
3. `buildMeshRenderBuffers` maps per-face zone labels (`leading_edge`, `trailing_edge`, `suction_side`, `pressure_side`, `blade_root`, `blade_tip`) to vertex colors, constructs triangle-edge segments from `face_indices`, constructs outward normal segments from `face_normals`, and supports instant per-zone visibility filtering.
4. `TurbineViewer` integrates `@react-three/drei`'s `OrbitControls`, `Grid`, `axesHelper`, and `Box3` bounding-box edges with camera reset to `bounding_box.centroid`.

---

## 4. Verification & Data Preservation

- Preserved core Python packages (`src/physics/`, `src/models/`, `src/data/`, `src/training/`, `src/evaluation/`, `src/visualization/`, `src/thermal/`, `src/geometry/`) untouched.
- Preserved raw and processed CFD datasets (`datasets/`), Task 17 checkpoints, Task 18 metrics/reports, M2 smoke outputs, and M3 geometry artifacts untouched.
