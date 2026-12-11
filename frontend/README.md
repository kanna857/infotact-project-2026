# AeroTwin M4 Digital Twin Frontend & FastAPI Dashboard

**Project:** AeroTwin — Unified Aerodynamic and Thermal Digital Twin Platform  
**Organization:** Infotact Solutions  

This directory contains the interactive React + TypeScript + Three.js frontend dashboard (`frontend/`), paired with the read-only Python FastAPI backend (`../backend/`).

---

## Features Implemented (Milestone M4)

- **Six Navigation Modules:** `Overview`, `Digital Twin 3D`, `Aerodynamics`, `Thermal Analysis`, `Geometry & Mesh`, and `System Status`.
- **Interactive 3D M3 Blade Viewer:** Renders `synthetic_blade_frontend.json` (`1,278` vertices, `2,552` faces) from `/api/geometry/mesh` with orbit/pan/zoom/reset camera controls, zone color shading, solid/wireframe/surface-edge modes, `face_normals` vector segments, bounding box, reference grid, axes helper, and per-zone visibility toggles.
- **Read-Only Scientific Transparency:** Persistent disclosure banners (`SYNTHETIC DEMONSTRATION GEOMETRY — NOT REAL TURBINE CAD`), frozen Task 18 error charts (`PressureChart`, `VelocityChart`), M2 smoke-run chart (`TemperatureChart`), and explicit `"Awaiting validated simulation data"` panels for missing 3D fields.

---

## Prerequisites

- **Python:** 3.10+ (verified with Python 3.14.0) with packages from `backend/requirements.txt` (`fastapi`, `uvicorn`, `pydantic`, `httpx`, `pytest`)
- **Node.js & npm:** Verified with Node `v26.14.0` and npm `11.21.3` (Windows PowerShell users may run `npm.cmd`)

---

## Installation & Startup

### 1. Start the Read-Only FastAPI Backend (`http://127.0.0.1:8000`)

From the project root (`INFOTECH/`):

```powershell
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

### 2. Install & Start the Vite React Frontend (`http://127.0.0.1:5173`)

From `INFOTECH/frontend/`:

```powershell
npm.cmd install
npm.cmd run dev
```

Vite proxies `/api/*` requests directly to `http://127.0.0.1:8000`. Open `http://127.0.0.1:5173` in a WebGL-capable browser.

---

## Automated Tests & Production Build

- **Backend API tests (from `INFOTECH/`):**
  ```powershell
  python -m pytest backend/tests -v
  ```
- **Frontend unit tests & TypeScript + Vite production build (from `INFOTECH/frontend/`):**
  ```powershell
  npm.cmd run test
  npm.cmd run build
  ```
