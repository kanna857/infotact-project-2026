# AeroTwin M4 — Advanced 3D Rotation and Interaction Controls Report

**Project:** AeroTwin — Unified Aerodynamic and Thermal Digital Twin Platform  
**Organization:** Infotact Solutions  
**Date:** 2026-12-11  

---

## 1. Objective & Preservation Summary

Implemented independent object-rotation controls, 360° turntable/auto-rotation controls, smooth camera preset transitions, interactive inspection/measurement tools, and presentation bookmarking (save/restore view, screenshot, fullscreen) for the existing M3 synthetic turbine blade without altering underlying vertex coordinates, face indices, aerodynamic/thermal models, or backend APIs.

---

## 2. Features Implemented (`RotationControls.tsx`, `TurbineViewer.tsx`, `ViewerControls.tsx`)

### A. Manual Object Rotation (`RotationControls.tsx` + `<group>` Transform)
- Object transforms are applied to a nested Three.js `<group>` centered at `bounding_box.centroid` (`-centroid` -> `rotate` -> `+centroid`), leaving all `vertices_xyz` values invariant.
- Independent from `OrbitControls`: orbiting/panning/zooming the camera never mutates the blade orientation sliders, and rotating the blade never overrides camera orbit.
- **Controls implemented:**
  - Interactive sliders from `-180°` to `+180°` for **Rotate X (Pitch)**, **Rotate Y (Yaw)**, and **Rotate Z (Roll)** with live degree indicators.
  - Quick step buttons (`±15°` wrapped within `[-180°, +180°]` via `wrapDegrees`): **Left / Right** (Y), **Up / Down** (X), **CW / CCW** (Z).
  - **Reset** button resets `(X, Y, Z)` back to `(0°, 0°, 0°)`.

### B. Automatic 360° Rotation & Turntable (`useFrame` Loop)
- **Auto Rotate ON/OFF** toggle and **Pause / Resume** button.
- Axis selection: **Horiz (Y)**, **Vert (X)**, **Roll (Z)**.
- Direction selection: **Clockwise (CW)** and **Anticlockwise (CCW)**.
- Speed presets (**Slow** `12°/s`, **Normal** `30°/s`, **Fast** `72°/s`, **Custom**) plus continuous speed slider (`2°/s – 120°/s`).
- **Reset Animation & Orientation** button restores initial neutral state (`0°, 0°, 0°`, auto-rotate OFF).
- Syncs displayed React angle indicators cleanly at ~8 Hz cooldown (`syncCooldownRef`) so 60 FPS WebGL animation does not trigger excessive React re-renders every frame.

### C. Camera Presets & Bookmarks
- Presets implemented via `computePresetCameraPose`: **3/4 View**, **Isometric**, **Front**, **Back**, **Left**, **Right**, **Top**, **Bottom**, plus **Custom** (set automatically when user manually orbits/pans) and **Reset Camera**.
- Smooth `useFrame` exponential lerp (`1 - exp(-8 * dt)`) between presets, cancelling immediately on `OrbitControls.onStart` so user drag/zoom never fights preset animations.
- **Save View / Restore View** stores current `camera.position`, `controls.target`, projection mode (`perspective` / `orthographic`), and zoom, then restores smoothly on demand.

### D. Inspection & Presentation Controls
- **Inspection Tools:** Click Zone Selection, 2-Point Distance (`computeDistance3D`), 3-Point Interior Angle (`computeAngleDeg3D`), plus Clear Measurements button.
- **Presentation Controls:** Browser Fullscreen toggle (`requestFullscreen`), WebGL canvas PNG export (`toDataURL('image/png')` with `preserveDrawingBuffer: true`).

---

## 3. Verification Status

| Check | Scope | Status & Evidence |
|---|---|---|
| Pure Math & Geometry Unit Tests (`vitest run`) | `wrapDegrees`, `computePresetCameraPose` (all presets), `computeDistance3D`, `computeAngleDeg3D`, buffer generation & zone filtering | **PASS (`5/5` tests)** in `frontend/tests/geometryService.test.ts` |
| TypeScript & Production Build (`tsc -b && vite build`) | Strict type checking (`noUnusedLocals`, `noUnusedParameters`, strict mode) + Vite bundling | **PASS (Exit 0, `22.40s`)** |
| Backend Preservation & API Tests (`pytest backend/tests -v`) | All read-only FastAPI routes & M3 artifact integrity | **PASS (`9/9` tests)** |
| Live Browser Interaction (Sliders, 360° Auto-Rotate, Presets, Fullscreen, Screenshot) | `http://127.0.0.1:5173` via Chrome DevTools MCP | **NOT VERIFIED / BLOCKED** (`ENOENT: DevToolsActivePort`) |

---

## 4. Documented Limitations

1. **Interactive Browser UI Not Verified Automatically:** Because Chrome DevTools remote debugging is unavailable on the host (`ENOENT: DevToolsActivePort`), live runtime clicking of the X/Y/Z sliders, auto-rotate animation frames, camera preset transitions, PNG file download trigger, and Fullscreen API behavior have not been verified in a headless/automated browser session.
2. **Euler Angle Order:** Object orientation uses Three.js default `XYZ` Euler order (`grp.rotation.set(rx, ry, rz)`), so combined large pitch + roll rotations remain subject to Euler ordering conventions rather than quaternion trackball accumulation.
3. **Orthographic View Restore:** When switching to Orthographic mode and restoring a saved view, the saved camera position and target are interpolated smoothly, while orthographic zoom scales from the current viewport dimensions rather than restoring a custom scroll-wheel zoom delta.
