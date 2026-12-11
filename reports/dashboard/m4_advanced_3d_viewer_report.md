# AeroTwin M4 — Advanced Realistic 3D Digital Twin Viewer Upgrade Report

**Project:** AeroTwin — Unified Aerodynamic and Thermal Digital Twin Platform  
**Organization:** Infotact Solutions  
**Date:** 2026-12-11  

---

## 1. Scientific & Geometric Preservation Statement

The upgraded 3D viewer operates purely at the visualization presentation layer over the preserved M3 synthetic blade surface export (`results/geometry/processed/synthetic_blade_frontend.json`, `1,278` vertices, `2,552` triangles, SHA-256 `6252A1F76FA716486C9239A9E183766159793DE96EB0E4FE3C6EDA36E607A00F`).
- No vertex positions, triangle connectivity, normals, or zone labels were modified.
- No aerodynamic, thermal, or conjugate CFD/PINN physics results were fabricated.
- Both `<GeometryWarning>` and the HUD warning chip continue to disclose: `SYNTHETIC DEMONSTRATION GEOMETRY — NOT REAL TURBINE CAD`.

---

## 2. Files Modified or Added

| File | Purpose |
|---|---|
| `frontend/src/types/geometry.ts` | Added `VisualizationMode`, `SurfaceMaterialPreset`, `CameraPresetId`, `CameraProjectionMode`, `ObjectRotationState`, `InspectionToolMode`, `HoveredSurfaceInfo`, `SavedCameraView` |
| `frontend/src/services/geometryService.ts` | Added `MATERIAL_PRESETS`, `computePresetCameraPose`, `computeDistance3D`, `computeAngleDeg3D`, `wrapDegrees`, vertex point cloud buffers (`vertexPositions`), raycast `activeOriginalFaceIndices`, and selected-zone highlight buffers (`highlightPositions`) |
| `frontend/src/components/viewer/TurbineViewer.tsx` | Upgraded R3F Canvas (`ACESFilmicToneMapping`, antialiasing, shadows), offline `<Environment>` + `<Lightformer>` reflections, 3-point/hemisphere studio lights, `<ContactShadows>`, Perspective/Orthographic camera switching, smooth preset transitions, raycast hover/click inspection, measurement overlays, top toolbar (`Reset View`, PNG screenshot, fullscreen, mode pills, refresh) |
| `frontend/src/components/viewer/ViewerControls.tsx` | Redesigned right sidebar panel organized into Camera Presets, Visualization Modes & Materials, Engineering Overlays & Inspection Tools, and Presentation Controls |
| `frontend/src/components/viewer/RotationControls.tsx` | Added dedicated Object Rotation (`-180°` to `+180°` sliders + directional steps) and 360° Auto-Rotation / Turntable controls |
| `frontend/src/components/viewer/GeometryLegend.tsx` | Added interactive click-to-select zone highlighting with face count, synthetic surface area readout, and `Reset Selection` button |
| `frontend/src/App.tsx` | Wired state handlers across modes, materials, camera presets, object/auto rotation, measurement tools, saved camera bookmarks, screenshot & fullscreen signals |
| `frontend/src/styles/dashboard.css` | Added responsive `.viewer-shell`, `.viewer-toolbar`, scrollable `.viewer-sidebar-stack`, slider, grid button, and selected-zone highlight styles |
| `frontend/tests/geometryService.test.ts` | Expanded Vitest suite to 5 unit tests covering preset framing, buffer construction, filtering, validation errors, rotation wrapping, and 3D distance/angle geometry |

---

## 3. Rendering, Materials, Camera, Overlays & Inspection Features Implemented

### PBR Rendering & Lighting
- **Renderer:** `antialias: true`, `preserveDrawingBuffer: true` (enables PNG screenshot capture), `THREE.ACESFilmicToneMapping`, `toneMappingExposure: 1.08`, responsive DPR `[1, 2]`.
- **Offline Studio Reflections:** Procedural `<Environment resolution={256} frames={1}>` using inline `<Lightformer>` panels (avoids external HDRI network calls).
- **Studio Lighting:** Adjustable master `lightingIntensity` (`0.4x–2.0x`) driving ambient fill, sky/ground `<hemisphereLight>`, shadow-casting key `<directionalLight>`, aerodynamic cool rim light, underside directional fill, and `<ContactShadows>` floor projection.
- **Materials (`SurfaceMaterialPreset`):**
  1. `brushed_titanium` (Default — `#9db0c4`, metalness `0.78`, roughness `0.34`)
  2. `polished_steel` (`#d4deea`, metalness `0.92`, roughness `0.16`)
  3. `dark_graphite` (`#3c4654`, metalness `0.45`, roughness `0.48`)
  4. `solid_metallic` (`#88b4dc`, metalness `0.65`, roughness `0.28`)
  5. `zone_colors` (Per-face colors from `surface_zones.face_zone_labels`)
  6. `wireframe_mat` (`#38bdf8` wireframe)
  7. `xray` (Translucent surface + illuminated triangle edge overlay)

### Visualization Modes
- **Realistic:** Metallic PBR surface, studio reflections, contact shadows, smooth shading.
- **Engineering:** Zone-colored surface, triangle mesh edges, bounding box, coordinate axes, reference grid.
- **Wireframe:** CAD triangle wireframe surface + crisp edge overlay.
- **Inspection:** Face normals, all `1,278` vertex points (`<points>`), and click/hover surface-zone raycasting.
- **Transparent:** Reduced opacity (`0.42` default, adjustable slider) + visible mesh edges.

### Camera System & Engineering Overlays
- **Presets:** Three-Quarter (default), Isometric, Front, Back, Left, Right, Top, Bottom, Custom, plus Reset Camera and Perspective / Orthographic switching.
- **Toggles:** Mesh Edges, Face Normals, Vertex Points, Bounding Box, Coordinate Axes, Reference Grid & Floor Shadows, plus per-zone visibility toggles (`leading_edge`, `trailing_edge`, `suction_side`, `pressure_side`, `blade_root`, `blade_tip`).
- **Raycasting & Measurement Tools:** Hover HUD readout (`Face #`, `Zone`, `(x, y, z)`), Click-to-select zone highlighting with amber translucent overlay, 2-point Distance tool (`computeDistance3D`), and 3-point Angle tool (`computeAngleDeg3D`).

---

## 4. Verification Results & Honest Limitations

| Verification Check | Command / Tool | Outcome |
|---|---|---|
| **Frontend Unit Tests** | `npm.cmd run test` (`vitest run`) | **PASS** — 5/5 tests in `frontend/tests/geometryService.test.ts` |
| **TypeScript & Production Bundle** | `npm.cmd run build` (`tsc -b && vite build`) | **PASS** — Exit 0 (`2775` modules, CSS `10.18 kB`, JS `1,739.76 kB`, built in `22.40s`) |
| **FastAPI Backend Pytest** | `python -m pytest backend/tests -v` | **PASS** — 9/9 backend route tests |
| **M3 Mesh Preservation** | `Get-FileHash ... synthetic_blade_frontend.json` | **PASS** — SHA-256 unchanged (`6252A1F76FA716486C9239A9E183766159793DE96EB0E4FE3C6EDA36E607A00F`) |
| **Live Browser WebGL / Screenshots** | `browser` subagent (`Chrome DevTools`) | **NOT VERIFIED / BLOCKED** — `ENOENT: no such file or directory, open 'C:\Users\padma\AppData\Local\Google\Chrome\User Data\DevToolsActivePort'` |

### Known Limitations
1. **Browser Automation Block:** Chrome DevTools remote debugging (`DevToolsActivePort`) is inactive on the host environment, so WebGL shading quality, screenshot capture, fullscreen toggle, raycast click interaction, and runtime browser console checks were not verified via automated browser tooling and should be inspected interactively at `http://127.0.0.1:5173/`.
2. **Vertex Point Filtering:** The vertex point cloud overlay currently renders all `1,278` M3 vertices rather than hiding vertices belonging exclusively to toggled-off zones.
3. **Zone Selection Highlight Shader:** Highlights selected zone faces using a translucent amber overlay mesh derived from the original triangles rather than per-material vertex uniforms.
4. **Bundle Chunk Size Warning:** Vite reports `index-*.js` at `1,739.76 kB` (`> 500 kB`) due to Three.js + Recharts in a single bundle; dynamic code-splitting can reduce initial bundle size in future optimization.
