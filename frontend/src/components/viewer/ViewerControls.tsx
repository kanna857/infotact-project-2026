import React from 'react';
import { Bookmark, Camera, Maximize2, RotateCcw } from 'lucide-react';
import { MATERIAL_PRESETS } from '../../services/geometryService';
import type {
  CameraPresetId,
  InspectionToolMode,
  SavedCameraView,
  SurfaceMaterialPreset,
  ViewerDisplaySettings,
  VisualizationMode,
} from '../../types/geometry';

interface ViewerControlsProps {
  settings: ViewerDisplaySettings;
  savedView: SavedCameraView | null;
  measurementCount: number;
  onUpdate: (patch: Partial<ViewerDisplaySettings>) => void;
  onSelectMode: (mode: VisualizationMode) => void;
  onSelectMaterial: (mat: SurfaceMaterialPreset) => void;
  onSelectCameraPreset: (preset: CameraPresetId) => void;
  onResetCamera: () => void;
  onSaveCameraView: () => void;
  onRestoreCameraView: () => void;
  onClearMeasurements: () => void;
  onCaptureScreenshot: () => void;
  onToggleFullscreen: () => void;
}

const VIZ_MODES: { id: VisualizationMode; label: string }[] = [
  { id: 'realistic', label: 'Realistic' },
  { id: 'engineering', label: 'Engineering' },
  { id: 'wireframe', label: 'Wireframe' },
  { id: 'inspection', label: 'Inspection' },
  { id: 'transparent', label: 'Transparent' },
];

const CAMERA_PRESETS: { id: CameraPresetId; label: string }[] = [
  { id: 'three_quarter', label: '3/4 View' },
  { id: 'isometric', label: 'Isometric' },
  { id: 'front', label: 'Front' },
  { id: 'back', label: 'Back' },
  { id: 'left', label: 'Left' },
  { id: 'right', label: 'Right' },
  { id: 'top', label: 'Top' },
  { id: 'bottom', label: 'Bottom' },
];

export const ViewerControls: React.FC<ViewerControlsProps> = ({
  settings,
  savedView,
  measurementCount,
  onUpdate,
  onSelectMode,
  onSelectMaterial,
  onSelectCameraPreset,
  onResetCamera,
  onSaveCameraView,
  onRestoreCameraView,
  onClearMeasurements,
  onCaptureScreenshot,
  onToggleFullscreen,
}) => {
  return (
    <div className="card">
      <div className="card-header">
        <div>
          <div className="card-title">Visualization, Camera &amp; Inspection</div>
          <div className="card-subtitle">Mouse: Left orbit • Right pan • Wheel zoom</div>
        </div>
        <button
          type="button"
          className="ctrl-btn icon-btn"
          onClick={onResetCamera}
          title="Reset camera to fitted 3/4 view"
        >
          <RotateCcw size={12} />
          <span>Reset</span>
        </button>
      </div>

      {/* C. Camera Presets */}
      <div className="control-group">
        <div className="control-label">C. Camera Presets &amp; Projection</div>
        <div className="btn-grid-4">
          {CAMERA_PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              className={`ctrl-btn ${settings.cameraPreset === p.id ? 'active' : ''}`}
              onClick={() => onSelectCameraPreset(p.id)}
            >
              {p.label}
            </button>
          ))}
        </div>
        <div className="btn-grid">
          <button
            type="button"
            className={`ctrl-btn ${settings.cameraProjection === 'perspective' ? 'active' : ''}`}
            onClick={() => onUpdate({ cameraProjection: 'perspective' })}
          >
            Perspective
          </button>
          <button
            type="button"
            className={`ctrl-btn ${settings.cameraProjection === 'orthographic' ? 'active' : ''}`}
            onClick={() => onUpdate({ cameraProjection: 'orthographic' })}
          >
            Orthographic
          </button>
        </div>
      </div>

      {/* D. Visualization Modes & PBR Material */}
      <div className="control-group">
        <div className="control-label">D. Visualization Modes &amp; Material Finish</div>
        <div className="btn-grid-3">
          {VIZ_MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              className={`ctrl-btn ${settings.visualizationMode === m.id ? 'active' : ''}`}
              onClick={() => onSelectMode(m.id)}
            >
              {m.label}
            </button>
          ))}
        </div>

        <label className="slider-row">
          <span className="slider-head">
            <span>Surface Material (Visual Only)</span>
          </span>
          <select
            className="ctrl-select"
            value={settings.materialPreset}
            onChange={(e) => onSelectMaterial(e.target.value as SurfaceMaterialPreset)}
          >
            {Object.values(MATERIAL_PRESETS).map((mat) => (
              <option key={mat.id} value={mat.id}>
                {mat.label}
              </option>
            ))}
          </select>
        </label>

        <div className="slider-row">
          <div className="slider-head">
            <span>Metalness</span>
            <span className="mono">{settings.metalness.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0}
            max={1}
            step={0.02}
            value={settings.metalness}
            onChange={(e) => onUpdate({ metalness: Number(e.target.value) })}
          />
        </div>

        <div className="slider-row">
          <div className="slider-head">
            <span>Roughness</span>
            <span className="mono">{settings.roughness.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0.05}
            max={1}
            step={0.02}
            value={settings.roughness}
            onChange={(e) => onUpdate({ roughness: Number(e.target.value) })}
          />
        </div>

        <div className="slider-row">
          <div className="slider-head">
            <span>Opacity</span>
            <span className="mono">{Math.round(settings.opacity * 100)}%</span>
          </div>
          <input
            type="range"
            min={0.12}
            max={1}
            step={0.02}
            value={settings.opacity}
            onChange={(e) => onUpdate({ opacity: Number(e.target.value) })}
          />
        </div>

        <div className="slider-row">
          <div className="slider-head">
            <span>Studio Lighting</span>
            <span className="mono">{settings.lightingIntensity.toFixed(2)}x</span>
          </div>
          <input
            type="range"
            min={0.4}
            max={2.0}
            step={0.05}
            value={settings.lightingIntensity}
            onChange={(e) => onUpdate({ lightingIntensity: Number(e.target.value) })}
          />
        </div>
      </div>

      {/* E. Engineering Overlays & Inspection Tools */}
      <div className="control-group">
        <div className="control-label">E. Engineering Overlays &amp; Inspection</div>
        <div className="btn-grid-3">
          {(
            [
              { id: 'zone_inspect', label: 'Click Zone' },
              { id: 'measure_distance', label: 'Distance (2pt)' },
              { id: 'measure_angle', label: 'Angle (3pt)' },
            ] as { id: InspectionToolMode; label: string }[]
          ).map((tool) => (
            <button
              key={tool.id}
              type="button"
              className={`ctrl-btn ${settings.inspectionTool === tool.id ? 'active' : ''}`}
              onClick={() => onUpdate({ inspectionTool: tool.id })}
            >
              {tool.label}
            </button>
          ))}
        </div>

        {measurementCount > 0 && (
          <button type="button" className="ctrl-btn" onClick={onClearMeasurements}>
            Clear Measurement Points ({measurementCount})
          </button>
        )}

        <label className="toggle-row">
          <span>Show Blade Surface</span>
          <input
            type="checkbox"
            checked={settings.showBlade}
            onChange={(e) => onUpdate({ showBlade: e.target.checked })}
          />
        </label>
        <label className="toggle-row">
          <span>Surface Mesh Edges</span>
          <input
            type="checkbox"
            checked={settings.showMeshEdges}
            onChange={(e) => onUpdate({ showMeshEdges: e.target.checked })}
          />
        </label>
        <label className="toggle-row">
          <span>Face Normals (face_normals)</span>
          <input
            type="checkbox"
            checked={settings.showFaceNormals}
            onChange={(e) => onUpdate({ showFaceNormals: e.target.checked })}
          />
        </label>
        <label className="toggle-row">
          <span>Vertex Points (1,278 nodes)</span>
          <input
            type="checkbox"
            checked={settings.showVertexPoints}
            onChange={(e) => onUpdate({ showVertexPoints: e.target.checked })}
          />
        </label>
        <label className="toggle-row">
          <span>Bounding Box Bounds</span>
          <input
            type="checkbox"
            checked={settings.showBoundingBox}
            onChange={(e) => onUpdate({ showBoundingBox: e.target.checked })}
          />
        </label>
        <label className="toggle-row">
          <span>Reference Grid &amp; Floor Shadow</span>
          <input
            type="checkbox"
            checked={settings.showGrid && settings.showShadows}
            onChange={(e) =>
              onUpdate({ showGrid: e.target.checked, showShadows: e.target.checked })
            }
          />
        </label>
        <label className="toggle-row">
          <span>Coordinate Axes (XYZ)</span>
          <input
            type="checkbox"
            checked={settings.showAxes}
            onChange={(e) => onUpdate({ showAxes: e.target.checked })}
          />
        </label>
      </div>

      {/* F. Presentation Controls */}
      <div className="control-group">
        <div className="control-label">F. Presentation &amp; Camera Bookmark</div>
        <div className="btn-grid">
          <button type="button" className="ctrl-btn icon-btn" onClick={onSaveCameraView}>
            <Bookmark size={12} />
            <span>Save View</span>
          </button>
          <button
            type="button"
            className="ctrl-btn icon-btn"
            disabled={!savedView}
            onClick={onRestoreCameraView}
          >
            <RotateCcw size={12} />
            <span>{savedView ? 'Restore View' : 'No Saved View'}</span>
          </button>
          <button type="button" className="ctrl-btn icon-btn" onClick={onCaptureScreenshot}>
            <Camera size={12} />
            <span>Screenshot PNG</span>
          </button>
          <button type="button" className="ctrl-btn icon-btn" onClick={onToggleFullscreen}>
            <Maximize2 size={12} />
            <span>Fullscreen</span>
          </button>
        </div>
      </div>
    </div>
  );
};
