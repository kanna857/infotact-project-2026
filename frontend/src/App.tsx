import React, { useCallback, useEffect, useState } from 'react';
import { SimulationOverview } from './components/dashboard/SimulationOverview';
import { Header } from './components/layout/Header';
import { Sidebar } from './components/layout/Sidebar';
import { AerodynamicsPanel } from './components/panels/AerodynamicsPanel';
import { GeometryPanel } from './components/panels/GeometryPanel';
import { SystemStatusPanel } from './components/panels/SystemStatusPanel';
import { ThermalPanel } from './components/panels/ThermalPanel';
import { GeometryLegend } from './components/viewer/GeometryLegend';
import { GeometryWarning } from './components/viewer/GeometryWarning';
import { RotationControls } from './components/viewer/RotationControls';
import { TurbineViewer } from './components/viewer/TurbineViewer';
import { ViewerControls } from './components/viewer/ViewerControls';
import { apiClient } from './services/api';
import {
  MATERIAL_PRESETS,
  buildLocalFallbackMesh,
  validateGeometryMeshPayload,
} from './services/geometryService';
import type {
  CameraPresetId,
  GeometryMeshData,
  GeometryMetadata,
  ObjectRotationState,
  SavedCameraView,
  SurfaceMaterialPreset,
  ViewerDisplaySettings,
  VisualizationMode,
} from './types/geometry';
import type {
  AerodynamicsStatusData,
  HealthStatus,
  NavTabId,
  SimulationStatusOverview,
  ThermalStatusData,
} from './types/simulation';

const INITIAL_VIEWER_SETTINGS: ViewerDisplaySettings = {
  visualizationMode: 'realistic',
  materialPreset: 'brushed_titanium',
  metalness: MATERIAL_PRESETS.brushed_titanium.metalness,
  roughness: MATERIAL_PRESETS.brushed_titanium.roughness,
  opacity: 1.0,
  lightingIntensity: 1.0,
  showBlade: true,
  showMeshEdges: false,
  showFaceNormals: false,
  showVertexPoints: false,
  showBoundingBox: false,
  showGrid: true,
  showAxes: true,
  showShadows: true,
  cameraPreset: 'three_quarter',
  cameraProjection: 'perspective',
  cameraTransitionToken: 0,
  inspectionTool: 'zone_inspect',
  selectedZone: null,
  visibleZones: {},
};

const INITIAL_ROTATION_STATE: ObjectRotationState = {
  xDeg: 0,
  yDeg: 0,
  zDeg: 0,
  autoRotateEnabled: false,
  autoRotatePaused: false,
  autoRotateAxis: 'horizontal',
  autoRotateDirection: 'cw',
  autoRotateSpeedPreset: 'normal',
  autoRotateSpeedDegPerSec: 30,
  rotationResetToken: 0,
};

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<NavTabId>('overview');
  const [loading, setLoading] = useState<boolean>(true);
  const [apiOnline, setApiOnline] = useState<boolean>(false);
  const [lastError, setLastError] = useState<string | null>(null);

  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [geometryMeta, setGeometryMeta] = useState<GeometryMetadata | null>(null);
  const [mesh, setMesh] = useState<GeometryMeshData | null>(null);
  const [statusOverview, setStatusOverview] = useState<SimulationStatusOverview | null>(null);
  const [aeroStatus, setAeroStatus] = useState<AerodynamicsStatusData | null>(null);
  const [thermalStatus, setThermalStatus] = useState<ThermalStatusData | null>(null);

  const [viewerSettings, setViewerSettings] = useState<ViewerDisplaySettings>(INITIAL_VIEWER_SETTINGS);
  const [rotationState, setRotationState] = useState<ObjectRotationState>(INITIAL_ROTATION_STATE);
  const [measurementPoints, setMeasurementPoints] = useState<[number, number, number][]>([]);
  const [savedCameraView, setSavedCameraView] = useState<SavedCameraView | null>(null);
  const [restoreViewToken, setRestoreViewToken] = useState<number>(0);
  const [captureSignal, setCaptureSignal] = useState<number>(0);
  const [fullscreenSignal, setFullscreenSignal] = useState<number>(0);

  const loadDashboardData = useCallback(async () => {
    setLoading(true);
    setLastError(null);

    try {
      const [hRes, gMetaRes, gMeshRes, sRes, aRes, tRes] = await Promise.all([
        apiClient.getHealth(),
        apiClient.getGeometryMetadata(),
        apiClient.getGeometryMesh(),
        apiClient.getSimulationStatus(),
        apiClient.getAerodynamicsStatus(),
        apiClient.getThermalStatus(),
      ]);

      const validatedMesh = validateGeometryMeshPayload(gMeshRes);
      validatedMesh.dataSourceMode = 'backend_m3_export';

      const initialZoneVis: Record<string, boolean> = {};
      for (const zone of Object.keys(validatedMesh.surface_zones.zone_counts)) {
        initialZoneVis[zone] = true;
      }

      setHealth(hRes);
      setGeometryMeta(gMetaRes);
      setMesh(validatedMesh);
      setStatusOverview(sRes);
      setAeroStatus(aRes);
      setThermalStatus(tRes);
      setApiOnline(true);
      setViewerSettings((prev) => ({
        ...prev,
        visibleZones: Object.keys(prev.visibleZones).length > 0 ? prev.visibleZones : initialZoneVis,
      }));
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unknown API connection failure';
      setLastError(msg);
      setApiOnline(false);

      const fallback = buildLocalFallbackMesh();
      const fallbackZones: Record<string, boolean> = {};
      for (const z of Object.keys(fallback.surface_zones.zone_counts)) {
        fallbackZones[z] = true;
      }
      setMesh((prev) => prev ?? fallback);
      setViewerSettings((prev) => ({
        ...prev,
        visibleZones: Object.keys(prev.visibleZones).length > 0 ? prev.visibleZones : fallbackZones,
      }));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadDashboardData();
  }, [loadDashboardData]);

  const handleUpdateViewer = (patch: Partial<ViewerDisplaySettings>) => {
    setViewerSettings((prev) => ({ ...prev, ...patch }));
  };

  const handleSelectMode = (mode: VisualizationMode) => {
    setViewerSettings((prev) => {
      if (mode === 'realistic') {
        const mat = prev.materialPreset === 'wireframe_mat' ? 'brushed_titanium' : prev.materialPreset;
        const mDef = MATERIAL_PRESETS[mat];
        return {
          ...prev,
          visualizationMode: mode,
          materialPreset: mat,
          metalness: mDef.metalness,
          roughness: mDef.roughness,
          opacity: 1.0,
          showMeshEdges: false,
          showFaceNormals: false,
          showVertexPoints: false,
          showShadows: true,
        };
      }
      if (mode === 'engineering') {
        const mDef = MATERIAL_PRESETS.zone_colors;
        return {
          ...prev,
          visualizationMode: mode,
          materialPreset: 'zone_colors',
          metalness: mDef.metalness,
          roughness: mDef.roughness,
          opacity: 1.0,
          showMeshEdges: true,
          showBoundingBox: true,
          showAxes: true,
          showGrid: true,
          showFaceNormals: false,
          showVertexPoints: false,
        };
      }
      if (mode === 'wireframe') {
        return {
          ...prev,
          visualizationMode: mode,
          materialPreset: 'wireframe_mat',
          opacity: 1.0,
          showMeshEdges: true,
        };
      }
      if (mode === 'inspection') {
        const mDef = MATERIAL_PRESETS.zone_colors;
        return {
          ...prev,
          visualizationMode: mode,
          materialPreset: 'zone_colors',
          metalness: mDef.metalness,
          roughness: mDef.roughness,
          opacity: 1.0,
          showFaceNormals: true,
          showVertexPoints: true,
          showMeshEdges: false,
        };
      }
      // transparent mode
      return {
        ...prev,
        visualizationMode: 'transparent',
        materialPreset: prev.materialPreset === 'wireframe_mat' ? 'solid_metallic' : prev.materialPreset,
        opacity: 0.42,
        showMeshEdges: true,
      };
    });
  };

  const handleSelectMaterial = (mat: SurfaceMaterialPreset) => {
    const def = MATERIAL_PRESETS[mat];
    setViewerSettings((prev) => ({
      ...prev,
      materialPreset: mat,
      metalness: def.metalness,
      roughness: def.roughness,
      opacity: mat === 'xray' ? 0.36 : prev.visualizationMode === 'transparent' ? 0.42 : 1.0,
    }));
  };

  const handleSelectCameraPreset = (preset: CameraPresetId) => {
    setViewerSettings((prev) => ({
      ...prev,
      cameraPreset: preset,
      cameraTransitionToken: prev.cameraTransitionToken + 1,
    }));
  };

  const handleResetCamera = () => {
    setViewerSettings((prev) => ({
      ...prev,
      cameraPreset: 'three_quarter',
      cameraProjection: 'perspective',
      cameraTransitionToken: prev.cameraTransitionToken + 1,
    }));
  };

  const handleToggleZone = (zone: string) => {
    setViewerSettings((prev) => ({
      ...prev,
      visibleZones: {
        ...prev.visibleZones,
        [zone]: prev.visibleZones[zone] === false,
      },
    }));
  };

  const handleAddMeasurementPoint = (point: [number, number, number]) => {
    setMeasurementPoints((prev) => {
      const maxPts = viewerSettings.inspectionTool === 'measure_angle' ? 3 : 2;
      if (prev.length >= maxPts) {
        return [point];
      }
      return [...prev, point];
    });
  };

  const handleUpdateRotation = (patch: Partial<ObjectRotationState>) => {
    setRotationState((prev) => ({ ...prev, ...patch }));
  };

  const handleSyncAutoRotationAngle = useCallback(
    (axis: 'xDeg' | 'yDeg' | 'zDeg', deg: number) => {
      setRotationState((prev) => (prev[axis] === deg ? prev : { ...prev, [axis]: deg }));
    },
    [],
  );

  const handleResetObjectRotation = () => {
    setRotationState((prev) => ({
      ...prev,
      xDeg: 0,
      yDeg: 0,
      zDeg: 0,
      rotationResetToken: prev.rotationResetToken + 1,
    }));
  };

  const handleResetAnimation = () => {
    setRotationState((prev) => ({
      ...INITIAL_ROTATION_STATE,
      rotationResetToken: prev.rotationResetToken + 1,
    }));
  };

  return (
    <div className="app-shell">
      <Sidebar activeTab={activeTab} onSelectTab={setActiveTab} apiOnline={apiOnline} />

      <div className="main-column">
        <Header
          activeTab={activeTab}
          health={health}
          apiOnline={apiOnline}
          onRefresh={() => void loadDashboardData()}
          loading={loading}
        />

        <main className="content-body">
          {!apiOnline && lastError && (
            <GeometryWarning
              message={`FASTAPI BACKEND UNREACHABLE (${lastError})`}
              dataSourceMode="local_fallback"
              variant="danger"
            />
          )}

          {activeTab === 'overview' && (
            <>
              <GeometryWarning
                message={
                  geometryMeta?.warning_banner ??
                  'SYNTHETIC DEMONSTRATION GEOMETRY — NOT REAL TURBINE CAD'
                }
                dataSourceMode={mesh?.dataSourceMode}
              />
              <SimulationOverview
                statusOverview={statusOverview}
                geometryMeta={geometryMeta}
                aero={aeroStatus}
                thermal={thermalStatus}
                onNavigate={setActiveTab}
              />
            </>
          )}

          {activeTab === 'digital_twin' && (
            <>
              <GeometryWarning
                message={
                  mesh?.frontend_placeholder_warning ??
                  'SYNTHETIC DEMONSTRATION GEOMETRY — NOT REAL TURBINE CAD'
                }
                dataSourceMode={mesh?.dataSourceMode}
              />
              <div className="twin-workspace">
                <TurbineViewer
                  mesh={mesh}
                  settings={viewerSettings}
                  rotation={rotationState}
                  measurementPoints={measurementPoints}
                  savedView={savedCameraView}
                  restoreViewToken={restoreViewToken}
                  captureSignal={captureSignal}
                  fullscreenSignal={fullscreenSignal}
                  onSelectMode={handleSelectMode}
                  onSelectZone={(z) => handleUpdateViewer({ selectedZone: z })}
                  onAddMeasurementPoint={handleAddMeasurementPoint}
                  onSaveCameraViewSnapshot={(snap) => setSavedCameraView(snap)}
                  onSyncAutoRotationAngle={handleSyncAutoRotationAngle}
                  onResetCamera={handleResetCamera}
                  onRefreshGeometry={() => void loadDashboardData()}
                  onUserOrbitStart={() =>
                    setViewerSettings((prev) =>
                      prev.cameraPreset === 'custom'
                        ? prev
                        : { ...prev, cameraPreset: 'custom' },
                    )
                  }
                />

                <div className="viewer-sidebar-stack">
                  <RotationControls
                    rotation={rotationState}
                    onUpdateRotation={handleUpdateRotation}
                    onResetObjectRotation={handleResetObjectRotation}
                    onResetAnimation={handleResetAnimation}
                  />
                  <ViewerControls
                    settings={viewerSettings}
                    savedView={savedCameraView}
                    measurementCount={measurementPoints.length}
                    onUpdate={handleUpdateViewer}
                    onSelectMode={handleSelectMode}
                    onSelectMaterial={handleSelectMaterial}
                    onSelectCameraPreset={handleSelectCameraPreset}
                    onResetCamera={handleResetCamera}
                    onSaveCameraView={() =>
                      window.dispatchEvent(new CustomEvent('aerotwin-request-camera-snapshot'))
                    }
                    onRestoreCameraView={() => {
                      if (savedCameraView) {
                        setViewerSettings((prev) => ({
                          ...prev,
                          cameraProjection: savedCameraView.projection,
                        }));
                        setRestoreViewToken((n) => n + 1);
                      }
                    }}
                    onClearMeasurements={() => setMeasurementPoints([])}
                    onCaptureScreenshot={() => setCaptureSignal((n) => n + 1)}
                    onToggleFullscreen={() => setFullscreenSignal((n) => n + 1)}
                  />
                  <GeometryLegend
                    zoneCounts={mesh?.surface_zones.zone_counts ?? geometryMeta?.zone_counts ?? {}}
                    zoneAreas={geometryMeta?.zone_surface_areas}
                    visibleZones={viewerSettings.visibleZones}
                    selectedZone={viewerSettings.selectedZone}
                    onSelectZone={(z) => handleUpdateViewer({ selectedZone: z })}
                    onToggleZone={handleToggleZone}
                  />
                </div>
              </div>
            </>
          )}

          {activeTab === 'aerodynamics' && <AerodynamicsPanel aero={aeroStatus} />}
          {activeTab === 'thermal' && <ThermalPanel thermal={thermalStatus} />}
          {activeTab === 'geometry' && <GeometryPanel metadata={geometryMeta} mesh={mesh} />}
          {activeTab === 'system_status' && (
            <SystemStatusPanel
              health={health}
              statusOverview={statusOverview}
              apiOnline={apiOnline}
              lastError={lastError}
            />
          )}
        </main>
      </div>
    </div>
  );
};

export default App;
