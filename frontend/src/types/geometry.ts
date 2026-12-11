export interface BoundingBox {
  min: [number, number, number];
  max: [number, number, number];
  extent: [number, number, number];
  centroid: [number, number, number];
}

export interface GeometryMetadata {
  geometry_id: string;
  geometry_origin: string;
  is_synthetic: boolean;
  provenance_label: string;
  warning_banner: string;
  mesh_format: string;
  representation_kind: string;
  units: string;
  vertex_count: number;
  face_count: number;
  edge_count: number | null;
  volume_cell_count: number;
  surface_area: number | null;
  enclosed_volume: number | null;
  is_valid: boolean | null;
  is_watertight: boolean | null;
  is_manifold: boolean | null;
  bounding_box: BoundingBox | null;
  zone_counts: Record<string, number>;
  zone_surface_areas: Record<string, number> | null;
  source_artifact: string;
}

export interface SurfaceZonesPayload {
  identification_method: string;
  zone_counts: Record<string, number>;
  face_zone_labels: string[];
}

export interface GeometryMeshData {
  schema_version: string;
  geometry_id: string;
  is_synthetic: boolean;
  provenance_label: string;
  frontend_placeholder_warning: string;
  units: string;
  representation_kind: string;
  bounding_box: BoundingBox;
  vertex_count: number;
  face_count: number;
  vertices_xyz: [number, number, number][];
  face_indices: [number, number, number][];
  face_normals: [number, number, number][];
  surface_zones: SurfaceZonesPayload;
  gltf_export_note: string;
  source_artifact: string;
  dataSourceMode?: 'backend_m3_export' | 'local_fallback';
}

export type VisualizationMode =
  | 'realistic'
  | 'engineering'
  | 'wireframe'
  | 'inspection'
  | 'transparent';

export type SurfaceMaterialPreset =
  | 'brushed_titanium'
  | 'polished_steel'
  | 'dark_graphite'
  | 'solid_metallic'
  | 'zone_colors'
  | 'wireframe_mat'
  | 'xray';

export type CameraPresetId =
  | 'three_quarter'
  | 'isometric'
  | 'front'
  | 'back'
  | 'left'
  | 'right'
  | 'top'
  | 'bottom'
  | 'custom';

export type CameraProjectionMode = 'perspective' | 'orthographic';

export type AutoRotateAxis = 'horizontal' | 'vertical' | 'roll';
export type AutoRotateDirection = 'cw' | 'ccw';
export type AutoRotateSpeedPreset = 'slow' | 'normal' | 'fast' | 'custom';

export interface ObjectRotationState {
  xDeg: number;
  yDeg: number;
  zDeg: number;
  autoRotateEnabled: boolean;
  autoRotatePaused: boolean;
  autoRotateAxis: AutoRotateAxis;
  autoRotateDirection: AutoRotateDirection;
  autoRotateSpeedPreset: AutoRotateSpeedPreset;
  autoRotateSpeedDegPerSec: number;
  rotationResetToken: number;
}

export type InspectionToolMode = 'zone_inspect' | 'measure_distance' | 'measure_angle';

export interface HoveredSurfaceInfo {
  originalFaceIndex: number;
  zoneLabel: string;
  point: [number, number, number];
}

export interface SavedCameraView {
  position: [number, number, number];
  target: [number, number, number];
  projection: CameraProjectionMode;
  zoom: number;
  savedAtLabel: string;
}

export interface ViewerDisplaySettings {
  visualizationMode: VisualizationMode;
  materialPreset: SurfaceMaterialPreset;
  metalness: number;
  roughness: number;
  opacity: number;
  lightingIntensity: number;
  showBlade: boolean;
  showMeshEdges: boolean;
  showFaceNormals: boolean;
  showVertexPoints: boolean;
  showBoundingBox: boolean;
  showGrid: boolean;
  showAxes: boolean;
  showShadows: boolean;
  cameraPreset: CameraPresetId;
  cameraProjection: CameraProjectionMode;
  cameraTransitionToken: number;
  inspectionTool: InspectionToolMode;
  selectedZone: string | null;
  visibleZones: Record<string, boolean>;
}
