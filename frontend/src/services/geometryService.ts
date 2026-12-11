import type {
  BoundingBox,
  CameraPresetId,
  GeometryMeshData,
  SurfaceMaterialPreset,
} from '../types/geometry';

export interface FittedCameraPose {
  position: [number, number, number];
  target: [number, number, number];
  minDistance: number;
  maxDistance: number;
  boundingRadius: number;
}

export interface MaterialPresetDefinition {
  id: SurfaceMaterialPreset;
  label: string;
  color: string;
  metalness: number;
  roughness: number;
  note: string;
}

export const MATERIAL_PRESETS: Record<SurfaceMaterialPreset, MaterialPresetDefinition> = {
  brushed_titanium: {
    id: 'brushed_titanium',
    label: 'Brushed Titanium',
    color: '#9db0c4',
    metalness: 0.78,
    roughness: 0.34,
    note: 'Visualization material preset only — not physical alloy specification',
  },
  polished_steel: {
    id: 'polished_steel',
    label: 'Polished Steel',
    color: '#d4deea',
    metalness: 0.92,
    roughness: 0.16,
    note: 'High-specular metallic visualization finish',
  },
  dark_graphite: {
    id: 'dark_graphite',
    label: 'Dark Graphite',
    color: '#3c4654',
    metalness: 0.45,
    roughness: 0.48,
    note: 'Low-glare matte dark composite visualization finish',
  },
  solid_metallic: {
    id: 'solid_metallic',
    label: 'Solid Metallic',
    color: '#88b4dc',
    metalness: 0.65,
    roughness: 0.28,
    note: 'Standard engineering CAD solid shader',
  },
  zone_colors: {
    id: 'zone_colors',
    label: 'Surface Zone Colors',
    color: '#ffffff',
    metalness: 0.25,
    roughness: 0.36,
    note: 'Per-face shading derived from M3 surface_zones.face_zone_labels',
  },
  wireframe_mat: {
    id: 'wireframe_mat',
    label: 'Engineering Wireframe',
    color: '#38bdf8',
    metalness: 0.1,
    roughness: 0.5,
    note: 'Triangulated CAD surface wireframe',
  },
  xray: {
    id: 'xray',
    label: 'X-Ray Inspection',
    color: '#38bdf8',
    metalness: 0.12,
    roughness: 0.22,
    note: 'Translucent inspection shading with visible internal edges',
  },
};

export const ZONE_COLOR_MAP: Record<string, [number, number, number]> = {
  leading_edge: [0.95, 0.52, 0.16],
  trailing_edge: [0.85, 0.28, 0.36],
  suction_side: [0.22, 0.72, 0.96],
  pressure_side: [0.18, 0.82, 0.62],
  blade_root: [0.58, 0.64, 0.72],
  blade_tip: [0.76, 0.56, 0.96],
};

export const ZONE_HEX_MAP: Record<string, string> = {
  leading_edge: '#f28529',
  trailing_edge: '#d9475c',
  suction_side: '#38b8f5',
  pressure_side: '#2ed19e',
  blade_root: '#94a3b8',
  blade_tip: '#c28ff5',
};

const PRESET_VIEW_DIRECTIONS: Record<Exclude<CameraPresetId, 'custom'>, [number, number, number]> = {
  three_quarter: [0.64, 0.42, 0.64],
  isometric: [1, 1, 1],
  front: [0, 0.04, 1],
  back: [0, 0.04, -1],
  left: [-1, 0.04, 0],
  right: [1, 0.04, 0],
  top: [0, 1, 0.02],
  bottom: [0, -1, 0.02],
};

export function computePresetCameraPose(
  boundingBox: BoundingBox,
  preset: CameraPresetId = 'three_quarter',
  fovDeg = 40,
  aspectRatio = 1.45,
  paddingFactor = 1.18,
): FittedCameraPose {
  const [ex, ey, ez] = boundingBox.extent;
  const radius = Math.max(0.5 * Math.hypot(ex, ey, ez), 0.15);
  const halfV = ((Math.max(fovDeg, 10) * Math.PI) / 180) * 0.5;
  const safeAspect = Math.max(aspectRatio, 0.5);
  const halfH = Math.atan(Math.tan(halfV) * safeAspect);
  const limitingHalfAngle = Math.min(halfV, halfH);
  const distance = (radius / Math.sin(limitingHalfAngle)) * paddingFactor;

  const dirKey: Exclude<CameraPresetId, 'custom'> =
    preset === 'custom' ? 'three_quarter' : preset;
  const [dx, dy, dz] = PRESET_VIEW_DIRECTIONS[dirKey];
  const norm = Math.hypot(dx, dy, dz) || 1;

  const [cx, cy, cz] = boundingBox.centroid;
  return {
    position: [
      cx + (dx / norm) * distance,
      cy + (dy / norm) * distance,
      cz + (dz / norm) * distance,
    ],
    target: [cx, cy, cz],
    minDistance: Math.max(radius * 0.3, 0.12),
    maxDistance: Math.max(radius * 10.0, 12.0),
    boundingRadius: radius,
  };
}

export function computeFittedCameraPose(
  boundingBox: BoundingBox,
  fovDeg = 40,
  aspectRatio = 1.45,
  paddingFactor = 1.18,
): FittedCameraPose {
  return computePresetCameraPose(boundingBox, 'three_quarter', fovDeg, aspectRatio, paddingFactor);
}

export function wrapDegrees(angleDeg: number): number {
  let a = ((angleDeg + 180) % 360 + 360) % 360 - 180;
  if (a === -180 && angleDeg > 0) a = 180;
  return a;
}

export function computeDistance3D(
  a: [number, number, number],
  b: [number, number, number],
): number {
  return Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
}

/**
 * Interior vertex angle ABC in degrees (angle at vertex B between BA and BC).
 */
export function computeAngleDeg3D(
  a: [number, number, number],
  b: [number, number, number],
  c: [number, number, number],
): number {
  const bax = a[0] - b[0];
  const bay = a[1] - b[1];
  const baz = a[2] - b[2];
  const bcx = c[0] - b[0];
  const bcy = c[1] - b[1];
  const bcz = c[2] - b[2];
  const magBA = Math.hypot(bax, bay, baz);
  const magBC = Math.hypot(bcx, bcy, bcz);
  if (magBA < 1e-12 || magBC < 1e-12) return 0;
  const cosTheta = Math.max(
    -1,
    Math.min(1, (bax * bcx + bay * bcy + baz * bcz) / (magBA * magBC)),
  );
  return (Math.acos(cosTheta) * 180) / Math.PI;
}

export interface MeshRenderBuffers {
  positions: Float32Array;
  vertexColors: Float32Array;
  highlightPositions: Float32Array;
  faceCount: number;
  highlightFaceCount: number;
  vertexCount: number;
  vertexPositions: Float32Array;
  normalLinePositions: Float32Array;
  edgePositions: Float32Array;
  activeOriginalFaceIndices: Int32Array;
}

export function validateGeometryMeshPayload(payload: GeometryMeshData): GeometryMeshData {
  if (!Array.isArray(payload.vertices_xyz) || payload.vertices_xyz.length === 0) {
    throw new Error('Geometry mesh contains no vertices_xyz.');
  }
  if (!Array.isArray(payload.face_indices) || payload.face_indices.length === 0) {
    throw new Error('Geometry mesh contains no face_indices.');
  }
  const nVerts = payload.vertices_xyz.length;
  for (let i = 0; i < payload.face_indices.length; i++) {
    const tri = payload.face_indices[i];
    if (!Array.isArray(tri) || tri.length !== 3) {
      throw new Error(`Invalid triangle tuple at face index ${i}.`);
    }
    if (
      tri[0] < 0 ||
      tri[1] < 0 ||
      tri[2] < 0 ||
      tri[0] >= nVerts ||
      tri[1] >= nVerts ||
      tri[2] >= nVerts
    ) {
      throw new Error(`Out-of-bounds vertex index at face ${i}.`);
    }
  }
  return payload;
}

export function buildMeshRenderBuffers(
  mesh: GeometryMeshData,
  visibleZones?: Record<string, boolean>,
  selectedZone?: string | null,
  normalScale = 0.035,
): MeshRenderBuffers {
  const verts = mesh.vertices_xyz;
  const faces = mesh.face_indices;
  const normals = mesh.face_normals;
  const labels = mesh.surface_zones?.face_zone_labels ?? [];

  const activeFaceIndices: number[] = [];
  const highlightFaceIndices: number[] = [];

  for (let f = 0; f < faces.length; f++) {
    const label = labels[f] ?? 'suction_side';
    if (!visibleZones || visibleZones[label] !== false) {
      activeFaceIndices.push(f);
      if (selectedZone && label === selectedZone) {
        highlightFaceIndices.push(f);
      }
    }
  }

  const activeCount = activeFaceIndices.length;
  const positions = new Float32Array(activeCount * 9);
  const vertexColors = new Float32Array(activeCount * 9);
  const normalLinePositions = new Float32Array(activeCount * 6);
  const edgePositions = new Float32Array(activeCount * 18);
  const activeOriginalFaceIndices = new Int32Array(activeCount);

  for (let k = 0; k < activeCount; k++) {
    const f = activeFaceIndices[k];
    activeOriginalFaceIndices[k] = f;
    const [i0, i1, i2] = faces[f];
    const v0 = verts[i0];
    const v1 = verts[i1];
    const v2 = verts[i2];
    const label = labels[f] ?? 'suction_side';
    const [r, g, b] = ZONE_COLOR_MAP[label] ?? [0.45, 0.72, 0.92];

    const isSelected = Boolean(selectedZone && label === selectedZone);
    const dimFactor = selectedZone && !isSelected ? 0.38 : 1.0;

    const pOff = k * 9;
    positions[pOff] = v0[0];
    positions[pOff + 1] = v0[1];
    positions[pOff + 2] = v0[2];
    positions[pOff + 3] = v1[0];
    positions[pOff + 4] = v1[1];
    positions[pOff + 5] = v1[2];
    positions[pOff + 6] = v2[0];
    positions[pOff + 7] = v2[1];
    positions[pOff + 8] = v2[2];

    for (let c = 0; c < 3; c++) {
      vertexColors[pOff + c * 3] = Math.min(1, r * dimFactor);
      vertexColors[pOff + c * 3 + 1] = Math.min(1, g * dimFactor);
      vertexColors[pOff + c * 3 + 2] = Math.min(1, b * dimFactor);
    }

    const cx = (v0[0] + v1[0] + v2[0]) / 3;
    const cy = (v0[1] + v1[1] + v2[1]) / 3;
    const cz = (v0[2] + v1[2] + v2[2]) / 3;
    const fn = normals[f] ?? [0, 1, 0];
    const nOff = k * 6;
    normalLinePositions[nOff] = cx;
    normalLinePositions[nOff + 1] = cy;
    normalLinePositions[nOff + 2] = cz;
    normalLinePositions[nOff + 3] = cx + fn[0] * normalScale;
    normalLinePositions[nOff + 4] = cy + fn[1] * normalScale;
    normalLinePositions[nOff + 5] = cz + fn[2] * normalScale;

    const eOff = k * 18;
    edgePositions[eOff] = v0[0];
    edgePositions[eOff + 1] = v0[1];
    edgePositions[eOff + 2] = v0[2];
    edgePositions[eOff + 3] = v1[0];
    edgePositions[eOff + 4] = v1[1];
    edgePositions[eOff + 5] = v1[2];

    edgePositions[eOff + 6] = v1[0];
    edgePositions[eOff + 7] = v1[1];
    edgePositions[eOff + 8] = v1[2];
    edgePositions[eOff + 9] = v2[0];
    edgePositions[eOff + 10] = v2[1];
    edgePositions[eOff + 11] = v2[2];

    edgePositions[eOff + 12] = v2[0];
    edgePositions[eOff + 13] = v2[1];
    edgePositions[eOff + 14] = v2[2];
    edgePositions[eOff + 15] = v0[0];
    edgePositions[eOff + 16] = v0[1];
    edgePositions[eOff + 17] = v0[2];
  }

  const highlightPositions = new Float32Array(highlightFaceIndices.length * 9);
  for (let h = 0; h < highlightFaceIndices.length; h++) {
    const [i0, i1, i2] = faces[highlightFaceIndices[h]];
    const v0 = verts[i0];
    const v1 = verts[i1];
    const v2 = verts[i2];
    const off = h * 9;
    highlightPositions[off] = v0[0];
    highlightPositions[off + 1] = v0[1];
    highlightPositions[off + 2] = v0[2];
    highlightPositions[off + 3] = v1[0];
    highlightPositions[off + 4] = v1[1];
    highlightPositions[off + 5] = v1[2];
    highlightPositions[off + 6] = v2[0];
    highlightPositions[off + 7] = v2[1];
    highlightPositions[off + 8] = v2[2];
  }

  const vertexPositions = new Float32Array(verts.length * 3);
  for (let v = 0; v < verts.length; v++) {
    vertexPositions[v * 3] = verts[v][0];
    vertexPositions[v * 3 + 1] = verts[v][1];
    vertexPositions[v * 3 + 2] = verts[v][2];
  }

  return {
    positions,
    vertexColors,
    highlightPositions,
    faceCount: activeCount,
    highlightFaceCount: highlightFaceIndices.length,
    vertexCount: verts.length,
    vertexPositions,
    normalLinePositions,
    edgePositions,
    activeOriginalFaceIndices,
  };
}

/**
 * Local fallback ONLY when the backend /api/geometry/mesh endpoint is unreachable.
 * Clearly labeled as local emergency fallback synthetic placeholder.
 */
export function buildLocalFallbackMesh(): GeometryMeshData {
  const spanStations = 18;
  const profilePoints = 24;
  const span = 2.0;
  const vertices_xyz: [number, number, number][] = [];
  const face_indices: [number, number, number][] = [];
  const face_normals: [number, number, number][] = [];
  const face_zone_labels: string[] = [];

  for (let s = 0; s < spanStations; s++) {
    const t = s / (spanStations - 1);
    const z = (t - 0.5) * span;
    const chord = 0.85 - 0.35 * t;
    const twist = (t * 20 * Math.PI) / 180;
    const cosT = Math.cos(twist);
    const sinT = Math.sin(twist);

    for (let p = 0; p < profilePoints; p++) {
      const theta = (p / profilePoints) * Math.PI * 2;
      const xc = 0.5 * (1 - Math.cos(theta));
      const yt =
        5 *
        0.12 *
        (0.2969 * Math.sqrt(Math.max(xc, 0)) -
          0.126 * xc -
          0.3516 * xc ** 2 +
          0.2843 * xc ** 3 -
          0.1015 * xc ** 4);
      const yLocal = (Math.sin(theta) >= 0 ? yt : -yt) * chord;
      const xLocal = (xc - 0.25) * chord;
      const rx = xLocal * cosT - yLocal * sinT;
      const ry = xLocal * sinT + yLocal * cosT;
      vertices_xyz.push([rx, ry, z]);
    }
  }

  const pushTri = (a: number, b: number, c: number, zone: string) => {
    face_indices.push([a, b, c]);
    const va = vertices_xyz[a];
    const vb = vertices_xyz[b];
    const vc = vertices_xyz[c];
    const ux = vb[0] - va[0];
    const uy = vb[1] - va[1];
    const uz = vb[2] - va[2];
    const wx = vc[0] - va[0];
    const wy = vc[1] - va[1];
    const wz = vc[2] - va[2];
    let nx = uy * wz - uz * wy;
    let ny = uz * wx - ux * wz;
    let nz = ux * wy - uy * wx;
    const mag = Math.hypot(nx, ny, nz) || 1;
    nx /= mag;
    ny /= mag;
    nz /= mag;
    face_normals.push([nx, ny, nz]);
    face_zone_labels.push(zone);
  };

  for (let s = 0; s < spanStations - 1; s++) {
    for (let p = 0; p < profilePoints; p++) {
      const pNext = (p + 1) % profilePoints;
      const i00 = s * profilePoints + p;
      const i01 = s * profilePoints + pNext;
      const i10 = (s + 1) * profilePoints + p;
      const i11 = (s + 1) * profilePoints + pNext;

      const frac = p / profilePoints;
      const zone =
        frac < 0.1 || frac > 0.9
          ? 'trailing_edge'
          : Math.abs(frac - 0.5) < 0.12
            ? 'leading_edge'
            : frac < 0.5
              ? 'suction_side'
              : 'pressure_side';

      pushTri(i00, i10, i11, zone);
      pushTri(i00, i11, i01, zone);
    }
  }

  const zone_counts: Record<string, number> = {};
  for (const label of face_zone_labels) {
    zone_counts[label] = (zone_counts[label] ?? 0) + 1;
  }

  return {
    schema_version: '1.0-fallback',
    geometry_id: 'local_fallback_synthetic_blade',
    is_synthetic: true,
    provenance_label: 'LOCAL_FALLBACK_SYNTHETIC_GEOMETRY',
    frontend_placeholder_warning:
      'LOCAL FALLBACK — BACKEND API UNAVAILABLE; SYNTHETIC DEMONSTRATION GEOMETRY ONLY',
    units: 'synthetic_meters_demo',
    representation_kind: 'surface_only',
    bounding_box: {
      min: [-0.25, -0.15, -1.0],
      max: [0.65, 0.15, 1.0],
      extent: [0.9, 0.3, 2.0],
      centroid: [0.2, 0.0, 0.0],
    },
    vertex_count: vertices_xyz.length,
    face_count: face_indices.length,
    vertices_xyz,
    face_indices,
    face_normals,
    surface_zones: {
      identification_method: 'local_fallback_procedural',
      zone_counts,
      face_zone_labels,
    },
    gltf_export_note: 'Local fallback active when FastAPI /api/geometry/mesh is offline.',
    source_artifact: 'frontend/src/services/geometryService.ts (fallback)',
    dataSourceMode: 'local_fallback',
  };
}
