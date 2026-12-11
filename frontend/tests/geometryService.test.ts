import { describe, expect, it } from 'vitest';
import {
  MATERIAL_PRESETS,
  buildLocalFallbackMesh,
  buildMeshRenderBuffers,
  computeAngleDeg3D,
  computeDistance3D,
  computeFittedCameraPose,
  computePresetCameraPose,
  validateGeometryMeshPayload,
  wrapDegrees,
} from '../src/services/geometryService';

describe('geometryService M3 mesh parsing, camera presets, and measurement math', () => {
  it('computes fitted three-quarter and orthographic camera presets around the centroid', () => {
    const fallback = buildLocalFallbackMesh();
    const poseWide = computeFittedCameraPose(fallback.bounding_box, 40, 1.6);
    const poseNarrow = computeFittedCameraPose(fallback.bounding_box, 40, 0.8);

    expect(poseWide.target).toEqual(fallback.bounding_box.centroid);
    expect(poseWide.minDistance).toBeGreaterThan(0);
    expect(poseWide.maxDistance).toBeGreaterThan(poseWide.minDistance);

    const distWide = computeDistance3D(poseWide.position, poseWide.target);
    const distNarrow = computeDistance3D(poseNarrow.position, poseNarrow.target);
    expect(distNarrow).toBeGreaterThan(distWide);

    for (const preset of ['front', 'back', 'left', 'right', 'top', 'bottom', 'isometric'] as const) {
      const p = computePresetCameraPose(fallback.bounding_box, preset, 40, 1.45);
      expect(p.target).toEqual(fallback.bounding_box.centroid);
      expect(computeDistance3D(p.position, p.target)).toBeGreaterThan(0.5);
    }
  });

  it('builds vertex points, face index mapping, and selected zone highlight buffers cleanly', () => {
    const fallback = buildLocalFallbackMesh();
    const validated = validateGeometryMeshPayload(fallback);
    const buffers = buildMeshRenderBuffers(validated, undefined, 'leading_edge');

    expect(buffers.faceCount).toBe(fallback.face_indices.length);
    expect(buffers.vertexPositions.length).toBe(fallback.vertices_xyz.length * 3);
    expect(buffers.activeOriginalFaceIndices.length).toBe(fallback.face_indices.length);
    expect(buffers.highlightFaceCount).toBe(fallback.surface_zones.zone_counts.leading_edge);
    expect(buffers.highlightPositions.length).toBe(
      fallback.surface_zones.zone_counts.leading_edge * 9,
    );
  });

  it('filters faces cleanly when toggling surface zones off', () => {
    const fallback = buildLocalFallbackMesh();
    const onlyLeading = buildMeshRenderBuffers(fallback, {
      leading_edge: true,
      trailing_edge: false,
      suction_side: false,
      pressure_side: false,
    });
    expect(onlyLeading.faceCount).toBe(fallback.surface_zones.zone_counts.leading_edge);
  });

  it('rejects out-of-bounds vertex indices strictly', () => {
    const fallback = buildLocalFallbackMesh();
    const corrupted = {
      ...fallback,
      face_indices: [[0, 1, 999999]] as [number, number, number][],
    };
    expect(() => validateGeometryMeshPayload(corrupted)).toThrow(/Out-of-bounds/);
  });

  it('wraps rotation degrees within [-180, 180] and computes accurate 3D distances & angles', () => {
    expect(wrapDegrees(195)).toBe(-165);
    expect(wrapDegrees(-195)).toBe(165);
    expect(wrapDegrees(0)).toBe(0);

    expect(computeDistance3D([0, 0, 0], [3, 4, 0])).toBeCloseTo(5.0, 8);
    expect(computeAngleDeg3D([1, 0, 0], [0, 0, 0], [0, 1, 0])).toBeCloseTo(90.0, 6);
    expect(computeAngleDeg3D([1, 0, 0], [0, 0, 0], [1, 0, 0])).toBeCloseTo(0.0, 6);
    expect(Object.keys(MATERIAL_PRESETS)).toContain('brushed_titanium');
  });
});
