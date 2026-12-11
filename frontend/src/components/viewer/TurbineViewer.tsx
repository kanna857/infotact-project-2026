import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Canvas, type ThreeEvent, useFrame, useThree } from '@react-three/fiber';
import {
  ContactShadows,
  Environment,
  Grid,
  Lightformer,
  Line,
  OrbitControls,
  OrthographicCamera,
  PerspectiveCamera,
} from '@react-three/drei';
import { Camera, Maximize2, Minimize2, RefreshCw, RotateCcw } from 'lucide-react';
import * as THREE from 'three';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import {
  MATERIAL_PRESETS,
  buildMeshRenderBuffers,
  computeAngleDeg3D,
  computeDistance3D,
  computePresetCameraPose,
  wrapDegrees,
} from '../../services/geometryService';
import type {
  GeometryMeshData,
  HoveredSurfaceInfo,
  ObjectRotationState,
  SavedCameraView,
  ViewerDisplaySettings,
  VisualizationMode,
} from '../../types/geometry';

interface TurbineViewerProps {
  mesh: GeometryMeshData | null;
  settings: ViewerDisplaySettings;
  rotation: ObjectRotationState;
  measurementPoints: [number, number, number][];
  savedView: SavedCameraView | null;
  restoreViewToken: number;
  captureSignal: number;
  fullscreenSignal: number;
  onSelectMode: (mode: VisualizationMode) => void;
  onSelectZone: (zone: string | null) => void;
  onAddMeasurementPoint: (point: [number, number, number]) => void;
  onSaveCameraViewSnapshot: (snapshot: SavedCameraView) => void;
  onSyncAutoRotationAngle: (axis: 'xDeg' | 'yDeg' | 'zDeg', deg: number) => void;
  onResetCamera: () => void;
  onRefreshGeometry: () => void;
  onUserOrbitStart: () => void;
}

const CAMERA_FOV_DEG = 40;

interface CameraTransitionState {
  active: boolean;
  goalPos: THREE.Vector3;
  goalTarget: THREE.Vector3;
}

const BladeSceneContent: React.FC<{
  mesh: GeometryMeshData;
  settings: ViewerDisplaySettings;
  rotation: ObjectRotationState;
  measurementPoints: [number, number, number][];
  savedView: SavedCameraView | null;
  restoreViewToken: number;
  captureSignal: number;
  onHoverInfo: (info: HoveredSurfaceInfo | null) => void;
  onSelectZone: (zone: string | null) => void;
  onAddMeasurementPoint: (point: [number, number, number]) => void;
  onSaveCameraViewSnapshot: (snapshot: SavedCameraView) => void;
  onSyncAutoRotationAngle: (axis: 'xDeg' | 'yDeg' | 'zDeg', deg: number) => void;
  onUserOrbitStart: () => void;
  saveSnapshotToken: number;
}> = ({
  mesh,
  settings,
  rotation,
  measurementPoints,
  savedView,
  restoreViewToken,
  captureSignal,
  onHoverInfo,
  onSelectZone,
  onAddMeasurementPoint,
  onSaveCameraViewSnapshot,
  onSyncAutoRotationAngle,
  onUserOrbitStart,
  saveSnapshotToken,
}) => {
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const bladeGroupRef = useRef<THREE.Group | null>(null);
  const autoAccumRef = useRef<{ x: number; y: number; z: number }>({
    x: rotation.xDeg,
    y: rotation.yDeg,
    z: rotation.zDeg,
  });
  const transitionRef = useRef<CameraTransitionState>({
    active: false,
    goalPos: new THREE.Vector3(),
    goalTarget: new THREE.Vector3(),
  });
  const { camera, gl, size } = useThree();

  const aspectRatio = size.height > 0 ? size.width / size.height : 1.45;
  const presetPose = useMemo(
    () =>
      computePresetCameraPose(
        mesh.bounding_box,
        settings.cameraPreset,
        CAMERA_FOV_DEG,
        aspectRatio,
        1.16,
      ),
    [mesh.bounding_box, settings.cameraPreset, aspectRatio],
  );

  const buffers = useMemo(
    () => buildMeshRenderBuffers(mesh, settings.visibleZones, settings.selectedZone),
    [mesh, settings.visibleZones, settings.selectedZone],
  );

  const surfaceGeometry = useMemo(() => {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(buffers.positions, 3));
    geom.setAttribute('color', new THREE.BufferAttribute(buffers.vertexColors, 3));
    geom.computeVertexNormals();
    geom.computeBoundingSphere();
    return geom;
  }, [buffers]);

  const highlightGeometry = useMemo(() => {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(buffers.highlightPositions, 3));
    geom.computeVertexNormals();
    return geom;
  }, [buffers]);

  const edgeGeometry = useMemo(() => {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(buffers.edgePositions, 3));
    return geom;
  }, [buffers]);

  const normalsGeometry = useMemo(() => {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(buffers.normalLinePositions, 3));
    return geom;
  }, [buffers]);

  const vertexPointsGeometry = useMemo(() => {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(buffers.vertexPositions, 3));
    return geom;
  }, [buffers]);

  const boxGeometry = useMemo(() => {
    const [minX, minY, minZ] = mesh.bounding_box.min;
    const [maxX, maxY, maxZ] = mesh.bounding_box.max;
    const box = new THREE.Box3(
      new THREE.Vector3(minX, minY, minZ),
      new THREE.Vector3(maxX, maxY, maxZ),
    );
    const boxSize = new THREE.Vector3();
    const boxCenter = new THREE.Vector3();
    box.getSize(boxSize);
    box.getCenter(boxCenter);
    const g = new THREE.BoxGeometry(boxSize.x, boxSize.y, boxSize.z);
    const edges = new THREE.EdgesGeometry(g);
    g.dispose();
    return { edges, center: boxCenter };
  }, [mesh.bounding_box]);

  useEffect(() => {
    return () => {
      surfaceGeometry.dispose();
      highlightGeometry.dispose();
      edgeGeometry.dispose();
      normalsGeometry.dispose();
      vertexPointsGeometry.dispose();
      boxGeometry.edges.dispose();
    };
  }, [
    surfaceGeometry,
    highlightGeometry,
    edgeGeometry,
    normalsGeometry,
    vertexPointsGeometry,
    boxGeometry,
  ]);

  // Keep auto-accumulator aligned when manual sliders or reset are triggered
  useEffect(() => {
    autoAccumRef.current = {
      x: rotation.xDeg,
      y: rotation.yDeg,
      z: rotation.zDeg,
    };
  }, [rotation.xDeg, rotation.yDeg, rotation.zDeg, rotation.rotationResetToken]);

  // Initial snap + smooth preset transition
  const lastTokenRef = useRef<number>(-1);
  useEffect(() => {
    const ctrl = controlsRef.current;
    if (!ctrl) return;
    if (lastTokenRef.current === -1) {
      lastTokenRef.current = settings.cameraTransitionToken;
      ctrl.target.set(...presetPose.target);
      camera.position.set(...presetPose.position);
      ctrl.update();
      return;
    }
    if (lastTokenRef.current !== settings.cameraTransitionToken) {
      lastTokenRef.current = settings.cameraTransitionToken;
      transitionRef.current.goalPos.set(...presetPose.position);
      transitionRef.current.goalTarget.set(...presetPose.target);
      transitionRef.current.active = true;
    }
  }, [settings.cameraTransitionToken, presetPose, camera]);

  // Restore saved camera view smoothly
  const lastRestoreRef = useRef<number>(0);
  useEffect(() => {
    if (restoreViewToken === 0 || restoreViewToken === lastRestoreRef.current || !savedView) {
      return;
    }
    lastRestoreRef.current = restoreViewToken;
    transitionRef.current.goalPos.set(...savedView.position);
    transitionRef.current.goalTarget.set(...savedView.target);
    transitionRef.current.active = true;
  }, [restoreViewToken, savedView]);

  // Capture saved camera view snapshot when triggered
  const lastSaveSnapRef = useRef<number>(0);
  useEffect(() => {
    if (saveSnapshotToken === 0 || saveSnapshotToken === lastSaveSnapRef.current) return;
    lastSaveSnapRef.current = saveSnapshotToken;
    const ctrl = controlsRef.current;
    if (!ctrl) return;
    onSaveCameraViewSnapshot({
      position: [camera.position.x, camera.position.y, camera.position.z],
      target: [ctrl.target.x, ctrl.target.y, ctrl.target.z],
      projection: settings.cameraProjection,
      zoom: camera.zoom,
      savedAtLabel: new Date().toLocaleTimeString(),
    });
  }, [saveSnapshotToken, camera, settings.cameraProjection, onSaveCameraViewSnapshot]);

  // Export PNG screenshot from WebGL canvas
  const lastCaptureRef = useRef<number>(0);
  useEffect(() => {
    if (captureSignal === 0 || captureSignal === lastCaptureRef.current) return;
    lastCaptureRef.current = captureSignal;
    try {
      const dataUrl = gl.domElement.toDataURL('image/png');
      const link = document.createElement('a');
      link.href = dataUrl;
      link.download = `${mesh.geometry_id}_${settings.visualizationMode}.png`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    } catch {
      // Ignore if canvas capture is restricted in headless environment
    }
  }, [captureSignal, gl, mesh.geometry_id, settings.visualizationMode]);

  const syncCooldownRef = useRef<number>(0);
  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);

    // 1. Independent Object Auto-Rotation (360° turntable / pitch / roll)
    const grp = bladeGroupRef.current;
    if (grp) {
      if (rotation.autoRotateEnabled && !rotation.autoRotatePaused) {
        const sign = rotation.autoRotateDirection === 'cw' ? -1 : 1;
        const step = sign * rotation.autoRotateSpeedDegPerSec * dt;
        const axisKey =
          rotation.autoRotateAxis === 'horizontal'
            ? 'y'
            : rotation.autoRotateAxis === 'vertical'
              ? 'x'
              : 'z';
        autoAccumRef.current[axisKey] = wrapDegrees(autoAccumRef.current[axisKey] + step);
        syncCooldownRef.current += dt;
        if (syncCooldownRef.current >= 0.12) {
          syncCooldownRef.current = 0;
          const reactKey =
            axisKey === 'x' ? 'xDeg' : axisKey === 'y' ? 'yDeg' : 'zDeg';
          onSyncAutoRotationAngle(reactKey, Math.round(autoAccumRef.current[axisKey]));
        }
      }
      grp.rotation.set(
        THREE.MathUtils.degToRad(autoAccumRef.current.x),
        THREE.MathUtils.degToRad(autoAccumRef.current.y),
        THREE.MathUtils.degToRad(autoAccumRef.current.z),
      );
    }

    // 2. Smooth Camera Preset Transition
    const ctrl = controlsRef.current;
    if (ctrl && transitionRef.current.active) {
      const alpha = 1 - Math.exp(-8 * dt);
      camera.position.lerp(transitionRef.current.goalPos, alpha);
      ctrl.target.lerp(transitionRef.current.goalTarget, alpha);
      ctrl.update();
      if (
        camera.position.distanceTo(transitionRef.current.goalPos) < 0.006 &&
        ctrl.target.distanceTo(transitionRef.current.goalTarget) < 0.006
      ) {
        camera.position.copy(transitionRef.current.goalPos);
        ctrl.target.copy(transitionRef.current.goalTarget);
        ctrl.update();
        transitionRef.current.active = false;
      }
    }
  });

  const centroid = mesh.bounding_box.centroid;
  const matDef = MATERIAL_PRESETS[settings.materialPreset];
  const isWireframeMat =
    settings.visualizationMode === 'wireframe' || settings.materialPreset === 'wireframe_mat';
  const isTransparentMode =
    settings.visualizationMode === 'transparent' || settings.materialPreset === 'xray' || settings.opacity < 0.99;
  const effectiveOpacity =
    settings.materialPreset === 'xray' ? Math.min(settings.opacity, 0.36) : settings.opacity;

  const useVertexColors =
    settings.materialPreset === 'zone_colors' || settings.visualizationMode === 'engineering';

  const handlePointerMove = (e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    const localIdx = e.faceIndex ?? -1;
    if (localIdx < 0 || localIdx >= buffers.activeOriginalFaceIndices.length) {
      return;
    }
    const origFace = buffers.activeOriginalFaceIndices[localIdx];
    const zoneLabel = mesh.surface_zones.face_zone_labels[origFace] ?? 'unknown';
    onHoverInfo({
      originalFaceIndex: origFace,
      zoneLabel,
      point: [e.point.x, e.point.y, e.point.z],
    });
  };

  const handleClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    const localIdx = e.faceIndex ?? -1;
    if (localIdx < 0 || localIdx >= buffers.activeOriginalFaceIndices.length) {
      return;
    }
    const origFace = buffers.activeOriginalFaceIndices[localIdx];
    const zoneLabel = mesh.surface_zones.face_zone_labels[origFace] ?? 'unknown';

    if (settings.inspectionTool === 'zone_inspect') {
      onSelectZone(settings.selectedZone === zoneLabel ? null : zoneLabel);
    } else {
      onAddMeasurementPoint([e.point.x, e.point.y, e.point.z]);
    }
  };

  const gridExtent = Math.max(Math.ceil(presetPose.boundingRadius * 4.5), 4);
  const orthoScale = Math.max(size.height / Math.max(presetPose.boundingRadius * 3.1, 1.0), 120);
  const intensity = settings.lightingIntensity;

  return (
    <>
      <color attach="background" args={['#09101c']} />

      {/* Active Camera (Perspective or Orthographic) */}
      {settings.cameraProjection === 'perspective' ? (
        <PerspectiveCamera
          makeDefault
          fov={CAMERA_FOV_DEG}
          near={0.01}
          far={160}
          position={presetPose.position}
        />
      ) : (
        <OrthographicCamera
          makeDefault
          zoom={orthoScale}
          near={-60}
          far={160}
          position={presetPose.position}
        />
      )}

      {/* Offline Procedural Studio HDR Environment Reflections */}
      <Environment resolution={256} frames={1}>
        <Lightformer
          form="rect"
          intensity={2.2}
          color="#f8fafc"
          position={[4, 6, 4]}
          scale={[6, 3, 1]}
          target={[0, 0, 0]}
        />
        <Lightformer
          form="rect"
          intensity={1.4}
          color="#7dd3fc"
          position={[-5, 2, -4]}
          scale={[5, 4, 1]}
          target={[0, 0, 0]}
        />
        <Lightformer
          form="ring"
          intensity={0.9}
          color="#cbd5e1"
          position={[0, -5, 2]}
          scale={5}
          target={[0, 0, 0]}
        />
      </Environment>

      {/* Studio 3-point + Hemisphere Lighting */}
      <ambientLight intensity={0.45 * intensity} color="#f8fafc" />
      <hemisphereLight args={['#e0f2fe', '#162032', 0.62 * intensity]} />
      <directionalLight
        castShadow={settings.showShadows}
        position={[4.5, 6.5, 5]}
        intensity={1.7 * intensity}
        color="#ffffff"
        shadow-mapSize-width={1024}
        shadow-mapSize-height={1024}
      />
      <directionalLight position={[-5, 2.5, -4]} intensity={0.85 * intensity} color="#7dd3fc" />
      <directionalLight position={[1.5, -4.5, 3.5]} intensity={0.48 * intensity} color="#cbd5e1" />

      {/* Centered Blade Object Rotation Group (vertices themselves remain invariant) */}
      <group position={centroid}>
        <group ref={bladeGroupRef}>
          <group position={[-centroid[0], -centroid[1], -centroid[2]]}>
            {settings.showBlade && buffers.faceCount > 0 && (
              <mesh
                geometry={surfaceGeometry}
                castShadow
                receiveShadow
                onPointerMove={handlePointerMove}
                onPointerOut={() => onHoverInfo(null)}
                onClick={handleClick}
              >
                {isWireframeMat ? (
                  <meshBasicMaterial color="#38bdf8" wireframe />
                ) : (
                  <meshStandardMaterial
                    color={useVertexColors ? '#ffffff' : matDef.color}
                    vertexColors={useVertexColors}
                    metalness={settings.metalness}
                    roughness={settings.roughness}
                    transparent={isTransparentMode}
                    opacity={effectiveOpacity}
                    depthWrite={!isTransparentMode}
                    side={THREE.DoubleSide}
                  />
                )}
              </mesh>
            )}

            {/* Selected Surface Zone Highlight Overlay */}
            {settings.showBlade &&
              settings.selectedZone &&
              buffers.highlightFaceCount > 0 && (
                <mesh geometry={highlightGeometry}>
                  <meshStandardMaterial
                    color="#fbbf24"
                    emissive="#f59e0b"
                    emissiveIntensity={0.35}
                    roughness={0.25}
                    metalness={0.2}
                    transparent
                    opacity={0.55}
                    polygonOffset
                    polygonOffsetFactor={-1}
                    side={THREE.DoubleSide}
                  />
                </mesh>
              )}

            {(settings.showMeshEdges ||
              settings.visualizationMode === 'engineering' ||
              settings.materialPreset === 'xray') &&
              buffers.faceCount > 0 && (
                <lineSegments geometry={edgeGeometry}>
                  <lineBasicMaterial
                    color={settings.materialPreset === 'xray' ? '#7dd3fc' : '#e2e8f0'}
                    transparent
                    opacity={settings.materialPreset === 'xray' ? 0.42 : 0.34}
                  />
                </lineSegments>
              )}

            {(settings.showFaceNormals || settings.visualizationMode === 'inspection') &&
              buffers.faceCount > 0 && (
                <lineSegments geometry={normalsGeometry}>
                  <lineBasicMaterial color="#fbbf24" transparent opacity={0.84} />
                </lineSegments>
              )}

            {(settings.showVertexPoints || settings.visualizationMode === 'inspection') && (
              <points geometry={vertexPointsGeometry}>
                <pointsMaterial color="#38bdf8" size={0.012} sizeAttenuation />
              </points>
            )}

            {settings.showBoundingBox && (
              <lineSegments
                geometry={boxGeometry.edges}
                position={[boxGeometry.center.x, boxGeometry.center.y, boxGeometry.center.z]}
              >
                <lineBasicMaterial color="#22d3ee" transparent opacity={0.78} />
              </lineSegments>
            )}
          </group>
        </group>
      </group>

      {/* Interactive Measurement Overlay (World Hit Space) */}
      {measurementPoints.map((pt, idx) => (
        <mesh key={`${idx}-${pt[0]}`} position={pt}>
          <sphereGeometry args={[Math.max(presetPose.boundingRadius * 0.016, 0.012), 16, 16]} />
          <meshBasicMaterial color={idx === 1 && settings.inspectionTool === 'measure_angle' ? '#fbbf24' : '#34d399'} />
        </mesh>
      ))}
      {measurementPoints.length >= 2 && (
        <Line points={[measurementPoints[0], measurementPoints[1]]} color="#34d399" lineWidth={2} />
      )}
      {measurementPoints.length >= 3 && (
        <Line points={[measurementPoints[1], measurementPoints[2]]} color="#fbbf24" lineWidth={2} />
      )}

      {settings.showShadows && (
        <ContactShadows
          position={[centroid[0], mesh.bounding_box.min[1] - 0.125, centroid[2]]}
          opacity={0.45}
          scale={gridExtent}
          blur={2.4}
          far={4}
        />
      )}

      {settings.showGrid && (
        <Grid
          position={[centroid[0], mesh.bounding_box.min[1] - 0.13, centroid[2]]}
          args={[gridExtent, gridExtent]}
          cellSize={0.25}
          cellThickness={0.55}
          cellColor="#1e293b"
          sectionSize={1.0}
          sectionThickness={1}
          sectionColor="#334155"
          fadeDistance={Math.max(presetPose.maxDistance * 0.75, 12)}
        />
      )}

      {settings.showAxes && (
        <axesHelper args={[Math.max(presetPose.boundingRadius * 0.78, 0.75)]} />
      )}

      <OrbitControls
        ref={controlsRef}
        target={presetPose.target}
        enableDamping
        dampingFactor={0.07}
        enablePan
        panSpeed={0.9}
        rotateSpeed={0.85}
        zoomSpeed={0.95}
        minDistance={presetPose.minDistance}
        maxDistance={presetPose.maxDistance}
        onStart={() => {
          transitionRef.current.active = false;
          onUserOrbitStart();
        }}
      />
    </>
  );
};

export const TurbineViewer: React.FC<TurbineViewerProps> = ({
  mesh,
  settings,
  rotation,
  measurementPoints,
  savedView,
  restoreViewToken,
  captureSignal,
  fullscreenSignal,
  onSelectMode,
  onSelectZone,
  onAddMeasurementPoint,
  onSaveCameraViewSnapshot,
  onSyncAutoRotationAngle,
  onResetCamera,
  onRefreshGeometry,
  onUserOrbitStart,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [hoverInfo, setHoverInfo] = useState<HoveredSurfaceInfo | null>(null);
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);
  const [localCaptureToken, setLocalCaptureToken] = useState<number>(0);
  const [saveSnapToken, setSaveSnapToken] = useState<number>(0);

  // Sync fullscreen request from sidebar or toolbar button
  const toggleFullscreen = async () => {
    if (!containerRef.current) return;
    try {
      if (!document.fullscreenElement) {
        await containerRef.current.requestFullscreen();
      } else {
        await document.exitFullscreen();
      }
    } catch {
      // Ignore if fullscreen is disallowed by browser policy
    }
  };

  useEffect(() => {
    const onFsChange = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener('fullscreenchange', onFsChange);
    return () => document.removeEventListener('fullscreenchange', onFsChange);
  }, []);

  const lastFsSignalRef = useRef<number>(0);
  useEffect(() => {
    if (fullscreenSignal !== 0 && fullscreenSignal !== lastFsSignalRef.current) {
      lastFsSignalRef.current = fullscreenSignal;
      void toggleFullscreen();
    }
  }, [fullscreenSignal]);

  // Allow sidebar Save Camera button to ask BladeSceneContent for snapshot via custom window event or prop
  useEffect(() => {
    const handler = () => setSaveSnapToken((n) => n + 1);
    window.addEventListener('aerotwin-request-camera-snapshot', handler);
    return () => window.removeEventListener('aerotwin-request-camera-snapshot', handler);
  }, []);

  if (!mesh) {
    return (
      <div className="viewer-frame" style={{ display: 'grid', placeItems: 'center' }}>
        <div style={{ color: 'var(--text-secondary)', fontSize: 13 }}>
          Loading M3 synthetic blade mesh...
        </div>
      </div>
    );
  }

  const initialPose = computePresetCameraPose(mesh.bounding_box, 'three_quarter', CAMERA_FOV_DEG, 1.45, 1.16);
  const measuredDistance =
    measurementPoints.length >= 2
      ? computeDistance3D(measurementPoints[0], measurementPoints[1])
      : null;
  const measuredAngleDeg =
    measurementPoints.length >= 3
      ? computeAngleDeg3D(measurementPoints[0], measurementPoints[1], measurementPoints[2])
      : null;

  return (
    <div ref={containerRef} className="viewer-shell">
      {/* Top Viewer Toolbar */}
      <div className="viewer-toolbar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <strong style={{ fontSize: 13, color: '#f1f5f9' }}>{mesh.geometry_id}</strong>
          <span className="badge warn">{mesh.provenance_label}</span>
          <span className="badge info" style={{ textTransform: 'uppercase' }}>
            Mode: {settings.visualizationMode}
          </span>
          <span className="badge mono">
            Rot ({rotation.xDeg}°, {rotation.yDeg}°, {rotation.zDeg}°)
          </span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
          {(['realistic', 'engineering', 'wireframe', 'inspection', 'transparent'] as VisualizationMode[]).map(
            (m) => (
              <button
                key={m}
                type="button"
                className={`ctrl-btn ${settings.visualizationMode === m ? 'active' : ''}`}
                onClick={() => onSelectMode(m)}
                style={{ textTransform: 'capitalize', padding: '5px 9px', fontSize: 11.5 }}
              >
                {m}
              </button>
            ),
          )}
          <button
            type="button"
            className="ctrl-btn icon-btn"
            onClick={onResetCamera}
            title="Reset camera view"
          >
            <RotateCcw size={12} />
            <span>Reset View</span>
          </button>
          <button
            type="button"
            className="ctrl-btn icon-btn"
            onClick={() => setLocalCaptureToken((n) => n + 1)}
            title="Capture PNG screenshot"
          >
            <Camera size={12} />
            <span>PNG</span>
          </button>
          <button
            type="button"
            className="ctrl-btn icon-btn"
            onClick={onRefreshGeometry}
            title="Reload geometry from backend API"
          >
            <RefreshCw size={12} />
          </button>
          <button
            type="button"
            className="ctrl-btn icon-btn"
            onClick={() => void toggleFullscreen()}
            title="Toggle fullscreen viewer"
          >
            {isFullscreen ? <Minimize2 size={12} /> : <Maximize2 size={12} />}
          </button>
        </div>
      </div>

      {/* Main WebGL Viewport */}
      <div className="viewer-frame">
        <div className="viewer-overlay-top">
          <div
            className="overlay-chip"
            style={{ borderColor: 'rgba(245, 158, 11, 0.55)', color: '#fcd34d' }}
          >
            {mesh.frontend_placeholder_warning}
          </div>
          <div className="overlay-chip mono">
            V: {mesh.vertex_count.toLocaleString()} | F: {mesh.face_count.toLocaleString()} |{' '}
            {mesh.units}
          </div>
        </div>

        <Canvas
          shadows
          dpr={[1, 2]}
          gl={{
            antialias: true,
            preserveDrawingBuffer: true,
            toneMapping: THREE.ACESFilmicToneMapping,
            toneMappingExposure: 1.08,
          }}
          camera={{
            position: initialPose.position,
            fov: CAMERA_FOV_DEG,
            near: 0.01,
            far: 160,
          }}
        >
          <BladeSceneContent
            mesh={mesh}
            settings={settings}
            rotation={rotation}
            measurementPoints={measurementPoints}
            savedView={savedView}
            restoreViewToken={restoreViewToken}
            captureSignal={captureSignal + localCaptureToken}
            onHoverInfo={setHoverInfo}
            onSelectZone={onSelectZone}
            onAddMeasurementPoint={onAddMeasurementPoint}
            onSaveCameraViewSnapshot={onSaveCameraViewSnapshot}
            onSyncAutoRotationAngle={onSyncAutoRotationAngle}
            onUserOrbitStart={onUserOrbitStart}
            saveSnapshotToken={saveSnapToken}
          />
        </Canvas>

        {/* Bottom HUD: Hover Inspection Readout & Measurement Output */}
        <div className="viewer-overlay-bottom">
          <div className="overlay-chip mono">
            {hoverInfo
              ? `Face #${hoverInfo.originalFaceIndex} | Zone: ${hoverInfo.zoneLabel} | (${hoverInfo.point[0].toFixed(3)}, ${hoverInfo.point[1].toFixed(3)}, ${hoverInfo.point[2].toFixed(3)})`
              : `Source: ${mesh.source_artifact}`}
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            {measuredDistance !== null && (
              <div className="overlay-chip mono" style={{ borderColor: '#34d399', color: '#6ee7b7' }}>
                Dist: {measuredDistance.toFixed(4)} {mesh.units}
              </div>
            )}
            {measuredAngleDeg !== null && (
              <div className="overlay-chip mono" style={{ borderColor: '#fbbf24', color: '#fde68a' }}>
                Angle: {measuredAngleDeg.toFixed(2)}°
              </div>
            )}
            <button
              type="button"
              className="overlay-chip overlay-action-btn"
              onClick={onResetCamera}
            >
              <RotateCcw size={12} />
              <span>Reset Camera</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
