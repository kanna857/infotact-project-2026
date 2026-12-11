import React from 'react';
import {
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Pause,
  Play,
  RotateCcw,
  RotateCw,
} from 'lucide-react';
import { wrapDegrees } from '../../services/geometryService';
import type {
  AutoRotateAxis,
  AutoRotateDirection,
  AutoRotateSpeedPreset,
  ObjectRotationState,
} from '../../types/geometry';

interface RotationControlsProps {
  rotation: ObjectRotationState;
  onUpdateRotation: (patch: Partial<ObjectRotationState>) => void;
  onResetObjectRotation: () => void;
  onResetAnimation: () => void;
}

const SPEED_MAP: Record<Exclude<AutoRotateSpeedPreset, 'custom'>, number> = {
  slow: 12,
  normal: 30,
  fast: 72,
};

export const RotationControls: React.FC<RotationControlsProps> = ({
  rotation,
  onUpdateRotation,
  onResetObjectRotation,
  onResetAnimation,
}) => {
  const stepAxis = (axis: 'xDeg' | 'yDeg' | 'zDeg', deltaDeg: number) => {
    onUpdateRotation({ [axis]: Math.round(wrapDegrees(rotation[axis] + deltaDeg)) });
  };

  const applySpeedPreset = (preset: Exclude<AutoRotateSpeedPreset, 'custom'>) => {
    onUpdateRotation({
      autoRotateSpeedPreset: preset,
      autoRotateSpeedDegPerSec: SPEED_MAP[preset],
    });
  };

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <div className="card-title">Rotation &amp; Turntable Controls</div>
          <div className="card-subtitle">Object transforms independent of camera orbit</div>
        </div>
        <button
          type="button"
          className="ctrl-btn"
          onClick={onResetObjectRotation}
          style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}
          title="Reset X/Y/Z object angles to 0°"
        >
          <RotateCcw size={12} />
          <span>Reset</span>
        </button>
      </div>

      {/* A. Manual Object Rotation */}
      <div className="control-group">
        <div className="control-label">A. Object Rotation (Mesh Group)</div>

        <div className="slider-row">
          <div className="slider-head">
            <span>Rotate X (Pitch Up / Down)</span>
            <span className="mono">{rotation.xDeg.toFixed(0)}°</span>
          </div>
          <input
            type="range"
            min={-180}
            max={180}
            step={1}
            value={rotation.xDeg}
            onChange={(e) => onUpdateRotation({ xDeg: Number(e.target.value) })}
          />
        </div>

        <div className="slider-row">
          <div className="slider-head">
            <span>Rotate Y (Yaw Left / Right)</span>
            <span className="mono">{rotation.yDeg.toFixed(0)}°</span>
          </div>
          <input
            type="range"
            min={-180}
            max={180}
            step={1}
            value={rotation.yDeg}
            onChange={(e) => onUpdateRotation({ yDeg: Number(e.target.value) })}
          />
        </div>

        <div className="slider-row">
          <div className="slider-head">
            <span>Rotate Z (Roll CW / CCW)</span>
            <span className="mono">{rotation.zDeg.toFixed(0)}°</span>
          </div>
          <input
            type="range"
            min={-180}
            max={180}
            step={1}
            value={rotation.zDeg}
            onChange={(e) => onUpdateRotation({ zDeg: Number(e.target.value) })}
          />
        </div>

        <div className="btn-grid-3">
          <button
            type="button"
            className="ctrl-btn icon-btn"
            onClick={() => stepAxis('yDeg', -15)}
            title="Rotate Left (-15° Y)"
          >
            <ArrowLeft size={12} />
            <span>Left</span>
          </button>
          <button
            type="button"
            className="ctrl-btn icon-btn"
            onClick={() => stepAxis('xDeg', -15)}
            title="Rotate Up (-15° X)"
          >
            <ArrowUp size={12} />
            <span>Up</span>
          </button>
          <button
            type="button"
            className="ctrl-btn icon-btn"
            onClick={() => stepAxis('yDeg', 15)}
            title="Rotate Right (+15° Y)"
          >
            <ArrowRight size={12} />
            <span>Right</span>
          </button>
          <button
            type="button"
            className="ctrl-btn icon-btn"
            onClick={() => stepAxis('zDeg', 15)}
            title="Anticlockwise (+15° Z)"
          >
            <RotateCcw size={12} />
            <span>CCW</span>
          </button>
          <button
            type="button"
            className="ctrl-btn icon-btn"
            onClick={() => stepAxis('xDeg', 15)}
            title="Rotate Down (+15° X)"
          >
            <ArrowDown size={12} />
            <span>Down</span>
          </button>
          <button
            type="button"
            className="ctrl-btn icon-btn"
            onClick={() => stepAxis('zDeg', -15)}
            title="Clockwise (-15° Z)"
          >
            <RotateCw size={12} />
            <span>CW</span>
          </button>
        </div>
      </div>

      {/* B. Auto Rotation & Turntable */}
      <div className="control-group">
        <div className="control-label">B. 360° Auto-Rotation &amp; Turntable</div>

        <div className="btn-grid">
          <button
            type="button"
            className={`ctrl-btn ${rotation.autoRotateEnabled ? 'active' : ''}`}
            onClick={() =>
              onUpdateRotation({
                autoRotateEnabled: !rotation.autoRotateEnabled,
                autoRotatePaused: false,
              })
            }
          >
            {rotation.autoRotateEnabled ? 'Auto Rotate: ON' : 'Auto Rotate: OFF'}
          </button>
          <button
            type="button"
            className={`ctrl-btn icon-btn ${rotation.autoRotatePaused ? 'active' : ''}`}
            disabled={!rotation.autoRotateEnabled}
            onClick={() =>
              onUpdateRotation({ autoRotatePaused: !rotation.autoRotatePaused })
            }
          >
            {rotation.autoRotatePaused ? <Play size={12} /> : <Pause size={12} />}
            <span>{rotation.autoRotatePaused ? 'Resume' : 'Pause'}</span>
          </button>
        </div>

        <div className="btn-grid-3">
          {(['horizontal', 'vertical', 'roll'] as AutoRotateAxis[]).map((axis) => (
            <button
              key={axis}
              type="button"
              className={`ctrl-btn ${rotation.autoRotateAxis === axis ? 'active' : ''}`}
              onClick={() => onUpdateRotation({ autoRotateAxis: axis })}
            >
              {axis === 'horizontal' ? 'Horiz (Y)' : axis === 'vertical' ? 'Vert (X)' : 'Roll (Z)'}
            </button>
          ))}
        </div>

        <div className="btn-grid">
          {(['cw', 'ccw'] as AutoRotateDirection[]).map((dir) => (
            <button
              key={dir}
              type="button"
              className={`ctrl-btn ${rotation.autoRotateDirection === dir ? 'active' : ''}`}
              onClick={() => onUpdateRotation({ autoRotateDirection: dir })}
            >
              {dir === 'cw' ? 'Clockwise (CW)' : 'Anticlockwise (CCW)'}
            </button>
          ))}
        </div>

        <div className="btn-grid-4">
          {(['slow', 'normal', 'fast'] as const).map((preset) => (
            <button
              key={preset}
              type="button"
              className={`ctrl-btn ${rotation.autoRotateSpeedPreset === preset ? 'active' : ''}`}
              onClick={() => applySpeedPreset(preset)}
            >
              {preset.charAt(0).toUpperCase() + preset.slice(1)}
            </button>
          ))}
          <button
            type="button"
            className={`ctrl-btn ${rotation.autoRotateSpeedPreset === 'custom' ? 'active' : ''}`}
            onClick={() => onUpdateRotation({ autoRotateSpeedPreset: 'custom' })}
          >
            Custom
          </button>
        </div>

        <div className="slider-row">
          <div className="slider-head">
            <span>Turntable Speed</span>
            <span className="mono">{rotation.autoRotateSpeedDegPerSec.toFixed(0)}°/s</span>
          </div>
          <input
            type="range"
            min={2}
            max={120}
            step={1}
            value={rotation.autoRotateSpeedDegPerSec}
            onChange={(e) =>
              onUpdateRotation({
                autoRotateSpeedPreset: 'custom',
                autoRotateSpeedDegPerSec: Number(e.target.value),
              })
            }
          />
        </div>

        <button type="button" className="ctrl-btn" onClick={onResetAnimation}>
          Reset Animation &amp; Orientation
        </button>
      </div>
    </div>
  );
};
