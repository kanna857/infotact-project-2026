export type NavTabId =
  | 'overview'
  | 'digital_twin'
  | 'aerodynamics'
  | 'thermal'
  | 'geometry'
  | 'system_status';

export interface HealthStatus {
  status: string;
  application_name: string;
  api_version: string;
  read_only_mode: boolean;
}

export interface SubsystemStatus {
  subsystem: string;
  status: string;
  software_ready: boolean;
  physically_validated: boolean;
  summary: string;
}

export interface SimulationStatusOverview {
  geometry: SubsystemStatus;
  aerodynamics: SubsystemStatus;
  thermal: SubsystemStatus;
  coupling: SubsystemStatus;
  readiness_note: string;
}

export interface HistoricalMetricItem {
  name: string;
  unit: string;
  value: number;
  provenance: string;
}

export interface AerodynamicsStatusData {
  status: string;
  warning_banner: string;
  reference_case: string;
  geometry: string | null;
  mach_number: number | null;
  angle_of_attack_deg: number | null;
  chord_m: number | null;
  turbulence_model: string | null;
  cfd_cell_count: number | null;
  cfd_reference_available: boolean;
  pilot_training_summary: Record<string, unknown> | null;
  historical_evaluation_summary: Record<string, unknown> | null;
  historical_metrics: HistoricalMetricItem[];
  limitations: string[];
}

export interface ThermalStatusData {
  status: string;
  warning_banner: string;
  governing_equation: string;
  heat_equation_status: string;
  material_configuration_status: string;
  boundary_condition_status: string;
  initial_condition_status: string;
  benchmark_verification_status: string;
  deepxde_status: string;
  smoke_test_summary: Record<string, unknown> | null;
  missing_physical_inputs: string[];
  limitations: string[];
}
