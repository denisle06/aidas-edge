export type DriverStatus = 'attentive' | 'warning' | 'dangerous' | 'unknown';
export type TripStatus = 'active' | 'finalizing' | 'completed' | 'interrupted';
export type DataState = 'loading' | 'empty' | 'valid' | 'stale' | 'unavailable' | 'error' | 'reconnecting';

export interface DashboardSnapshot {
  trip_uuid: string | null;
  trip_status: 'idle' | TripStatus;
  driver_id: string | null;
  speed_kmh: number | null;
  duration_seconds: number | null;
  distance_km: number | null;
  driver_status: DriverStatus;
  fatigue_risk_score?: number | null;
  fatigue_risk_level?: string;
  fatigue_risk_source?: string;
  source: string | null;
  updated_at: string;
}

export interface AIStatus {
  driver_id?: string | null;
  trip_uuid?: string | null;
  fatigue_risk_score?: number | null;
  fatigue_risk_level?: string;
  fatigue_risk_source?: string;
  recording?: { status: string; trip_uuid: string | null; error: string | null };
  live_sync?: { pending_trips:number; last_error:string|null };
  status: string;
  model_name: string | null;
  model_version: string | null;
  model_status: 'available' | 'partial' | 'not_configured' | 'missing' | 'error' | string;
  unavailable_reason: string | null;
  driver_status: DriverStatus;
  confidence: number | null;
  inference_fps: number | null;
  latency_ms: number | null;
  behavior_model_name: string | null;
  behavior_model_status: string;
  behavior_unavailable_reason: string | null;
  behavior_provider: string | null;
  behavior_inference_fps: number | null;
  behavior_latency_ms: number | null;
  behavior_detections: Detection[];
  drowsiness_model_name: string | null;
  face_detector_name: string | null;
  drowsiness_model_status: string;
  drowsiness_unavailable_reason: string | null;
  drowsiness_provider: string | null;
  drowsiness_state: string;
  drowsiness_confidence: number | null;
  drowsiness_face_detected: boolean | null;
  drowsiness_face_bbox: number[] | null;
  drowsiness_inference_fps: number | null;
  drowsiness_latency_ms: number | null;
  drowsiness_detections: Detection[];
  camera_status: string;
  camera_source?: string;
  camera_unavailable_reason: string | null;
  camera_captured_fps: number | null;
  updated_at: string;
  source: string | null;
}

export interface Detection {
  class_id: number;
  class_name: string;
  confidence: number;
  bbox: [number, number, number, number];
  pipeline: 'behavior' | 'drowsiness' | string;
  model_name: string;
  model_version: string | null;
}

export interface AILog {
  log_id: string;
  ts: string;
  level: string;
  message: string;
  event_id?: string | null;
  trip_uuid?: string | null;
  source?: string | null;
}

export interface CursorPage<T> {
  items: T[];
  next_cursor: string | null;
}

export interface TripSummary {
  trip_uuid: string;
  driver_id: string;
  device_id?: string;
  start_time: string;
  end_time: string | null;
  status: TripStatus;
  duration_seconds: number;
  distance_km: number;
  avg_speed_kmh: number | null;
  event_count: number;
  source: string;
  origin: string;
  revision: number;
}

export interface RoutePoint { ts: string; lat: number; lon: number }
export interface RouteMarker { event_id: string; ts: string; lat: number; lon: number; subparam: string; severity: number }
export interface TripRoute { points: RoutePoint[]; event_markers: RouteMarker[]; truncated: boolean }
export interface TripEvent {
  event_id: string;
  ts: string;
  type: string;
  detail: string | null;
  severity: number;
  duration_seconds: number;
  segment_id: string | null;
  source: string;
}
export interface VideoSegment {
  segment_id: string;
  start_time: string;
  end_time: string | null;
  size_bytes: number | null;
  source: string;
  availability: 'available' | 'unavailable' | 'expired' | string;
  playback_url: string | null;
}

export interface SyncStatus {
  status: string;
  active_batch_id: string | null;
  total_bytes: number;
  acknowledged_bytes: number;
  transferring_bytes: number;
  upload_bps: number | null;
  pending_count: number;
  last_successful_sync_at: string | null;
  next_scheduled_at: string | null;
  platform_reachable: boolean;
  last_error?: string | null;
}
export interface SyncBatch {
  batch_id: string;
  window_start: string;
  window_end: string;
  total_bytes: number;
  acknowledged_bytes: number;
  status: string;
  retry_count: number;
  last_error?: string | null;
}
export interface SystemHealth {
  cpu_percent: number | null;
  gpu_percent: number | null;
  ram_percent: number | null;
  disk_percent: number | null;
  temperature_c: number | null;
  network_status: string | null;
  platform_reachable: boolean;
  camera_status: string | null;
  gps_status: string | null;
  telemetry_source: string | null;
  updated_at: string;
  ai_status?: string | null;
  recording_status?: string | null;
}

export interface LiveEnvelope<T = unknown> {
  type: string;
  boot_id: string;
  seq: number;
  ts: string;
  data: T;
}

export interface APIErrorEnvelope {
  error: { code: string; message: string; details?: unknown };
}
