export type PersonRole = "teacher" | "student";

export type TargetStatus =
  | "normal"
  | "identity_uncertain"
  | "temporarily_unobservable"
  | "face_not_visible"
  | "focus_low"
  | "leave"
  | "absent"
  | "unknown"
  | "unknown_presence"
  | "unauthorized_confirmed";

export type Person = {
  id: number;
  name: string;
  code: string;
  role: PersonRole;
  enabled: boolean;
  avatarPath?: string | null;
  createdAt: string;
  updatedAt: string;
};

export type RealtimeTarget = {
  trackId: string;
  name?: string | null;
  role?: PersonRole | null;
  authorized: boolean;
  focusScore?: number | null;
  focusLevel?: "high" | "medium" | "low" | null;
  status: TargetStatus;
  bbox: [number, number, number, number];
  matchScore?: number;
  identitySource?: string;
  attentionEvidence?: string | null;
  evidenceSeconds?: number;
  faceHiddenSeconds?: number;
  presenceSeconds?: number;
  evidenceHits?: number;
  poseCalibrated?: boolean;
  inClassTime?: boolean;
};

export type AlertRecord = {
  id: number;
  type: "unauthorized" | "focus_low" | "face_not_visible" | "leave" | "absence" | "device";
  level: "info" | "warning" | "critical";
  title: string;
  detail: string;
  target_name?: string | null;
  screenshot_path?: string | null;
  happened_at: string;
  processed: boolean;
};

export type DashboardState = {
  running: boolean;
  cameraStatus: string;
  timestamp: string;
  targets: RealtimeTarget[];
  recentAlerts: Array<{
    type: string;
    level: string;
    title: string;
    detail: string;
    targetName?: string | null;
    happenedAt: string;
  }>;
  stats: {
    authorizedCount: number;
    unauthorizedCount: number;
    unknownCount?: number;
    averageFocus: number;
    deviceHealthy: boolean;
    inClassTime?: boolean;
  };
};

export type Settings = {
  id: number;
  camera_source: string;
  camera_type: string;
  focus_threshold: number;
  leave_duration_seconds: number;
  absence_duration_seconds: number;
  focus_low_duration_seconds: number;
  face_missing_grace_seconds: number;
  unauthorized_confirm_seconds: number;
  unauthorized_min_hits: number;
  class_schedule_enabled: boolean;
  class_start_time: string;
  class_end_time: string;
  alert_popup_enabled: boolean;
  updated_at: string;
};

export type ToastAlert = {
  id: string;
  title: string;
  detail: string;
  level: string;
  happenedAt: string;
};

