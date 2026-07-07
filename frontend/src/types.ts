export type PersonRole = "teacher" | "student";

export type TargetStatus = "normal" | "focus_low" | "leave" | "absent" | "unknown";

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
};

export type AlertRecord = {
  id: number;
  type: "unauthorized" | "focus_low" | "leave" | "absence" | "device";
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
    averageFocus: number;
    deviceHealthy: boolean;
  };
};

export type Settings = {
  id: number;
  camera_source: string;
  focus_threshold: number;
  leave_duration_seconds: number;
  absence_duration_seconds: number;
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

export type CameraDevice = {
  label: string;
  source: string;
  device_index?: string;
};

