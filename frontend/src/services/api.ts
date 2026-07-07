import type { AlertRecord, CameraDevice, DashboardState, Person, Settings } from "@/types";

const DEFAULT_API_BASE = "http://127.0.0.1:8000";

export const apiBase =
  import.meta.env.VITE_API_BASE?.replace(/\/$/, "") ||
  DEFAULT_API_BASE;

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${apiBase}${path}`, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...init?.headers,
    },
  });

  if (!response.ok) {
    const payload = (await response.json().catch(() => ({}))) as { detail?: string };
    throw new Error(payload.detail || "请求失败");
  }

  return (await response.json()) as T;
}

export const api = {
  getDashboard: () => request<{ engine: DashboardState; pendingAlerts: number }>("/api/dashboard/status"),
  getPeople: () => request<Person[]>("/api/people"),
  getAlerts: () => request<AlertRecord[]>("/api/alerts"),
  getSettings: () => request<Settings>("/api/settings"),
  saveSettings: (payload: Partial<Settings>) =>
    request<Settings>("/api/settings", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  createPerson: (payload: FormData) =>
    request<Person>("/api/people", {
      method: "POST",
      body: payload,
    }),
  updatePerson: (id: number, payload: FormData) =>
    request<Person>(`/api/people/${id}`, {
      method: "PUT",
      body: payload,
    }),
  deletePerson: (id: number) =>
    request<{ ok: boolean }>(`/api/people/${id}`, {
      method: "DELETE",
    }),
  processAlert: (id: number, processed: boolean) =>
    request<AlertRecord>(`/api/alerts/${id}/process`, {
      method: "PUT",
      body: JSON.stringify({ processed }),
    }),
  startAnalysis: () =>
    request<{ running: boolean }>("/api/analysis/start", {
      method: "POST",
    }),
  stopAnalysis: () =>
    request<{ running: boolean }>("/api/analysis/stop", {
      method: "POST",
    }),
  testCamera: (source: string) =>
    request<{ ok: boolean }>("/api/camera/test", {
      method: "POST",
      body: JSON.stringify({ source }),
    }),
  getCameras: () => request<{ items: CameraDevice[] }>("/api/cameras"),
  snapshot: (source: string) => {
    const url = `${apiBase}/api/camera/snapshot`;
    return fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source }),
    }).then(async (response) => {
      if (!response.ok) {
        throw new Error("抓拍失败");
      }
      const blob = await response.blob();
      return new File([blob], `snapshot-${Date.now()}.jpg`, { type: "image/jpeg" });
    });
  },
};

