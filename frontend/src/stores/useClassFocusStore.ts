import { create } from "zustand";

import { api, apiBase } from "@/services/api";
import type { AlertRecord, DashboardState, Person, Settings, ToastAlert } from "@/types";

type PersonDraft = {
  id?: number;
  name: string;
  code: string;
  role: "teacher" | "student";
  enabled: boolean;
  avatar?: File | null;
};

type StoreState = {
  dashboard: DashboardState | null;
  alerts: AlertRecord[];
  people: Person[];
  settings: Settings | null;
  wsStatus: "idle" | "connected" | "closed";
  loading: boolean;
  error: string | null;
  toasts: ToastAlert[];
  hydrate: () => Promise<void>;
  refreshAlerts: () => Promise<void>;
  refreshPeople: () => Promise<void>;
  saveSettings: (payload: Partial<Settings>) => Promise<void>;
  savePerson: (payload: PersonDraft) => Promise<void>;
  deletePerson: (id: number) => Promise<void>;
  setAlertProcessed: (id: number, processed: boolean) => Promise<void>;
  dismissToast: (id: string) => void;
  connectRealtime: () => () => void;
  toggleAnalysis: (running: boolean) => Promise<void>;
};

const toastKeys = new Set<string>();

function buildFormData(payload: PersonDraft) {
  const data = new FormData();
  data.append("name", payload.name);
  data.append("code", payload.code);
  data.append("role", payload.role);
  data.append("enabled", String(payload.enabled));
  if (payload.avatar) {
    data.append("avatar", payload.avatar);
  }
  return data;
}

export const useClassFocusStore = create<StoreState>((set, get) => ({
  dashboard: null,
  alerts: [],
  people: [],
  settings: null,
  wsStatus: "idle",
  loading: false,
  error: null,
  toasts: [],

  hydrate: async () => {
    set({ loading: true, error: null });
    try {
      const [dashboard, alerts, people, settings] = await Promise.all([
        api.getDashboard(),
        api.getAlerts(),
        api.getPeople(),
        api.getSettings(),
      ]);
      set({
        dashboard: dashboard.engine,
        alerts,
        people,
        settings,
        loading: false,
      });
    } catch (error) {
      set({
        loading: false,
        error: error instanceof Error ? error.message : "初始化失败",
      });
    }
  },

  refreshAlerts: async () => {
    const alerts = await api.getAlerts();
    set({ alerts });
  },

  refreshPeople: async () => {
    const people = await api.getPeople();
    set({ people });
  },

  saveSettings: async (payload) => {
    const settings = await api.saveSettings(payload);
    set({ settings });
  },

  savePerson: async (payload) => {
    if (payload.id) {
      await api.updatePerson(payload.id, buildFormData(payload));
    } else {
      await api.createPerson(buildFormData(payload));
    }
    await get().refreshPeople();
  },

  deletePerson: async (id) => {
    await api.deletePerson(id);
    await get().refreshPeople();
  },

  setAlertProcessed: async (id, processed) => {
    await api.processAlert(id, processed);
    await get().refreshAlerts();
  },

  dismissToast: (id) => {
    set((state) => ({
      toasts: state.toasts.filter((item) => item.id !== id),
    }));
  },

  connectRealtime: () => {
    const ws = new WebSocket(`${apiBase.replace("http", "ws")}/ws/realtime`);
    set({ wsStatus: "idle" });

    ws.onopen = () => set({ wsStatus: "connected" });
    ws.onclose = () => set({ wsStatus: "closed" });
    ws.onerror = () => set({ wsStatus: "closed" });
    ws.onmessage = (event) => {
      const payload = JSON.parse(event.data) as DashboardState;
      const nextToasts = [...get().toasts];
      let hasNewAlerts = false;
      for (const alert of payload.recentAlerts) {
        const toastId = `${alert.type}:${alert.targetName || "guest"}:${alert.happenedAt}`;
        if (toastKeys.has(toastId)) {
          continue;
        }
        toastKeys.add(toastId);
        hasNewAlerts = true;
        nextToasts.unshift({
          id: toastId,
          title: alert.title,
          detail: alert.detail,
          level: alert.level,
          happenedAt: alert.happenedAt,
        });
      }

      set({
        dashboard: payload,
        toasts: nextToasts.slice(0, 6),
      });
      if (hasNewAlerts) {
        void get().refreshAlerts();
      }
    };

    return () => {
      ws.close();
    };
  },

  toggleAnalysis: async (running) => {
    if (running) {
      await api.stopAnalysis();
    } else {
      await api.startAnalysis();
    }
  },
}));
