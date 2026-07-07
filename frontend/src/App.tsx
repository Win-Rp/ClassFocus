import { useEffect } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";

import { AppShell } from "@/components/AppShell";
import { ToastStack } from "@/components/ToastStack";
import { AlertsPage } from "@/pages/AlertsPage";
import { MonitorPage } from "@/pages/MonitorPage";
import { PeoplePage } from "@/pages/PeoplePage";
import { SettingsPage } from "@/pages/SettingsPage";
import { useClassFocusStore } from "@/stores/useClassFocusStore";

export default function App() {
  const hydrate = useClassFocusStore((state) => state.hydrate);
  const connectRealtime = useClassFocusStore((state) => state.connectRealtime);

  useEffect(() => {
    void hydrate();
    const cleanup = connectRealtime();
    return cleanup;
  }, [hydrate, connectRealtime]);

  return (
    <BrowserRouter>
      <ToastStack />
      <Routes>
        <Route element={<AppShell />}>
          <Route path="/" element={<Navigate to="/monitor" replace />} />
          <Route path="/monitor" element={<MonitorPage />} />
          <Route path="/alerts" element={<AlertsPage />} />
          <Route path="/people" element={<PeoplePage />} />
          <Route path="/settings" element={<SettingsPage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
