import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { MonitorPage } from "@/pages/MonitorPage";
import type { DashboardState } from "@/types";

type MockStore = {
  dashboard: DashboardState;
  toggleAnalysis: () => void;
};

vi.mock("@/stores/useClassFocusStore", () => ({
  useClassFocusStore: (selector: (state: MockStore) => unknown) =>
    selector({
      dashboard: {
        running: true,
        cameraStatus: "demo",
        timestamp: "2026-07-06T06:00:00.000Z",
        targets: [
          {
            trackId: "student-1",
            name: "李学员",
            role: "student",
            authorized: true,
            focusScore: 88,
            focusLevel: "high",
            status: "normal",
            bbox: [0, 0, 100, 100],
          },
        ],
        recentAlerts: [],
        stats: {
          authorizedCount: 1,
          unauthorizedCount: 0,
          averageFocus: 88,
          deviceHealthy: true,
        },
      },
      toggleAnalysis: vi.fn(),
    }),
}));

describe("MonitorPage", () => {
  it("renders monitor metrics and title", () => {
    render(<MonitorPage />);

    expect(screen.getByText("课堂专注视觉分析主舞台")).toBeTruthy();
    expect(screen.getByText("授权目标")).toBeTruthy();
    expect(screen.getByText("李学员")).toBeTruthy();
  });
});
