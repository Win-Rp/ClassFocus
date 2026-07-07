import { BellRing, Camera, Radar, Settings2, Shield, Users2 } from "lucide-react";
import { NavLink, Outlet } from "react-router-dom";

import { useClassFocusStore } from "@/stores/useClassFocusStore";

const links = [
  { to: "/monitor", label: "实时监控", icon: Camera },
  { to: "/alerts", label: "异常记录", icon: BellRing },
  { to: "/people", label: "人员管理", icon: Users2 },
  { to: "/settings", label: "设备配置", icon: Settings2 },
];

export function AppShell() {
  const dashboard = useClassFocusStore((state) => state.dashboard);
  const wsStatus = useClassFocusStore((state) => state.wsStatus);

  return (
    <div className="min-h-screen bg-[#090d12] text-slate-100">
      <div className="mx-auto flex min-h-screen max-w-[1720px] gap-4 px-4 py-4">
        <aside className="flex w-[220px] shrink-0 flex-col rounded-[28px] border border-white/6 bg-white/[0.03] p-4 shadow-[0_0_0_1px_rgba(255,255,255,0.02),0_30px_80px_rgba(0,0,0,0.45)]">
          <div className="mb-8 flex items-center gap-3 rounded-2xl border border-cyan-400/10 bg-cyan-400/[0.05] px-3 py-3">
            <div className="rounded-2xl border border-cyan-400/20 bg-cyan-400/10 p-2">
              <Radar className="h-5 w-5 text-cyan-300" />
            </div>
            <div>
              <p className="text-[11px] uppercase tracking-[0.3em] text-slate-500">ClassFocus</p>
              <h1 className="text-sm font-semibold text-slate-100">课堂视觉分析台</h1>
            </div>
          </div>

          <nav className="space-y-2">
            {links.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                className={({ isActive }) =>
                  [
                    "flex items-center gap-3 rounded-2xl border px-3 py-3 text-sm transition",
                    isActive
                      ? "border-cyan-400/30 bg-cyan-400/[0.08] text-slate-50 shadow-[0_0_0_1px_rgba(34,211,238,0.08)]"
                      : "border-transparent bg-transparent text-slate-400 hover:border-white/10 hover:bg-white/[0.04] hover:text-slate-100",
                  ].join(" ")
                }
              >
                <Icon className="h-4 w-4" />
                {label}
              </NavLink>
            ))}
          </nav>

          <div className="mt-auto space-y-3 rounded-2xl border border-white/6 bg-[#0d141c] p-3">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>分析引擎</span>
              <span className={dashboard?.running ? "text-emerald-300" : "text-amber-300"}>
                {dashboard?.running ? "运行中" : "已停止"}
              </span>
            </div>
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>实时通道</span>
              <span className={wsStatus === "connected" ? "text-cyan-300" : "text-slate-500"}>
                {wsStatus}
              </span>
            </div>
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>在线目标</span>
              <span className="text-slate-200">{dashboard?.targets.length ?? 0}</span>
            </div>
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>授权目标</span>
              <span className="text-slate-200">{dashboard?.stats.authorizedCount ?? 0}</span>
            </div>
            <div className="flex items-center gap-2 rounded-xl border border-white/6 bg-white/[0.03] px-3 py-2 text-[11px] text-slate-400">
              <Shield className="h-3.5 w-3.5 text-cyan-300" />
              告警关闭后即从当前界面完全移除
            </div>
          </div>
        </aside>

        <main className="min-w-0 flex-1">
          <Outlet />
        </main>
      </div>
    </div>
  );
}

