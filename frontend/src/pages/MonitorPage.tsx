import { AlertTriangle, Eye, MonitorPlay, OctagonAlert, Play, RefreshCw, Square, Wifi } from "lucide-react";
import React, { type ReactNode } from "react";

import { api } from "@/services/api";
import { apiBase } from "@/services/api";
import { useClassFocusStore } from "@/stores/useClassFocusStore";
import type { RealtimeTarget } from "@/types";

function statusText(target: RealtimeTarget) {
  if (!target.authorized) return "非授权";
  if (target.status === "focus_low") return "专注偏低";
  if (target.status === "leave") return "离岗";
  if (target.status === "absent") return "脱岗";
  return "正常";
}

export function MonitorPage() {
  const dashboard = useClassFocusStore((state) => state.dashboard);
  const toggleAnalysis = useClassFocusStore((state) => state.toggleAnalysis);
  const [engineRestarting, setEngineRestarting] = React.useState(false);

  const engineStopped = dashboard && !dashboard.running;
  const engineFaulted = dashboard?.cameraStatus === "faulted";

  async function handleRestartEngine() {
    setEngineRestarting(true);
    try {
      await api.startAnalysis();
    } catch {
      // ignore
    } finally {
      setEngineRestarting(false);
    }
  }

  return (
    <section className="flex min-h-[calc(100vh-32px)] flex-col gap-4">
      <header className="grid grid-cols-[1fr_auto] gap-4 rounded-[28px] border border-white/6 bg-white/[0.03] p-4">
        <div>
          <p className="text-[11px] uppercase tracking-[0.28em] text-slate-500">Realtime Monitor</p>
          <h2 className="mt-2 text-2xl font-semibold text-slate-50">课堂专注视觉分析主舞台</h2>
          <p className="mt-2 max-w-3xl text-sm leading-6 text-slate-400">
            实时展示视频流、身份结果、专注度与异常状态。请先在设备配置中选择摄像头，再到此页面启动分析。
          </p>
        </div>

        <div className="flex items-start gap-3">
          <button
            type="button"
            onClick={() => void toggleAnalysis(Boolean(dashboard?.running))}
            className="inline-flex items-center gap-2 rounded-2xl border border-cyan-400/20 bg-cyan-400/[0.08] px-4 py-3 text-sm text-cyan-200 transition hover:border-cyan-300/40 hover:bg-cyan-300/[0.12]"
          >
            {dashboard?.running ? <Square className="h-4 w-4" /> : <Play className="h-4 w-4" />}
            {dashboard?.running ? "停止分析" : "启动分析"}
          </button>
        </div>
      </header>

      <div className="grid min-h-0 flex-1 grid-cols-[minmax(0,1fr)_360px] gap-4">
        <div className="rounded-[30px] border border-white/6 bg-[#0b1219] p-3 shadow-[0_0_0_1px_rgba(255,255,255,0.02)]">
          <div className="flex items-center justify-between rounded-[24px] border border-white/6 bg-black/20 px-4 py-3">
            <div className="flex items-center gap-2 text-sm text-slate-300">
              <MonitorPlay className="h-4 w-4 text-cyan-300" />
              单路视频主视图
            </div>
            <div className="flex items-center gap-4 text-xs text-slate-400">
              <span className="inline-flex items-center gap-2">
                <Wifi className="h-3.5 w-3.5 text-cyan-300" />
                {dashboard?.cameraStatus ?? "未连接"}
              </span>
              <span>{dashboard ? new Date(dashboard.timestamp).toLocaleTimeString("zh-CN") : "--:--:--"}</span>
            </div>
          </div>

          <div className="relative mt-3 overflow-hidden rounded-[28px] border border-white/6 bg-[#05080d]">
            {(engineStopped || engineFaulted) ? (
              <div className="flex aspect-[16/9] w-full flex-col items-center justify-center gap-4">
                <AlertTriangle className="h-10 w-10 text-amber-400" />
                <p className="text-sm text-slate-300">
                  {engineFaulted ? "分析引擎出现异常，请尝试重启" : "分析引擎未启动"}
                </p>
                <button
                  type="button"
                  className="inline-flex items-center gap-2 rounded-2xl border border-cyan-400/20 bg-cyan-400/[0.08] px-4 py-3 text-sm text-cyan-200 transition hover:border-cyan-300/40 hover:bg-cyan-300/[0.12]"
                  onClick={handleRestartEngine}
                  disabled={engineRestarting}
                >
                  <RefreshCw className={`h-4 w-4 ${engineRestarting ? "animate-spin" : ""}`} />
                  {engineRestarting ? "启动中..." : "重启分析引擎"}
                </button>
              </div>
            ) : (
              <img
                src={`${apiBase}/api/stream.mjpg`}
                alt="课堂实时画面"
                className="aspect-[16/9] w-full object-cover"
              />
            )}
            <div className="pointer-events-none absolute inset-x-0 bottom-0 bg-gradient-to-t from-[#05080d] via-[#05080d]/70 to-transparent p-4">
              <div className="grid grid-cols-4 gap-3">
                <MetricCard label="授权目标" value={String(dashboard?.stats.authorizedCount ?? 0)} accent="text-cyan-300" />
                <MetricCard label="非授权人员" value={String(dashboard?.stats.unauthorizedCount ?? 0)} accent="text-red-300" />
                <MetricCard label="平均专注度" value={`${dashboard?.stats.averageFocus ?? 0}`} accent="text-amber-300" />
                <MetricCard label="设备健康" value={dashboard?.stats.deviceHealthy ? "正常" : "离线"} accent="text-emerald-300" />
              </div>
            </div>
          </div>
        </div>

        <aside className="grid min-h-0 grid-rows-[auto_auto_1fr] gap-4">
          <section className="rounded-[28px] border border-white/6 bg-white/[0.03] p-4">
            <p className="text-xs uppercase tracking-[0.22em] text-slate-500">状态摘要</p>
            <div className="mt-4 space-y-3">
              <SummaryRow icon={<Eye className="h-4 w-4 text-cyan-300" />} label="在线目标" value={String(dashboard?.targets.length ?? 0)} />
              <SummaryRow icon={<OctagonAlert className="h-4 w-4 text-amber-300" />} label="即时异常" value={String(dashboard?.recentAlerts.length ?? 0)} />
              <SummaryRow icon={<Wifi className="h-4 w-4 text-emerald-300" />} label="视频状态" value={dashboard?.cameraStatus ?? "未知"} />
            </div>
          </section>

          <section className="rounded-[28px] border border-white/6 bg-white/[0.03] p-4">
            <p className="text-xs uppercase tracking-[0.22em] text-slate-500">最新异常</p>
            <div className="mt-3 space-y-3">
              {(dashboard?.recentAlerts ?? []).slice(0, 3).map((alert) => (
                <div key={`${alert.type}-${alert.happenedAt}`} className="rounded-2xl border border-white/6 bg-white/[0.03] p-3">
                  <p className="text-sm text-slate-100">{alert.title}</p>
                  <p className="mt-1 text-xs leading-5 text-slate-400">{alert.detail}</p>
                </div>
              ))}
              {!(dashboard?.recentAlerts?.length) && (
                <div className="rounded-2xl border border-dashed border-white/10 px-3 py-5 text-center text-xs text-slate-500">
                  暂无新告警
                </div>
              )}
            </div>
          </section>

          <section className="min-h-0 rounded-[28px] border border-white/6 bg-white/[0.03] p-4">
            <p className="text-xs uppercase tracking-[0.22em] text-slate-500">目标识别明细</p>
            <div className="mt-3 h-[calc(100%-28px)] space-y-3 overflow-auto pr-1">
              {(dashboard?.targets ?? []).map((target) => (
                <div key={target.trackId} className="rounded-2xl border border-white/6 bg-[#0d141c] p-3">
                  <div className="flex items-center justify-between gap-2">
                    <div>
                      <p className="text-sm text-slate-100">{target.name || "陌生人员"}</p>
                      <p className="mt-1 text-[11px] uppercase tracking-[0.18em] text-slate-500">
                        {target.role || "guest"} · {statusText(target)}
                        {target.matchScore !== undefined && (
                          <span className="ml-2 text-[10px] text-slate-600">{`匹配 ${(target.matchScore * 100).toFixed(0)}%`}</span>
                        )}
                      </p>
                    </div>
                    <span
                      className={[
                        "rounded-full px-2 py-1 text-[11px]",
                        target.authorized ? "bg-cyan-400/10 text-cyan-200" : "bg-red-500/10 text-red-200",
                      ].join(" ")}
                    >
                      {target.authorized ? "已授权" : "未授权"}
                    </span>
                  </div>
                  <div className="mt-3">
                    <div className="flex items-center justify-between text-[11px] text-slate-500">
                      <span>专注度</span>
                      <span>{target.focusScore ?? "--"}</span>
                    </div>
                    <div className="mt-2 h-2 rounded-full bg-white/[0.05]">
                      <div
                        className={[
                          "h-2 rounded-full transition-all",
                          target.focusLevel === "high"
                            ? "bg-emerald-400"
                            : target.focusLevel === "medium"
                              ? "bg-cyan-300"
                              : "bg-amber-300",
                        ].join(" ")}
                        style={{ width: `${target.focusScore ?? 0}%` }}
                      />
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </section>
        </aside>
      </div>
    </section>
  );
}

function MetricCard({
  label,
  value,
  accent,
}: {
  label: string;
  value: string;
  accent: string;
}) {
  return (
    <div className="rounded-2xl border border-white/6 bg-black/30 px-3 py-3">
      <p className="text-[11px] uppercase tracking-[0.18em] text-slate-500">{label}</p>
      <p className={`mt-2 text-xl font-semibold ${accent}`}>{value}</p>
    </div>
  );
}

function SummaryRow({
  icon,
  label,
  value,
}: {
  icon: ReactNode;
  label: string;
  value: string;
}) {
  return (
    <div className="flex items-center justify-between rounded-2xl border border-white/6 bg-[#0d141c] px-3 py-3">
      <div className="flex items-center gap-3 text-sm text-slate-300">
        <span className="rounded-xl border border-white/6 bg-white/[0.03] p-2">{icon}</span>
        {label}
      </div>
      <span className="text-sm text-slate-100">{value}</span>
    </div>
  );
}
