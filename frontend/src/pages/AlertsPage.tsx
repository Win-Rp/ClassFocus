import { CheckCheck, Filter, ImageIcon } from "lucide-react";
import { useMemo, useState } from "react";

import { apiBase } from "@/services/api";
import { useClassFocusStore } from "@/stores/useClassFocusStore";

export function AlertsPage() {
  const alerts = useClassFocusStore((state) => state.alerts);
  const setAlertProcessed = useClassFocusStore((state) => state.setAlertProcessed);
  const [typeFilter, setTypeFilter] = useState("all");

  const filtered = useMemo(() => {
    if (typeFilter === "all") {
      return alerts;
    }
    return alerts.filter((alert) => alert.type === typeFilter);
  }, [alerts, typeFilter]);

  return (
    <section className="space-y-4">
      <header className="rounded-[28px] border border-white/6 bg-white/[0.03] p-4">
        <p className="text-[11px] uppercase tracking-[0.28em] text-slate-500">Alert History</p>
        <div className="mt-3 flex items-end justify-between gap-4">
          <div>
            <h2 className="text-2xl font-semibold text-slate-50">异常记录与截图留痕</h2>
            <p className="mt-2 text-sm text-slate-400">
              统一查看非授权、专注度异常、离岗脱岗和设备异常，支持处理状态更新与截图追溯。
            </p>
          </div>
          <label className="flex items-center gap-2 rounded-2xl border border-white/6 bg-[#0d141c] px-3 py-3 text-sm text-slate-300">
            <Filter className="h-4 w-4 text-cyan-300" />
            <select
              value={typeFilter}
              onChange={(event) => setTypeFilter(event.target.value)}
              className="bg-transparent text-sm text-slate-100 outline-none"
            >
              <option value="all">全部异常</option>
              <option value="unauthorized">非授权</option>
              <option value="focus_low">专注度异常</option>
              <option value="leave">离岗</option>
              <option value="absence">脱岗</option>
              <option value="device">设备异常</option>
            </select>
          </label>
        </div>
      </header>

      <div className="grid grid-cols-[minmax(0,1.5fr)_420px] gap-4">
        <div className="overflow-hidden rounded-[28px] border border-white/6 bg-white/[0.03]">
          <div className="grid grid-cols-[160px_140px_1fr_120px_120px] gap-4 border-b border-white/6 px-4 py-3 text-[11px] uppercase tracking-[0.18em] text-slate-500">
            <span>时间</span>
            <span>类型</span>
            <span>内容</span>
            <span>对象</span>
            <span>处理</span>
          </div>
          <div className="max-h-[calc(100vh-220px)] overflow-auto">
            {filtered.map((alert) => (
              <div
                key={alert.id}
                className="grid grid-cols-[160px_140px_1fr_120px_120px] gap-4 border-b border-white/6 px-4 py-4 text-sm text-slate-300"
              >
                <span className="text-xs text-slate-500">
                  {new Date(alert.happened_at).toLocaleString("zh-CN")}
                </span>
                <span className="text-xs text-slate-200">{labelForType(alert.type)}</span>
                <div>
                  <p className="text-sm text-slate-100">{alert.title}</p>
                  <p className="mt-1 text-xs leading-5 text-slate-400">{alert.detail}</p>
                </div>
                <span className="text-xs text-slate-400">{alert.target_name || "未知"}</span>
                <button
                  type="button"
                  onClick={() => void setAlertProcessed(alert.id, !alert.processed)}
                  className={[
                    "inline-flex h-fit items-center justify-center gap-2 rounded-full border px-3 py-1.5 text-xs transition",
                    alert.processed
                      ? "border-emerald-400/20 bg-emerald-400/10 text-emerald-200"
                      : "border-amber-400/20 bg-amber-400/10 text-amber-200 hover:border-amber-300/40",
                  ].join(" ")}
                >
                  <CheckCheck className="h-3.5 w-3.5" />
                  {alert.processed ? "已处理" : "待处理"}
                </button>
              </div>
            ))}
          </div>
        </div>

        <aside className="rounded-[28px] border border-white/6 bg-white/[0.03] p-4">
          <p className="text-[11px] uppercase tracking-[0.18em] text-slate-500">最新截图</p>
          <div className="mt-4 space-y-4">
            {filtered.slice(0, 3).map((alert) => (
              <div key={alert.id} className="overflow-hidden rounded-[24px] border border-white/6 bg-[#0d141c]">
                {alert.screenshot_path ? (
                  <img
                    src={`${apiBase}${alert.screenshot_path}`}
                    alt={alert.title}
                    className="aspect-[16/10] w-full object-cover"
                  />
                ) : (
                  <div className="flex aspect-[16/10] items-center justify-center bg-black/20 text-slate-500">
                    <ImageIcon className="h-6 w-6" />
                  </div>
                )}
                <div className="p-3">
                  <p className="text-sm text-slate-100">{alert.title}</p>
                  <p className="mt-1 text-xs text-slate-400">{alert.target_name || "未知对象"}</p>
                </div>
              </div>
            ))}
          </div>
        </aside>
      </div>
    </section>
  );
}

function labelForType(type: string) {
  switch (type) {
    case "unauthorized":
      return "非授权人员";
    case "focus_low":
      return "专注度异常";
    case "leave":
      return "离岗异常";
    case "absence":
      return "脱岗异常";
    case "device":
      return "设备异常";
    default:
      return type;
  }
}

