import { AlertTriangle, ShieldAlert, Siren, X } from "lucide-react";

import { useClassFocusStore } from "@/stores/useClassFocusStore";

function iconByLevel(level: string) {
  if (level === "critical") {
    return <ShieldAlert className="h-4 w-4 text-red-300" />;
  }
  if (level === "warning") {
    return <Siren className="h-4 w-4 text-amber-300" />;
  }
  return <AlertTriangle className="h-4 w-4 text-cyan-300" />;
}

export function ToastStack() {
  const toasts = useClassFocusStore((state) => state.toasts);
  const dismissToast = useClassFocusStore((state) => state.dismissToast);

  return (
    <div className="pointer-events-none fixed right-5 top-5 z-50 flex w-[360px] flex-col gap-3">
      {toasts.map((toast) => (
        <div
          key={toast.id}
          className="pointer-events-auto rounded-2xl border border-white/10 bg-[#10161e]/95 p-4 shadow-[0_24px_48px_rgba(0,0,0,0.45)] backdrop-blur"
        >
          <div className="flex items-start gap-3">
            <div className="mt-0.5 rounded-xl border border-white/10 bg-white/[0.04] p-2">
              {iconByLevel(toast.level)}
            </div>
            <div className="min-w-0 flex-1">
              <div className="flex items-center justify-between gap-2">
                <p className="text-sm font-medium text-slate-100">{toast.title}</p>
                <button
                  type="button"
                  className="rounded-lg border border-transparent p-1 text-slate-400 transition hover:border-white/10 hover:bg-white/[0.04] hover:text-slate-100"
                  onClick={() => dismissToast(toast.id)}
                  aria-label="关闭预警"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              <p className="mt-1 text-xs leading-5 text-slate-400">{toast.detail}</p>
              <p className="mt-2 text-[11px] text-slate-500">
                {new Date(toast.happenedAt).toLocaleString("zh-CN")}
              </p>
            </div>
          </div>
        </div>
      ))}
    </div>
  );
}

