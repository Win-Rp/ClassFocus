import { Camera, CircleCheckBig, RefreshCw, SlidersHorizontal } from "lucide-react";
import type { ReactNode } from "react";
import { useEffect, useState } from "react";

import { api } from "@/services/api";
import { useClassFocusStore } from "@/stores/useClassFocusStore";
import type { CameraDevice } from "@/types";

export function SettingsPage() {
  const settings = useClassFocusStore((state) => state.settings);
  const saveSettings = useClassFocusStore((state) => state.saveSettings);
  const [cameraSource, setCameraSource] = useState("");
  const [focusThreshold, setFocusThreshold] = useState(60);
  const [leaveDuration, setLeaveDuration] = useState(10);
  const [absenceDuration, setAbsenceDuration] = useState(15);
  const [popupEnabled, setPopupEnabled] = useState(true);
  const [cameraTestResult, setCameraTestResult] = useState<string | null>(null);
  const [cameras, setCameras] = useState<CameraDevice[]>([]);
  const [camerasLoaded, setCamerasLoaded] = useState(false);
  const [customSource, setCustomSource] = useState("");
  const [legacyWarning, setLegacyWarning] = useState(false);

  useEffect(() => {
    if (!settings) {
      return;
    }
    setFocusThreshold(settings.focus_threshold);
    setLeaveDuration(settings.leave_duration_seconds);
    setAbsenceDuration(settings.absence_duration_seconds);
    setPopupEnabled(settings.alert_popup_enabled);
  }, [settings]);

  useEffect(() => {
    fetchCameras();
  }, []);

  useEffect(() => {
    if (!settings || !camerasLoaded) {
      return;
    }
    const saved = settings.camera_source;
    if (!saved) {
      setCameraSource("");
      return;
    }
    // Check if saved source matches a camera (by source/device_path or label)
    const matched = cameras.find((d) => d.source === saved || d.label === saved);
    if (matched) {
      setCameraSource(matched.source);
      setLegacyWarning(false);
      return;
    }
    // Legacy numeric index - try to find by device_index
    if (/^\d+$/.test(saved)) {
      const byIdx = cameras.find((d) => d.device_index === saved);
      if (byIdx) {
        setCameraSource(byIdx.source);
      } else if (cameras.length > 0) {
        setCameraSource(cameras[0].source);
      }
      setLegacyWarning(true);
      return;
    }
    // Saved source not found in current camera list (camera may be disconnected)
    setCameraSource(saved);
    setLegacyWarning(false);
  }, [settings, cameras, camerasLoaded]);

  async function fetchCameras() {
    try {
      const payload = await api.getCameras();
      setCameras(payload.items);
    } catch {
      setCameras([]);
    } finally {
      setCamerasLoaded(true);
    }
  }

  function handleSourceChange(value: string) {
    setCameraSource(value);
    if (value !== "custom") {
      setCustomSource("");
    }
  }

  function resolveDisplaySource() {
    if (cameraSource === "custom") {
      return customSource || "请输入视频源";
    }
    const found = cameras.find((device) => device.source === cameraSource || device.label === cameraSource);
    return found ? found.label : cameraSource;
  }

  return (
    <section className="grid grid-cols-[minmax(0,1.2fr)_360px] gap-4">
      <div className="rounded-[28px] border border-white/6 bg-white/[0.03] p-4">
        <p className="text-[11px] uppercase tracking-[0.24em] text-slate-500">Settings</p>
        <h2 className="mt-2 text-2xl font-semibold text-slate-50">设备与规则配置</h2>
        <p className="mt-2 text-sm text-slate-400">
          系统将自动扫描本地摄像头。请选择视频源后保存配置，再到监控页启动分析。
        </p>

        <div className="mt-6 grid gap-4 md:grid-cols-2">
          <Panel title="摄像头输入" icon={<Camera className="h-4 w-4 text-cyan-300" />}>
            <label className="block">
              <span className="mb-2 flex items-center justify-between text-xs uppercase tracking-[0.18em] text-slate-500">
                视频源
                <button
                  type="button"
                  className="inline-flex items-center gap-1 rounded-xl px-2 py-1 text-[11px] text-slate-400 transition hover:text-slate-200"
                  onClick={() => fetchCameras()}
                  title="重新扫描"
                >
                  <RefreshCw className="h-3 w-3" />
                  刷新
                </button>
              </span>
              <select
                value={cameraSource}
                onChange={(event) => handleSourceChange(event.target.value)}
                className="field-input"
              >
                <option value="" disabled={camerasLoaded}>
                  {camerasLoaded ? "请选择摄像头" : "正在扫描..."}
                </option>
                {cameras.map((device) => (
                  <option key={device.source} value={device.source}>
                    {device.label}
                  </option>
                ))}
                <option value="custom">手动输入地址...</option>
              </select>
            </label>
            {cameraSource === "custom" && (
              <label className="mt-3 block">
                <span className="mb-2 block text-xs uppercase tracking-[0.18em] text-slate-500">自定义地址</span>
                <input
                  value={customSource}
                  onChange={(event) => setCustomSource(event.target.value)}
                  className="field-input"
                  placeholder="0 / 1 / rtsp://..."
                />
              </label>
            )}
            {legacyWarning && (
              <p className="mt-3 rounded-xl border border-amber-400/20 bg-amber-400/[0.06] px-3 py-2 text-xs text-amber-200">
                检测到旧版摄像头索引配置，已自动匹配当前设备。请点击"保存配置"以更新设置。
              </p>
            )}
            <button
              type="button"
              className="mt-3 rounded-2xl border border-white/6 px-4 py-3 text-sm text-slate-200 transition hover:bg-white/[0.04]"
              onClick={async () => {
                const source = cameraSource === "custom" ? customSource : cameraSource;
                if (!source.trim()) {
                  setCameraTestResult("请先选择或输入视频源");
                  return;
                }
                const result = await api.testCamera(source);
                setCameraTestResult(result.ok ? "连接成功" : "连接失败");
              }}
            >
              测试连接
            </button>
            {cameraTestResult && <p className="mt-2 text-xs text-slate-400">{cameraTestResult}</p>}
          </Panel>

          <Panel title="告警策略" icon={<SlidersHorizontal className="h-4 w-4 text-amber-300" />}>
            <RangeField label="专注度阈值" value={focusThreshold} onChange={setFocusThreshold} min={20} max={100} />
            <RangeField label="离岗判定秒数" value={leaveDuration} onChange={setLeaveDuration} min={5} max={60} />
            <RangeField label="脱岗判定秒数" value={absenceDuration} onChange={setAbsenceDuration} min={5} max={60} />
          </Panel>
        </div>

        <label className="mt-4 flex items-center gap-3 rounded-2xl border border-white/6 bg-[#0d141c] px-4 py-4 text-sm text-slate-300">
          <input type="checkbox" checked={popupEnabled} onChange={(event) => setPopupEnabled(event.target.checked)} />
          启用本地弹窗预警
        </label>

        <div className="mt-4 flex gap-3">
          <button
            type="button"
            className="inline-flex items-center gap-2 rounded-2xl border border-cyan-400/20 bg-cyan-400/[0.08] px-4 py-3 text-sm text-cyan-200 transition hover:border-cyan-300/40 hover:bg-cyan-300/[0.12]"
            onClick={() =>
              void saveSettings({
                camera_source: cameraSource === "custom" ? customSource : cameraSource,
                focus_threshold: focusThreshold,
                leave_duration_seconds: leaveDuration,
                absence_duration_seconds: absenceDuration,
                alert_popup_enabled: popupEnabled,
              })
            }
          >
            <CircleCheckBig className="h-4 w-4" />
            保存配置
          </button>
        </div>
      </div>

      <aside className="rounded-[28px] border border-white/6 bg-white/[0.03] p-4">
        <p className="text-[11px] uppercase tracking-[0.18em] text-slate-500">当前配置快照</p>
        <div className="mt-4 space-y-3">
          <SnapshotRow label="视频源" value={resolveDisplaySource()} />
          <SnapshotRow label="专注度阈值" value={String(settings?.focus_threshold ?? 60)} />
          <SnapshotRow label="离岗秒数" value={String(settings?.leave_duration_seconds ?? 10)} />
          <SnapshotRow label="脱岗秒数" value={String(settings?.absence_duration_seconds ?? 15)} />
          <SnapshotRow label="弹窗预警" value={settings?.alert_popup_enabled ? "开启" : "关闭"} />
        </div>
      </aside>
    </section>
  );
}

function Panel({
  title,
  icon,
  children,
}: {
  title: string;
  icon: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="rounded-[24px] border border-white/6 bg-[#0d141c] p-4">
      <div className="mb-4 flex items-center gap-2 text-sm text-slate-200">
        {icon}
        {title}
      </div>
      {children}
    </div>
  );
}

function RangeField({
  label,
  value,
  min,
  max,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  onChange: (value: number) => void;
}) {
  return (
    <label className="mb-4 block last:mb-0">
      <div className="mb-2 flex items-center justify-between text-xs uppercase tracking-[0.18em] text-slate-500">
        <span>{label}</span>
        <span>{value}</span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        className="w-full accent-cyan-400"
      />
    </label>
  );
}

function SnapshotRow({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div className="flex items-center justify-between rounded-2xl border border-white/6 bg-[#0d141c] px-3 py-3 text-sm">
      <span className="text-slate-500">{label}</span>
      <span className="text-slate-100">{value}</span>
    </div>
  );
}
