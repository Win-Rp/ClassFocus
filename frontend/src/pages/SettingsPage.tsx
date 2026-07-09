import { Camera, CircleCheckBig, SlidersHorizontal } from "lucide-react";
import type { ReactNode } from "react";
import { useEffect, useState } from "react";

import { api } from "@/services/api";
import { useClassFocusStore } from "@/stores/useClassFocusStore";

export function SettingsPage() {
  const settings = useClassFocusStore((state) => state.settings);
  const saveSettings = useClassFocusStore((state) => state.saveSettings);
  const [streamUrl, setStreamUrl] = useState("");
  const [focusThreshold, setFocusThreshold] = useState(60);
  const [leaveDuration, setLeaveDuration] = useState(10);
  const [absenceDuration, setAbsenceDuration] = useState(15);
  const [popupEnabled, setPopupEnabled] = useState(true);
  const [cameraTestResult, setCameraTestResult] = useState<string | null>(null);

  useEffect(() => {
    if (!settings) {
      return;
    }
    setStreamUrl(settings.camera_source || "");
    setFocusThreshold(settings.focus_threshold);
    setLeaveDuration(settings.leave_duration_seconds);
    setAbsenceDuration(settings.absence_duration_seconds);
    setPopupEnabled(settings.alert_popup_enabled);
  }, [settings]);

  return (
    <section className="grid grid-cols-[minmax(0,1.2fr)_360px] gap-4">
      <div className="rounded-[28px] border border-white/6 bg-white/[0.03] p-4">
        <p className="text-[11px] uppercase tracking-[0.24em] text-slate-500">Settings</p>
        <h2 className="mt-2 text-2xl font-semibold text-slate-50">设备与规则配置</h2>
        <p className="mt-2 text-sm text-slate-400">
          请输入视频流地址（支持 RTSP / HTTP 等协议），保存配置后到监控页启动分析。
        </p>

        <div className="mt-6 grid gap-4 md:grid-cols-2">
          <Panel title="视频源配置" icon={<Camera className="h-4 w-4 text-cyan-300" />}>
            <label className="block">
              <span className="mb-2 block text-xs uppercase tracking-[0.18em] text-slate-500">
                视频流地址
              </span>
              <input
                value={streamUrl}
                onChange={(event) => setStreamUrl(event.target.value)}
                className="field-input"
                placeholder="rtsp://admin:password@192.168.1.100:554/stream1"
              />
            </label>
            <p className="mt-2 text-[11px] text-slate-500">
              支持 RTSP、HTTP(S)、FLV、HLS 等常见流媒体协议。
            </p>
            <button
              type="button"
              className="mt-3 rounded-2xl border border-white/6 px-4 py-3 text-sm text-slate-200 transition hover:bg-white/[0.04]"
              onClick={async () => {
                if (!streamUrl.trim()) {
                  setCameraTestResult("请先输入视频流地址");
                  return;
                }
                setCameraTestResult("正在测试连接...");
                try {
                  const result = await api.testCamera(streamUrl);
                  setCameraTestResult(result.ok ? "✓ 连接成功" : "✗ 连接失败");
                } catch {
                  setCameraTestResult("✗ 测试请求失败");
                }
              }}
            >
              测试连接
            </button>
            {cameraTestResult && (
              <p className={`mt-2 text-xs ${cameraTestResult.startsWith("✓") ? "text-emerald-300" : cameraTestResult.startsWith("✗") ? "text-red-300" : "text-slate-400"}`}>
                {cameraTestResult}
              </p>
            )}
          </Panel>

          <Panel title="告警策略" icon={<SlidersHorizontal className="h-4 w-4 text-amber-300" />}>
            <RangeField
              label="专注度阈值"
              unit="分"
              description="学员专注度评分低于此值时触发告警。评分范围 8–98，值越低越容易触发。建议 60。"
              value={focusThreshold}
              onChange={setFocusThreshold}
              min={20}
              max={100}
            />
            <RangeField
              label="离岗判定"
              unit="秒"
              description="学员从画面中消失超过此时长后触发离岗告警。单位：秒。建议 10–30。"
              value={leaveDuration}
              onChange={setLeaveDuration}
              min={5}
              max={60}
            />
            <RangeField
              label="脱岗判定"
              unit="秒"
              description="教员/学员长时间不在画面中超过此时长后触发脱岗告警。单位：秒。建议 15–60。"
              value={absenceDuration}
              onChange={setAbsenceDuration}
              min={5}
              max={60}
            />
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
                camera_source: streamUrl,
                camera_type: "stream",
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
          <SnapshotRow label="视频源类型" value="网络视频流" />
          <SnapshotRow label="视频流地址" value={settings?.camera_source ? (settings.camera_source.length > 24 ? settings.camera_source.slice(0, 24) + "..." : settings.camera_source) : "未配置"} />
          <SnapshotRow label="专注度阈值" value={`${settings?.focus_threshold ?? 60} 分`} />
          <SnapshotRow label="离岗判定" value={`${settings?.leave_duration_seconds ?? 10} 秒`} />
          <SnapshotRow label="脱岗判定" value={`${settings?.absence_duration_seconds ?? 15} 秒`} />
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
  unit,
  description,
  value,
  min,
  max,
  onChange,
}: {
  label: string;
  unit: string;
  description?: string;
  value: number;
  min: number;
  max: number;
  onChange: (value: number) => void;
}) {
  return (
    <label className="mb-4 block last:mb-0">
      <div className="mb-2 flex items-center justify-between text-xs uppercase tracking-[0.18em] text-slate-500">
        <span>{label}</span>
        <span className="text-slate-300">
          {value} {unit}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        className="w-full accent-cyan-400"
      />
      {description && (
        <p className="mt-1.5 text-[11px] leading-4 text-slate-600">{description}</p>
      )}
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
