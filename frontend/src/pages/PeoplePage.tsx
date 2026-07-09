import { Camera, PencilLine, Plus, Trash2, Upload, UserRound, X } from "lucide-react";
import type { ReactNode } from "react";
import { useEffect, useMemo, useRef, useState } from "react";

import { apiBase } from "@/services/api";
import { useClassFocusStore } from "@/stores/useClassFocusStore";
import type { Person } from "@/types";

type Draft = {
  id?: number;
  name: string;
  code: string;
  role: "teacher" | "student";
  enabled: boolean;
  avatar?: File | null;
};

const emptyDraft: Draft = {
  name: "",
  code: "",
  role: "student",
  enabled: true,
  avatar: null,
};

export function PeoplePage() {
  const people = useClassFocusStore((state) => state.people);
  const savePerson = useClassFocusStore((state) => state.savePerson);
  const deletePerson = useClassFocusStore((state) => state.deletePerson);
  const [draft, setDraft] = useState<Draft>(emptyDraft);
  const [showCamera, setShowCamera] = useState(false);

  const sortedPeople = useMemo(
    () => [...people].sort((a, b) => a.role.localeCompare(b.role) || a.code.localeCompare(b.code)),
    [people],
  );

  return (
    <section className="grid grid-cols-[minmax(0,1.3fr)_400px] gap-4">
      <div className="overflow-hidden rounded-[28px] border border-white/6 bg-white/[0.03]">
        <div className="border-b border-white/6 px-4 py-4">
          <p className="text-[11px] uppercase tracking-[0.24em] text-slate-500">People Registry</p>
          <h2 className="mt-2 text-2xl font-semibold text-slate-50">人员底库管理</h2>
          <p className="mt-2 text-sm text-slate-400">维护教员和学员实名信息、人脸照片与启停状态。</p>
        </div>

        <div className="grid grid-cols-[110px_1fr_120px_120px_120px] gap-4 border-b border-white/6 px-4 py-3 text-[11px] uppercase tracking-[0.18em] text-slate-500">
          <span>身份</span>
          <span>姓名 / 编号</span>
          <span>角色</span>
          <span>状态</span>
          <span>操作</span>
        </div>

        <div className="max-h-[calc(100vh-180px)] overflow-auto">
          {sortedPeople.map((person) => (
            <div key={person.id} className="grid grid-cols-[110px_1fr_120px_120px_120px] gap-4 border-b border-white/6 px-4 py-4">
              <div className="flex items-center gap-3">
                <div className="flex h-11 w-11 items-center justify-center rounded-2xl border border-white/6 bg-[#0d141c]">
                  {person.avatarPath ? (
                    <img src={`${apiBase}${person.avatarPath}`} alt={person.name} className="h-full w-full rounded-2xl object-cover" />
                  ) : (
                    <UserRound className="h-4 w-4 text-slate-500" />
                  )}
                </div>
              </div>
              <div>
                <p className="text-sm text-slate-100">{person.name}</p>
                <p className="mt-1 text-xs text-slate-500">{person.code}</p>
              </div>
              <span className="text-sm text-slate-300">{person.role === "teacher" ? "教员" : "学员"}</span>
              <span className={person.enabled ? "text-emerald-300" : "text-slate-500"}>
                {person.enabled ? "启用" : "停用"}
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  className="rounded-xl border border-white/6 bg-white/[0.03] p-2 text-slate-300 transition hover:bg-white/[0.06]"
                  onClick={() => setDraft(personToDraft(person))}
                >
                  <PencilLine className="h-4 w-4" />
                </button>
                <button
                  type="button"
                  className="rounded-xl border border-red-400/10 bg-red-500/10 p-2 text-red-200 transition hover:border-red-400/20 hover:bg-red-500/15"
                  onClick={() => void deletePerson(person.id)}
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
            </div>
          ))}
        </div>
      </div>

      <aside className="rounded-[28px] border border-white/6 bg-white/[0.03] p-4">
        <p className="text-[11px] uppercase tracking-[0.24em] text-slate-500">
          {draft.id ? "Edit Person" : "Create Person"}
        </p>
        <h3 className="mt-2 text-xl font-semibold text-slate-50">
          {draft.id ? "编辑人员" : "新增人员"}
        </h3>
        <div className="mt-5 space-y-4">
          <Field label="姓名">
            <input
              value={draft.name}
              onChange={(event) => setDraft((current) => ({ ...current, name: event.target.value }))}
              className="field-input"
              placeholder="请输入姓名"
            />
          </Field>
          <Field label="编号">
            <input
              value={draft.code}
              onChange={(event) => setDraft((current) => ({ ...current, code: event.target.value }))}
              className="field-input"
              placeholder="例如 S004"
            />
          </Field>
          <Field label="角色">
            <select
              value={draft.role}
              onChange={(event) =>
                setDraft((current) => ({ ...current, role: event.target.value as Draft["role"] }))
              }
              className="field-input"
            >
              <option value="teacher">教员</option>
              <option value="student">学员</option>
            </select>
          </Field>
          <Field label="人脸照片">
            <div className="flex gap-2">
              <label className="flex flex-1 cursor-pointer items-center gap-2 rounded-2xl border border-white/6 bg-[#0d141c] px-3 py-3 text-sm text-slate-300 transition hover:border-white/10">
                <Upload className="h-4 w-4 text-slate-400" />
                {draft.avatar ? draft.avatar.name : "选择文件"}
                <input
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(event) =>
                    setDraft((current) => ({ ...current, avatar: event.target.files?.[0] || null }))
                  }
                />
              </label>
              <button
                type="button"
                className="inline-flex items-center gap-2 rounded-2xl border border-cyan-400/20 bg-cyan-400/[0.08] px-4 py-3 text-sm text-cyan-200 transition hover:border-cyan-300/40 hover:bg-cyan-300/[0.12]"
                onClick={() => setShowCamera(true)}
              >
                <Camera className="h-4 w-4" />
                拍照
              </button>
            </div>
            {draft.avatar && (
              <div className="mt-3 flex items-start gap-3 rounded-2xl border border-white/6 bg-[#0d141c] p-3">
                <img
                  src={URL.createObjectURL(draft.avatar)}
                  alt="预览"
                  className="h-20 w-20 rounded-xl object-cover"
                />
                <button
                  type="button"
                  className="mt-1 rounded-xl p-1 text-slate-400 transition hover:text-red-300"
                  onClick={() => setDraft((current) => ({ ...current, avatar: null }))}
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            )}
          </Field>
          <label className="flex items-center gap-3 rounded-2xl border border-white/6 bg-[#0d141c] px-3 py-3 text-sm text-slate-300">
            <input
              type="checkbox"
              checked={draft.enabled}
              onChange={(event) => setDraft((current) => ({ ...current, enabled: event.target.checked }))}
            />
            启用此人员
          </label>
          <div className="flex gap-3">
            <button
              type="button"
              className="inline-flex flex-1 items-center justify-center gap-2 rounded-2xl border border-cyan-400/20 bg-cyan-400/[0.08] px-4 py-3 text-sm text-cyan-200 transition hover:border-cyan-300/40 hover:bg-cyan-300/[0.12]"
              onClick={async () => {
                await savePerson(draft);
                setDraft(emptyDraft);
              }}
            >
              <Plus className="h-4 w-4" />
              {draft.id ? "保存修改" : "创建人员"}
            </button>
            <button
              type="button"
              className="rounded-2xl border border-white/6 px-4 py-3 text-sm text-slate-300 transition hover:bg-white/[0.04]"
              onClick={() => setDraft(emptyDraft)}
            >
              清空
            </button>
          </div>
        </div>
      </aside>

      {showCamera && (
        <CameraCaptureDialog
          onCapture={(file) => {
            setDraft((current) => ({ ...current, avatar: file }));
            setShowCamera(false);
          }}
          onClose={() => setShowCamera(false)}
        />
      )}
    </section>
  );
}

function CameraCaptureDialog({
  onCapture,
  onClose,
}: {
  onCapture: (file: File) => void;
  onClose: () => void;
}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [captured, setCaptured] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    navigator.mediaDevices
      .getUserMedia({ video: { width: 640, height: 480, facingMode: "user" } })
      .then((mediaStream) => {
        if (!active || !videoRef.current) {
          mediaStream.getTracks().forEach((track) => track.stop());
          return;
        }
        setStream(mediaStream);
        videoRef.current.srcObject = mediaStream;
      })
      .catch(() => {
        if (active) {
          setError("无法访问摄像头，请确认已授权或设备可用");
        }
      });

    return () => {
      active = false;
      if (stream) {
        stream.getTracks().forEach((track) => track.stop());
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function handleSnapshot() {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) {
      return;
    }
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      return;
    }
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    setCaptured(canvas.toDataURL("image/jpeg", 0.92));
  }

  function handleConfirm() {
    const canvas = canvasRef.current;
    if (!canvas || !captured) {
      return;
    }
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          return;
        }
        const file = new File([blob], `snapshot-${Date.now()}.jpg`, { type: "image/jpeg" });
        onCapture(file);
      },
      "image/jpeg",
      0.92,
    );
  }

  function handleRetake() {
    setCaptured(null);
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm">
      <div className="w-[520px] overflow-hidden rounded-[28px] border border-white/8 bg-[#0a0e14] shadow-2xl">
        <div className="flex items-center justify-between border-b border-white/6 px-4 py-4">
          <span className="text-sm font-medium text-slate-200">摄像头拍照</span>
          <button
            type="button"
            className="rounded-xl p-1 text-slate-400 transition hover:text-slate-200"
            onClick={onClose}
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="relative flex aspect-[4/3] items-center justify-center bg-[#020508]">
          {error ? (
            <p className="px-6 text-center text-sm text-slate-400">{error}</p>
          ) : captured ? (
            <img src={captured} alt="抓拍结果" className="h-full w-full object-contain" />
          ) : (
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className="h-full w-full object-contain"
            />
          )}
          <canvas ref={canvasRef} className="hidden" />
        </div>

        <div className="flex gap-3 border-t border-white/6 px-4 py-4">
          {captured ? (
            <>
              <button
                type="button"
                className="flex-1 rounded-2xl border border-white/6 px-4 py-3 text-sm text-slate-300 transition hover:bg-white/[0.04]"
                onClick={handleRetake}
              >
                重新拍摄
              </button>
              <button
                type="button"
                className="flex-1 rounded-2xl border border-cyan-400/20 bg-cyan-400/[0.08] px-4 py-3 text-sm text-cyan-200 transition hover:border-cyan-300/40 hover:bg-cyan-300/[0.12]"
                onClick={handleConfirm}
              >
                确认使用
              </button>
            </>
          ) : (
            <button
              type="button"
              className="flex-1 rounded-2xl border border-cyan-400/20 bg-cyan-400/[0.08] px-4 py-3 text-sm text-cyan-200 transition hover:border-cyan-300/40 hover:bg-cyan-300/[0.12]"
              onClick={handleSnapshot}
              disabled={!!error}
            >
              抓拍
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

function Field({
  label,
  children,
}: {
  label: string;
  children: ReactNode;
}) {
  return (
    <label className="block">
      <span className="mb-2 block text-xs uppercase tracking-[0.18em] text-slate-500">{label}</span>
      {children}
    </label>
  );
}

function personToDraft(person: Person): Draft {
  return {
    id: person.id,
    name: person.name,
    code: person.code,
    role: person.role,
    enabled: person.enabled,
    avatar: null,
  };
}
