# ClassFocus - 课堂专注视觉分析工具

面向课堂与实训场景的本地化视觉分析系统，围绕单路摄像头输入，实现身份识别、个人专注度分析、离岗脱岗检测、异常告警与截图留痕等核心能力。

## 核心功能

- **实时视频监控** — 单路高清摄像头接入，实时展示带标注的分析画面
- **人脸身份识别** — 基于 InsightFace 的底库匹配，区分教员/学员/非授权人员
- **专注度分析** — 依据头部朝向、持续低头、持续闭眼等可观察证据进行时间判定，并通过个人姿态基线降低座位视角误差
- **身份连续性** — 人脸暂时不可识别时，以 ByteTrack 身体轨迹和短时位置历史维持学员身份，不立即判为未授权人员
- **抗误报状态机** — 眨眼、短暂转头、低头拿东西只记录为瞬时证据，达到持续时长后才告警
- **离岗/脱岗检测** — 学员离开工位或教员长时间不在区域时自动告警
- **异常告警与留痕** — 本地弹窗提示 + 异常截图保存 + 结构化记录查询
- **人员与设备管理** — 人员底库维护、摄像头配置、分析阈值配置

## 技术栈

| 层级 | 技术选型 |
|------|----------|
| 前端 | React 18 + TypeScript + Vite + Zustand + Tailwind CSS |
| 后端 | Python 3.11 + FastAPI + Uvicorn |
| 数据库 | SQLite (SQLModel ORM) |
| 视频处理 | OpenCV + Ultralytics YOLO + Supervision ByteTrack |
| 人脸算法 | InsightFace (buffalo_l 模型, 检测 + 识别) |
| 实时通信 | WebSocket + MJPEG 视频流 |

## 项目结构

```
ClassFocus/
├── backend/                 # FastAPI 后端
│   ├── app/
│   │   ├── main.py          # API 路由与启动入口
│   │   ├── analysis_engine.py  # 视频分析引擎 (采集/检测/告警/截图)
│   │   ├── vision.py        # 算法层 (人脸检测/识别/专注度计算/摄像头管理)
│   │   ├── database.py      # 数据库会话与初始化
│   │   └── models.py        # SQLModel 数据模型
│   ├── data/                # SQLite 数据文件
│   ├── storage/             # 头像与异常截图存储
│   ├── tests/
│   └── requirements.txt
├── frontend/                # React 前端
│   ├── src/
│   │   ├── pages/           # 监控页/异常记录页/人员管理页/设备配置页
│   │   ├── components/      # AppShell / Toast / Empty 等通用组件
│   │   ├── stores/          # Zustand 全局状态
│   │   ├── services/        # API 与 WebSocket 封装
│   │   ├── hooks/           # 自定义 Hooks
│   │   └── types.ts         # TypeScript 类型定义
│   └── package.json
├── .trae/documents/         # 产品需求文档与技术架构文档
└── 课堂专注视觉分析工具需求规格说明书.md
```

## 快速开始

### 环境要求

- Python 3.11+
- Node.js 18+
- NVIDIA 服务器部署建议使用 Linux、支持当前显卡的 NVIDIA 驱动与 CUDA 版 PyTorch
- CPU 环境可以启动，但生产环境建议设置 `CLASSFOCUS_REQUIRE_CUDA=1`，避免静默回退到 CPU

### 后端启动

```bash
cd backend
python -m venv .venv
windows:.venv\Scripts\activate
linux:source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8585
```

### RTX 5090 服务器建议配置

先根据服务器驱动安装兼容的 CUDA 版 PyTorch，再安装本项目依赖。不要仅依赖 `pip install ultralytics` 自动选择 PyTorch，否则可能安装到 CPU 构建。

```bash
export CLASSFOCUS_REQUIRE_CUDA=1
export CLASSFOCUS_YOLO_DEVICE=cuda:0
export CLASSFOCUS_YOLO_MODEL=yolo11m.pt
export CLASSFOCUS_YOLO_HALF=1
export CLASSFOCUS_YOLO_IMGSZ=960
export CLASSFOCUS_FACE_DEVICE_ID=0
export CLASSFOCUS_FACE_DET_SIZE=960
export CLASSFOCUS_FACE_MATCH_THRESHOLD=0.42
export CLASSFOCUS_FACE_MATCH_MARGIN=0.06
export CLASSFOCUS_ANALYSIS_FPS=4
export CLASSFOCUS_MAX_FRAME_WIDTH=1920
export CLASSFOCUS_OPENCV_HW_ACCEL=1
uvicorn app.main:app --host 0.0.0.0 --port 8585
```

启动后访问 `GET /api/health`，确认 `acceleration.onnxCuda=true`、`acceleration.torchCuda=true`、`acceleration.yoloDevice=cuda:0`，并核对 `torchDeviceName` 为实际 5090。若生产环境设置了 `CLASSFOCUS_REQUIRE_CUDA=1`，人脸 CUDA Provider 不可用时会直接报错，不会静默降级。

模型与推理环境也可按现场效果调整：远排小人脸识别不足时优先提高 `CLASSFOCUS_FACE_DET_SIZE` 和摄像头有效像素；人员漏检时提高 `CLASSFOCUS_YOLO_IMGSZ`；吞吐不足时先降低分析帧率或输入尺寸。程序的持续判定使用真实时间，不依赖固定帧数。

### 前端启动

```bash
cd frontend
npm install
npm run dev
```

浏览器访问 `http://localhost:5173`，默认重定向到实时监控页。

### 使用流程

1. 进入 **设备配置页** (`/settings`)，选择摄像头并保存配置
2. 进入 **人员管理页** (`/people`)，录入教员/学员信息并上传人脸照片
3. 回到 **实时监控页** (`/monitor`)，点击"启动分析"
4. 系统自动进行身份识别、专注度分析与异常检测
5. 在 **异常记录页** (`/alerts`) 查看历史告警与截图

## API 接口

### REST API

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/health` | 健康检查 |
| GET | `/api/dashboard/status` | 系统运行状态摘要 |
| GET | `/api/people` | 人员列表 |
| POST | `/api/people` | 新增人员 (multipart/form-data) |
| PUT | `/api/people/{id}` | 更新人员 |
| DELETE | `/api/people/{id}` | 删除人员 |
| GET | `/api/settings` | 获取系统配置 |
| PUT | `/api/settings` | 更新系统配置 |
| GET | `/api/cameras` | 本地摄像头列表 |
| POST | `/api/camera/test` | 测试摄像头连接 |
| POST | `/api/camera/snapshot` | 抓取摄像头快照 |
| POST | `/api/analysis/start` | 启动分析引擎 |
| POST | `/api/analysis/stop` | 停止分析引擎 |
| GET | `/api/alerts` | 异常记录列表 |
| GET | `/api/alerts/{id}` | 异常记录详情 |
| PUT | `/api/alerts/{id}/process` | 标记异常处理状态 |

### 实时通道

| 路径 | 协议 | 说明 |
|------|------|------|
| `/api/stream.mjpg` | MJPEG | 实时视频流 (带标注画面) |
| `/ws/realtime` | WebSocket | 实时状态推送 (每秒) |

## 配置项

系统配置存储在 SQLite `system_setting` 表中，可通过设备配置页或 API 修改：

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `camera_source` | — | 摄像头设备路径或索引 |
| `focus_threshold` | 60 | 专注度异常阈值 (低于此值触发告警) |
| `leave_duration_seconds` | 10 | 学员离岗判定秒数 |
| `absence_duration_seconds` | 15 | 教员脱岗判定秒数 |
| `focus_low_duration_seconds` | 20 | 低专注证据持续确认基准时长 |
| `face_missing_grace_seconds` | 20 | 已知人员面部不可见的宽限时长 |
| `unauthorized_confirm_seconds` | 5 | 未知人员持续出现确认时长 |
| `unauthorized_min_hits` | 4 | 未知人员确认所需最少检测次数 |
| `class_schedule_enabled` | false | 是否仅在上课时间执行专注/离岗/缺席规则 |
| `class_start_time` | 08:00 | 每日上课开始时间 |
| `class_end_time` | 18:00 | 每日上课结束时间，支持跨午夜时段 |
| `alert_popup_enabled` | true | 是否启用本地弹窗预警 |

## 异常类型

| 编码 | 名称 | 触发条件 |
|------|------|----------|
| A01 | 非授权人员 | 同一未知轨迹持续出现并达到时间与命中次数 |
| A02 | 专注度异常 | 学员低头、转头、闭眼等证据达到对应持续时间 |
| A03 | 离岗异常 | 学员离开工位超过设定时长 |
| A04 | 脱岗异常 | 教员长时间不在有效区域 |
| A05 | 设备异常 | 摄像头掉线/视频中断/无有效画面 |
| A06 | 面部不可见 | 身体轨迹仍属于已知学员，但面部长时间不可观察；该状态不等同于低专注 |

## 服务器验收重点

建议使用真实教室录像逐项验证并记录误报率：正常听课、单次眨眼、连续眨眼、短时闭眼、持续闭眼、短时低头取物、持续低头、左右转头、遮挡后恢复、学员转身、人脸丢失但身体轨迹连续、学员离开后陌生人坐入原位置、未知人员短暂经过与持续停留。阈值应基于现场摄像机角度和样本统计调整，不建议只凭单段视频确定。

## 版本

当前版本：**算法验证版** — 单教室、单视频源、本地闭环验证。

## 服务器部署环境变量

如果你准备在 NVIDIA 服务器上部署，建议使用下面这组环境变量：

```bash
export CLASSFOCUS_REQUIRE_CUDA=1
export CLASSFOCUS_YOLO_DEVICE=cuda:0
export CLASSFOCUS_YOLO_MODEL=yolo11m.pt
export CLASSFOCUS_YOLO_HALF=1
export CLASSFOCUS_YOLO_IMGSZ=960
export CLASSFOCUS_FACE_DET_SIZE=960
export CLASSFOCUS_ANALYSIS_FPS=4
export CLASSFOCUS_MAX_FRAME_WIDTH=1920
```

这些参数分别表示：

- `CLASSFOCUS_REQUIRE_CUDA=1`：强制使用 GPU，避免静默降级到 CPU
- `CLASSFOCUS_YOLO_DEVICE=cuda:0`：指定 YOLO 使用第一块显卡
- `CLASSFOCUS_YOLO_MODEL=yolo11m.pt`：使用更强的检测模型，适合服务器推理
- `CLASSFOCUS_YOLO_HALF=1`：启用半精度，降低显存占用
- `CLASSFOCUS_YOLO_IMGSZ=960`：提高人员检测输入分辨率，利于远距离小目标
- `CLASSFOCUS_FACE_DET_SIZE=960`：提高人脸检测输入尺寸，利于远距离识别
- `CLASSFOCUS_ANALYSIS_FPS=4`：降低分析帧率，减少重复推理
- `CLASSFOCUS_MAX_FRAME_WIDTH=1920`：限制分析输入最大宽度，避免超大画面拖慢系统

启动后建议访问 `GET /api/health`，确认 `acceleration.onnxCuda=true`、`acceleration.torchCuda=true`、`acceleration.yoloDevice=cuda:0`，并核对 `torchDeviceName` 是否是实际服务器 GPU。若设置了 `CLASSFOCUS_REQUIRE_CUDA=1`，但人脸 CUDA Provider 不可用，程序会直接报错，不会悄悄回退到 CPU。
