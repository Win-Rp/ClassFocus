# ClassFocus - 课堂专注视觉分析工具

面向课堂与实训场景的本地化视觉分析系统，围绕单路摄像头输入，实现身份识别、个人专注度分析、离岗脱岗检测、异常告警与截图留痕等核心能力。

## 核心功能

- **实时视频监控** — 单路高清摄像头接入，实时展示带标注的分析画面
- **人脸身份识别** — 基于 InsightFace 的底库匹配，区分教员/学员/非授权人员
- **专注度分析** — 依据面部可见性、画面位置、人脸占比等信号计算学员个体专注度评分
- **离岗/脱岗检测** — 学员离开工位或教员长时间不在区域时自动告警
- **异常告警与留痕** — 本地弹窗提示 + 异常截图保存 + 结构化记录查询
- **人员与设备管理** — 人员底库维护、摄像头配置、分析阈值配置

## 技术栈

| 层级 | 技术选型 |
|------|----------|
| 前端 | React 18 + TypeScript + Vite + Zustand + Tailwind CSS |
| 后端 | Python 3.11 + FastAPI + Uvicorn |
| 数据库 | SQLite (SQLModel ORM) |
| 视频处理 | OpenCV + pygrabber (DirectShow 设备枚举) |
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
- Windows 操作系统 (摄像头采集依赖 DirectShow)

### 后端启动

```bash
cd backend
python -m venv .venv
windows:.venv\Scripts\activate
linux:source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8585
```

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
| `alert_popup_enabled` | true | 是否启用本地弹窗预警 |

## 异常类型

| 编码 | 名称 | 触发条件 |
|------|------|----------|
| A01 | 非授权人员 | 画面中出现未登记人员 |
| A02 | 专注度异常 | 学员专注度持续低于阈值 |
| A03 | 离岗异常 | 学员离开工位超过设定时长 |
| A04 | 脱岗异常 | 教员长时间不在有效区域 |
| A05 | 设备异常 | 摄像头掉线/视频中断/无有效画面 |

## 版本

当前版本：**算法验证版** — 单教室、单视频源、本地闭环验证。
