# 视频流开发 - 视觉大模型 (YOLO + 多模态模型)

> 案例6：通过 EasyDarwin + FFmpeg 模拟视频推流与拉流，结合 YOLO 目标检测和视觉大模型（Qwen2.5-VL-7B）进行实时视频分析

## 项目简介

本项目实现了一套完整的视频流处理与 AI 视觉分析方案，核心功能包括：

- **RTSP 视频流处理**：从 RTSP 流媒体服务器拉取视频帧，进行实时图像处理
- **YOLO 目标检测**：基于 Ultralytics 框架，支持 YOLOv8/v9/v10/v11 系列模型，对视频流进行实时目标检测与标注
- **多模态视觉大模型**：通过 OpenAI 兼容 API 调用 Qwen2.5-VL-7B 等视觉大模型，对视频帧进行语义理解与分析
- **实时整合模式**：将 YOLO 检测与视觉大模型分析融合，支持异步处理，不阻塞视频流

## 技术栈

| 组件 | 技术 | 说明 |
|------|------|------|
| 视频流服务器 | EasyDarwin v8.3.1 | RTSP/RTMP/HLS 流媒体服务器 |
| 视频推拉流 | FFmpeg | 视频编解码与流传输 |
| 目标检测 | Ultralytics (YOLO) | 支持 YOLOv8/v9/v10/v11 |
| 视觉大模型 | Qwen2.5-VL-7B | 通过 SiliconFlow API 调用 |
| 图像处理 | OpenCV + NumPy | 视频帧读取、灰度转换、标注绘制 |
| API 调用 | OpenAI SDK / LangChain | 兼容多种多模态 API |

## 功能模式

| 模式 | 功能 | 说明 |
|------|------|------|
| 1 | 视频流灰度处理 | 从 RTSP 拉流 → 灰度处理 → FFmpeg 推流输出 |
| 2 | YOLO 目标检测 | 对视频流/图片/摄像头进行实时目标检测并标注 |
| 3 | 视觉大模型图片分析 | 使用 Qwen2.5-VL-7B 分析图片内容 |
| 4 | 实时视频流+视觉大模型整合 | YOLO + 视觉大模型实时分析（异步） |
| 5 | FFmpeg 推流命令参考 | 显示常用 FFmpeg 推流/拉流命令 |

## 项目结构

```
video_stream_vision/
├── main.py                   # 主程序入口（交互式菜单）
├── config.py                 # 配置管理（读取 config.ini）
├── config.ini                # 项目配置文件
├── rtsp_gray.py              # RTSP 视频流灰度处理与推流
├── yolo_detect.py            # YOLO 目标检测
├── vision_model.py           # 视觉大模型（Qwen2.5-VL-7B）调用
├── realtime_vision.py        # 实时视频流 + 视觉大模型整合
├── requirements.txt          # Python 依赖
├── __init__.py               # 包初始化
└── README.md                 # 项目文档
```

## 环境要求

- **操作系统**：Windows
- **Python**：3.8+
- **FFmpeg**：需添加到系统 PATH
- **EasyDarwin**：v8.3.1（流媒体服务器，需单独下载）

## 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/tonmghgf/video-yolo.git
cd video-yolo/video_stream_vision
```

### 2. 安装 Python 依赖

```bash
pip install -r requirements.txt
```

核心依赖：
- `opencv-python` - 视频读写与图像处理
- `numpy` - 数值计算
- `ultralytics` - YOLO 目标检测框架
- `openai` - 视觉大模型 API 调用（兼容 SiliconFlow）
- `langchain-community` / `langchain-core` - LangChain 调用方式（可选）
- `Pillow` - 图像格式转换

### 3. 下载 YOLO 模型

将 YOLO 模型文件（如 `yolo11n.pt`）放到 `video_stream_vision/` 目录下。

下载地址：[Ultralytics 官方模型](https://github.com/ultralytics/assets/releases)

### 4. 启动 EasyDarwin 流媒体服务器

```bash
cd EasyDarwin-win-v8.3.1-202501201535
start.bat
```

启动后：
- RTSP 服务端口：`25544`
- Web 管理界面：`http://127.0.0.1:10086`
- 默认账号密码：`admin@admin`

### 5. 推送视频流到 EasyDarwin

使用 FFmpeg 将本地视频推送到 RTSP 服务器：

```bash
ffmpeg -re -stream_loop -1 -i your_video.mp4 -c copy -f rtsp rtsp://127.0.0.1:25544/input
```

### 6. 运行主程序

```bash
cd video_stream_vision
python main.py
```

按提示选择功能模式即可。

## 配置说明

项目通过 `config.ini` 进行配置管理，各配置项如下：

### RTSP 流地址

```ini
[rtsp]
input_url = "rtsp://127.0.0.1:25544/input"    # 拉流地址
output_url = "rtsp://127.0.0.1:25544/output"   # 推流地址
```

### 视频参数

```ini
[video]
width = 1280       # 视频宽度
height = 720       # 视频高度
fps = 25           # 帧率
```

### FFmpeg 编码配置

```ini
[ffmpeg]
codec = "libx264"          # 视频编码器
preset = "ultrafast"       # 编码预设（ultrafast/superfast/veryfast/...）
tune = "zerolatency"       # 延迟优化
crf = 28                   # 视频质量（0-51，越小质量越高）
threads = 4                # 编码线程数
```

### YOLO 目标检测

```ini
[yolo]
model_path = "yolov8n.pt"   # 模型文件路径
conf_threshold = 0.5        # 置信度阈值
iou_threshold = 0.45        # IOU 阈值（NMS）
```

### 视觉大模型（多模态）

```ini
[vision_model]
api_key = "sk-your-api-key"                        # SiliconFlow API Key
base_url = "https://api.siliconflow.cn/v1"          # API 基础地址
model_name = "Pro/Qwen/Qwen2.5-VL-7B-Instruct"     # 模型名称
temperature = 0.7                                   # 生成温度
max_tokens = 1024                                   # 最大生成 token 数
```

### 实时处理

```ini
[realtime]
frame_interval = 30                              # 每隔多少帧分析一次
default_question = "请描述这张图片中的内容。"      # 默认提问
```

## 模块详细说明

### config.py - 配置管理

提供统一的配置接口，通过 `Config` 类从 `config.ini` 读取所有参数，支持懒加载全局实例。

```python
from config import get_config
cfg = get_config()
print(cfg.rtsp_input_url)   # rtsp://127.0.0.1:25544/input
print(cfg.yolo_conf_threshold)  # 0.5
```

### rtsp_gray.py - RTSP 灰度处理

从 RTSP 流拉取视频帧，转为灰度图后通过 FFmpeg 子进程推流输出。

```python
from rtsp_gray import RTSPGrayProcessor
processor = RTSPGrayProcessor()
processor.run(show_preview=True)
```

### yolo_detect.py - YOLO 目标检测

支持视频流、本地视频、摄像头和单张图片的目标检测。

```python
from yolo_detect import YOLODetector
detector = YOLODetector(model_path="yolo11n.pt")

# 视频流检测
detector.run_stream(source="rtsp://127.0.0.1:25544/input")

# 单张图片检测
detector.run_image("test.jpg", save_path="result.jpg")
```

### vision_model.py - 视觉大模型调用

封装多模态 API 调用，支持 OpenAI SDK 和 LangChain 两种方式。

```python
from vision_model import VisionModelClient
client = VisionModelClient()

# OpenAI SDK 方式
answer = client.analyze_image("请描述这张图片", "test.jpg")

# LangChain 方式
answer = client.analyze_image_with_langchain("请描述这张图片", "test.jpg")
```

### realtime_vision.py - 实时整合处理

将视频流处理、YOLO 检测和视觉大模型分析整合，支持异步分析不阻塞视频流。

```python
from realtime_vision import RealtimeVisionProcessor
processor = RealtimeVisionProcessor(
    source="rtsp://127.0.0.1:25544/input",
    question="画面中有哪些物体？",
    frame_interval=30,
    enable_yolo=True,
)
processor.run()
```

## 常用 FFmpeg 命令

### 推送本地视频到 RTSP 服务器

```bash
ffmpeg -re -stream_loop -1 -i video.mp4 -c copy -f rtsp rtsp://127.0.0.1:25544/input
```

### 使用摄像头推流

```bash
ffmpeg -f dshow -i video="USB Camera" -vcodec libx264 -preset ultrafast -tune zerolatency -f rtsp rtsp://127.0.0.1:25544/input
```

### 拉取 RTSP 流并保存为文件

```bash
ffmpeg -i rtsp://127.0.0.1:25544/input -c copy output.mp4
```

### 使用 VLC 播放 RTSP 流

打开 VLC → 媒体 → 打开网络串流 → 输入：`rtsp://127.0.0.1:25544/input`

## 架构流程图

```
┌──────────────┐     ┌──────────────────┐     ┌──────────────┐
│  视频源输入    │────▶│  视频帧处理 pipeline │────▶│  输出/推流     │
│ (RTSP/文件/   │     │                  │     │ (RTSP/文件/   │
│  摄像头)       │     │  ┌────────────┐  │     │  预览窗口)    │
└──────────────┘     │  │ 灰度处理    │  │     └──────────────┘
                     │  └────────────┘  │
                     │  ┌────────────┐  │
                     │  │ YOLO 检测   │  │
                     │  └────────────┘  │
                     │  ┌────────────┐  │
                     │  │ 视觉大模型   │  │
                     │  │ (异步分析)   │  │
                     │  └────────────┘  │
                     └──────────────────┘
```

## 注意事项

- 使用视觉大模型功能前，需在 `config.ini` 中配置有效的 API Key（[SiliconFlow](https://siliconflow.cn/)）
- 确保 FFmpeg 已安装并添加到系统 PATH
- EasyDarwin 必须先启动，再进行推流操作
- 实时模式下，视觉大模型分析为异步执行，不会阻塞视频流
- YOLO 模型文件（`.pt`）需自行下载并放到 `video_stream_vision/` 目录
