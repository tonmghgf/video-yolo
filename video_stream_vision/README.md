# 视频流开发 - 视觉大模型（案例6）

通过 EasyDarwin + ffmpeg 模拟视频推流与拉流，结合视觉大模型进行实时处理。

## 环境准备

### 软件依赖

1. **Python 3.8+**
2. **EasyDarwin** - RTSP 流媒体服务器
3. **FFmpeg** - 视频编解码工具
4. **VLC** - 视频播放器（用于验证流）

### 安装 Python 依赖

```bash
pip install -r requirements.txt
```

### 安装 EasyDarwin

1. 从 [EasyDarwin 官网](https://www.easydarwin.org/) 下载并安装
2. 启动 EasyDarwin 服务（默认端口 25544）
3. 确保服务正常运行

### 安装 FFmpeg

- Windows: 从 [ffmpeg.org](https://ffmpeg.org/) 下载，添加到系统 PATH
- Linux: `sudo apt install ffmpeg`
- macOS: `brew install ffmpeg`

## 项目结构

```
video_stream_vision/
├── __init__.py          # 包初始化
├── config.py            # 配置管理模块
├── config.ini           # 配置文件
├── main.py              # 主程序入口（交互式菜单）
├── rtsp_gray.py         # RTSP 视频流灰度处理模块
├── yolo_detect.py       # YOLO 目标检测模块
├── vision_model.py      # 视觉大模型调用模块
├── realtime_vision.py   # 实时视频流+视觉大模型整合模块
└── requirements.txt     # Python 依赖
```

## 快速开始

### 1. 启动 EasyDarwin

启动 EasyDarwin 服务，确保 RTSP 服务器在 `rtsp://127.0.0.1:25544` 可用。

### 2. 推送视频流

使用 ffmpeg 将本地视频推送到 EasyDarwin：

```bash
ffmpeg -re -stream_loop -1 -i 1.mp4 -c copy -f rtsp rtsp://127.0.0.1:25544/input
```

### 3. 验证流是否可用

使用 VLC 播放器打开网络串流：
```
rtsp://127.0.0.1:25544/input
```

### 4. 运行项目

```bash
python main.py
```

## 功能说明

### 模式1：视频流灰度处理

从 RTSP 拉取视频流，将每帧转为灰度图，再通过 FFmpeg 推送回 RTSP 服务器。

```bash
# 命令行方式
python rtsp_gray.py --input rtsp://127.0.0.1:25544/input --output rtsp://127.0.0.1:25544/output --preview
```

### 模式2：YOLO 目标检测

对视频流进行实时目标检测，在画面上绘制检测框。

```bash
# 命令行方式
python yolo_detect.py --source rtsp://127.0.0.1:25544/input --model yolov8n.pt --output result.mp4
```

### 模式3：视觉大模型图片分析

使用 Qwen2.5-VL-7B 视觉大模型分析图片内容。

```bash
# 命令行方式
python vision_model.py ./test.png --question "请描述这张图片的内容"
```

### 模式4：实时视频流+视觉大模型整合

将视频流帧定时发送给视觉大模型进行分析，结果实时叠加显示。

```bash
# 命令行方式
python realtime_vision.py --source rtsp://127.0.0.1:25544/input --question "画面中有什么" --interval 30 --yolo
```

## 配置说明

编辑 `config.ini` 文件修改配置：

```ini
[rtsp]
input_url = "rtsp://127.0.0.1:25544/input"
output_url = "rtsp://127.0.0.1:25544/output"

[vision_model]
api_key = "sk-your-api-key-here"    # 替换为你的 SiliconFlow API Key
base_url = "https://api.siliconflow.cn/v1"
model_name = "Pro/Qwen/Qwen2.5-VL-7B-Instruct"
```

### 获取 API Key

1. 注册 [SiliconFlow](https://siliconflow.cn/) 账号
2. 在控制台创建 API Key
3. 将 Key 填入 `config.ini` 的 `api_key` 字段

## FFmpeg 命令参考

| 场景 | 命令 |
|------|------|
| 推送本地视频 | `ffmpeg -re -stream_loop -1 -i 1.mp4 -c copy -f rtsp rtsp://127.0.0.1:25544/input` |
| 推送摄像头 | `ffmpeg -f dshow -i video="USB Camera" -vcodec libx264 -preset ultrafast -tune zerolatency -f rtsp rtsp://127.0.0.1:25544/input` |
| 保存 RTSP 流 | `ffmpeg -i rtsp://127.0.0.1:25544/input -c copy output.mp4` |
| VLC 播放 | 打开 VLC → 媒体 → 打开网络串流 → 输入 RTSP 地址 |

## 技术架构

```
┌─────────────┐     RTSP 推流      ┌──────────────┐
│  FFmpeg     │ ──────────────────> │  EasyDarwin  │
│  (视频源)    │                     │  (RTSP服务器) │
└─────────────┘                     └──────┬───────┘
                                           │
                                     RTSP 拉流
                                           │
                              ┌────────────▼────────────┐
                              │     Python 处理程序       │
                              │                          │
                              │  ┌──────────────────┐    │
                              │  │ 灰度处理模块      │    │
                              │  │ (rtsp_gray.py)   │    │
                              │  └──────────────────┘    │
                              │  ┌──────────────────┐    │
                              │  │ YOLO 检测模块     │    │
                              │  │ (yolo_detect.py) │    │
                              │  └──────────────────┘    │
                              │  ┌──────────────────┐    │
                              │  │ 视觉大模型模块    │    │
                              │  │ (vision_model.py)│    │
                              │  └──────────────────┘    │
                              │  ┌──────────────────┐    │
                              │  │ 实时整合模块      │    │
                              │  │(realtime_vision) │    │
                              │  └──────────────────┘    │
                              └──────────────────────────┘
```

## 注意事项

1. **API Key 安全**：不要将 API Key 提交到版本控制系统
2. **网络延迟**：视觉大模型 API 调用存在网络延迟，建议设置合理的帧间隔（默认30帧）
3. **FFmpeg 路径**：确保 FFmpeg 已添加到系统 PATH 环境变量
4. **EasyDarwin 端口**：确保 25544 端口未被占用
5. **GPU 加速**：如有 GPU，YOLO 检测会自动使用 CUDA 加速
