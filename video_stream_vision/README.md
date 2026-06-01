# 视频流视觉大模型分析系统

基于 Python + OpenCV + FFmpeg 的实时视频流处理系统，集成 YOLO 目标检测和视觉大模型（Qwen-VL）分析能力。

## 功能特性

- **实时视频流处理**：支持 RTSP 输入/输出、本地视频文件、摄像头
- **YOLO 目标检测**：实时检测画面中的物体并标注
- **视觉大模型分析**：定时截图发送给 AI 进行内容分析
- **RTSP 推流**：将处理后的画面推送到 RTSP 服务器，可用 VLC 播放
- **中文支持**：界面和 AI 分析结果均支持中文显示

## 系统架构

```
视频源 (RTSP/文件/摄像头)
    ↓
OpenCV 拉流 → YOLO 检测 (可选)
    ↓
定时截图 → 视觉大模型 API (SiliconFlow)
    ↓
画面叠加分析结果 → FFmpeg 推流 (可选)
    ↓
RTSP 输出 → VLC 播放器
```

## 环境要求

- Python 3.8+
- FFmpeg 7.0+ (支持 RTSP 推流)
- EasyDarwin 或其他 RTSP 服务器（可选）

## 安装依赖

```bash
pip install -r requirements.txt
```

主要依赖：
- opencv-python
- ultralytics (YOLO)
- openai
- Pillow
- numpy

## 配置说明

编辑 `config.ini`：

```ini
[vision_model]
api_key = sk-your-api-key-here
base_url = https://api.siliconflow.cn/v1
model_name = Qwen/Qwen3-VL-32B-Instruct

[rtsp]
input_url = rtsp://127.0.0.1:25544/input
output_url = rtsp://127.0.0.1:25544/output
```

## 使用方式

### 启动程序

```bash
python main.py
```

### 功能模式

1. **视频流灰度处理** - 基础 RTSP 流转码
2. **YOLO 目标检测** - 仅运行目标检测
3. **视觉大模型图片分析** - 分析单张图片
4. **实时视频流+视觉大模型整合** - 完整功能
5. **查看 FFmpeg 推流命令参考**

### 模式4：完整功能示例

```
请选择功能模式 (0-5): 4

--- 模式4：实时视频流+视觉大模型整合 ---

请输入视频源 (RTSP地址/视频文件/摄像头编号, 默认: rtsp://127.0.0.1:25544/input): 
请输入提问内容 (默认: 请描述这张图片中的内容。): 
每隔多少帧分析一次 (默认: 30): 30
同时启用 YOLO 检测? (y/n, 默认: n): y
启用 RTSP 推流到 output? (y/n, 默认: y): y
请输入 RTSP 输出地址 (默认: rtsp://127.0.0.1:25544/output): 
```

### VLC 播放

在 VLC 中打开网络串流：`rtsp://127.0.0.1:25544/output`

## 常见问题

### FFmpeg 推流失败

确保使用 FFmpeg 7.0+，并在 `realtime_vision.py` 中指定正确路径：

```python
ffmpeg_cmd = [
    "D:/moxing/ffmpeg-7.0.2-full_build/bin/ffmpeg.exe",
    ...
]
```

### 模型不存在/被禁用

在 `config.ini` 中更换模型名称，常见可用模型：
- `Qwen/Qwen3-VL-32B-Instruct`
- `Pro/Qwen/Qwen2.5-VL-7B-Instruct`

### 中文显示乱码

程序已集成 PIL 中文渲染，无需额外配置。

## 项目结构

```
video_stream_vision/
├── main.py              # 主程序入口
├── config.py            # 配置管理
├── config.ini           # 配置文件
├── vision_model.py      # 视觉大模型客户端
├── yolo_detect.py       # YOLO 目标检测
├── realtime_vision.py   # 实时视频流处理
├── rtsp_gray.py         # RTSP 灰度处理
└── requirements.txt     # 依赖列表
```

## License

MIT License
