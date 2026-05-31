"""
视频流开发 - 视觉大模型 项目
案例6：通过 EasyDarwin + ffmpeg 模拟视频推流与拉流，结合视觉大模型进行实时处理

模块说明：
- config.py        : 配置管理
- rtsp_gray.py     : RTSP 视频流灰度处理与推流
- yolo_detect.py   : YOLO 目标检测
- vision_model.py  : 视觉大模型（Qwen2.5-VL-7B）调用
- realtime_vision.py: 实时视频流 + 视觉大模型整合
- main.py          : 主程序入口
"""
