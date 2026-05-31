"""
配置管理模块
从 config.ini 读取项目配置，提供统一的配置接口
"""

import configparser
import os


class Config:
    """项目配置管理类"""

    def __init__(self, config_path: str = None):
        """
        初始化配置

        Args:
            config_path: 配置文件路径，默认为项目根目录下的 config.ini
        """
        if config_path is None:
            config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.ini")

        self.config = configparser.ConfigParser()
        self.config.read(config_path, encoding="utf-8")

    # ---- RTSP 配置 ----
    @property
    def rtsp_input_url(self) -> str:
        """RTSP 输入流地址"""
        return self.config.get("rtsp", "input_url", fallback="rtsp://127.0.0.1:25544/input")

    @property
    def rtsp_output_url(self) -> str:
        """RTSP 输出流地址"""
        return self.config.get("rtsp", "output_url", fallback="rtsp://127.0.0.1:25544/output")

    # ---- 视频参数 ----
    @property
    def video_width(self) -> int:
        """视频宽度"""
        return self.config.getint("video", "width", fallback=1280)

    @property
    def video_height(self) -> int:
        """视频高度"""
        return self.config.getint("video", "height", fallback=720)

    @property
    def video_fps(self) -> int:
        """视频帧率"""
        return self.config.getint("video", "fps", fallback=25)

    # ---- FFmpeg 配置 ----
    @property
    def ffmpeg_codec(self) -> str:
        """视频编码器"""
        return self.config.get("ffmpeg", "codec", fallback="libx264")

    @property
    def ffmpeg_preset(self) -> str:
        """编码预设"""
        return self.config.get("ffmpeg", "preset", fallback="ultrafast")

    @property
    def ffmpeg_tune(self) -> str:
        """延迟优化"""
        return self.config.get("ffmpeg", "tune", fallback="zerolatency")

    @property
    def ffmpeg_crf(self) -> int:
        """视频质量"""
        return self.config.getint("ffmpeg", "crf", fallback=28)

    @property
    def ffmpeg_threads(self) -> int:
        """编码线程数"""
        return self.config.getint("ffmpeg", "threads", fallback=4)

    # ---- YOLO 配置 ----
    @property
    def yolo_model_path(self) -> str:
        """YOLO 模型路径"""
        return self.config.get("yolo", "model_path", fallback="yolov8n.pt")

    @property
    def yolo_conf_threshold(self) -> float:
        """YOLO 置信度阈值"""
        return self.config.getfloat("yolo", "conf_threshold", fallback=0.5)

    @property
    def yolo_iou_threshold(self) -> float:
        """YOLO IOU 阈值"""
        return self.config.getfloat("yolo", "iou_threshold", fallback=0.45)

    # ---- 视觉大模型配置 ----
    @property
    def vision_api_key(self) -> str:
        """API Key"""
        return self.config.get("vision_model", "api_key", fallback="")

    @property
    def vision_base_url(self) -> str:
        """API 基础地址"""
        return self.config.get("vision_model", "base_url", fallback="https://api.siliconflow.cn/v1")

    @property
    def vision_model_name(self) -> str:
        """模型名称"""
        return self.config.get("vision_model", "model_name", fallback="Pro/Qwen/Qwen2.5-VL-7B-Instruct")

    @property
    def vision_temperature(self) -> float:
        """生成温度"""
        return self.config.getfloat("vision_model", "temperature", fallback=0.7)

    @property
    def vision_max_tokens(self) -> int:
        """最大生成 token 数"""
        return self.config.getint("vision_model", "max_tokens", fallback=1024)

    # ---- 实时处理配置 ----
    @property
    def realtime_frame_interval(self) -> int:
        """每隔多少帧发送给视觉大模型"""
        return self.config.getint("realtime", "frame_interval", fallback=30)

    @property
    def realtime_default_question(self) -> str:
        """默认提问内容"""
        return self.config.get("realtime", "default_question", fallback="请描述这张图片中的内容。")


# 全局配置实例（懒加载）
_global_config = None


def get_config() -> Config:
    """获取全局配置实例"""
    global _global_config
    if _global_config is None:
        _global_config = Config()
    return _global_config
