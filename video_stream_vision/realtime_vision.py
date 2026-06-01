"""
实时视频流 + 视觉大模型整合模块

功能：
1. 从 RTSP 流拉取视频帧
2. 定时将帧发送给视觉大模型进行分析
3. 将分析结果叠加显示在视频画面上
4. 支持同时运行 YOLO 目标检测 + 视觉大模型分析

使用方式：
    python realtime_vision.py
    或在代码中调用：
        from realtime_vision import RealtimeVisionProcessor
        processor = RealtimeVisionProcessor()
        processor.run()
"""

import cv2
import subprocess
import time
import threading
import numpy as np
from typing import Optional
from PIL import Image, ImageDraw, ImageFont

from config import get_config
from vision_model import VisionModelClient


class RealtimeVisionProcessor:
    """实时视频流 + 视觉大模型整合处理器"""

    def __init__(
        self,
        source: str = None,
        question: str = None,
        frame_interval: int = None,
        enable_yolo: bool = False,
        enable_rtsp_push: bool = False,
        rtsp_output_url: str = None,
    ):
        """
        初始化实时视觉处理器

        Args:
            source:           视频源（RTSP 地址 / 视频文件 / 摄像头编号）
            question:         向视觉大模型提问的内容
            frame_interval:   每隔多少帧发送给视觉大模型
            enable_yolo:      是否同时启用 YOLO 目标检测
            enable_rtsp_push: 是否启用 RTSP 推流
            rtsp_output_url:  RTSP 推流输出地址
        """
        cfg = get_config()
        self.source = source or cfg.rtsp_input_url
        self.question = question or cfg.realtime_default_question
        self.frame_interval = frame_interval or cfg.realtime_frame_interval
        self.enable_yolo = enable_yolo
        self.enable_rtsp_push = enable_rtsp_push
        self.rtsp_output_url = rtsp_output_url or cfg.rtsp_output_url

        self.cap = None
        self.vision_client = None
        self.yolo_detector = None
        self.ffmpeg_process = None

        # 当前分析结果
        self.current_analysis = "等待分析..."
        self.analysis_lock = threading.Lock()
        self.is_analyzing = False

        # 中文字体（延迟加载）
        self._cn_font = None

    def _get_cn_font(self, font_size: int = 18):
        """获取中文字体（带缓存）"""
        if self._cn_font is None or self._cn_font.size != font_size:
            # 尝试常见中文字体路径
            font_paths = [
                "C:/Windows/Fonts/msyh.ttc",      # 微软雅黑
                "C:/Windows/Fonts/simhei.ttf",     # 黑体
                "C:/Windows/Fonts/simsun.ttc",     # 宋体
            ]
            for fp in font_paths:
                try:
                    self._cn_font = ImageFont.truetype(fp, font_size)
                    break
                except (IOError, OSError):
                    continue
            if self._cn_font is None:
                # 回退到默认字体
                self._cn_font = ImageFont.load_default()
        return self._cn_font

    @staticmethod
    def _put_chinese_text(frame, text, position, font_size=18, color=(0, 255, 0)):
        """
        在 OpenCV 帧（BGR）上绘制中文文字

        Args:
            frame:      numpy 数组 (BGR)
            text:       要绘制的文字
            position:   (x, y) 左上角坐标
            font_size:  字体大小
            color:      BGR 颜色元组
        """
        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)

        font_paths = [
            "C:/Windows/Fonts/msyh.ttc",
            "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/simsun.ttc",
        ]
        font = None
        for fp in font_paths:
            try:
                font = ImageFont.truetype(fp, font_size)
                break
            except (IOError, OSError):
                continue
        if font is None:
            font = ImageFont.load_default()

        draw.text(position, text, font=font, fill=(color[2], color[1], color[0]))
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    def _init_vision_client(self):
        """初始化视觉大模型客户端"""
        self.vision_client = VisionModelClient()
        print("[信息] 视觉大模型客户端初始化完成")

    def _init_yolo(self):
        """初始化 YOLO 检测器"""
        from yolo_detect import YOLODetector
        self.yolo_detector = YOLODetector()
        self.yolo_detector.load_model()
        print("[信息] YOLO 检测器初始化完成")

    def _init_ffmpeg_push(self, width, height, fps):
        """
        初始化 FFmpeg RTSP 推流进程

        Args:
            width:  视频宽度
            height: 视频高度
            fps:    视频帧率
        """
        cfg = get_config()
        codec = cfg.ffmpeg_codec
        preset = cfg.ffmpeg_preset
        tune = cfg.ffmpeg_tune
        crf = str(cfg.ffmpeg_crf)
        threads = str(cfg.ffmpeg_threads)

        ffmpeg_cmd = [
            "D:/moxing/ffmpeg-7.0.2-full_build/bin/ffmpeg.exe",
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "-",
            "-c:v", codec,
            "-preset", preset,
            "-tune", tune,
            "-crf", crf,
            "-threads", threads,
            "-f", "rtsp",
            "-rtsp_transport", "tcp",
            self.rtsp_output_url,
        ]

        print(f"[信息] 正在启动 FFmpeg 推流到: {self.rtsp_output_url}")
        self.ffmpeg_process = subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        print("[信息] FFmpeg 推流已启动")

    def _push_frame(self, frame):
        """
        将帧写入 FFmpeg 推流管道

        Args:
            frame: 视频帧 (numpy array, BGR格式)
        """
        if self.ffmpeg_process and self.ffmpeg_process.stdin:
            try:
                # 检查进程是否还在运行
                if self.ffmpeg_process.poll() is not None:
                    print(f"[警告] FFmpeg 进程已退出，退出码: {self.ffmpeg_process.returncode}")
                    # 读取错误输出
                    stderr = self.ffmpeg_process.stderr.read().decode('utf-8', errors='ignore')
                    if stderr:
                        print(f"[错误] FFmpeg 错误: {stderr[:500]}")
                    self.ffmpeg_process = None
                    return
                self.ffmpeg_process.stdin.write(frame.tobytes())
            except (BrokenPipeError, OSError) as e:
                print(f"[警告] FFmpeg 推流管道已断开: {e}")
                self.ffmpeg_process = None

    def _analyze_frame_async(self, frame):
        """
        异步分析帧（在后台线程中执行）

        Args:
            frame: 视频帧
        """
        if self.is_analyzing:
            return  # 上一帧还在分析中，跳过

        self.is_analyzing = True

        def _do_analyze():
            try:
                result = self.vision_client.analyze_image(self.question, frame)
                with self.analysis_lock:
                    self.current_analysis = result
                print(f"\n[AI 分析结果] {result}\n")
            except Exception as e:
                with self.analysis_lock:
                    self.current_analysis = f"分析失败: {str(e)}"
                print(f"\n[AI 分析失败] {str(e)}\n")
            finally:
                self.is_analyzing = False

        thread = threading.Thread(target=_do_analyze, daemon=True)
        thread.start()

    def _draw_analysis_on_frame(self, frame, analysis_text: str) -> None:
        """
        在帧上绘制分析结果

        Args:
            frame:         视频帧
            analysis_text: 分析文本
        """
        h, w = frame.shape[:2]

        # 绘制半透明背景
        overlay = frame.copy()
        # 计算文本行数和背景高度
        lines = []
        max_width = w - 20
        current_line = ""
        for char in analysis_text:
            test_line = current_line + char
            if cv2.getTextSize(test_line, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] > max_width:
                lines.append(current_line)
                current_line = char
            else:
                current_line = test_line
        if current_line:
            lines.append(current_line)

        bg_height = min(len(lines) * 22 + 20, h // 3)
        cv2.rectangle(overlay, (0, h - bg_height), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # 绘制文本
        y_offset = h - bg_height + 18
        for line in lines:
            if y_offset > h - 5:
                break
            frame = self._put_chinese_text(
                frame, line, (10, y_offset),
                font_size=16, color=(0, 255, 255),
            )
            y_offset += 22

    def run(self, show_preview: bool = True):
        """
        运行实时视觉处理

        Args:
            show_preview: 是否显示预览窗口
        """
        try:
            # 初始化视觉模型
            self._init_vision_client()

            # 可选：初始化 YOLO
            if self.enable_yolo:
                self._init_yolo()

            print(f"[信息] 正在打开视频源: {self.source}")
            self.cap = cv2.VideoCapture(self.source)

            if not self.cap.isOpened():
                print(f"[错误] 无法打开视频源: {self.source}")
                return

            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = int(self.cap.get(cv2.CAP_PROP_FPS)) or 25
            print(f"[信息] 视频尺寸: {width}x{height}")
            print(f"[信息] 每 {self.frame_interval} 帧发送给视觉大模型分析一次")
            print(f"[信息] 提问内容: {self.question}")

            # 可选：初始化 FFmpeg RTSP 推流
            if self.enable_rtsp_push:
                self._init_ffmpeg_push(width, height, fps)

            print("[信息] 开始实时处理... (按 'q' 退出)")

            frame_count = 0
            fps_start = time.time()
            fps_frames = 0
            current_fps = 0.0

            try:
                while True:
                    ret, frame = self.cap.read()
                    if not ret:
                        print("[警告] 无法读取帧，检查视频源是否有数据")
                        # 尝试获取FFmpeg错误
                        if self.ffmpeg_process and self.ffmpeg_process.poll() is not None:
                            stderr = self.ffmpeg_process.stderr.read().decode('utf-8', errors='ignore')
                            if stderr:
                                print(f"[错误] FFmpeg错误: {stderr[:500]}")
                        break

                    # YOLO 检测（可选）
                    if self.enable_yolo and self.yolo_detector is not None:
                        _, frame = self.yolo_detector.detect_frame(frame)

                    # 定时发送帧给视觉大模型
                    if frame_count > 0 and frame_count % self.frame_interval == 0:
                        self._analyze_frame_async(frame)

                    # 在画面上显示当前分析结果
                    with self.analysis_lock:
                        analysis = self.current_analysis

                    # 绘制分析状态指示
                    status_color = (0, 0, 255) if self.is_analyzing else (0, 255, 0)
                    status_text = "AI 分析中..." if self.is_analyzing else "AI 就绪"
                    cv2.circle(frame, (width - 20, 20), 8, status_color, -1)
                    frame = self._put_chinese_text(
                        frame, status_text, (width - 150, 8),
                        font_size=18, color=status_color,
                    )

                    # 绘制分析结果
                    self._draw_analysis_on_frame(frame, analysis)

                    # 计算 FPS
                    fps_frames += 1
                    elapsed = time.time() - fps_start
                    if elapsed >= 1.0:
                        current_fps = fps_frames / elapsed
                        fps_start = time.time()
                        fps_frames = 0

                    cv2.putText(
                        frame,
                        f"FPS: {current_fps:.1f} | Frame: {frame_count}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )

                    if show_preview:
                        cv2.imshow("Realtime Vision", frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            print("[信息] 用户手动停止")
                            break

                    # 推流到 RTSP 输出
                    if self.enable_rtsp_push:
                        self._push_frame(frame)

                    frame_count += 1

            except KeyboardInterrupt:
                print(f"\n[信息] 用户中断，共处理 {frame_count} 帧")
            except Exception as e:
                print(f"\n[错误] 运行时异常: {type(e).__name__}: {e}")
                import traceback
                traceback.print_exc()

        except Exception as e:
            print(f"\n[错误] 初始化异常: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self._cleanup()

    def run_image_mode(self, image_path: str):
        """
        图片模式：对单张图片进行视觉大模型分析

        Args:
            image_path: 图片路径
        """
        self._init_vision_client()

        frame = cv2.imread(image_path)
        if frame is None:
            print(f"[错误] 无法读取图片: {image_path}")
            return

        print(f"[信息] 正在分析图片: {image_path}")
        print(f"[信息] 提问: {self.question}")

        try:
            answer = self.vision_client.analyze_image(self.question, frame)
            print(f"\n[AI 回答] {answer}")

            # 在图片上显示结果
            self._draw_analysis_on_frame(frame, answer)
            cv2.imshow("Vision Analysis", frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except Exception as e:
            print(f"[错误] 分析失败: {str(e)}")

    def _cleanup(self):
        """清理资源"""
        print("[信息] 正在清理资源...")
        if self.ffmpeg_process is not None:
            try:
                self.ffmpeg_process.stdin.close()
            except Exception:
                pass
            self.ffmpeg_process.terminate()
            self.ffmpeg_process.wait(timeout=5)
            print("[信息] FFmpeg 推流已停止")
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        print("[信息] 资源清理完成")


def main():
    """命令行入口"""
    import argparse

    parser = argparse.ArgumentParser(description="实时视频流 + 视觉大模型整合")
    parser.add_argument("--source", type=str, help="视频源（RTSP地址/视频文件/摄像头编号）")
    parser.add_argument("--question", type=str, help="向视觉大模型提问的内容")
    parser.add_argument("--interval", type=int, help="每隔多少帧分析一次")
    parser.add_argument("--yolo", action="store_true", help="同时启用 YOLO 目标检测")
    parser.add_argument("--push", action="store_true", help="启用 RTSP 推流（推送到 config.ini 中的 output_url）")
    parser.add_argument("--push-url", type=str, help="自定义 RTSP 推流输出地址")
    parser.add_argument("--image", type=str, help="图片模式：分析单张图片")
    parser.add_argument("--no-preview", action="store_true", help="不显示预览窗口")
    args = parser.parse_args()

    processor = RealtimeVisionProcessor(
        source=args.source,
        question=args.question,
        frame_interval=args.interval,
        enable_yolo=args.yolo,
        enable_rtsp_push=args.push,
        rtsp_output_url=args.push_url,
    )

    if args.image:
        processor.run_image_mode(args.image)
    else:
        processor.run(show_preview=not args.no_preview)


if __name__ == "__main__":
    main()
