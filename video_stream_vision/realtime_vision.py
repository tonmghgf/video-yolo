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
import time
import threading
from typing import Optional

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
    ):
        """
        初始化实时视觉处理器

        Args:
            source:         视频源（RTSP 地址 / 视频文件 / 摄像头编号）
            question:       向视觉大模型提问的内容
            frame_interval: 每隔多少帧发送给视觉大模型
            enable_yolo:    是否同时启用 YOLO 目标检测
        """
        cfg = get_config()
        self.source = source or cfg.rtsp_input_url
        self.question = question or cfg.realtime_default_question
        self.frame_interval = frame_interval or cfg.realtime_frame_interval
        self.enable_yolo = enable_yolo

        self.cap = None
        self.vision_client = None
        self.yolo_detector = None

        # 当前分析结果
        self.current_analysis = "等待分析..."
        self.analysis_lock = threading.Lock()
        self.is_analyzing = False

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
            except Exception as e:
                with self.analysis_lock:
                    self.current_analysis = f"分析失败: {str(e)}"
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
            cv2.putText(
                frame,
                line,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            y_offset += 22

    def run(self, show_preview: bool = True):
        """
        运行实时视觉处理

        Args:
            show_preview: 是否显示预览窗口
        """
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
        print(f"[信息] 视频尺寸: {width}x{height}")
        print(f"[信息] 每 {self.frame_interval} 帧发送给视觉大模型分析一次")
        print(f"[信息] 提问内容: {self.question}")
        print("[信息] 开始实时处理... (按 'q' 退出)")

        frame_count = 0
        fps_start = time.time()
        fps_frames = 0
        current_fps = 0.0

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("[警告] 无法读取帧，退出")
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
                cv2.putText(
                    frame,
                    status_text,
                    (width - 160, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    status_color,
                    1,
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

                frame_count += 1

        except KeyboardInterrupt:
            print(f"\n[信息] 用户中断，共处理 {frame_count} 帧")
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
    parser.add_argument("--image", type=str, help="图片模式：分析单张图片")
    parser.add_argument("--no-preview", action="store_true", help="不显示预览窗口")
    args = parser.parse_args()

    processor = RealtimeVisionProcessor(
        source=args.source,
        question=args.question,
        frame_interval=args.interval,
        enable_yolo=args.yolo,
    )

    if args.image:
        processor.run_image_mode(args.image)
    else:
        processor.run(show_preview=not args.no_preview)


if __name__ == "__main__":
    main()
