"""
YOLO 目标检测模块

功能：
1. 加载 YOLO 模型（支持 YOLOv8 系列）
2. 对视频流帧进行实时目标检测
3. 在画面上绘制检测框和标签
4. 支持从 RTSP 流或本地视频文件进行检测

使用方式：
    python yolo_detect.py
    或在代码中调用：
        from yolo_detect import YOLODetector
        detector = YOLODetector()
        detector.run_stream()
"""

import cv2
import time
from typing import Optional, Tuple
from config import get_config


class YOLODetector:
    """YOLO 目标检测器"""

    def __init__(
        self,
        model_path: str = None,
        conf_threshold: float = None,
        iou_threshold: float = None,
    ):
        """
        初始化 YOLO 检测器

        Args:
            model_path:     YOLO 模型文件路径
            conf_threshold: 置信度阈值
            iou_threshold:  IOU 阈值
        """
        cfg = get_config()
        self.model_path = model_path or cfg.yolo_model_path
        self.conf_threshold = conf_threshold or cfg.yolo_conf_threshold
        self.iou_threshold = iou_threshold or cfg.yolo_iou_threshold

        self.model = None
        self.cap = None

    def load_model(self):
        """加载 YOLO 模型"""
        from ultralytics import YOLO

        print(f"[信息] 正在加载 YOLO 模型: {self.model_path}")
        self.model = YOLO(self.model_path)
        print("[信息] YOLO 模型加载完成")

    def detect_frame(self, frame):
        """
        对单帧进行目标检测

        Args:
            frame: 输入图像帧 (numpy array)

        Returns:
            results: YOLO 检测结果
            annotated_frame: 绘制了检测框的图像帧
        """
        if self.model is None:
            self.load_model()

        results = self.model(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False,
        )
        annotated_frame = results[0].plot()
        return results, annotated_frame

    def get_detections_info(self, results) -> list:
        """
        从检测结果中提取检测信息

        Args:
            results: YOLO 检测结果

        Returns:
            检测信息列表，每个元素包含 class_name, confidence, bbox
        """
        detections = []
        if results and len(results) > 0:
            boxes = results[0].boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = results[0].names[cls_id]
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append({
                    "class": cls_name,
                    "confidence": round(confidence, 3),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                })
        return detections

    def run_stream(
        self,
        source: str = None,
        show_preview: bool = True,
        output_path: str = None,
    ):
        """
        对视频流进行实时目标检测

        Args:
            source:       视频源（RTSP 地址 / 视频文件路径 / 摄像头编号）
            show_preview: 是否显示检测画面
            output_path:  输出视频文件路径（可选）
        """
        if self.model is None:
            self.load_model()

        cfg = get_config()
        source = source or cfg.rtsp_input_url

        print(f"[信息] 正在打开视频源: {source}")
        self.cap = cv2.VideoCapture(source)

        if not self.cap.isOpened():
            print(f"[错误] 无法打开视频源: {source}")
            return

        # 获取视频信息
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(self.cap.get(cv2.CAP_PROP_FPS)) or 25
        print(f"[信息] 视频尺寸: {width}x{height}, 帧率: {fps}")

        # 创建视频写入器（可选）
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"[信息] 检测结果将保存到: {output_path}")

        frame_count = 0
        fps_calc_start = time.time()
        fps_calc_frames = 0
        current_fps = 0.0

        print("[信息] 开始目标检测... (按 'q' 退出)")

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("[警告] 无法读取帧，退出")
                    break

                # 执行目标检测
                results, annotated_frame = self.detect_frame(frame)

                # 获取检测信息
                detections = self.get_detections_info(results)

                # 计算 FPS
                fps_calc_frames += 1
                elapsed = time.time() - fps_calc_start
                if elapsed >= 1.0:
                    current_fps = fps_calc_frames / elapsed
                    fps_calc_start = time.time()
                    fps_calc_frames = 0

                # 在画面上显示 FPS 和检测数量
                info_text = f"FPS: {current_fps:.1f} | Objects: {len(detections)}"
                cv2.putText(
                    annotated_frame,
                    info_text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

                # 显示检测到的目标列表
                if detections:
                    # 统计各类别数量
                    class_counts = {}
                    for det in detections:
                        cls = det["class"]
                        class_counts[cls] = class_counts.get(cls, 0) + 1
                    summary = " | ".join([f"{k}: {v}" for k, v in class_counts.items()])
                    cv2.putText(
                        annotated_frame,
                        summary,
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2,
                    )

                # 保存视频
                if writer is not None:
                    writer.write(annotated_frame)

                # 显示预览
                if show_preview:
                    cv2.imshow("YOLO Detection", annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("[信息] 用户手动停止")
                        break

                frame_count += 1
                if frame_count % 100 == 0:
                    print(f"[信息] 已处理 {frame_count} 帧, FPS: {current_fps:.1f}")

        except KeyboardInterrupt:
            print(f"\n[信息] 用户中断，共处理 {frame_count} 帧")
        finally:
            self._cleanup(writer)

    def run_image(self, image_path: str, save_path: str = None):
        """
        对单张图片进行目标检测

        Args:
            image_path: 图片路径
            save_path:  检测结果保存路径（可选）
        """
        if self.model is None:
            self.load_model()

        frame = cv2.imread(image_path)
        if frame is None:
            print(f"[错误] 无法读取图片: {image_path}")
            return

        results, annotated_frame = self.detect_frame(frame)
        detections = self.get_detections_info(results)

        print(f"[信息] 检测到 {len(detections)} 个目标:")
        for det in detections:
            print(f"  - {det['class']}: 置信度 {det['confidence']:.3f}, 位置 {det['bbox']}")

        if save_path:
            cv2.imwrite(save_path, annotated_frame)
            print(f"[信息] 检测结果已保存到: {save_path}")

        cv2.imshow("YOLO Detection", annotated_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def _cleanup(self, writer=None):
        """清理资源"""
        print("[信息] 正在清理资源...")
        if self.cap is not None:
            self.cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        print("[信息] 资源清理完成")


def main():
    """命令行入口"""
    import argparse

    parser = argparse.ArgumentParser(description="YOLO 目标检测")
    parser.add_argument("--source", type=str, help="视频源（RTSP地址/视频文件/摄像头编号）")
    parser.add_argument("--model", type=str, help="YOLO 模型路径")
    parser.add_argument("--image", type=str, help="对单张图片进行检测")
    parser.add_argument("--output", type=str, help="输出视频/图片路径")
    parser.add_argument("--no-preview", action="store_true", help="不显示预览窗口")
    args = parser.parse_args()

    detector = YOLODetector(model_path=args.model)

    if args.image:
        detector.run_image(args.image, save_path=args.output)
    else:
        detector.run_stream(
            source=args.source,
            show_preview=not args.no_preview,
            output_path=args.output,
        )


if __name__ == "__main__":
    main()
