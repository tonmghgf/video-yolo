"""
RTSP 视频流灰度处理模块

功能：
1. 从 RTSP 流拉取视频帧
2. 将每帧转换为灰度图
3. 通过 FFmpeg 子进程将灰度帧重新推送到 RTSP 服务器

使用方式：
    python rtsp_gray.py
    或在代码中调用：
        from rtsp_gray import RTSPGrayProcessor
        processor = RTSPGrayProcessor()
        processor.run()
"""

import cv2
import subprocess
import numpy as np
from config import get_config


class RTSPGrayProcessor:
    """RTSP 视频流灰度处理器"""

    def __init__(
        self,
        input_url: str = None,
        output_url: str = None,
        width: int = None,
        height: int = None,
    ):
        """
        初始化灰度处理器

        Args:
            input_url:  RTSP 输入流地址
            output_url: RTSP 输出流地址
            width:      视频宽度
            height:     视频高度
        """
        cfg = get_config()
        self.input_url = input_url or cfg.rtsp_input_url
        self.output_url = output_url or cfg.rtsp_output_url
        self.width = width or cfg.video_width
        self.height = height or cfg.video_height

        self.cap = None
        self.process = None

    def _build_ffmpeg_cmd(self) -> list:
        """
        构建 FFmpeg 推流命令

        Returns:
            FFmpeg 命令参数列表
        """
        cmd = [
            "ffmpeg",
            "-y",                          # 覆盖已存在的文件
            "-f", "rawvideo",              # 输入格式：原始视频
            "-pix_fmt", "gray",            # 输入像素格式：灰度
            "-s", f"{self.width}x{self.height}",  # 输入视频尺寸
            "-r", str(get_config().video_fps),    # 输入帧率
            "-i", "-",                     # 从标准输入读取数据
            "-c:v", get_config().ffmpeg_codec,    # 视频编码器
            "-preset", get_config().ffmpeg_preset, # 编码预设
            "-tune", get_config().ffmpeg_tune,     # 延迟优化
            "-crf", str(get_config().ffmpeg_crf),  # 视频质量
            "-threads", str(get_config().ffmpeg_threads),  # 线程数
            "-f", "rtsp",                  # 输出格式：RTSP
            self.output_url,               # 输出地址
        ]
        return cmd

    def run(self, show_preview: bool = False):
        """
        运行灰度处理流程

        Args:
            show_preview: 是否显示处理后的画面预览
        """
        print(f"[信息] 正在连接 RTSP 输入流: {self.input_url}")
        self.cap = cv2.VideoCapture(self.input_url)

        if not self.cap.isOpened():
            print(f"[错误] 无法打开视频流: {self.input_url}")
            print("[提示] 请确保 EasyDarwin 已启动，且视频流已推送")
            return

        # 获取实际视频尺寸（可能与配置不同）
        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if actual_width > 0 and actual_height > 0:
            self.width = actual_width
            self.height = actual_height
            print(f"[信息] 实际视频尺寸: {self.width}x{self.height}")

        print(f"[信息] 正在启动 FFmpeg 推流到: {self.output_url}")
        ffmpeg_cmd = self._build_ffmpeg_cmd()
        print(f"[调试] FFmpeg 命令: {' '.join(ffmpeg_cmd)}")

        self.process = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

        frame_count = 0
        print("[信息] 开始处理视频流... (按 Ctrl+C 停止)")

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("[警告] 无法读取帧，尝试重新连接...")
                    break

                # 将彩色帧转换为灰度帧
                gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # 将灰度帧转为字节数据并写入 FFmpeg 的 stdin
                try:
                    self.process.stdin.write(gray_frame.tobytes())
                except BrokenPipeError:
                    print("[错误] FFmpeg 进程已关闭")
                    break

                frame_count += 1

                # 可选：本地预览
                if show_preview:
                    cv2.imshow("Grayscale Preview", gray_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("[信息] 用户手动停止")
                        break

                # 每 100 帧打印一次进度
                if frame_count % 100 == 0:
                    print(f"[信息] 已处理 {frame_count} 帧")

        except KeyboardInterrupt:
            print(f"\n[信息] 用户中断，共处理 {frame_count} 帧")
        finally:
            self._cleanup()

    def _cleanup(self):
        """清理资源"""
        print("[信息] 正在清理资源...")
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        if self.process is not None and self.process.poll() is None:
            self.process.stdin.close()
            self.process.wait()
        print("[信息] 资源清理完成")


def main():
    """命令行入口"""
    import argparse

    parser = argparse.ArgumentParser(description="RTSP 视频流灰度处理")
    parser.add_argument("--input", type=str, help="RTSP 输入流地址")
    parser.add_argument("--output", type=str, help="RTSP 输出流地址")
    parser.add_argument("--preview", action="store_true", help="显示预览窗口")
    args = parser.parse_args()

    processor = RTSPGrayProcessor(
        input_url=args.input,
        output_url=args.output,
    )
    processor.run(show_preview=args.preview)


if __name__ == "__main__":
    main()
