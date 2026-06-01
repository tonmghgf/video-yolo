"""
视频流开发 - 视觉大模型 主程序入口

案例6：通过 EasyDarwin + ffmpeg 模拟视频推流与拉流，结合视觉大模型进行实时处理

功能模式：
    1. 视频流灰度处理 - 从 RTSP 拉流，灰度处理后推流
    2. YOLO 目标检测 - 对视频流进行实时目标检测
    3. 视觉大模型分析 - 使用 Qwen2.5-VL-7B 分析图片
    4. 实时整合模式 - 视频流 + 视觉大模型实时分析
    5. 推流命令参考 - 显示 ffmpeg 推流命令
"""

import sys
import os

# 确保项目目录在 Python 路径中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def print_banner():
    """打印程序横幅"""
    banner = """
╔══════════════════════════════════════════════════╗
║     视频流开发 - 视觉大模型 (案例6)              ║
║     Video Stream + Vision LLM Integration         ║
╠══════════════════════════════════════════════════╣
║  1. 视频流灰度处理                               ║
║  2. YOLO 目标检测                                ║
║  3. 视觉大模型图片分析                           ║
║  4. 实时视频流+视觉大模型整合                    ║
║  5. 查看 ffmpeg 推流命令参考                     ║
║  0. 退出                                         ║
╚══════════════════════════════════════════════════╝
"""
    print(banner)


def show_ffmpeg_commands():
    """显示 ffmpeg 推流命令参考"""
    print("\n" + "=" * 60)
    print("  FFmpeg 推流命令参考")
    print("=" * 60)
    print()
    print("1. 模拟视频推流（将本地视频推送到 EasyDarwin RTSP 服务器）：")
    print()
    print("   ffmpeg -re -stream_loop -1 -i 1.mp4 -c copy -f rtsp rtsp://127.0.0.1:25544/input")
    print()
    print("   参数说明：")
    print("   -re             : 按照原始帧率读取（模拟实时流）")
    print("   -stream_loop -1 : 无限循环输入文件")
    print("   -i 1.mp4        : 输入视频文件")
    print("   -c copy         : 直接复制编码（不重新编码，速度快）")
    print("   -f rtsp         : 输出格式为 RTSP")
    print()
    print("-" * 60)
    print()
    print("2. 使用摄像头推流：")
    print()
    print("   ffmpeg -f dshow -i video=\"USB Camera\" -vcodec libx264 -preset ultrafast -tune zerolatency -f rtsp rtsp://127.0.0.1:25544/input")
    print()
    print("-" * 60)
    print()
    print("3. 拉取 RTSP 流并保存为文件：")
    print()
    print("   ffmpeg -i rtsp://127.0.0.1:25544/input -c copy output.mp4")
    print()
    print("-" * 60)
    print()
    print("4. 使用 VLC 播放 RTSP 流：")
    print()
    print("   打开 VLC → 媒体 → 打开网络串流 → 输入: rtsp://127.0.0.1:25544/input")
    print()
    print("=" * 60)
    print()


def mode_gray():
    """模式1：视频流灰度处理"""
    print("\n--- 模式1：视频流灰度处理 ---\n")
    from rtsp_gray import RTSPGrayProcessor

    input_url = input("请输入 RTSP 输入流地址 (默认: rtsp://127.0.0.1:25544/input): ").strip()
    output_url = input("请输入 RTSP 输出流地址 (默认: rtsp://127.0.0.1:25544/output): ").strip()
    preview = input("是否显示预览窗口? (y/n, 默认: n): ").strip().lower() == "y"

    processor = RTSPGrayProcessor(
        input_url=input_url or None,
        output_url=output_url or None,
    )
    processor.run(show_preview=preview)


def mode_yolo():
    """模式2：YOLO 目标检测"""
    print("\n--- 模式2：YOLO 目标检测 ---\n")
    from yolo_detect import YOLODetector

    source = input("请输入视频源 (RTSP地址/视频文件/摄像头编号, 默认: rtsp://127.0.0.1:25544/input): ").strip()
    model_path = input("请输入 YOLO 模型路径 (默认: yolov8n.pt): ").strip()
    output = input("请输入输出视频路径 (可选，直接回车跳过): ").strip()

    detector = YOLODetector(model_path=model_path or None)
    detector.run_stream(
        source=source or None,
        output_path=output or None,
    )


def mode_vision():
    """模式3：视觉大模型图片分析"""
    print("\n--- 模式3：视觉大模型图片分析 ---\n")
    from vision_model import VisionModelClient

    image_path = input("请输入图片路径: ").strip()
    question = input("请输入提问内容 (默认: 请描述这张图片的内容。): ").strip()
    use_langchain = input("使用 LangChain 方式调用? (y/n, 默认: n): ").strip().lower() == "y"

    if not image_path:
        print("[错误] 请输入图片路径")
        return

    client = VisionModelClient()
    try:
        if use_langchain:
            answer = client.analyze_image_with_langchain(
                question or "请描述这张图片的内容。",
                image_path,
            )
        else:
            answer = client.analyze_image(
                question or "请描述这张图片的内容。",
                image_path,
            )
        print(f"\n[AI 回答] {answer}")
    except Exception as e:
        print(f"[错误] {str(e)}")


def mode_realtime():
    """模式4：实时视频流+视觉大模型整合"""
    print("\n--- 模式4：实时视频流+视觉大模型整合 ---\n")
    from realtime_vision import RealtimeVisionProcessor

    source = input("请输入视频源 (RTSP地址/视频文件/摄像头编号, 默认: rtsp://127.0.0.1:25544/input): ").strip()
    question = input("请输入提问内容 (默认: 请描述这张图片中的内容。): ").strip()
    interval = input("每隔多少帧分析一次 (默认: 30): ").strip()
    enable_yolo = input("同时启用 YOLO 检测? (y/n, 默认: n): ").strip().lower() == "y"
    enable_push = input("启用 RTSP 推流到 output? (y/n, 默认: y): ").strip().lower() != "n"
    push_url = ""
    if enable_push:
        push_url = input("请输入 RTSP 输出地址 (默认: rtsp://127.0.0.1:25544/output): ").strip()

    processor = RealtimeVisionProcessor(
        source=source or None,
        question=question or None,
        frame_interval=int(interval) if interval.isdigit() else None,
        enable_yolo=enable_yolo,
        enable_rtsp_push=enable_push,
        rtsp_output_url=push_url or None,
    )
    processor.run()


def main():
    """主程序入口"""
    print_banner()

    while True:
        try:
            choice = input("\n请选择功能模式 (0-5): ").strip()

            if choice == "0":
                print("\n再见！")
                break
            elif choice == "1":
                mode_gray()
            elif choice == "2":
                mode_yolo()
            elif choice == "3":
                mode_vision()
            elif choice == "4":
                mode_realtime()
            elif choice == "5":
                show_ffmpeg_commands()
            else:
                print("[错误] 无效选择，请输入 0-5")

        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"\n[错误] {str(e)}")


if __name__ == "__main__":
    main()
