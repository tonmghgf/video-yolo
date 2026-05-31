import cv2
import subprocess
import numpy as np
import os
import time
from ultralytics import YOLO
from langchain_community.chat_models import ChatOpenAI
from langchain_core.messages import HumanMessage
import base64

# ===================== 全局配置 =====================
RTSP_IN = "rtsp://127.0.0.1:25544/input"
RTSP_OUT = "rtsp://127.0.0.1:25544/output"
FRAME_W = 1280
FRAME_H = 720
TEMP_IMG_DIR = "./temp"
os.makedirs(TEMP_IMG_DIR, exist_ok=True)
# SiliconFlow Qwen2.5-VL-7B API配置
SILICON_API_KEY = "sk-zzoxhlbwjrkbhqlhhdbmpgjrwqzywgramhbdmajjrbavvrxq"
BASE_URL = "https://api.siliconflow.cn/v1"
MODEL_NAME = "Pro/Qwen/Qwen2.5-VL-7B-Instruct"
# 每5帧调用一次大模型，减少API请求频次
CALL_VL_INTERVAL = 5

# ===================== 1.Qwen2.5-VL大模型封装 =====================
def image_to_base64(img_path: str) -> str:
    with open(img_path, "rb") as f:
        return f"data:image/jpeg;base64,{base64.b64encode(f.read()).decode('utf-8')}"

def qwen_vl_analyse(img_path: str, prompt: str = "详细描述画面中有什么物体、场景") -> str:
    chat_model = ChatOpenAI(
        openai_api_key=SILICON_API_KEY,
        base_url=BASE_URL,
        model=MODEL_NAME,
        temperature=0.5,
        max_tokens=1024
    )
    msg = [HumanMessage(content=[
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": image_to_base64(img_path)}}
    ])]
    resp = chat_model.invoke(msg)
    return resp.content

# ===================== 2.YOLO模型初始化 =====================
yolo_model = YOLO("yolov8n.pt") # 自动下载轻量yolov8n权重

# ===================== 3.FFmpeg二次推流参数 =====================
ffmpeg_cmd = [
    'ffmpeg',
    '-y',
    '-f', 'rawvideo',
    '-pix_fmt', 'gray',
    '-s', f'{FRAME_W}x{FRAME_H}',
    '-i', '-',
    '-c:v', 'libx264',
    '-preset', 'ultrafast',
    '-tune', 'zerolatency',
    '-crf', '28',
    '-threads', '4',
    '-f', 'rtsp',
    RTSP_OUT
]

if __name__ == "__main__":
    # 打开RTSP输入流
    cap = cv2.VideoCapture(RTSP_IN)
    if not cap.isOpened():
        print(f"拉流失败：{RTSP_IN}")
        exit(1)
    # 启动FFmpeg推输出流子进程
    ffmpeg_proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    frame_count = 0
    print("===== 视频流处理启动成功 =====")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("视频流断开，程序退出")
            break
        frame_count +=1

        # ①灰度处理
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ②YOLO目标检测（基于原图彩色帧检测）
        detect_result = yolo_model(frame)[0]
        detect_img = detect_result.plot() # 绘制检测框画面

        # ③间隔N帧截图送入Qwen2.5-VL视觉大模型
        if frame_count % CALL_VL_INTERVAL == 0:
            save_path = os.path.join(TEMP_IMG_DIR, f"frame_{frame_count}.jpg")
            cv2.imwrite(save_path, detect_img)
            try:
                ans = qwen_vl_analyse(save_path)
                print(f"\n【Qwen2.5-VL大模型分析结果】\n{ans}\n")
            except Exception as e:
                print(f"大模型调用异常:{str(e)}")

        # ④灰度帧写入FFmpeg stdin，二次推RTSP输出流
        try:
            ffmpeg_proc.stdin.write(gray_frame.tobytes())
        except BrokenPipeError:
            print("FFmpeg推流进程异常断开")
            break

        # 本地弹窗预览检测画面，Q退出
        cv2.imshow("YOLO Detect Frame", detect_img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 资源释放
    cap.release()
    cv2.destroyAllWindows()
    if ffmpeg_proc.poll() is None:
        ffmpeg_proc.stdin.close()
        ffmpeg_proc.wait()