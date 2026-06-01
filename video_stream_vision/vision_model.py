"""
视觉大模型调用模块

功能：
1. 封装 Qwen2.5-VL-7B 视觉大模型 API 调用
2. 支持图片 + 文本的多模态输入
3. 支持从本地图片文件或 numpy 数组进行推理
4. 兼容 SiliconFlow API（OpenAI 兼容格式）

使用方式：
    python vision_model.py
    或在代码中调用：
        from vision_model import VisionModelClient
        client = VisionModelClient()
        result = client.analyze_image("请描述这张图片", "./test.png")
"""

import base64
import io
import time
from typing import Optional, Union

import cv2
import numpy as np
from PIL import Image

from config import get_config


class VisionModelClient:
    """视觉大模型客户端"""

    def __init__(
        self,
        api_key: str = None,
        base_url: str = None,
        model_name: str = None,
        temperature: float = None,
        max_tokens: int = None,
    ):
        """
        初始化视觉大模型客户端

        Args:
            api_key:     API Key
            base_url:    API 基础地址
            model_name:  模型名称
            temperature: 生成温度
            max_tokens:  最大生成 token 数
        """
        cfg = get_config()
        self.api_key = api_key or cfg.vision_api_key
        self.base_url = base_url or cfg.vision_base_url
        self.model_name = model_name or cfg.vision_model_name
        self.temperature = temperature or cfg.vision_temperature
        self.max_tokens = max_tokens or cfg.vision_max_tokens

        self._client = None

    def _get_client(self):
        """懒加载 OpenAI 客户端"""
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                )
            except ImportError:
                raise ImportError(
                    "请安装 openai 库: pip install openai"
                )
        return self._client

    @staticmethod
    def image_file_to_base64(image_path: str) -> str:
        """
        将本地图片文件转换为 base64 编码

        Args:
            image_path: 图片文件路径

        Returns:
            base64 编码的 Data URI 字符串
        """
        with open(image_path, "rb") as f:
            data = base64.b64encode(f.read()).decode("utf-8")
        return f"data:image/jpeg;base64,{data}"

    @staticmethod
    def image_array_to_base64(frame: np.ndarray, format: str = "JPEG") -> str:
        """
        将 numpy 数组（OpenCV 帧）转换为 base64 编码

        Args:
            frame:  numpy 数组（BGR 格式）
            format: 图片格式（JPEG / PNG）

        Returns:
            base64 编码的 Data URI 字符串
        """
        # 将 BGR 转换为 RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if len(frame.shape) == 3 and frame.shape[2] == 3 else frame
        pil_image = Image.fromarray(rgb_frame)

        buffer = io.BytesIO()
        pil_image.save(buffer, format=format)
        buffer.seek(0)

        data = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return f"data:image/{format.lower()};base64,{data}"

    def analyze_image(
        self,
        question: str,
        image_source: Union[str, np.ndarray],
    ) -> str:
        """
        使用视觉大模型分析图片

        Args:
            question:     提问内容
            image_source: 图片来源（文件路径或 numpy 数组）

        Returns:
            模型的回答文本
        """
        # 准备图片的 base64 编码
        if isinstance(image_source, str):
            image_url = self.image_file_to_base64(image_source)
        elif isinstance(image_source, np.ndarray):
            image_url = self.image_array_to_base64(image_source)
        else:
            raise ValueError("image_source 必须是文件路径(str)或 numpy 数组")

        # 构建多模态消息
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ]

        # 调用 API
        client = self._get_client()
        start_time = time.time()

        response = client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        elapsed = time.time() - start_time
        answer = response.choices[0].message.content
        print(f"[信息] 视觉模型响应耗时: {elapsed:.2f}s")

        return answer

    def analyze_image_with_langchain(
        self,
        question: str,
        image_path: str,
    ) -> str:
        """
        使用 LangChain + ChatOpenAI 调用视觉大模型（兼容方式）

        Args:
            question:   提问内容
            image_path: 图片文件路径

        Returns:
            模型的回答文本
        """
        try:
            from langchain_community.chat_models import ChatOpenAI
            from langchain_core.messages import HumanMessage
        except ImportError:
            raise ImportError(
                "请安装 langchain 相关库: pip install langchain-community langchain-core"
            )

        # 配置 ChatOpenAI
        chat_model = ChatOpenAI(
            openai_api_key=self.api_key,
            base_url=self.base_url,
            model=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        # 构建多模态消息
        image_base64 = self.image_file_to_base64(image_path)
        messages = [
            HumanMessage(
                content=[
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": image_base64}},
                ]
            )
        ]

        # 调用 API
        start_time = time.time()
        response = chat_model.invoke(messages)
        elapsed = time.time() - start_time

        print(f"[信息] LangChain 视觉模型响应耗时: {elapsed:.2f}s")
        return response.content


def main():
    """命令行入口"""
    import argparse

    parser = argparse.ArgumentParser(description="视觉大模型图片分析")
    parser.add_argument("image", type=str, help="图片路径")
    parser.add_argument("--question", type=str, default="请描述这张图片的内容。", help="提问内容")
    parser.add_argument("--langchain", action="store_true", help="使用 LangChain 方式调用")
    args = parser.parse_args()

    client = VisionModelClient()

    try:
        if args.langchain:
            answer = client.analyze_image_with_langchain(args.question, args.image)
        else:
            answer = client.analyze_image(args.question, args.image)
        print(f"\n[AI 回答] {answer}")
    except Exception as e:
        print(f"[错误] API 调用失败: {str(e)}")


if __name__ == "__main__":
    main()
