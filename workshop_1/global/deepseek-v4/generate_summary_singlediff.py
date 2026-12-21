#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用 DeepSeek API 生成股权架构图全局摘要
用法: python deepseek_api_summary.py [easy/medium/hard]
示例: nohup python ./generate_summary_singlediff.py hard > ./log/summary_v4_hard.log 2>&1 &
"""

import os
import sys
import json
import base64
import re
from PIL import Image
from openai import OpenAI

# =========================
# 配置（按需修改）
# =========================
API_KEY = ""   # 替换为你的实际API Key
BASE_URL = "https://api.deepseek.com"
MODEL_NAME = "deepseek-v4-flash-vision-exp"

IMG_DIR = "/data/wufanghao/EquityFlow/dataset/images"
BBOX_BASE_DIR = "/data/wufanghao/AAAI_2025/benchmark/spatial_bias"   # 包含 json_easy, json_medium, json_hard
OUTPUT_DIR = "./result"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# 解析命令行参数（难度）
# =========================
if len(sys.argv) != 2:
    print("用法: python deepseek_api_summary.py [easy/medium/hard]")
    sys.exit(1)

target_difficulty = sys.argv[1].lower()
if target_difficulty not in ["easy", "medium", "hard"]:
    print("错误: 难度参数必须是 easy, medium 或 hard")
    sys.exit(1)

print(f"目标难度: {target_difficulty}")

diff_to_folder = {
    "easy": "json_easy",
    "medium": "json_medium",
    "hard": "json_hard"
}
bbox_folder = os.path.join(BBOX_BASE_DIR, diff_to_folder[target_difficulty])

if not os.path.exists(bbox_folder):
    print(f"错误: BBOX文件夹不存在: {bbox_folder}")
    sys.exit(1)

# =========================
# 从 BBOX 文件夹中提取图片 ID 列表
# =========================
image_ids = []
for fname in os.listdir(bbox_folder):
    if fname.endswith("_ocr.json"):
        image_id = fname.replace("_ocr.json", "")
        image_ids.append(image_id)

print(f"目标难度 {target_difficulty} 包含 {len(image_ids)} 张图片")
if len(image_ids) == 0:
    print("没有找到图片，程序退出。")
    sys.exit(0)

# =========================
# 初始化 OpenAI 客户端（无代理）
# =========================
# 强制清除代理环境变量
os.environ["HTTP_PROXY"] = ""
os.environ["HTTPS_PROXY"] = ""
os.environ["http_proxy"] = ""
os.environ["https_proxy"] = ""

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=120.0,       # 摘要生成可能较慢，适当增加超时
    max_retries=3
)

# =========================
# 摘要提示词构建（移除 <image> 占位符，因为 API 通过 content 传递图片）
# =========================
def build_summary_prompt():
    return (
        "你是一名专业的金融分析师。请仔细观察所提供的股权结构图，并基于以下严格规则生成一份结构化的中文文本摘要：\n\n"
        "1. **层级描述规则**：你必须从最顶层的控股股东开始，逐级向下描述至最底层的子公司。如果同一父节点下存在多个独立分支，请按分支逐一描述。\n"
        "2. **原子关系格式**：对于每一条由箭头指向的直接股权关系，你必须显式输出一个完整的句子。句子必须严格遵循以下格式：\n"
        "   “[母公司实体名称] 持有 [子公司实体名称] [精确百分比]% 的股权”\n"
        "   （如果图中未显示具体百分比，请根据视觉上下文判断为“多数股权”或“全部股权”，但优先输出精确数字）。\n"
        "3. **实体命名规则**：必须使用图中文本框内显示的原始文字标签。不得翻译、改写或缩写实体名称。\n"
        "4. **约束条件**：不要添加任何外部金融知识（如行业背景、市场趋势）。不要包含礼貌性的开头或结尾客套话。只输出最终的摘要段落。"
    )

# =========================
# API 摘要生成函数
# =========================
def generate_summary_api(image_path):
    """使用 DeepSeek API 生成图片摘要"""
    # 读取并编码图片为 Base64
    with open(image_path, "rb") as f:
        b64_image = base64.b64encode(f.read()).decode("utf-8")
    
    # 构建消息（图片作为 user content 的一部分）
    question = build_summary_prompt()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": question},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64_image}"}
                }
            ]
        }
    ]
    
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            max_tokens=4096,          # 摘要通常较长，设置足够大
            temperature=0,
            extra_body={
                "reasoning_effort": "none"   # 禁用思考过程，直接输出答案
            }
        )
        summary = response.choices[0].message.content.strip()
        # 清理可能残留的特殊标记（如果有）
        summary = re.sub(r"<\|.*?\|>", "", summary).strip()
        return summary
    except Exception as e:
        print(f"API 调用出错: {e}")
        return ""

# =========================
# 主循环：遍历图片生成摘要
# =========================
summary_results = {}

for image_id in image_ids:
    img_path = os.path.join(IMG_DIR, image_id + ".png")
    if not os.path.exists(img_path):
        print(f"跳过 {image_id}，图片不存在")
        continue
    
    print(f"正在处理: {image_id} (难度: {target_difficulty})")
    summary_text = generate_summary_api(img_path)
    summary_results[image_id] = summary_text
    # 打印摘要前 200 字符以供检查
    preview = summary_text[:200].replace('\n', ' ') + ("..." if len(summary_text) > 200 else "")
    print(f"  摘要预览: {preview}\n")

# =========================
# 保存结果
# =========================
output_filename = f"deepseek_api_summary_{target_difficulty}.json"
output_path = os.path.join(OUTPUT_DIR, output_filename)
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(summary_results, f, ensure_ascii=False, indent=2)

print(f"\n难度 {target_difficulty} 的摘要已保存至: {output_path} (共 {len(summary_results)} 张图片)")
print("全部完成！")