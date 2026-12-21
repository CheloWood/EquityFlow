import os
import json
import re
import math
import time
import base64
from collections import defaultdict
from PIL import Image
import Levenshtein
from zhconv import convert
from openai import OpenAI
import unicodedata
import httpx

# nohup python ./relationpre_tolerant.py > ./log/easy_3.1-pro.log 2>&1 &

# =========================
# 1. 环境配置 - 使用 OpenAI 客户端
# =========================
client = OpenAI(
    api_key="",
    base_url="" # 使用 .tech 域名，延迟更低
    # http_client=httpx.Client(proxy=None)          # 禁用代理
)

# 模型名称 - 根据中转站支持的模型填写
MODEL_NAME = "gemini-3.1-pro-preview"  # 或 "gpt-3.5-turbo", "gpt-4o"

IMG_DIR = "/data/wufanghao/EquityFlow/dataset/images"
REL_DIR = "/data/wufanghao/EquityFlow/dataset/relation_labels"
BBOX_DIR = "/data/wufanghao/AAAI_2025/benchmark/spatial_bias/json_easy"

OUT_PATH = "./result/easy_gemini.json"
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

# =========================
# 2. 几何工具
# =========================
def center(bbox):
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)

def calc_distances(b1, b2):
    c1 = center(b1)
    c2 = center(b2)
    dx = abs(c1[0] - c2[0])
    dy = abs(c1[1] - c2[1])
    de = math.hypot(dx, dy)
    return de, dx, dy

# =========================
# 3. 文本归一化与匹配
# =========================
def normalize(text, convert_to_simplified=True):
    if not isinstance(text, str):
        return ""
    def fullwidth_to_halfwidth(u_str):
        return unicodedata.normalize('NFKC', u_str)
    if convert_to_simplified:
        text = convert(text, 'zh-cn')
    text = fullwidth_to_halfwidth(text)
    text = text.lower()
    text = re.sub(r"[^\w\u4e00-\u9fff]", "", text)
    text = re.sub(r"\s+", "", text)
    return text.replace(" ", "")

def match_node(answer, node_names):
    node_list = answer.split(";")
    match = []
    for ans in node_list:
        ans_n = normalize(ans)
        best_name_n = None
        best_score = 0.0
        for name in node_names:
            name_n = normalize(name)
            score = Levenshtein.ratio(ans_n, name_n)
            if score > best_score:
                best_score = score
                best_name_n = name
        if best_score >= 0.7:
            match.append(best_name_n)
    return match if match else None

# =========================
# 4. 提示构造
# =========================
def build_prompt(entity_name):
    return (
        "这是一张股权架构图。\n\n"
        f"请根据图中信息回答：\n"
        f"根据箭头连线的走向，节点「{entity_name}」的下一个节点是什么？\n\n"
        "只回答节点名称，不要解释。"
        "如果有多个节点名称，请用“;”作为分隔符输出，例如：节点名称;节点名称;节点名称"
    )

# =========================
# 5. 调用 API（使用 OpenAI 客户端 + 视觉能力）
# =========================
def infer_with_retry(image_path, entity_name, max_retries=3):
    # 编码图像为 base64
    with open(image_path, "rb") as img_file:
        img_base64 = base64.b64encode(img_file.read()).decode("utf-8")

    question = build_prompt(entity_name)
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{img_base64}",
                        "detail": "auto"
                    }
                },
                {
                    "type": "text",
                    "text": question
                }
            ]
        }
    ]

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                # max_tokens=1024,
                # temperature=0.0
            )
            output_text = response.choices[0].message.content.strip()
            # 只取第一句
            for delimiter in ["。", ".", "，", ",", "\n"]:
                if delimiter in output_text:
                    output_text = output_text.split(delimiter)[0]
                    break
            print("output_text:", output_text)
            return output_text
        except Exception as e:
            print(f"API call failed (attempt {attempt+1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                return ""
    return ""

# =========================
# 6. 主循环（支持断点续跑）
# =========================
# 加载已有结果（如果存在）
existing_results = []
if os.path.exists(OUT_PATH):
    with open(OUT_PATH, "r", encoding="utf-8") as f:
        existing_results = json.load(f)
    print(f"加载已有 {len(existing_results)} 条结果。")
else:
    print("无已有结果，从头开始。")

# 构建已处理的唯一键集合 (image_id, holder, target) 组合
processed_keys = set()
for item in existing_results:
    key = (item.get("image_id"), item.get("holder"), item.get("target"))
    if all(key):
        processed_keys.add(key)

stat_samples = list(existing_results)  # 先加入已有结果

for fname in os.listdir(REL_DIR):
    if not fname.endswith(".json"):
        continue
    image_id = fname.replace(".json", "")
    rel_path = os.path.join(REL_DIR, fname)
    bbox_path = os.path.join(BBOX_DIR, image_id + "_ocr.json")
    img_path = os.path.join(IMG_DIR, image_id + ".png")
    if not os.path.exists(bbox_path) or not os.path.exists(img_path):
        continue

    with open(bbox_path, "r", encoding="utf-8") as f:
        bbox_data = json.load(f)
    nodes = defaultdict(list)
    for item in bbox_data.get(image_id, []):
        nodes[item["name"]].append(item["bbox"])
    if len(nodes) < 2:
        continue

    with open(rel_path, "r", encoding="utf-8") as f:
        rel_data = json.load(f)

    for rel in rel_data.get("relations", []):
        holder = rel["持有人名称"]
        target = rel["被持标的名称"]
        if holder not in nodes or target not in nodes:
            continue

        # 检查是否已处理
        key = (image_id, holder, target)
        if key in processed_keys:
            print(f"跳过已处理: {image_id} {holder} → {target}")
            continue

        # 调用 API 进行推理
        answer_text = infer_with_retry(img_path, holder)
        if not answer_text:
            print(f"警告: 无法获得 {image_id} {holder} → {target} 的答案，跳过。")
            continue

        pred_nodes = match_node(answer_text, list(nodes.keys()))
        correct = int(pred_nodes is not None and target in pred_nodes)

        min_de = min_dx = min_dy = float("inf")
        for hb in nodes[holder]:
            for tb in nodes[target]:
                de, dx, dy = calc_distances(hb, tb)
                if de < min_de:
                    min_de, min_dx, min_dy = de, dx, dy

        with Image.open(img_path) as img:
            width, height = img.size

        sample = {
            "image_id": image_id,
            "image_size_x": width,
            "image_size_y": height,
            "holder": holder,
            "target": target,
            "correct": correct,
            "d_euclid": min_de,
            "d_x": min_dx,
            "d_y": min_dy
        }
        stat_samples.append(sample)
        processed_keys.add(key)
        print(f"[{image_id}] {holder} → {target} | correct={correct} | d={min_de:.1f}, dx={min_dx:.1f}, dy={min_dy:.1f}")
        time.sleep(0.2)

        # 每处理一个样本就保存一次
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            json.dump(stat_samples, f, ensure_ascii=False, indent=2)

print(f"\n最终保存 {len(stat_samples)} 个样本到 {OUT_PATH}")