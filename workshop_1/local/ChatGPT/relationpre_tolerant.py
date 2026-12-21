import os
import base64
import json
import re
import math
from collections import defaultdict, Counter
from PIL import Image
import Levenshtein
from zhconv import convert
from openai import OpenAI
import time
import json, re, unicodedata
# nohup python ./relationpre_tolerant.py > ./log/hard_4o.log 2>&1 &
# =========================
# 1. 环境配置（请修改）
# =========================
# 设置 OpenAI API Key（也可通过环境变量 OPENAI_API_KEY 设置）
client = OpenAI(
    api_key="",
    base_url='',
)
# client = OpenAI(api_key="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")  # 默认读取环境变量 OPENAI_API_KEY

# 路径配置（与原代码保持一致）
IMG_DIR = "/data/wufanghao/EquityFlow/dataset/images"
REL_DIR = "/data/wufanghao/EquityFlow/dataset/relation_labels"
BBOX_DIR = "/data/wufanghao/EquityFlow/spatial_bias/json_hard"

# 使用的模型名称（支持 gpt-4o, gpt-4-turbo, gpt-4-vision-preview 等）
MODEL_NAME = "gpt-4o"  # 建议使用最新视觉模型
# MODEL_NAME = "gpt-5.6-sol"
# 输出结果路径n
OUT_PATH = "./result/hard_4o.json"
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

# =========================
# 2. 几何工具（与原代码相同）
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
# 3. 文本归一化与匹配（与原代码相同）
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
# 4. 提示构造（与原代码相同）
# =========================
def build_prompt(entity_name):
    return (
        "这是一张股权架构图。\n\n"
        f"请根据图中信息回答：\n"
        f"根据箭头连线的走向，节点「{entity_name}」的下一个节点是什么？\n\n"
        "【重要】只回答节点名称，不要解释，不要思考过程，不要输出任何额外文字。"
        "如果有多个节点，用英文分号（;）分隔，例如：节点A;节点B"
    )

# =========================
# 5. 调用 ChatGPT API 的推理函数（替换原 infer）
# =========================
def infer_gpt4v(image_path, entity_name):
    """
    使用 OpenAI 视觉模型进行单次推理
    """
    # 编码图像为 base64
    with open(image_path, "rb") as img_file:
        img_base64 = base64.b64encode(img_file.read()).decode("utf-8")

    # 构造消息
    question = build_prompt(entity_name)
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{img_base64}",
                        "detail": "auto"  # 可设为 "high" 或 "low" 以控制 token 消耗
                    }
                },
                {
                    "type": "text",
                    "text": question
                }
            ]
        }
    ]

    # 调用 API
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            # max_tokens=64,          # 与原代码 max_new_tokens 对应
            # temperature=0.0,        # 与原代码 do_sample=False 对应（贪婪解码）
        )
        print("response:",response)
        output_text = response.choices[0].message.content.strip()
    except Exception as e:
        print(f"API call failed: {e}")
        # 可选择重试或返回空字符串
        return ""

    # 后处理：只取第一句（与原代码一致）
    for delimiter in ["。", ".", "，", ",", "\n"]:
        if delimiter in output_text:
            output_text = output_text.split(delimiter)[0]
            break

    print("output_text:", output_text)
    return output_text

# =========================
# 6. 主循环（与原代码逻辑一致）
# =========================
stat_samples = []

for fname in os.listdir(REL_DIR):
    if not fname.endswith(".json"):
        continue
    image_id = fname.replace(".json", "")
    rel_path = os.path.join(REL_DIR, fname)
    bbox_path = os.path.join(BBOX_DIR, image_id + "_ocr.json")
    img_path = os.path.join(IMG_DIR, image_id + ".png")
    if not os.path.exists(bbox_path) or not os.path.exists(img_path):
        continue

    # 加载 bbox 数据
    with open(bbox_path, "r", encoding="utf-8") as f:
        bbox_data = json.load(f)
    nodes = defaultdict(list)
    for item in bbox_data.get(image_id, []):
        nodes[item["name"]].append(item["bbox"])
    if len(nodes) < 2:
        continue

    # 加载关系数据
    with open(rel_path, "r", encoding="utf-8") as f:
        rel_data = json.load(f)

    for rel in rel_data.get("relations", []):
        holder = rel["持有人名称"]
        target = rel["被持标的名称"]
        if holder not in nodes or target not in nodes:
            continue

        # 调用 API 推理
        answer_text = infer_gpt4v(img_path, holder)
        pred_nodes = match_node(answer_text, list(nodes.keys()))
        correct = int(pred_nodes is not None and target in pred_nodes)

        # 计算距离
        min_de = min_dx = min_dy = float("inf")
        for hb in nodes[holder]:
            for tb in nodes[target]:
                de, dx, dy = calc_distances(hb, tb)
                if de < min_de:
                    min_de, min_dx, min_dy = de, dx, dy

        with Image.open(img_path) as img:
            width, height = img.size

        stat_samples.append({
            "image_id": image_id,
            "image_size_x": width,
            "image_size_y": height,
            "holder": holder,
            "target": target,
            "correct": correct,
            "d_euclid": min_de,
            "d_x": min_dx,
            "d_y": min_dy
        })
        print(f"[{image_id}] {holder} → {target} | correct={correct} | d={min_de:.1f}, dx={min_dx:.1f}, dy={min_dy:.1f}")

        # 为避免速率限制，可添加短暂休眠（视 API 配额调整）
        time.sleep(0.2)

# =========================
# 7. 保存结果
# =========================
with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(stat_samples, f, ensure_ascii=False, indent=2)
print(f"\nSaved {len(stat_samples)} samples to {OUT_PATH}")