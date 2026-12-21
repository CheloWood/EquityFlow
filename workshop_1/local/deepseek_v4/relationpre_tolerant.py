import os
import json
import base64
import math
import re
import httpx
import unicodedata
from collections import defaultdict
from PIL import Image
from openai import OpenAI
import Levenshtein
from zhconv import convert
# http_client = httpx.Client(proxy=None)
os.environ["HTTP_PROXY"] = ""
os.environ["HTTPS_PROXY"] = ""
os.environ["http_proxy"] = ""
os.environ["https_proxy"] = ""
# nohup python ./relationpre_tolerant.py > ./log/hard_flash.log 2>&1 &
# =========================
# 配置（按需修改）
# =========================
API_KEY = ""  # 替换为你的实际API Key
BASE_URL = "https://api.deepseek.com"
MODEL_NAME = "deepseek-v4-flash-vision-exp"

IMG_DIR = "/data/wufanghao/EquityFlow/dataset/images"
REL_DIR = "/data/wufanghao/EquityFlow/dataset/relation_labels"
BBOX_DIR = "/data/wufanghao/AAAI_2025/benchmark/spatial_bias/json_hard"
OUT_PATH = "./result/hard_flash.json"

# =========================
# 初始化OpenAI客户端
# =========================
# client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    # http_client=http_client,  # 传入自定义客户端
    timeout=60.0,
    max_retries=3
)
# =========================
# 几何工具（与原代码一致）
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
# 文本归一化与匹配（与原代码一致）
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
# 提示构造（与原代码一致）
# =========================
# def build_prompt(entity_name):
#     return (
#         "这是一张股权架构图。\n\n"
#         f"请根据图中信息回答：\n"
#         f"根据箭头连线的走向，节点「{entity_name}」的下一个节点是什么？\n\n"
#         "只回答节点名称，不要解释。"
#         "如果有多个节点名称，请用“;”作为分隔符输出，例如：节点名称;节点名称;节点名称"
#     )
def build_prompt(entity_name):
    return (
        "这是一张股权架构图。\n\n"
        f"请根据图中信息回答：\n"
        f"根据箭头连线的走向，节点「{entity_name}」的下一个节点是什么？\n\n"
        "【重要】只回答节点名称，不要解释，不要思考过程，不要输出任何额外文字。"
        "如果有多个节点，用英文分号（;）分隔，例如：节点A;节点B"
    )
# =========================
# API推理函数（核心改动）
# =========================
def infer(image_path, entity_name):
    """使用DeepSeek API进行多模态推理"""
    question = build_prompt(entity_name)
    
    # 读取并编码图片为Base64
    with open(image_path, "rb") as f:
        b64_image = base64.b64encode(f.read()).decode("utf-8")
    
    # 调用API[reference:4]
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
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
        ],
        max_tokens=512,
        temperature=0,  # 确定性输出，与原代码do_sample=False对应
        extra_body={
        "reasoning_effort": "none"   # 或 "low" 以减少推理
        }
    )
    
    output_text = response.choices[0].message.content.strip()
    print("response:", response)
    # 如果还残留问题，去除
    if question in output_text:
        output_text = output_text.split(question)[-1].strip()
    
    # 取第一句
    for delimiter in ["。", ".", "，", ",", "\n"]:
        if delimiter in output_text:
            output_text = output_text.split(delimiter)[0]
            break
    
    print("output_text:", output_text)
    return output_text

# =========================
# 主循环（与原代码一致）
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

        answer_text = infer(img_path, holder)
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

# =========================
# 保存结果
# =========================
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(stat_samples, f, ensure_ascii=False, indent=2)
print(f"\nSaved {len(stat_samples)} samples to {OUT_PATH}")