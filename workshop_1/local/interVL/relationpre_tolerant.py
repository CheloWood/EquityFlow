import torch
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, GenerationConfig,
    AutoImageProcessor, CLIPImageProcessor
)
from collections import Counter, defaultdict
import Levenshtein
import os, math, sys, gc
from PIL import Image
import json, re, unicodedata
from zhconv import convert

# =========================
# 环境变量
# =========================
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "5,4,3,2,1,0"
# nohup python ./relationpre_tolerant.py > ./log/hard_38b.log 2>&1 &
# =========================
# 路径配置
# =========================
# model_path = "/data/wufanghao/LLM_models/models--OpenGVLab--InternVL3_5-4B-Instruct/snapshots/a3fd3158be4027880d91ccee80ea8089559e0896"
model_path = "/data/wufanghao/LLM_models/models/OpenGVLab--InternVL3_5-38B-Instruct/snapshots/master"
IMG_DIR = "/data/wufanghao/EquityFlow/dataset/images"
REL_DIR = "/data/wufanghao/EquityFlow/dataset/relation_labels"
BBOX_DIR = "/data/wufanghao/EquityFlow/spatial_bias/json_hard"

# =========================
# 几何工具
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
# 模型与处理器加载
# =========================
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto",
    attn_implementation="eager",
    trust_remote_code=True
)
model.eval()
print(model.config)

# 加载图像处理器
try:
    image_processor = AutoImageProcessor.from_pretrained(model_path, trust_remote_code=True)
    print("Loaded image processor from AutoImageProcessor")
except Exception as e:
    print(f"AutoImageProcessor failed: {e}, using CLIPImageProcessor manually.")
    vision_config = model.config.vision_config
    image_size = vision_config.image_size
    image_processor = CLIPImageProcessor(
        size={"height": image_size, "width": image_size},
        do_center_crop=False,
        do_resize=True,
        do_normalize=True,
        image_mean=[0.48145466, 0.4578275, 0.40821073],
        image_std=[0.26862954, 0.26130258, 0.27577711],
        resample=3,
    )

# =========================
# 文本归一化与匹配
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
# 提示构造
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
# 推理函数
# =========================
def infer(image_path, entity_name):
    # 1. 加载图像
    image = Image.open(image_path).convert("RGB")
    question = build_prompt(entity_name)

    # 2. 预处理图像 → 张量，并确保数据类型与模型一致
    inputs = image_processor(images=image, return_tensors="pt")
    pixel_values = inputs.pixel_values.to(device=model.device, dtype=model.dtype)

    # 3. 生成配置（已移除 'use_cache'）
    gen_config = {
        "max_new_tokens": 64,
        "do_sample": False
    }

    # 4. 调用模型对话接口
    response = model.chat(
        tokenizer=tokenizer,
        pixel_values=pixel_values,
        question=question,
        generation_config=gen_config
    )

    # 5. 处理返回值（可能是字符串或元组）
    if isinstance(response, tuple):
        output_text = response[0].strip()
    else:
        output_text = response.strip()

    # 6. 后处理：只取第一句
    for delimiter in ["。", ".", "，", ",", "\n"]:
        if delimiter in output_text:
            output_text = output_text.split(delimiter)[0]
            break

    print("output_text:", output_text)
    return output_text

# =========================
# 主循环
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

# =========================
# 保存结果（路径已改为 interVL）
# =========================
out_path = "./result/hard_38b.json"
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(stat_samples, f, ensure_ascii=False, indent=2)
print(f"\nSaved {len(stat_samples)} samples to {out_path}")