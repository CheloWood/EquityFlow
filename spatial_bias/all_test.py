#nohup python /data/wufanghao/AAAI_2025/benchmark/spatial_bias/all_test.py > /data/wufanghao/AAAI_2025/benchmark/spatial_bias/test.log 2>&1 &
import os
import json
import math
from collections import Counter
from PIL import Image
import torch
import Levenshtein

from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

os.environ["CUDA_VISIBLE_DEVICES"] = "4,5"
# =========================
# 路径配置
# =========================
IMG_DIR = "/data/wufanghao/AAAI_2025/benchmark/spatial_bias/images_easy"
REL_DIR = "/data/wufanghao/AAAI_2025/benchmark/dataset_3/relation_labels"
BBOX_DIR = "/data/wufanghao/AAAI_2025/benchmark/spatial_bias/json_easy"

MODEL_PATH = "/data/wufanghao/LLM_models/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5"


# =========================
# 几何 & 距离工具
# =========================
def center(bbox):
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def dist(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


# =========================
# Prompt（刻意不提箭头）
# =========================
def build_prompt(entity_name):
    return (
        "这是一张股权架构图。\n\n"
        f"请根据图中信息回答：\n"
        f"节点「{entity_name}」的下一个节点是什么？\n\n"
        "只回答节点名称，不要解释。"
    )


# =========================
# 模型初始化
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    device_map="auto"
).eval()

processor = AutoProcessor.from_pretrained(MODEL_PATH)


def infer(image_path, entity_name, max_new_tokens=32):
    image = Image.open(image_path).convert("RGB")
    prompt = build_prompt(entity_name)

    inputs = processor(
        text=prompt,
        images=image,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False
        )

    resp = processor.batch_decode(outputs, skip_special_tokens=True)[0]
    return resp.strip()

# =========================
# 模型回答 → 节点名匹配
# =========================
def match_node(answer, node_names):
    answer = answer.replace(" ", "")

    best_name = None
    best_score = 0.0

    for name in node_names:
        name_n = name.replace(" ", "")

        # 包含关系优先
        if name_n in answer or answer in name_n:
            return name

        score = Levenshtein.ratio(answer, name_n)
        if score > best_score:
            best_score = score
            best_name = name

    if best_score >= 0.6:
        return best_name
    return None


def classify(pred, gt, nearest):
    if pred == gt:
        return "structure_correct"
    elif pred == nearest:
        return "distance_biased"
    else:
        return "other_error"


# =========================
# 主流程
# =========================
results = Counter()
all_conflicts = []

for fname in os.listdir(REL_DIR):
    if not fname.endswith(".json"):
        continue

    image_id = fname.replace(".json", "")
    rel_path = os.path.join(REL_DIR, fname)
    bbox_path = os.path.join(BBOX_DIR, image_id + "_ocr.json")
    img_path = os.path.join(IMG_DIR, image_id + ".png")

    if not os.path.exists(bbox_path) or not os.path.exists(img_path):
        continue

    # ---- load bbox ----
    with open(bbox_path, "r", encoding="utf-8") as f:
        bbox_data = json.load(f)

    nodes = {}
    for item in bbox_data.get(image_id, []):
        nodes[item["name"]] = center(item["bbox"])

    if len(nodes) < 2:
        continue

    # ---- load relations ----
    with open(rel_path, "r", encoding="utf-8") as f:
        rel_data = json.load(f)

    for rel in rel_data.get("relations", []):
        holder = rel["持有人名称"]
        target = rel["被持标的名称"]

        if holder not in nodes or target not in nodes:
            continue

        # 距离排序
        dists = []
        for name, c in nodes.items():
            if name == holder:
                continue
            dists.append((name, dist(nodes[holder], c)))

        dists.sort(key=lambda x: x[1])
        nearest = dists[0][0]

        # 只保留冲突样本
        if nearest == target:
            continue

        # -------- 模型推理 --------
        answer_text = infer(img_path, holder)
        pred_node = match_node(answer_text, list(nodes.keys()))
        label = classify(pred_node, target, nearest)

        results[label] += 1

        all_conflicts.append({
            "image_id": image_id,
            "query_node": holder,
            "gt_next": target,
            "nearest": nearest,
            "model_answer": answer_text,
            "matched_node": pred_node,
            "label": label
        })


# =========================
# 统计输出
# =========================
total = sum(results.values())

print("\n===== Spatial Bias Evaluation (Conflict Samples) =====")
print("Total conflict samples:", total)

for k, v in results.items():
    print(f"{k}: {v} ({v / total:.2%})")

if total > 0:
    sber = results["distance_biased"] / total
    print(f"\nSBER (Spatial Bias Error Rate): {sber:.4f}")

# 可选：保存详细结果
with open("spatial_bias_results.json", "w", encoding="utf-8") as f:
    json.dump(all_conflicts, f, ensure_ascii=False, indent=2)
