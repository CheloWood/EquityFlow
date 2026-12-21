import torch
from transformers import AutoModelForCausalLM
from deepseek_vl.models import VLChatProcessor
from deepseek_vl.utils.io import load_pil_images
from collections import defaultdict
import Levenshtein
import os, math, sys, gc
from PIL import Image
import json, re, unicodedata
from zhconv import convert

# =========================
# 环境变量（按需修改）
# =========================
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "5,4,3,2,1"
# nohup python ./relationpre_tolerant.py > ./log/easy_vl.log 2>&1 &
# =========================
# 路径配置（务必修改为你的实际路径）
# =========================
model_path = "/data/wufanghao/LLM_models/models/deepseek-ai--deepseek-vl-7b-chat/snapshots/master"  
# model_path = "/data/wufanghao/LLM_models/models/deepseek-ai--deepseek-vl2/snapshots/master"
IMG_DIR = "/data/wufanghao/EquityFlow/dataset/images"
REL_DIR = "/data/wufanghao/EquityFlow/dataset/relation_labels"
BBOX_DIR = "/data/wufanghao/AAAI_2025/benchmark/spatial_bias/json_easy"
OUT_PATH = "./result/easy_vl2.json"

# =========================
# 几何工具（不变）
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
# 文本归一化与匹配（不变）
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
# 提示构造（按官方demo添加占位符）
# =========================
def build_prompt(entity_name):
    return (
        "<image_placeholder>这是一张股权架构图。\n\n"
        f"请根据图中信息回答：\n"
        f"根据箭头连线的走向，节点「{entity_name}」的下一个节点是什么？\n\n"
        "只回答节点名称，不要解释。"
        "如果有多个节点名称，请用“;”作为分隔符输出，例如：节点名称;节点名称;节点名称"
    )

# =========================
# 加载模型与处理器（完全按照官方demo）
# =========================
print("Loading VLChatProcessor...")
vl_chat_processor = VLChatProcessor.from_pretrained(model_path)
tokenizer = vl_chat_processor.tokenizer

print("Loading model with AutoModelForCausalLM...")
vl_gpt = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True)
vl_gpt = vl_gpt.to(torch.bfloat16).cuda().eval()

# =========================
# 推理函数（官方demo流程）
# =========================
def infer(image_path, entity_name):
    question = build_prompt(entity_name)

    # 构建对话（包含图像路径）
    conversation = [
        {
            "role": "User",
            "content": question,
            "images": [image_path]
        },
        {"role": "Assistant", "content": ""}
    ]

    # 加载图像
    pil_images = load_pil_images(conversation)

    # 处理器生成准备输入
    prepare_inputs = vl_chat_processor(
        conversations=conversation,
        images=pil_images,
        force_batchify=True
    ).to(vl_gpt.device)

    # 获取输入嵌入
    inputs_embeds = vl_gpt.prepare_inputs_embeds(**prepare_inputs)

    # 生成
    with torch.no_grad():
        outputs = vl_gpt.language_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=prepare_inputs.attention_mask,
            pad_token_id=tokenizer.eos_token_id,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            max_new_tokens=64,
            do_sample=False,
            use_cache=True
        )

    # 解码
    answer = tokenizer.decode(outputs[0].cpu().tolist(), skip_special_tokens=True)

    # 提取助手回复（去除可能包含的用户消息）
    if "Assistant:" in answer:
        output_text = answer.split("Assistant:")[-1].strip()
    else:
        output_text = answer.strip()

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
# 主循环（与原来完全一致）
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