import torch
from transformers import AutoModelForCausalLM
from deepseek_vl2.models import DeepseekVLV2Processor
from deepseek_vl2.utils.io import load_pil_images
from collections import defaultdict
import Levenshtein
import os, math, sys, gc
from PIL import Image
import json, re, unicodedata
from zhconv import convert
# nohup python ./relationpre_tolerant_vl2.py > ./log/hard_vl2_tiny.log 2>&1 &
# =========================
# 环境变量（注释掉可能引起冲突的选项）
# =========================
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"   # 注释掉
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "5,4,3,2,1"

# =========================
# 路径配置
# =========================
model_path = "/data/wufanghao/LLM_models/models/deepseek-ai--deepseek-vl2-tiny/snapshots/master"
IMG_DIR = "/data/wufanghao/EquityFlow/dataset/images"
REL_DIR = "/data/wufanghao/EquityFlow/dataset/relation_labels"
BBOX_DIR = "/data/wufanghao/AAAI_2025/benchmark/spatial_bias/json_hard"
OUT_PATH = "./result/hard_vl2.json"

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
# 提示构造（使用 <image> 占位符，与官方一致）
# =========================
def build_prompt(entity_name):
    # 注意：官方使用 <image> 作为占位符，而不是 <image_placeholder>
    return (
        "<image>\n这是一张股权架构图。\n\n"
        f"请根据图中信息回答：\n"
        f"根据箭头连线的走向，节点「{entity_name}」的下一个节点是什么？\n\n"
        "只回答节点名称，不要解释。"
        "如果有多个节点名称，请用“;”作为分隔符输出，例如：节点名称;节点名称;节点名称"
    )

# =========================
# 加载模型与处理器（完全照官方demo）
# =========================
print("Loading processor...")
vl_chat_processor = DeepseekVLV2Processor.from_pretrained(model_path)
tokenizer = vl_chat_processor.tokenizer

print("Loading model...")
vl_gpt = AutoModelForCausalLM.from_pretrained(model_path, device_map="sequential",trust_remote_code=True)
vl_gpt = vl_gpt.to(torch.bfloat16).cuda().eval()

# =========================
# 推理函数（参考官方demo，但适配单图）
# =========================
def infer(image_path, entity_name):
    question = build_prompt(entity_name)
    
    # 构建对话，单张图像
    conversation = [
        {
            "role": "<|User|>",          # 注意角色名是 "<|User|>" 和 "<|Assistant|>"
            "content": question,
            "images": [image_path]       # 路径字符串
        },
        {"role": "<|Assistant|>", "content": ""}
    ]
    
    # 加载图像
    pil_images = load_pil_images(conversation)
    
    # 处理器准备输入（不加 system_prompt）
    prepare_inputs = vl_chat_processor(
        conversations=conversation,
        images=pil_images,
        force_batchify=True,
        system_prompt=""    # 明确设为空
    ).to(vl_gpt.device)
    
    with torch.no_grad():
        # 获取输入嵌入
        inputs_embeds = vl_gpt.prepare_inputs_embeds(**prepare_inputs)
        
        # 对于tiny版本可能不需要 incremental_prefilling，但保留也无害
        # 若显存充足，可跳过 incremental_prefilling，直接生成
        # 这里为了与官方一致，我们也调用 incremental_prefilling（但 chunck_size 可调）
        inputs_embeds, past_key_values = vl_gpt.incremental_prefilling(
            input_ids=prepare_inputs.input_ids,
            images=prepare_inputs.images,
            images_seq_mask=prepare_inputs.images_seq_mask,
            images_spatial_crop=prepare_inputs.images_spatial_crop,
            attention_mask=prepare_inputs.attention_mask,
            chunk_size=512   # 可根据显存调整
        )
        
        # 生成
        outputs = vl_gpt.generate(
            inputs_embeds=inputs_embeds,
            input_ids=prepare_inputs.input_ids,
            images=prepare_inputs.images,
            images_seq_mask=prepare_inputs.images_seq_mask,
            images_spatial_crop=prepare_inputs.images_spatial_crop,
            attention_mask=prepare_inputs.attention_mask,
            past_key_values=past_key_values,
            pad_token_id=tokenizer.eos_token_id,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            max_new_tokens=64,
            do_sample=False,
            use_cache=True,
        )
    
    # 解码：只取新生成的 token
    answer = tokenizer.decode(outputs[0][len(prepare_inputs.input_ids[0]):].cpu().tolist(), skip_special_tokens=False)
    
    # 清理：去除特殊标记和多余的空白
    # 有时会包含 <|Assistant|> 等，我们取最后有效部分
    if "<|Assistant|>" in answer:
        answer = answer.split("<|Assistant|>")[-1].strip()
    # 如果还有用户问题残留，去除
    if question in answer:
        answer = answer.split(question)[-1].strip()
    
    # 取第一句
    for delimiter in ["。", ".", "，", ",", "\n"]:
        if delimiter in answer:
            answer = answer.split(delimiter)[0]
            break
    
    print("output_text:", answer)
    return answer

# =========================
# 主循环（与原业务逻辑相同）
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