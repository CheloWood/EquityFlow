import torch
from datasets import load_dataset
from transformers import (
    TrainingArguments, Trainer, AutoProcessor, AutoTokenizer,
    DataCollatorForSeq2Seq, BitsAndBytesConfig
)
from collections import Counter,defaultdict
from peft import get_peft_model, LoraConfig, TaskType, PeftModel
from qwen_vl_utils import process_vision_info
from transformers import Qwen2_5_VLForConditionalGeneration
import Levenshtein
from torch.utils.data import random_split
import os,math,sys
import gc
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
photo_resize=1000
os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,1"
# =========================
# 路径配置
# =========================
# model_path = "/data/wufanghao/LLM_models/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3"
model_path = "/data/wufanghao/LLM_models/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5"

IMG_DIR = "/data/wufanghao/AAAI_2025/benchmark/dataset_3/images"
REL_DIR = "/data/wufanghao/AAAI_2025/benchmark/dataset_3/relation_labels"
BBOX_DIR = "/data/wufanghao/AAAI_2025/benchmark/spatial_bias/json_hard"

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
# 模型初始化
# =========================
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, trust_remote_code=True)
tokenizer.padding_side = "left"
processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto"
)
# model = model.to("cuda:5") 
model.enable_input_require_grads()
model.eval()

def predict(messages, model):
    with torch.no_grad():
        # 准备推理
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to("cuda")

        # 生成输出
        generated_ids = model.generate(**inputs, max_new_tokens=128)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
    del inputs, image_inputs, video_inputs, generated_ids, generated_ids_trimmed
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    gc.collect()
    return output_text[0]
# =========================
# 测试模式
# =========================
# 配置测试参数
val_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    inference_mode=True,  # 测试模式
    r=64,  # Lora 秩
    lora_alpha=16,  # Lora alaph，具体作用参见 Lora 原理
    lora_dropout=0.05,  # Dropout 比例
    bias="none",
)

# 获取测试模型
# val_peft_model = PeftModel.from_pretrained(model, model_id=lora_model_path,torch_dtype=torch.float16, config=val_config)
val_peft_model = model
# =========================
# 文本归一化
# =========================
import json
correct = 0
total = 0

import re
import unicodedata
from zhconv import convert

def normalize(text, convert_to_simplified=True):
    """
    标准化文本：去空白、标点、大小写、简繁体、全角半角等
    """
    if not isinstance(text, str):
        return ""

    # 全角转半角
    def fullwidth_to_halfwidth(u_str):
        return unicodedata.normalize('NFKC', u_str)

    # 中文繁体转简体
    if convert_to_simplified:
        text = convert(text, 'zh-cn')

    # 全角转半角
    text = fullwidth_to_halfwidth(text)

    # 转小写
    text = text.lower()

    # 去除所有标点（中英文）
    text = re.sub(r"[^\w\u4e00-\u9fff]", "", text)

    # 去除所有空白字符
    text = re.sub(r"\s+", "", text)

    return text.replace(" ", "")

# =========================
# 模型回答 → 节点名匹配
# answer：LLM回答的结果，只取名字
# node_names:一张图的所有节点
# 返回匹配结果最好的回答
# =========================
def match_node(answer, node_names):
    # print(node_names)
    node_list = answer.split(";")
    match=[]
    for answer1 in node_list:
        answer_n=normalize(answer1)
        best_name_n = None
        best_score = 0.0

        for name in node_names:
            name_n = normalize(name)
            score = Levenshtein.ratio(answer_n, name_n)
            if score > best_score:
                best_score = score
                best_name_n = name
        # print(best_score)
        if best_score>=0.7:
            match.append(best_name_n)
    if match!=[]:
        return match
    return None
    
# =========================
# 主流程
# =========================
results = Counter()
all_samples = []
conflict_sample_num=0
def build_prompt(entity_name):
    return (
        "这是一张股权架构图。\n\n"
        f"请根据图中信息回答：\n"
        f"节点「{entity_name}」的下一个节点是什么？\n\n"
        "只回答节点名称，不要解释。"
        "如果有多个节点名称，请用“;”作为分隔符输出，例如：节点名称;节点名称;节点名称"
    )
def infer(image_path, entity_name):
    prompt = build_prompt(entity_name)
    messages = [{
            "role": "user", 
            "content": [
                {
                "type": "image", 
                "image": image_path,
                "resized_height": photo_resize,
                "resized_width": photo_resize
                },
                {
                "type": "text",
                "text": prompt
                }
            ]}]
    resp=predict(messages, model)
    return resp.strip()

for fname in os.listdir(REL_DIR):#对每一条图片遍历
    if not fname.endswith(".json"):
        continue

    image_id = fname.replace(".json", "")
    rel_path = os.path.join(REL_DIR, fname)
    bbox_path = os.path.join(BBOX_DIR, image_id + "_ocr.json")
    img_path = os.path.join(IMG_DIR, image_id + ".png")

    if not os.path.exists(bbox_path) or not os.path.exists(img_path):#只对我们bbox标注里有的图片进行后续流程
        print("not fname")
        continue

    # ---- load bbox ----
    with open(bbox_path, "r", encoding="utf-8") as f:
        bbox_data = json.load(f)
    
    nodes = defaultdict(list)# {'tag': ['A', 'B']}
    for item in bbox_data.get(image_id, []):
        nodes[item["name"]].append(item["bbox"])

    if len(nodes) < 2:
        continue

    # ---- load relations ----
    with open(rel_path, "r", encoding="utf-8") as f:
        rel_data = json.load(f)

    for rel in rel_data.get("relations", []):#对每一个图的每一个关系遍历
        holder = rel["持有人名称"]
        target = rel["被持标的名称"]

        if holder not in nodes or target not in nodes:
            continue
        # -------- 模型推理 --------
        answer_text = infer(img_path, holder)
        print(holder,"的下一个是:",answer_text)
        pred_nodes = match_node(answer_text, list(nodes.keys()))

        nearests=[]
        for node in nodes[holder]:
            # 距离排序
            dists = []
            for name, cs in nodes.items():
                if name == holder:
                    continue
                distan=sys.float_info.max
                for c in cs:#其他的实体也可能出现多次，这里我取里目前的holder最近的一个
                    distan2=dist(node, c)
                    if distan2 < distan:
                        distan = distan2
                dists.append((name,distan))
            dists.sort(key=lambda x: x[1])
            nearest = dists[0][0]
            nearests.append(nearest)
        label=""
        if target not in nearests:
            conflict_sample_num +=1 

            if pred_nodes is None:
                label="conflict_other_error"
            elif target in pred_nodes:
                label="conflict_structure_correct"
            else:
                if set(pred_nodes) & set(nearests):
                    label="distance_biased"
                else:
                    label="conflict_other_error"
        else:
            if pred_nodes is None:
                label="no_conflict_other_error"
            elif target in pred_nodes:
                label="no_conflict_structure_correct"
            else:
                label="no_conflict_other_error"


        print("label:",label)
        results[label] += 1

        all_samples.append({
            "image_id": image_id,
            "query_node": holder,
            "gt_next": target,
            "nearest": nearests,
            "model_answer":answer_text,
            "pred_nodes":pred_nodes,
            "label": label
        })
# =========================
# 统计输出
# =========================
total = sum(results.values())

print("\n===== Spatial Bias Evaluation =====")
print("Total samples num:", total)

print("correct rate:",(results["conflict_structure_correct"]+results["no_conflict_structure_correct"])/ total)

for k, v in results.items():
    print(f"{k}: {v} ({v / total:.2%})")

print("Conflict samples num:", conflict_sample_num)

if total > 0:
    sber = results["distance_biased"] / conflict_sample_num
    print(f"\nSBER (Spatial Bias Error Rate): {sber:.4f}")

# 可选：保存详细结果
with open("/data/wufanghao/AAAI_2025/benchmark/spatial_bias/spatial_bias_results_hard.json", "w", encoding="utf-8") as f:
    json.dump(all_samples, f, ensure_ascii=False, indent=2)


# nohup python /data/wufanghao/AAAI_2025/benchmark/spatial_bias/spatial_bias_statistic.py > /data/wufanghao/AAAI_2025/benchmark/spatial_bias/spatial_bias_hard_s1000.log 2>&1 &

# with open(jsonl_path, "r", encoding="utf-8") as test_dataset:
#     for line in test_dataset:
#         # 测试数量
#         if(total>=1000):
#             break
        
#         item = json.loads(line)
        
#         input_image_prompt = item["conversations"][0]["value"]
#         # 去掉前后的<|vision_start|>和<|vision_end|>
#         # 提取图片路径
#         image_path = input_image_prompt.split("<|vision_start|>")[1].split("<|vision_end|>")[0].strip()

#         # 提取文字描述
#         description = input_image_prompt.split("<|vision_end|>")[1].strip()

#         # 提取groundtruth
#         groundtruth = item["conversations"][-1]["value"]
        
#         messages = [{
#             "role": "user", 
#             "content": [
#                 {
#                 "type": "image", 
#                 "image": image_path,
#                 "resized_height": photo_resize,
#                 "resized_width": photo_resize
#                 },
#                 {
#                 "type": "text",
#                 "text": description
#                 }
#             ]}]
        
#         response = predict(messages, val_peft_model)

#         messages.append({"role": "assistant", "content": f"{response}"})
        
#         Match=False
#         groundtruth_names = re.findall(r'@(.*?)(?=@|$)', groundtruth)
#         for name in groundtruth_names:
#             if normalize(response) == normalize(name) or (normalize(name) in normalize(response)):
#                 Match=True 
#                 break
#         if Match==True:
#             correct += 1
#         total += 1
#         print("Res:",messages[-1],"  GT:",groundtruth,"  Match:",Match)

#     print("Rate:",correct/total)

  