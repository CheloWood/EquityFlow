import torch
import json
import os
import sys
import gc
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer
from qwen_vl_utils import process_vision_info
from transformers import Qwen2_5_VLForConditionalGeneration

# ========== 环境配置 ==========
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "5,4,3,2,1,0"

photo_resize = 1000

# ========== 路径配置 ==========
model_path = "/data/wufanghao/LLM_models/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5"

IMG_DIR = "./data/wufanghao/EquityFlow/dataset/images"
REL_DIR = "./data/wufanghao/EquityFlow/dataset/relation_labels"
BBOX_BASE_DIR = "/data/wufanghao/AAAI_2025/benchmark/spatial_bias"  # 父目录，包含 json_easy, json_medium, json_hard

OUTPUT_DIR = "./result"
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_JSON = os.path.join(OUTPUT_DIR, "summary_outputs_with_difficulty.json")

# ========== 1. 构建 image_id -> difficulty 映射 ==========
difficulty_map = {}
difficulty_folders = {
    "easy": os.path.join(BBOX_BASE_DIR, "json_easy"),
    "medium": os.path.join(BBOX_BASE_DIR, "json_medium"),
    "hard": os.path.join(BBOX_BASE_DIR, "json_hard")
}

for diff, folder in difficulty_folders.items():
    if not os.path.exists(folder):
        print(f"警告: 难度文件夹 {folder} 不存在，跳过")
        continue
    for fname in os.listdir(folder):
        if fname.endswith("_ocr.json"):
            image_id = fname.replace("_ocr.json", "")
            if image_id not in difficulty_map:
                difficulty_map[image_id] = diff
            else:
                print(f"警告: 图片 {image_id} 同时出现在 {difficulty_map[image_id]} 和 {diff} 中，保留原有")
print(f"已加载 {len(difficulty_map)} 个图片的难度信息")

# ========== 2. 初始化 VLM ==========
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, trust_remote_code=True)
tokenizer.padding_side = "left"
processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto"
)
model.enable_input_require_grads()
model.eval()

def predict_vlm(messages):
    with torch.no_grad():
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to("cuda")
        generated_ids = model.generate(**inputs, max_new_tokens=256)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
    del inputs, image_inputs, video_inputs, generated_ids, generated_ids_trimmed
    torch.cuda.empty_cache()
    gc.collect()
    return output_text[0]

def build_summary_prompt():
    return (
        "你是一名专业的金融分析师。请仔细观察所提供的股权结构图，并基于以下严格规则生成一份结构化的中文文本摘要：\n\n"
        "1. **层级描述规则**：你必须从最顶层的控股股东开始，逐级向下描述至最底层的子公司。如果同一父节点下存在多个独立分支，请按分支逐一描述。\n"
        "2. **原子关系格式**：对于每一条由箭头指向的直接股权关系，你必须显式输出一个完整的句子。句子必须严格遵循以下格式：\n"
        "   “[母公司实体名称] 持有 [子公司实体名称] [精确百分比]% 的股权”\n"
        "   （如果图中未显示具体百分比，请根据视觉上下文判断为“多数股权”或“全部股权”，但优先输出精确数字）。\n"
        "3. **实体命名规则**：必须使用图中文本框内显示的原始文字标签。不得翻译、改写或缩写实体名称。\n"
        "4. **约束条件**：不要添加任何外部金融知识（如行业背景、市场趋势）。不要包含礼貌性的开头或结尾客套话。只输出最终的摘要段落。\n\n"
        "**输出示例（参考）**：\n"
        "“最终控股股东 A 持有 B 公司 60% 的股份。B 公司持有 C 公司 40% 的股份。同时，A 直接持有 D 公司 10% 的股份。”"
    )

def generate_summary_for_image(image_path):
    prompt_text = build_summary_prompt()
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image_path, "resized_height": photo_resize, "resized_width": photo_resize},
            {"type": "text", "text": prompt_text}
        ]
    }]
    try:
        response = predict_vlm(messages)
        return response.strip()
    except Exception as e:
        print(f"推理错误: {e}")
        return ""

# ========== 3. 主循环（只处理有难度标注的图片） ==========
summary_results = {}  # 格式: {image_id: {"summary": "...", "difficulty": "easy/medium/hard"}}

for fname in os.listdir(REL_DIR):
    if not fname.endswith(".json"):
        continue

    image_id = fname.replace(".json", "")
    
    if image_id not in difficulty_map:
        print(f"跳过 {image_id}，未找到难度标注")
        continue

    img_path = os.path.join(IMG_DIR, image_id + ".png")
    if not os.path.exists(img_path):
        print(f"跳过 {image_id}，图片不存在")
        continue

    difficulty = difficulty_map[image_id]
    print(f"正在处理: {image_id} (难度: {difficulty})")
    summary_text = generate_summary_for_image(img_path)
    
    summary_results[image_id] = {
        "summary": summary_text,
        "difficulty": difficulty
    }
    
    print(f"生成摘要: {summary_text[:50]}...")

# ========== 4. 保存结果（统一文件 + 分难度独立文件） ==========
# 4.1 统一保存
with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(summary_results, f, ensure_ascii=False, indent=2)
print(f"\n统一结果已保存至: {OUTPUT_JSON}")

# 4.2 按难度分别保存独立文件
for diff in ["easy", "medium", "hard"]:
    diff_results = {k: v["summary"] for k, v in summary_results.items() if v["difficulty"] == diff}
    if diff_results:
        diff_path = os.path.join(OUTPUT_DIR, f"summary_outputs_{diff}.json")
        with open(diff_path, "w", encoding="utf-8") as f:
            json.dump(diff_results, f, ensure_ascii=False, indent=2)
        print(f"难度 {diff} 的摘要已保存至 {diff_path} (共 {len(diff_results)} 张图片)")
    else:
        print(f"警告: 没有图片属于难度 {diff}")

print("\n全部完成！")