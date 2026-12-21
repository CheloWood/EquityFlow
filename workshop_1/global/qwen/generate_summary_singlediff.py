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
os.environ["CUDA_VISIBLE_DEVICES"] = "0,2,3,4,5"
# nohup python ./generate_summary_singlediff.py hard > ./log/generate_hard_32b.log 2>&1 &
photo_resize = 1000
max_memory = {0: "23GiB", 1: "23GiB", 2: "23GiB", 3: "23GiB", 4: "10GiB",5: "10GiB"}
# ========== 路径配置 ==========
model_path = "/data/wufanghao/LLM_models/models--Qwen--Qwen2.5-VL-32B-Instruct/snapshots/7cfb30d71a1f4f49a57592323337a4a4727301da"
# model_path = "/data/wufanghao/LLM_models/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5"
IMG_DIR = "/data/wufanghao/EquityFlow/dataset/images"
BBOX_BASE_DIR = "/data/wufanghao/EquityFlow/spatial_bias"  

OUTPUT_DIR = "./result"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========== 1. 解析命令行参数 ==========
if len(sys.argv) != 2:
    print("用法: python generate_summaries_single_difficulty.py [easy/medium/hard]")
    sys.exit(1)

target_difficulty = sys.argv[1].lower()
if target_difficulty not in ["easy", "medium", "hard"]:
    print("错误: 难度参数必须是 easy, medium 或 hard")
    sys.exit(1)

print(f"目标难度: {target_difficulty}")

# 根据难度确定BBOX文件夹
diff_to_folder = {
    "easy": "json_easy",
    "medium": "json_medium",
    "hard": "json_hard"
}
bbox_folder = os.path.join(BBOX_BASE_DIR, diff_to_folder[target_difficulty])

if not os.path.exists(bbox_folder):
    print(f"错误: BBOX文件夹不存在: {bbox_folder}")
    sys.exit(1)

# ========== 2. 从BBOX文件夹中提取图片ID列表 ==========
image_ids = []
for fname in os.listdir(bbox_folder):
    if fname.endswith("_ocr.json"):
        image_id = fname.replace("_ocr.json", "")
        image_ids.append(image_id)

print(f"目标难度 {target_difficulty} 包含 {len(image_ids)} 张图片")

if len(image_ids) == 0:
    print("没有找到图片，程序退出。")
    sys.exit(0)

# ========== 3. 初始化 VLM ==========
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, trust_remote_code=True)
tokenizer.padding_side = "left"
processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    # device_map="auto",
    device_map="balanced_low_0",
    # max_memory=max_memory,
    # attn_implementation="sdpa",
    low_cpu_mem_usage=True
)
# model.enable_input_require_grads()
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
        inputs = inputs.to(model.device)
        generated_ids = model.generate(**inputs, max_new_tokens=1024)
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

# ========== 4. 主循环：遍历目标难度的图片 ==========
summary_results = {}  # {image_id: summary_text}

for image_id in image_ids:
    img_path = os.path.join(IMG_DIR, image_id + ".png")
    if not os.path.exists(img_path):
        print(f"跳过 {image_id}，图片不存在")
        continue

    print(f"正在处理: {image_id} (难度: {target_difficulty})")
    summary_text = generate_summary_for_image(img_path)
    summary_results[image_id] = summary_text
    print(f"生成摘要: {summary_text[:50]}...")

# ========== 5. 保存结果 ==========
output_filename = f"summary_outputs_{target_difficulty}.json"
output_path = os.path.join(OUTPUT_DIR, output_filename)
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(summary_results, f, ensure_ascii=False, indent=2)

print(f"\n难度 {target_difficulty} 的摘要已保存至: {output_path} (共 {len(summary_results)} 张图片)")
print("全部完成！")