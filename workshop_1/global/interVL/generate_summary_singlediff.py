import torch
import json
import os
import sys
import gc
from PIL import Image
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    AutoImageProcessor, CLIPImageProcessor
)
# nohup python ./generate_summary_singlediff.py hard > ./log/generate_hard_38b.log 2>&1 &
# ========== 环境配置 ==========
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "5,4,3,2,1,0"

# ========== 路径配置 ==========
MODEL_PATH = "/data/wufanghao/LLM_models/models/OpenGVLab--InternVL3_5-38B-Instruct/snapshots/master"
IMG_DIR = "/data/wufanghao/EquityFlow/dataset/images"
BBOX_BASE_DIR = "/data/wufanghao/EquityFlow/spatial_bias"  # 包含 json_easy, json_medium, json_hard
OUTPUT_DIR = "./result"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========== 1. 解析命令行参数 ==========
if len(sys.argv) != 2:
    print("用法: python generate_summary_internvl.py [easy/medium/hard]")
    sys.exit(1)

target_difficulty = sys.argv[1].lower()
if target_difficulty not in ["easy", "medium", "hard"]:
    print("错误: 难度参数必须是 easy, medium 或 hard")
    sys.exit(1)

print(f"目标难度: {target_difficulty}")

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

# ========== 3. 初始化 InternVL 模型 ==========
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    device_map="auto",
    attn_implementation="eager",
    trust_remote_code=True
)
model.eval()
print(model.config)

# 加载图像处理器
try:
    image_processor = AutoImageProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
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

# ========== 4. 摘要生成相关函数 ==========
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
    """使用 InternVL 生成单张图片的摘要"""
    try:
        # 加载图像
        image = Image.open(image_path).convert("RGB")
        # 预处理图像
        inputs = image_processor(images=image, return_tensors="pt")
        pixel_values = inputs.pixel_values.to(device=model.device, dtype=model.dtype)
        
        question = build_summary_prompt()
        
        # 生成配置（摘要较长，加大 max_new_tokens）
        gen_config = {
            "max_new_tokens": 4096,
            "do_sample": False
        }
        
        # 调用 InternVL 的 chat 接口
        response = model.chat(
            tokenizer=tokenizer,
            pixel_values=pixel_values,
            question=question,
            generation_config=gen_config
        )
        
        # 处理返回值（可能是字符串或元组）
        if isinstance(response, tuple):
            output_text = response[0].strip()
        else:
            output_text = response.strip()
        
        return output_text
    except Exception as e:
        print(f"推理错误: {e}")
        return ""

# ========== 5. 主循环：遍历目标难度的图片 ==========
summary_results = {}

for image_id in image_ids:
    img_path = os.path.join(IMG_DIR, image_id + ".png")
    if not os.path.exists(img_path):
        print(f"跳过 {image_id}，图片不存在")
        continue

    print(f"正在处理: {image_id} (难度: {target_difficulty})")
    summary_text = generate_summary_for_image(img_path)
    summary_results[image_id] = summary_text
    print(f"生成摘要: {summary_text[:50]}...")

    # 主动清理显存
    torch.cuda.empty_cache()
    gc.collect()

# ========== 6. 保存结果 ==========
output_filename = f"summary_outputs_{target_difficulty}.json"
output_path = os.path.join(OUTPUT_DIR, output_filename)
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(summary_results, f, ensure_ascii=False, indent=2)

print(f"\n难度 {target_difficulty} 的摘要已保存至: {output_path} (共 {len(summary_results)} 张图片)")
print("全部完成！")