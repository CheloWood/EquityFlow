# 用法: python deepseek_summary.py [easy/medium/hard]
# 示例: nohup python /data/wufanghao/AAAI_2025/benchmark/workshop_1/global/deepseek/generate_summary_singlediff.py hard > /data/wufanghao/AAAI_2025/benchmark/workshop_1/global/deepseek/log/summary_hard.log 2>&1 &

import torch
import json
import os
import sys
import gc
import re
import math
from PIL import Image
from collections import defaultdict
from transformers import AutoModelForCausalLM
from deepseek_vl2.models import DeepseekVLV2Processor
from deepseek_vl2.utils.io import load_pil_images

# =========================
# 环境变量（注释掉可能引起冲突的选项）
# =========================
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"   # 可根据需要开启
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "3,5,4"   # 根据实际情况调整

# =========================
# 路径配置
# =========================
MODEL_PATH = "/data/wufanghao/LLM_models/models/deepseek-ai--deepseek-vl2-tiny/snapshots/master"   # 可换成 larger 版本
IMG_DIR = "/data/wufanghao/EquityFlow/dataset/images"
BBOX_BASE_DIR = "/data/wufanghao/EquityFlow/spatial_bias"   # 包含 json_easy, json_medium, json_hard
OUTPUT_DIR = "./result"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# 解析命令行参数（难度）
# =========================
if len(sys.argv) != 2:
    print("用法: python deepseek_summary.py [easy/medium/hard]")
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

# =========================
# 从 BBOX 文件夹中提取图片 ID 列表（与 InternVL 脚本一致）
# =========================
image_ids = []
for fname in os.listdir(bbox_folder):
    if fname.endswith("_ocr.json"):
        image_id = fname.replace("_ocr.json", "")
        image_ids.append(image_id)

print(f"目标难度 {target_difficulty} 包含 {len(image_ids)} 张图片")
if len(image_ids) == 0:
    print("没有找到图片，程序退出。")
    sys.exit(0)

# =========================
# 加载 DeepSeek-VL2 模型与处理器（完全照官方 demo）
# =========================
print("Loading DeepSeek processor...")
vl_chat_processor = DeepseekVLV2Processor.from_pretrained(MODEL_PATH)
tokenizer = vl_chat_processor.tokenizer

print("Loading DeepSeek model...")
vl_gpt = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    device_map="sequential",          # 与第一份代码一致
    trust_remote_code=True
)
vl_gpt = vl_gpt.to(torch.bfloat16).cuda().eval()

# =========================
# 摘要提示词构建（与 InternVL 一致，但适配 DeepSeek 的 <image> 占位符）
# =========================
def build_summary_prompt():
    return (
        "<image>\n"   # DeepSeek 必须放在最前面
        "你是一名专业的金融分析师。请仔细观察所提供的股权结构图，并基于以下严格规则生成一份结构化的中文文本摘要：\n\n"
        "1. **层级描述规则**：你必须从最顶层的控股股东开始，逐级向下描述至最底层的子公司。如果同一父节点下存在多个独立分支，请按分支逐一描述。\n"
        "2. **原子关系格式**：对于每一条由箭头指向的直接股权关系，你必须显式输出一个完整的句子。句子必须严格遵循以下格式：\n"
        "   “[母公司实体名称] 持有 [子公司实体名称] [精确百分比]% 的股权”\n"
        "   （如果图中未显示具体百分比，请根据视觉上下文判断为“多数股权”或“全部股权”，但优先输出精确数字）。\n"
        "3. **实体命名规则**：必须使用图中文本框内显示的原始文字标签。不得翻译、改写或缩写实体名称。\n"
        "4. **约束条件**：不要添加任何外部金融知识（如行业背景、市场趋势）。不要包含礼貌性的开头或结尾客套话。只输出最终的摘要段落。\n\n"
        # "**输出示例（参考,不需要输出该示例）**：\n"
        # "“最终控股股东 A 持有 B 公司 60% 的股份。B 公司持有 C 公司 40% 的股份。同时，A 直接持有 D 公司 10% 的股份。”"
    )

# =========================
# 摘要生成推理函数（仿照第一份代码的 infer，但去掉实体参数）
# =========================
def generate_summary(image_path):
    question = build_summary_prompt()
    # print(f"Image path: {image_path}, exists: {os.path.exists(image_path)}")
    # 构建对话，单张图像
    conversation = [
        {
            "role": "<|User|>",
            "content": question,
            "images": [image_path]      # 路径字符串
        },
        {"role": "<|Assistant|>", "content": ""}
    ]
    
    # 加载图像
    pil_images = load_pil_images(conversation)
    # print(f"Number of PIL images: {len(pil_images)}, size: {pil_images[0].size if pil_images else 'None'}")

    # 处理器准备输入（不加 system_prompt）
    prepare_inputs = vl_chat_processor(
        conversations=conversation,
        images=pil_images,
        force_batchify=True,
        system_prompt=""    # 明确设为空
    ).to(vl_gpt.device)
    # print("prepare_inputs keys:", prepare_inputs.keys())
    # if hasattr(prepare_inputs, 'images'):
    #     print("images tensor shape:", prepare_inputs.images.shape if prepare_inputs.images is not None else "None")
    with torch.no_grad():
        # 获取输入嵌入
        inputs_embeds = vl_gpt.prepare_inputs_embeds(**prepare_inputs)
        
        # 增量预填充（可保留 chunk_size 参数，显存不足时调小）
        inputs_embeds, past_key_values = vl_gpt.incremental_prefilling(
            input_ids=prepare_inputs.input_ids,
            images=prepare_inputs.images,
            images_seq_mask=prepare_inputs.images_seq_mask,
            images_spatial_crop=prepare_inputs.images_spatial_crop,
            attention_mask=prepare_inputs.attention_mask,
            chunk_size=512   # 可根据显存调整
        )
        
        # 生成摘要（需要较长输出）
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
            max_new_tokens=2048,          # 摘要较长，适当增加
            do_sample=False,
            use_cache=True,
        )
    
    # 解码：只取新生成的 token
    answer = tokenizer.decode(outputs[0][len(prepare_inputs.input_ids[0]):].cpu().tolist(), skip_special_tokens=False)
    
    # 清理：去除特殊标记和多余的空白
    if "<|Assistant|>" in answer:
        answer = answer.split("<|Assistant|>")[-1].strip()
    # 如果还有用户问题残留，去除
    if build_summary_prompt() in answer:   # 注意这里直接用函数调用，但比较的是原始提示，可能不精确，我们只去除明显标记
        # 更稳妥：去除第一个换行后的内容，但官方回复一般不会包含原始问题
        pass
    # 移除可能残留的 <image> 标记
    answer = answer.replace("<image>", "").strip()
    
    # 去除可能的特殊 token（如 <|endoftext|> 等）
    answer = re.sub(r"<\|.*?\|>", "", answer).strip()
    
    print("Generated summary (first 100 chars):", answer[:100])
    return answer

# =========================
# 主循环：遍历图片生成摘要
# =========================
summary_results = {}

for image_id in image_ids:
    img_path = os.path.join(IMG_DIR, image_id + ".png")
    if not os.path.exists(img_path):
        print(f"跳过 {image_id}，图片不存在")
        continue

    print(f"正在处理: {image_id} (难度: {target_difficulty})")
    try:
        summary_text = generate_summary(img_path)
        summary_results[image_id] = summary_text
    except Exception as e:
        print(f"处理 {image_id} 时出错: {e}")
        summary_results[image_id] = ""   # 留空或记录错误
    
    # 主动清理显存
    torch.cuda.empty_cache()
    gc.collect()

# =========================
# 保存结果
# =========================
output_filename = f"deepseek_summary_{target_difficulty}.json"
output_path = os.path.join(OUTPUT_DIR, output_filename)
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(summary_results, f, ensure_ascii=False, indent=2)

print(f"\n难度 {target_difficulty} 的摘要已保存至: {output_path} (共 {len(summary_results)} 张图片)")
print("全部完成！")