import torch
import json
import os
import re
import sys
import gc
from transformers import BitsAndBytesConfig
from transformers import AutoTokenizer, AutoModelForCausalLM
quant_config = BitsAndBytesConfig(load_in_8bit=True)
# ========== 环境配置 ==========
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "2,5"
# nohup python ./evaluate_summaries.py > ./log/eval_medium_7b_qwen7b.log 2>&1 &
# ========== 路径配置 ==========
# JUDGE_MODEL_PATH = "/data/wufanghao/LLM_models/models/Qwen--Qwen2.5-32B-Instruct/snapshots/master"
JUDGE_MODEL_PATH = "/data/wufanghao/LLM_models/models--Qwen--Qwen2.5-7B-Instruct-1M/snapshots/e28526f7bb80e2a9c8af03b831a9af3812f18fba"
REL_DIR = "./data/wufanghao/EquityFlow/dataset/relation_labels"
 
SUMMARY_JSON = "./result/summary_outputs_medium_7b.json"
OUTPUT_EVAL_JSON = "./result/judge_evaluation_result_medium_7b_qwen7b.json"

# ========== 加载裁判模型 ==========
print("正在加载裁判模型...")
judge_tokenizer = AutoTokenizer.from_pretrained(
    JUDGE_MODEL_PATH,
    trust_remote_code=True,
    local_files_only=True
)
judge_tokenizer.padding_side = "left"
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)
judge_model = AutoModelForCausalLM.from_pretrained(
    JUDGE_MODEL_PATH,
    quantization_config=quant_config,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
    local_files_only=True
)
judge_model.eval()
print("裁判模型加载完成！")

def predict_judge(messages):
    with torch.no_grad():
        text = judge_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = judge_tokenizer([text], return_tensors="pt", padding=True).to("cuda")
        generated_ids = judge_model.generate(**inputs, max_new_tokens=256)
        output_text = judge_tokenizer.batch_decode(
            generated_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
        )
    del inputs, generated_ids
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    gc.collect()
    return output_text[0]

def build_judge_prompt(gt_triples, vlm_summary):
    """
    构建裁判 Prompt，仅要求输出三个维度的分数（100分制），不含扣分解释。
    """
    gt_str = json.dumps(gt_triples, ensure_ascii=False, indent=2)
    
    prompt = (
        "你是一名严格的金融图表评估专家。你的任务是根据股权结构图的标准标注数据（Ground Truth）来评估视觉大模型（VLM）生成的文本摘要的质量。\n\n"
        "**1. 提供的输入数据：**\n"
        f"- **标准实体-关系三元组（参考标准）**：\n{gt_str}\n\n"
        f"- **VLM 生成的摘要**：\n{vlm_summary}\n\n"
        "**2. 评分维度（100分制，每个维度0-100分，整数）：**\n"
        "请对以下三个维度分别打分，依据下方细粒度标准：\n\n"
        
        "**维度1：覆盖率（Coverage）**\n"
        "衡量摘要是否覆盖了Ground Truth中的所有实体和关系。\n"
        "- 完全覆盖所有实体和关系：100分\n"
        "- 遗漏1条关系：扣10分\n"
        "- 遗漏2条关系：扣20分\n"
        "- 遗漏3条及以上关系：扣30分 + 每多遗漏1条额外扣10分（最低0分）\n"
        "- 遗漏1个实体（及其关联关系）：额外扣15分\n\n"
        
        "**维度2：准确率（Accuracy）**\n"
        "衡量持股比例的数值正确性和控制方向是否正确。\n"
        "- 所有比例和方向完全正确：100分\n"
        "- 出现1处比例数值错误（偏差≤5%）：扣10分\n"
        "- 出现1处比例数值错误（偏差>5%）：扣20分\n"
        "- 出现1处比例完全缺失（标注为\"未标注\"但实际应有数值）：扣15分\n"
        "- 出现1处控制方向反转（如说B持有A，实际是A持有B）：扣30分\n"
        "- 出现2处及以上方向反转：该项直接计0分\n"
        "- 多条错误累加，最低0分\n\n"
        
        "**维度3：拓扑逻辑（Topology）**\n"
        "衡量描述的层级结构和分支组织是否清晰正确。\n"
        "- 层级顺序完全正确（从根到叶），分支分组完美：100分\n"
        "- 层级顺序部分混乱（1-2处顺序颠倒）：扣15分\n"
        "- 层级顺序严重混乱（3处及以上颠倒）：扣30分\n"
        "- 关系错配/关系嫁接（如实际是A→B，但错误地描述为A→C或C→B，即正确的关系被替换为错误的关系对）：每处扣20分**\n"
        "- 完全随机罗列，无层级结构：该项计0分\n\n"
        
        "**3. 输出格式要求（必须严格输出 JSON）：**\n"
        "你必须输出一个严格的 JSON 对象，包含以下字段，**不要包含`overall_score`**。\n"
        "JSON 格式如下：\n"
        '{\n'
        '  "coverage_score": 85,\n'
        '  "accuracy_score": 80,\n'
        '  "topology_score": 90,\n'
        '  "reasoning_summary": "简要综合评语（中文）",\n'
        '  "hallucination_detected": false\n'
        '}\n'
        "请直接输出 JSON："
    )
    return prompt

def extract_ground_truth_triples(image_id):
    """提取 Ground Truth 三元组"""
    rel_path = os.path.join(REL_DIR, image_id + ".json")
    if not os.path.exists(rel_path):
        return []

    with open(rel_path, "r", encoding="utf-8") as f:
        rel_data = json.load(f)

    triples = []
    for rel in rel_data.get("relations", []):
        holder = rel.get("持有人名称", "")
        target = rel.get("被持标的名称", "")
        ratio_raw = rel.get("持有比例%", None)
        if ratio_raw is None:
            ratio_str = "未标注"
        else:
            ratio_str = str(ratio_raw) if isinstance(ratio_raw, (int, float)) else str(ratio_raw)
        if holder and target:
            triples.append({"parent": holder, "child": target, "ratio": ratio_str})
    return triples

# ========== 主评估流程 ==========
if not os.path.exists(SUMMARY_JSON):
    print(f"错误: 找不到摘要文件 {SUMMARY_JSON}")
    sys.exit(1)

with open(SUMMARY_JSON, "r", encoding="utf-8") as f:
    summary_data = json.load(f)

# 兼容两种输入格式
if all(isinstance(v, dict) and "summary" in v for v in summary_data.values()):
    items = {img_id: v["summary"] for img_id, v in summary_data.items()}
else:
    items = summary_data

evaluation_results = {}

for image_id, summary_text in items.items():
    print(f"正在评估: {image_id}")
    gt_triples = extract_ground_truth_triples(image_id)

    if not gt_triples:
        print(f"  警告: 无 Ground Truth，跳过")
        continue
    if not summary_text or len(summary_text) < 5:
        print(f"  警告: 摘要为空或过短，跳过")
        continue

    judge_prompt = build_judge_prompt(gt_triples, summary_text)
    messages = [{"role": "user", "content": judge_prompt}]

    try:
        raw_response = predict_judge(messages)
        json_match = re.search(r'\{.*\}', raw_response, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group(0))
        else:
            result = json.loads(raw_response)

        coverage = result.get("coverage_score", -1)
        accuracy = result.get("accuracy_score", -1)
        topology = result.get("topology_score", -1)

        # 计算综合总分（权重：Coverage 0.33, Accuracy 0.33, Topology 0.34）
        if coverage >= 0 and accuracy >= 0 and topology >= 0:
            overall = coverage * 0.33 + accuracy * 0.33 + topology * 0.34
        else:
            overall = -1

        evaluation_results[image_id] = {
            "coverage_score": coverage,
            "accuracy_score": accuracy,
            "topology_score": topology,
            "overall_score": overall,
            "reasoning_summary": result.get("reasoning_summary", ""),
            "hallucination_detected": result.get("hallucination_detected", False),
            "raw_judge_response": raw_response
        }
        print(f"  分数: coverage={coverage}, accuracy={accuracy}, topology={topology}, overall={overall:.2f}")

    except Exception as e:
        print(f"  错误: {e}")
        evaluation_results[image_id] = {
            "coverage_score": -1,
            "accuracy_score": -1,
            "topology_score": -1,
            "overall_score": -1,
            "reasoning_summary": f"解析异常: {str(e)}",
            "hallucination_detected": False,
            "raw_judge_response": raw_response if 'raw_response' in locals() else ""
        }

    torch.cuda.empty_cache()
    gc.collect()

# 保存结果
with open(OUTPUT_EVAL_JSON, "w", encoding="utf-8") as f:
    json.dump(evaluation_results, f, ensure_ascii=False, indent=2)

# 统计各维度平均分
valid_results = [v for v in evaluation_results.values() if v["coverage_score"] >= 0 and v["accuracy_score"] >= 0 and v["topology_score"] >= 0]

if valid_results:
    avg_cov = sum(v["coverage_score"] for v in valid_results) / len(valid_results)
    avg_acc = sum(v["accuracy_score"] for v in valid_results) / len(valid_results)
    avg_top = sum(v["topology_score"] for v in valid_results) / len(valid_results)
    avg_overall = sum(v["overall_score"] for v in valid_results) / len(valid_results)

    print(f"\n===== 评估统计（100分制） =====")
    print(f"有效样本数: {len(valid_results)}")
    print(f"平均覆盖率得分: {avg_cov:.2f}")
    print(f"平均准确率得分: {avg_acc:.2f}")
    print(f"平均拓扑逻辑得分: {avg_top:.2f}")
    print(f"平均综合总分 (Coverage×0.33 + Accuracy×0.33 + Topology×0.34): {avg_overall:.2f}")
else:
    print("没有有效评分。")
print(f"结果已保存至: {OUTPUT_EVAL_JSON}")
