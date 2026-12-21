import torch
import json
import os
import re
import sys
import gc
import time
from openai import OpenAI

# ========== 环境配置 ==========
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"

# ========== ChatGPT (GPT-5 系列) API 配置 ==========
API_KEY = ""   # 替换为你的实际API Key
BASE_URL = ""
MODEL_NAME = "gpt-5"          # 或 "gpt-5-sol" / "gpt-4o" 等，按需替换

# ========== 路径配置 ==========
REL_DIR = "/data/wufanghao/EquityFlow/dataset/relation_labels"

SUMMARY_JSON = "./result/summary_6sol_hard.json"
OUTPUT_EVAL_JSON = "./result/judge_6sol_hard_sample_check.json"

# ========== 验证参数 ==========
# 默认取前 3 个样本；也可在命令行传入 image_id 进行验证，例如：
#   python check_eval_gpt5.py img_001 img_002
DEFAULT_NUM_SAMPLES = 3
requested_ids = sys.argv[1:] if len(sys.argv) > 1 else None

# ========== 初始化客户端 ==========
print("正在初始化 ChatGPT API 客户端...")
os.environ["HTTP_PROXY"] = ""
os.environ["HTTPS_PROXY"] = ""
os.environ["http_proxy"] = ""
os.environ["https_proxy"] = ""

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL
)
print(f"ChatGPT 客户端初始化完成！使用模型: {MODEL_NAME}")


def predict_judge(messages, max_retry=3):
    """使用 ChatGPT API 进行裁判评估（JSON 模式）"""
    text = messages[0]["content"]
    for attempt in range(max_retry):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system",
                     "content": "你是一名严格的金融图表评估专家，请严格按照要求输出 JSON 格式的评分结果。"},
                    {"role": "user", "content": text}
                ],
                max_tokens=2048,
                temperature=0.0,
                stream=False,
                response_format={"type": "json_object"},
                extra_body={"reasoning_effort": "none"},
            )
            choice = response.choices[0]
            content = (choice.message.content or "").strip()
            print(f"    [debug] finish_reason={choice.finish_reason}, content_len={len(content)}")
            if content:
                return content
            print(f"    [retry] 第 {attempt + 1} 次返回空响应，等待后重试...")
            time.sleep(2)
        except Exception as e:
            print(f"    [retry] ChatGPT API 调用失败（第 {attempt + 1} 次）: {e}")
            time.sleep(3 * (attempt + 1))
    return ""


def build_judge_prompt(gt_triples, vlm_summary):
    """构建裁判 Prompt（与正式脚本完全一致）"""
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
        "- 关系错配/关系嫁接（如实际是A→B，但错误地描述为A→C或C→B，即正确的关系被替换为错误的关系对）：每处扣20分\n"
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


# ========== 载入摘要 ==========
if not os.path.exists(SUMMARY_JSON):
    print(f"错误: 找不到摘要文件 {SUMMARY_JSON}")
    sys.exit(1)

with open(SUMMARY_JSON, "r", encoding="utf-8") as f:
    summary_data = json.load(f)

if all(isinstance(v, dict) and "summary" in v for v in summary_data.values()):
    items = {img_id: v["summary"] for img_id, v in summary_data.items()}
else:
    items = summary_data

# ========== 挑选验证样本 ==========
if requested_ids:
    missing = [i for i in requested_ids if i not in items]
    if missing:
        print(f"警告: 以下 image_id 不在摘要文件中，将被忽略: {missing}")
    selected_items = [(i, items[i]) for i in requested_ids if i in items]
else:
    selected_items = list(items.items())[:DEFAULT_NUM_SAMPLES]

print(f"本次验证样本数: {len(selected_items)}")
for i, (img_id, _) in enumerate(selected_items, 1):
    print(f"  [{i}] {img_id}")

if not selected_items:
    print("没有可验证的样本，退出。")
    sys.exit(0)

# ========== 逐样本评估 ==========
evaluation_results = {}
ok_cnt, fail_cnt, skip_cnt = 0, 0, 0

for image_id, summary_text in selected_items:
    print(f"\n正在评估: {image_id}")
    gt_triples = extract_ground_truth_triples(image_id)

    if not gt_triples:
        print("  警告: 无 Ground Truth，跳过")
        skip_cnt += 1
        continue
    if not summary_text or len(summary_text) < 5:
        print("  警告: 摘要为空或过短，跳过")
        skip_cnt += 1
        continue

    judge_prompt = build_judge_prompt(gt_triples, summary_text)

    try:
        raw_response = predict_judge([{"role": "user", "content": judge_prompt}])
        if not raw_response:
            raise ValueError("ChatGPT API 返回空响应（已重试）")

        json_match = re.search(r'\{.*\}', raw_response, re.DOTALL)
        result = json.loads(json_match.group(0)) if json_match else json.loads(raw_response)

        coverage = result.get("coverage_score", -1)
        accuracy = result.get("accuracy_score", -1)
        topology = result.get("topology_score", -1)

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
        ok_cnt += 1

    except json.JSONDecodeError as e:
        print(f"  JSON 解析错误: {e}")
        evaluation_results[image_id] = {
            "coverage_score": -1, "accuracy_score": -1, "topology_score": -1,
            "overall_score": -1, "reasoning_summary": f"JSON解析异常: {str(e)}",
            "hallucination_detected": False,
            "raw_judge_response": raw_response if 'raw_response' in locals() else ""
        }
        fail_cnt += 1
    except Exception as e:
        print(f"  错误: {e}")
        evaluation_results[image_id] = {
            "coverage_score": -1, "accuracy_score": -1, "topology_score": -1,
            "overall_score": -1, "reasoning_summary": f"解析异常: {str(e)}",
            "hallucination_detected": False,
            "raw_judge_response": raw_response if 'raw_response' in locals() else ""
        }
        fail_cnt += 1

    torch.cuda.empty_cache()
    gc.collect()

# ========== 保存结果 ==========
with open(OUTPUT_EVAL_JSON, "w", encoding="utf-8") as f:
    json.dump(evaluation_results, f, ensure_ascii=False, indent=2)

# ========== 打印统计 ==========
valid_results = [v for v in evaluation_results.values()
                 if v["coverage_score"] >= 0 and v["accuracy_score"] >= 0 and v["topology_score"] >= 0]

print(f"\n===== 验证结果 =====")
print(f"成功评估: {ok_cnt} | 失败: {fail_cnt} | 跳过: {skip_cnt}")
if valid_results:
    avg_cov = sum(v["coverage_score"] for v in valid_results) / len(valid_results)
    avg_acc = sum(v["accuracy_score"] for v in valid_results) / len(valid_results)
    avg_top = sum(v["topology_score"] for v in valid_results) / len(valid_results)
    avg_overall = sum(v["overall_score"] for v in valid_results) / len(valid_results)
    print(f"平均覆盖率: {avg_cov:.2f}")
    print(f"平均准确率: {avg_acc:.2f}")
    print(f"平均拓扑逻辑: {avg_top:.2f}")
    print(f"平均综合总分: {avg_overall:.2f}")
else:
    print("没有有效评分。")
print(f"验证结果已保存至: {OUTPUT_EVAL_JSON}")