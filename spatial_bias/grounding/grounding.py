import os
import cv2
from paddleocr import PaddleOCR
import re
import numpy as np
import json
from sklearn.cluster import DBSCAN
import Levenshtein
import unicodedata

def normalize_text(s: str) -> str:
    if not s:
        return ""

    # 1. 全角转半角（最重要）
    s = unicodedata.normalize("NFKC", s)

    # 2. 括号统一
    s = (
        s.replace("（", "(").replace("）", ")")
         .replace("【", "[").replace("】", "]")
         .replace("｛", "{").replace("｝", "}")
    )

    # 3. 各种横线统一
    for h in "‐-‒–—―－":
        s = s.replace(h, "-")

    # 4. 空格处理
    s = s.replace("　", " ")
    s = re.sub(r"\s+", " ", s)
    
    return s.strip().replace(" ", "")
# 过滤条件函数
def is_text_entity(s):
    s = s.strip()
    if not s:
        return False

    # ① 含有 %（半角或全角）就排除
    if '%' in s or '％' in s:
        return False

    # ② 不含中文或英文就排除
    if not re.search(r'[A-Za-z\u4e00-\u9fff]', s):
        return False

    return True
# ---------- 配置 ----------
IMG_DIR = "/data/wufanghao/AAAI_2025/benchmark/dataset_3/images"
JSON_DIR = "/data/wufanghao/AAAI_2025/benchmark/dataset_3/relation_labels"
image_name = "AN202501251642553576_332_1"
img_path = os.path.join(IMG_DIR, image_name + ".png")  # 或 .jpg
json_path = os.path.join(JSON_DIR, image_name + ".json")  # 或 .jpg

ocr = PaddleOCR(lang="ch", use_angle_cls=True)

with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

entity_names = set()
for rel in data.get("relations", []):
    holder = rel.get("持有人名称")
    target = rel.get("被持标的名称")
    if holder:
        entity_names.add(holder)
    if target:
        entity_names.add(target)
entity_names = list(entity_names)

# ---------- OCR ----------
result = ocr.ocr(img_path, cls=True)

# ---------- 扁平化 OCR 输出 ----------
ocr_texts = []
for line in result:
    for word_info in line:
        bbox = word_info[0]
        text, conf = word_info[1]
        x_min = min(p[0] for p in bbox)
        y_min = min(p[1] for p in bbox)
        x_max = max(p[0] for p in bbox)
        y_max = max(p[1] for p in bbox)
        text = text.strip()
        if not is_text_entity(text):
            continue
        ocr_texts.append({"text": text, "bbox": [x_min, y_min, x_max, y_max], "conf": conf})
     
def merge_vertical_texts(ocr_texts, x_threshold=15, y_gap_ratio=1.5):
    """
    纵向文本合并
    - x_threshold: 横向偏差认为同一列
    - y_gap_ratio: 相邻文本间距 / 平均高度 < y_gap_ratio 认为连续
    """
    from collections import defaultdict
    columns = defaultdict(list)
    
    # 按 x 坐标分组
    for ent in ocr_texts:
        x_center = (ent["bbox"][0] + ent["bbox"][2]) / 2
        matched_col = None
        for col_x in columns:
            if abs(col_x - x_center) <= x_threshold:
                matched_col = col_x
                break
        if matched_col is None:
            matched_col = x_center
        columns[matched_col].append(ent)
    
    merged_texts = []
    for col_x, col_entities in columns.items():
        # 按 y 坐标排序
        col_entities.sort(key=lambda e: e["bbox"][1])
        current_text = ""
        current_bbox = None
        prev_ent = None
        for ent in col_entities:
            if prev_ent is None:
                current_text = ent["text"]
                current_bbox = ent["bbox"].copy()
            else:
                y_gap = ent["bbox"][1] - (prev_ent["bbox"][3])
                avg_height = (ent["bbox"][3] - ent["bbox"][1] + prev_ent["bbox"][3] - prev_ent["bbox"][1]) / 2
                if y_gap <= avg_height * y_gap_ratio:
                    # 纵向合并
                    current_text += ent["text"]
                    current_bbox[0] = min(current_bbox[0], ent["bbox"][0])
                    current_bbox[1] = min(current_bbox[1], ent["bbox"][1])
                    current_bbox[2] = max(current_bbox[2], ent["bbox"][2])
                    current_bbox[3] = max(current_bbox[3], ent["bbox"][3])
                else:
                    # 输出上一段
                    merged_texts.append({"text": current_text, "bbox": current_bbox})
                    current_text = ent["text"]
                    current_bbox = ent["bbox"].copy()
            prev_ent = ent
        # 添加最后一段
        if current_text:
            merged_texts.append({"text": current_text, "bbox": current_bbox})
    
    return merged_texts
# def merge_vertical_texts(ocr_texts, x_threshold=15, y_gap_ratio=1.5):
#     """
#     纵向文本合并，避免横向文本被误合并
#     - x_threshold: 横向偏差认为同一列
#     - y_gap_ratio: 相邻文本间距 / 平均高度 < y_gap_ratio 认为连续
#     """
#     from collections import defaultdict
#     columns = defaultdict(list)
    
#     # 先标记文本方向
#     for ent in ocr_texts:
#         x1, y1, x2, y2 = ent["bbox"]
#         width = x2 - x1
#         height = y2 - y1
#         ent["is_vertical"] =  width < height*2
    
#     # 按 x 坐标分组
#     for ent in ocr_texts:
#         x_center = (ent["bbox"][0] + ent["bbox"][2]) / 2
#         matched_col = None
#         for col_x in columns:
#             if abs(col_x - x_center) <= x_threshold:
#                 matched_col = col_x
#                 break
#         if matched_col is None:
#             matched_col = x_center
#         columns[matched_col].append(ent)
    
#     merged_texts = []
#     for col_x, col_entities in columns.items():
#         # 按 y 排序
#         col_entities.sort(key=lambda e: e["bbox"][1])
#         current_text = ""
#         current_bbox = None
#         prev_ent = None
#         for ent in col_entities:
#             # 如果是横向文本，直接输出，不参与纵向合并
#             if not ent["is_vertical"]:
#                 merged_texts.append({"text": ent["text"], "bbox": ent["bbox"]})
#                 prev_ent = None
#                 current_text = ""
#                 current_bbox = None
#                 continue
            
#             if prev_ent is None:
#                 current_text = ent["text"]
#                 current_bbox = ent["bbox"].copy()
#             else:
#                 # 只合并纵向文本
#                 if prev_ent["is_vertical"]:
#                     y_gap = ent["bbox"][1] - prev_ent["bbox"][3]
#                     avg_height = (ent["bbox"][3] - ent["bbox"][1] + prev_ent["bbox"][3] - prev_ent["bbox"][1]) / 2
#                     if y_gap <= avg_height * y_gap_ratio:
#                         # 纵向合并
#                         current_text += ent["text"]
#                         current_bbox[0] = min(current_bbox[0], ent["bbox"][0])
#                         current_bbox[1] = min(current_bbox[1], ent["bbox"][1])
#                         current_bbox[2] = max(current_bbox[2], ent["bbox"][2])
#                         current_bbox[3] = max(current_bbox[3], ent["bbox"][3])
#                     else:
#                         merged_texts.append({"text": current_text, "bbox": current_bbox})
#                         current_text = ent["text"]
#                         current_bbox = ent["bbox"].copy()
#                 else:
#                     # 如果前一个不是纵向文本，不合并
#                     merged_texts.append({"text": current_text, "bbox": current_bbox})
#                     current_text = ent["text"]
#                     current_bbox = ent["bbox"].copy()
            
#             prev_ent = ent
        
#         # 添加最后一段
#         if current_text:
#             merged_texts.append({"text": current_text, "bbox": current_bbox})
    
#     return merged_texts
print(ocr_texts)
# 在 OCR 扁平化之后调用
ocr_texts = merge_vertical_texts(ocr_texts)  
print(ocr_texts)
# merged_entities = []

# for name in entity_names:
#     # 找出 OCR 结果中属于这个名字的碎片
#     fragments = [o for o in ocr_texts if o['text'] in name]
    
#     if not fragments:
#         print(f"警告: '{name}' 没有匹配到 OCR")
#         continue
#     # 合并 bbox
#     x_min = min(f['bbox'][0] for f in fragments)
#     y_min = min(f['bbox'][1] for f in fragments)
#     x_max = max(f['bbox'][2] for f in fragments)
#     y_max = max(f['bbox'][3] for f in fragments)
#     merged_entities.append({"name": name, "bbox": [x_min, y_min, x_max, y_max]})
    
merged_entities = []

# def can_form_target(words, target):
#     def backtrack(start):
#         if start == len(target):
#             return True
#         for word in words:
#             # 如果目标字符串从 start 位置开始，正好以 word 开头
#             if target.startswith(word["text"], start):
#                 if backtrack(start + len(word["text"])):
#                     return True
#         return False

#     return backtrack(0)
def can_form_target(words, target, max_distance=1):
    def backtrack(start):
        if start == len(target):
            return True
        for word in words:
            end = start + len(word["text"])
            if end > len(target):
                continue
            # 计算目标片段和 word 的编辑距离
            segment = target[start:end]
            distance = Levenshtein.distance(segment, normalize_text(word["text"]))
            if distance <= max_distance:
                if backtrack(end):
                    return True
        return False

    return backtrack(0)

def find_exact_words(words, target):
    """
    找到与 target 完全匹配或编辑距离为1的所有 words
    返回两个列表：
      - exact_matches: distance=0 的 [(word, distance), ...]
      - close_matches: distance=1 的 [(word, distance), ...]
    """
    exact_matches = []
    close_matches = []
    close2_matches = []
    for word in words:
        distance = Levenshtein.distance(normalize_text(word["text"]), normalize_text(target))
        if distance == 0:
            exact_matches.append(word)
    
    return exact_matches
import Levenshtein
def best_match_score(words, target):
    """
    words: [{"text": ..., "bbox": ...}, ...]
    target: str
    返回：
        best_score: float (0~1)
        best_combination: list of word dicts
    """
    target_norm = normalize_text(target)
    n = len(words)
    best_score = -1
    best_combination = []

    # 为了保证顺序，先按 x,y 排序
    words_sorted = sorted(words, key=lambda f: (f['bbox'][1], f['bbox'][0]))

    # 尝试所有顺序的组合 (注意：碎片数目太多会慢，可只尝试线性顺序)
    # 这里用线性顺序即可，避免 factorial
    candidate = words_sorted
    combined_text = "".join([normalize_text(w['text']) for w in candidate])
    # 计算相似度
    score = Levenshtein.ratio(combined_text, target_norm)
    if score > best_score:
        best_score = score
        best_combination = candidate

    return best_score, best_combination
for name in entity_names:
    exact_matches=find_exact_words(ocr_texts,name)
    if exact_matches!=[]:
        FLAG=True
        for sw in exact_matches:
            merged_entities.append({"name": name, "bbox": sw["bbox"]})
        continue

    # 找出 OCR 结果中属于这个名字的碎片
    fragments = [o for o in ocr_texts if normalize_text(o['text']) in normalize_text(name)]

    if not fragments:
        print(f"警告: '{name}' 没有匹配到 OCR")
        continue
    
    # 计算每个碎片的中心点
    centers = np.array([[(f['bbox'][0]+f['bbox'][2])/2, (f['bbox'][1]+f['bbox'][3])/2] for f in fragments])
    # centers = np.array([[f['bbox'][0], f['bbox'][2]] for f in fragments])
    # DBSCAN 聚类，每个簇对应实体一次出现
    clustering = DBSCAN(eps=100, min_samples=1).fit(centers)
    labels = clustering.labels_
    print(labels)
    for lbl in set(labels):
        cluster_fragments = [fragments[i] for i in range(len(fragments)) if labels[i] == lbl]
        # score, best_fragments = best_match_score(cluster_fragments,normalize_text( name))
        if can_form_target(cluster_fragments, normalize_text(name)):
        # if score > 0.8:
            x_min = min(f['bbox'][0] for f in cluster_fragments)
            y_min = min(f['bbox'][1] for f in cluster_fragments)
            x_max = max(f['bbox'][2] for f in cluster_fragments)
            y_max = max(f['bbox'][3] for f in cluster_fragments)
            merged_entities.append({"name": name, "bbox": [x_min, y_min, x_max, y_max]})
            

# # 遍历每个 entity_names
for name in entity_names:
    # 检查这个名字是否已经在 merged_entities 中
    if any(entity["name"] == name for entity in merged_entities):
        continue  # 已经匹配到
    print("补齐",name)
    if len(name)>=3:
        best_score = -1
        best_fragment = None
        for frag in ocr_texts:
            score = Levenshtein.ratio(normalize_text(frag["text"]), normalize_text(name))
            if score > best_score:
                best_score = score
                best_fragment = frag

        # 可以设置一个最小阈值，例如 0.6
        if  best_fragment and best_score >= 0.6:
            merged_entities.append({
                "name": name,
                "bbox": best_fragment["bbox"]
            })
        else:
            print(f"兜底失败: '{name}' 找不到相似 OCR 碎片 (最高得分 {best_score:.2f})")
    else:
        FLAG2=False
        for frag in ocr_texts:
            dis=Levenshtein.distance(normalize_text(frag["text"]), normalize_text(name))
            print(dis)
            print(frag)
            if dis<=1:
                merged_entities.append({
                    "name": name,
                    "bbox": frag["bbox"]
                })
                FLAG2=True
                break
        if not FLAG2:
             print(f"兜底失败: '{name}' 找不到相似 OCR 碎片")
        
        
# merged_texts=ocr_texts
merged_texts=merged_entities
# # ---------- 输出 OCR 信息到控制台 ----------
print(f"OCR识别到的文本数量: {len(merged_texts)}")
# for e in merged_texts:
#     print(f"{e['text']} -> {e['bbox']}")

# ---------- 在图上画出 OCR bbox ----------
img = cv2.imread(img_path)
for e in merged_texts:
    x1, y1, x2, y2 = map(int, e['bbox'])
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)  # 红色框表示OCR结果

# ---------- 保存可视化图片 ----------
output_img_path = f"/data/wufanghao/AAAI_2025/benchmark/spatial_bias/{image_name}_ocr_vis.png"
cv2.imwrite(output_img_path, img)
print(f"OCR可视化图片已保存: {output_img_path}")

# ---------- 保存 OCR JSON ----------
output_json_path = f"/data/wufanghao/AAAI_2025/benchmark/spatial_bias/{image_name}_ocr.json"
import json
with open(output_json_path, "w", encoding="utf-8") as f:
    json.dump({image_name: merged_texts}, f, ensure_ascii=False, indent=2)
print(f"OCR JSON 已保存: {output_json_path}")
