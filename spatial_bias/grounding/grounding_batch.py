import os
import cv2
from paddleocr import PaddleOCR
import re
import numpy as np
import json
from sklearn.cluster import DBSCAN
import Levenshtein
import unicodedata
from collections import defaultdict

# ---------- 工具函数 ----------
def normalize_text(s: str) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("（", "(").replace("）", ")").replace("【", "[").replace("】", "]").replace("｛", "{").replace("｝", "}")
    for h in "‐-‒–—―－":
        s = s.replace(h, "-")
    s = s.replace("　", " ")
    s = re.sub(r"\s+", " ", s)
    return s.strip().replace(" ", "")

def is_text_entity(s):
    s = s.strip()
    if not s:
        return False
    if '%' in s or '％' in s:
        return False
    if not re.search(r'[A-Za-z\u4e00-\u9fff]', s):
        return False
    return True

def merge_vertical_texts(ocr_texts, x_threshold=15, y_gap_ratio=1.5):
    columns = defaultdict(list)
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
        col_entities.sort(key=lambda e: e["bbox"][1])
        current_text = ""
        current_bbox = None
        prev_ent = None
        for ent in col_entities:
            if prev_ent is None:
                current_text = ent["text"]
                current_bbox = ent["bbox"].copy()
            else:
                y_gap = ent["bbox"][1] - prev_ent["bbox"][3]
                avg_height = (ent["bbox"][3]-ent["bbox"][1] + prev_ent["bbox"][3]-prev_ent["bbox"][1])/2
                if y_gap <= avg_height * y_gap_ratio:
                    current_text += ent["text"]
                    current_bbox[0] = min(current_bbox[0], ent["bbox"][0])
                    current_bbox[1] = min(current_bbox[1], ent["bbox"][1])
                    current_bbox[2] = max(current_bbox[2], ent["bbox"][2])
                    current_bbox[3] = max(current_bbox[3], ent["bbox"][3])
                else:
                    merged_texts.append({"text": current_text, "bbox": current_bbox})
                    current_text = ent["text"]
                    current_bbox = ent["bbox"].copy()
            prev_ent = ent
        if current_text:
            merged_texts.append({"text": current_text, "bbox": current_bbox})
    return merged_texts

def can_form_target(words, target, max_distance=1):
    def backtrack(start):
        if start == len(target):
            return True
        for word in words:
            end = start + len(word["text"])
            if end > len(target):
                continue
            segment = target[start:end]
            distance = Levenshtein.distance(segment, normalize_text(word["text"]))
            if distance <= max_distance:
                if backtrack(end):
                    return True
        return False
    return backtrack(0)

def find_exact_words(words, target):
    exact_matches = []
    for word in words:
        distance = Levenshtein.distance(normalize_text(word["text"]), normalize_text(target))
        if distance == 0:
            exact_matches.append(word)
    return exact_matches

# ---------- 批量处理函数 ----------
def process_image(img_path, json_path, output_dir_img, output_dir_json, ocr):
    image_name = os.path.splitext(os.path.basename(img_path))[0]

    # 读取标注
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

    # OCR
    result = ocr.ocr(img_path, cls=True)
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

    ocr_texts = merge_vertical_texts(ocr_texts)

    merged_entities = []
    for name in entity_names:
        exact_matches = find_exact_words(ocr_texts, name)
        if exact_matches:
            for sw in exact_matches:
                merged_entities.append({"name": name, "bbox": sw["bbox"]})
            continue

        fragments = [o for o in ocr_texts if normalize_text(o['text']) in normalize_text(name)]
        if not fragments:
            continue
        centers = np.array([[(f['bbox'][0]+f['bbox'][2])/2, (f['bbox'][1]+f['bbox'][3])/2] for f in fragments])
        clustering = DBSCAN(eps=100, min_samples=1).fit(centers)
        labels = clustering.labels_
        for lbl in set(labels):
            cluster_fragments = [fragments[i] for i in range(len(fragments)) if labels[i] == lbl]
            if can_form_target(cluster_fragments, normalize_text(name)):
                x_min = min(f['bbox'][0] for f in cluster_fragments)
                y_min = min(f['bbox'][1] for f in cluster_fragments)
                x_max = max(f['bbox'][2] for f in cluster_fragments)
                y_max = max(f['bbox'][3] for f in cluster_fragments)
                merged_entities.append({"name": name, "bbox": [x_min, y_min, x_max, y_max]})
    FLAG3=True
    # 兜底补全
    for name in entity_names:
        if any(entity["name"] == name for entity in merged_entities):
            continue
        if len(name) >= 3:
            best_score = -1
            best_fragment = None
            for frag in ocr_texts:
                score = Levenshtein.ratio(normalize_text(frag["text"]), normalize_text(name))
                if score > best_score:
                    best_score = score
                    best_fragment = frag
            if best_fragment and best_score >= 0.6:
                merged_entities.append({"name": name, "bbox": best_fragment["bbox"]})
            else:
                FLAG3=False
                print(f"兜底失败: '{name}' 找不到相似 OCR 碎片 (最高得分 {best_score:.2f})")
        else:
            FLAG2=False
            for frag in ocr_texts:
                dis=Levenshtein.distance(normalize_text(frag["text"]), normalize_text(name))
                if dis<=1:
                    merged_entities.append({"name": name, "bbox": frag["bbox"]})
                    FLAG2=True
                    break
            if not FLAG2:
                FLAG3=False
                print(f"兜底失败: '{name}' 找不到相似 OCR 碎片")
    if FLAG3:
        # 可视化
        img = cv2.imread(img_path)
        for e in merged_entities:
            x1, y1, x2, y2 = map(int, e["bbox"])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        os.makedirs(output_dir_img, exist_ok=True)
        os.makedirs(output_dir_json, exist_ok=True)
        output_img_path = os.path.join(output_dir_img, f"{image_name}_ocr_vis.png")
        cv2.imwrite(output_img_path, img)
        output_json_path = os.path.join(output_dir_json, f"{image_name}_ocr.json")
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump({image_name: merged_entities}, f, ensure_ascii=False, indent=2)
        print(f"[完成] {image_name}")
    else:
        print(f"[未成功完成] {image_name}")

# ---------- 批量处理 ----------
def batch_process(img_dir, json_dir, output_dir_img, output_dir_json,name_file):
    with open(name_file, "r", encoding="utf-8") as f:
        easy_files = [line.strip() for line in f if line.strip()]  # strip 去掉首尾空白字符，并去掉空行
        
    ocr = PaddleOCR(lang="ch", use_angle_cls=True)
    
    for image_name in easy_files:
        img_path = os.path.join(img_dir, image_name + ".png")
        if not img_path:
            print(f"跳过 {image_name}，未找到对应图片")
            continue
        json_path = os.path.join(json_dir, image_name + ".json")
        if not os.path.exists(json_path):
            print(f"跳过 {image_name}，未找到对应 JSON 文件")
            continue
        
        img1_path = os.path.join("/data/wufanghao/AAAI_2025/benchmark/spatial_bias/images_hard1", image_name + "_ocr_vis.png")
        if not os.path.exists(img1_path):
            print(f"跳过 {image_name}，该图片不宜")
            continue
        
        # 处理
        process_image(img_path, json_path, output_dir_img, output_dir_json, ocr)


# ---------- 使用 ----------
IMG_DIR = "/data/wufanghao/AAAI_2025/benchmark/dataset_3/images"
JSON_DIR = "/data/wufanghao/AAAI_2025/benchmark/dataset_3/relation_labels"
OUTPUT_IMG_DIR = "/data/wufanghao/AAAI_2025/benchmark/spatial_bias/images_hard"
OUTPUT_JSON_DIR = "/data/wufanghao/AAAI_2025/benchmark/spatial_bias/json_hard"
EASY_TXT_PATH = "/data/wufanghao/AAAI_2025/benchmark/dataset_3/difficulty_split/hard.txt"

batch_process(IMG_DIR, JSON_DIR, OUTPUT_IMG_DIR, OUTPUT_JSON_DIR, EASY_TXT_PATH)
