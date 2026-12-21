import os
import json
import math
from collections import defaultdict

difficult = ["easy","medium","hard"]
for d in difficult:
    IMG_DIR = "/data/wufanghao/AAAI_2025/benchmark/spatial_bias/images_"+d
    REL_DIR = "/data/wufanghao/AAAI_2025/benchmark/dataset_3/relation_labels"
    BBOX_DIR = "/data/wufanghao/AAAI_2025/benchmark/spatial_bias/json_"+d


    def center(bbox):
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)


    def dist(p1, p2):
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


    stats = {
        "total_edges": 0,
        "conflict_edges": 0,
        "nearest_hit": 0,
        "gt_rank_sum": 0,
        "nearest_rank_sum": 0,
    }

    for fname in os.listdir(REL_DIR):
        if not fname.endswith(".json"):
            continue

        image_id = fname.replace(".json", "")
        rel_path = os.path.join(REL_DIR, fname)
        bbox_path = os.path.join(BBOX_DIR, image_id + "_ocr.json")

        if not os.path.exists(bbox_path):
            continue

        # ---------- load bbox ----------
        with open(bbox_path, "r", encoding="utf-8") as f:
            bbox_data = json.load(f)

        # 你的 bbox json 是 { image_id: [ ... ] }
        nodes = {}
        for item in bbox_data.get(image_id, []):
            nodes[item["name"]] = center(item["bbox"])

        if len(nodes) < 2:
            continue

        # ---------- load relations ----------
        with open(rel_path, "r", encoding="utf-8") as f:
            rel_data = json.load(f)

        for rel in rel_data.get("relations", []):
            holder = rel["持有人名称"]
            target = rel["被持标的名称"]

            if holder not in nodes or target not in nodes:
                continue

            stats["total_edges"] += 1

            # compute distance ranking 计算的是holder和其他节点的所有distance
            dists = []
            for name, c in nodes.items():
                if name == holder:
                    continue
                dists.append((name, dist(nodes[holder], c)))

            dists.sort(key=lambda x: x[1])#进行一个排序
            rank_map = {name: i + 1 for i, (name, _) in enumerate(dists)}

            nearest_node = dists[0][0]#最近的一个节点

            if nearest_node != target:
                stats["conflict_edges"] += 1
                stats["nearest_hit"] += 1  # “距离策略”必然选最近
                stats["gt_rank_sum"] += rank_map[target]
                stats["nearest_rank_sum"] += 1

    # ---------- report ----------
    print("---------------------------------------")
    print("Difficulty:",d)
    print("Total edges:", stats["total_edges"])
    print("Conflict edges:", stats["conflict_edges"])
    if stats["conflict_edges"] > 0:
        print("Avg GT rank in conflict:",
            stats["gt_rank_sum"] / stats["conflict_edges"])
