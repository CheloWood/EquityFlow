
import os
import json

IMG_DIR = "/data/wufanghao/AAAI_2025/benchmark/dataset_3/images"
REL_DIR = "/data/wufanghao/AAAI_2025/benchmark/dataset_3/relation_labels"
BBOX_DIR = "/data/wufanghao/AAAI_2025/benchmark/spatial_bias/json_hard"
total_entity = 0
total_files = 0

for root, dirs, files in os.walk(json_dir):
    for file in files:
        if not file.endswith(".json"):
            continue

        file_path = os.path.join(root, file)

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            entity_count = 0

            for sample_id, entities in data.items():
                for entity in entities:
                    if "name" in entity:
                        entity_count += 1

            total_entity += entity_count
            total_files += 1

            print(f"{file}: {entity_count} entities")

        except Exception as e:
            print(f"读取失败: {file_path}: {e}")

print("\n========== 最终统计 ==========")
print(f"JSON 文件数量: {total_files}")
print(f"Entity 总数量: {total_entity}")
