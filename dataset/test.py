import os
import json

image_dir = "/data/wufanghao/EquityFlow/dataset/images"
anno_dir = "/data/wufanghao/EquityFlow/dataset/relation_labels"
for fname in os.listdir(anno_dir):
    if fname.endswith(".json"):
        image_id = os.path.splitext(fname)[0]
        image_path = os.path.join(image_dir, image_id + ".png")
        json_path= os.path.join(anno_dir, image_id + ".json")
        
        if not os.path.exists(image_path):
            os.remove(json_path)
