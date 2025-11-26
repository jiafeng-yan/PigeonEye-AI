# scripts/1_prepare_data.py
import json
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import shutil
import yaml

# --- 用户配置 ---
# 假设你的类别只有一个: "iris" (信鸽虹膜)
# 在YOLO中, 它的 class_id 就是 0
# CLASSES = {"iris": 0}  # 假设你的标注label叫 "iris"，如果不是，请修改
LABEL_NAME = "eye"    # 对应你JSON中的 "label" 字段值

# 输入路径
ANNOTATIONS_DIR = Path("../../../data/metadataXG/annotations")
IMAGES_DIR = Path("../../../data/images") # 假设所有图片都在这里

# 输出路径 (YOLOv1 数据集)
DATASET_V1_DIR = Path("../yolo_dataset_v1")
IMG_OUT_DIR = DATASET_V1_DIR / "images"
LBL_OUT_DIR = DATASET_V1_DIR / "labels"

# --- 辅助函数 ---
def convert_bbox_to_yolo(img_width, img_height, bbx):
    """
    将 [x1, y1, x2, y2] 格式转换为 YOLO 格式
    (x_center_norm, y_center_norm, width_norm, height_norm)
    """
    x1, y1, x2, y2 = bbx
    w = x2 - x1
    h = y2 - y1
    x_center = x1 + w / 2
    y_center = y1 + h / 2
    
    x_center_norm = x_center / img_width
    y_center_norm = y_center / img_height
    width_norm = w / img_width
    height_norm = h / img_height
    
    return x_center_norm, y_center_norm, width_norm, height_norm

def process_annotation(json_file):
    """
    读取单个JSON文件并返回YOLO格式的字符串列表
    """
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    img_width = data['weidth'] # 注意README中的拼写
    img_height = data['height']
    img_name = data['img']
    
    yolo_labels = []
    
    for bbox in data['bbs']:
        # if bbox['label'] == LABEL_NAME:
            # class_id = CLASSES[LABEL_NAME]
            class_id = 0
            bbx = bbox['bbx']
            
            yolo_coords = convert_bbox_to_yolo(img_width, img_height, bbx)
            
            yolo_labels.append(
                f"{class_id} {yolo_coords[0]} {yolo_coords[1]} {yolo_coords[2]} {yolo_coords[3]}"
            )
            
    return img_name, yolo_labels

# --- 主逻辑 ---
def main():
    # 1. 创建输出目录
    os.makedirs(IMG_OUT_DIR / "train", exist_ok=True)
    os.makedirs(IMG_OUT_DIR / "val", exist_ok=True)
    os.makedirs(LBL_OUT_DIR / "train", exist_ok=True)
    os.makedirs(LBL_OUT_DIR / "val", exist_ok=True)
    
    # 2. 获取所有json标注文件
    json_files = list(ANNOTATIONS_DIR.glob("*.json"))
    print(f"找到 {len(json_files)} 个标注文件。")
    
    # 3. 划分训练集和验证集 (80/20 比例)
    train_files, val_files = train_test_split(json_files, test_size=0.2, random_state=42)
    
    file_splits = {
        "train": train_files,
        "val": val_files
    }
    
    all_image_paths = list(IMAGES_DIR.glob("**/*.jpg")) # 假设是.jpg, 你可能需要调整
    image_path_map = {p.name: p for p in all_image_paths}
    print(f"找到 {len(image_path_map)} 张原始图片。")

    # 4. 处理并保存文件
    for split_name, files in file_splits.items():
        print(f"处理 {split_name} 数据集...")
        for json_file in tqdm(files):
            try:
                img_name, yolo_labels = process_annotation(json_file)
                
                # 找到原始图片路径
                if img_name not in image_path_map:
                    print(f"警告：找不到图片 {img_name}，跳过 {json_file.name}")
                    continue
                
                original_img_path = image_path_map[img_name]
                
                # 定义输出路径
                label_filename = Path(img_name).with_suffix(".txt").name
                label_out_path = LBL_OUT_DIR / split_name / label_filename
                img_out_path = IMG_OUT_DIR / split_name / img_name
                
                # 写入 .txt 标注文件
                with open(label_out_path, 'w') as f:
                    f.write("\n".join(yolo_labels))
                    
                # 复制图片文件 (用复制，避免破坏原始数据)
                shutil.copy(original_img_path, img_out_path)
                
            except Exception as e:
                print(f"处理 {json_file.name} 时出错: {e}")

    # 5. 创建 dataset.yaml 文件
    yaml_content = {
        "path": str(DATASET_V1_DIR.resolve()), # YOLO需要绝对路径
        "train": "images/train",
        "val": "images/val",
        "names": {
            0: LABEL_NAME
        }
    }
    
    yaml_path = DATASET_V1_DIR / "dataset.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False)
        
    print(f"成功创建 v1 数据集在: {DATASET_V1_DIR}")
    print(f"YAML 配置文件已保存到: {yaml_path}")

if __name__ == "__main__":
    main()