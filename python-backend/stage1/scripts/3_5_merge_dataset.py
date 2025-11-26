import os
import shutil
import random
from pathlib import Path
from tqdm import tqdm
import yaml

# --- 配置 ---
# 1. V1 数据集路径 (优先级最高 - 黄金数据, 包含 images 和 labels)
DATASET_V1_DIR = Path("../yolo_dataset_v1")

# 2. Label Studio 导出路径 (V2 - 只有 labels)
#    假设这里面全是 .txt 文件 (或者在 labels/ 子文件夹下)
LABEL_STUDIO_LABELS_DIR = Path("../../../data/label_studio_export_unzipped/labels") 

# 3. 图片根目录 (V2 的图片来源)
#    脚本会递归查找这个目录下的所有图片
IMAGE_ROOT = Path("../../../data/images")

# 4. 最终输出路径
DATASET_FINAL_DIR = Path("../yolo_dataset_v2")

# 5. 验证集比例
VAL_RATIO = 0.2

def main():
    # 0. 检查路径
    if not IMAGE_ROOT.exists():
        raise FileNotFoundError(f"未找到图片根目录: {IMAGE_ROOT.resolve()}")
    
    # 1. 准备输出目录
    for split in ['train', 'val']:
        os.makedirs(DATASET_FINAL_DIR / 'images' / split, exist_ok=True)
        os.makedirs(DATASET_FINAL_DIR / 'labels' / split, exist_ok=True)
    
    unique_samples = {}

    print("--- 步骤 0: 建立图片索引 ---")
    # 因为 IMAGE_ROOT 可能很大，我们先扫描一遍建立索引，避免每次都去查找
    # 格式: { "123.jpg": Path(".../data/images/folder1/123.jpg") }
    image_map = {}
    print(f"正在递归扫描图片库: {IMAGE_ROOT} ...")
    # 支持 jpg, jpeg, png 等常见格式
    raw_images = list(IMAGE_ROOT.glob("**/*.jpg")) + \
                 list(IMAGE_ROOT.glob("**/*.jpeg")) + \
                 list(IMAGE_ROOT.glob("**/*.png"))
    
    for p in raw_images:
        image_map[p.name] = p
        
    print(f"索引构建完成，共找到 {len(image_map)} 张原始图片。")

    print("\n--- 步骤 A: 加载 V2 (Label Studio Labels) ---")
    # 遍历导出目录下的所有 .txt 文件
    v2_labels = list(LABEL_STUDIO_LABELS_DIR.glob("**/*.txt"))
    # 排除 classes.txt
    v2_labels = [p for p in v2_labels if p.name != "classes.txt"]
    
    print(f"找到 V2 标签文件: {len(v2_labels)} 个")
    
    v2_count = 0
    missing_img_count = 0
    
    for label_path in tqdm(v2_labels, desc="Mapping V2 Labels"):
        # 推断图片文件名: 123.txt -> 123.jpg
        # 注意: 这里假设图片主要是 jpg。如果后缀不统一，需要尝试匹配。
        # 更稳健的方法是利用 stem (文件名不含后缀)
        file_stem = label_path.stem # "123"
        
        # 在 image_map 中查找对应的图片
        # 我们尝试匹配 "123.jpg", "123.png" 等
        found_img_path = None
        
        # 简单策略：先尝试 .jpg
        target_name_jpg = file_stem + ".jpg"
        if target_name_jpg in image_map:
            found_img_path = image_map[target_name_jpg]
        else:
            # 如果没找到，尝试在 map 里找 stem 匹配的 (稍慢一点，但在字典里也很快)
            # 这里为了效率，如果你确定全是 jpg，可以省略这一步
            pass 

        if found_img_path:
            unique_samples[found_img_path.name] = {
                "img_path": found_img_path, # 来自 IMAGE_ROOT
                "label_path": label_path,   # 来自 LS Export
                "source": "V2"
            }
            v2_count += 1
        else:
            # 只有标签没有图？这通常不应该发生
            # print(f"警告: 找不到标签 {label_path.name} 对应的图片")
            missing_img_count += 1

    print(f"V2 加载成功: {v2_count} 对 (缺失图片: {missing_img_count})")

    print("\n--- 步骤 B: 加载 V1 (Golden Data) 并覆盖 ---")
    # V1 数据集通常是完整的（图片在 yolo_dataset_v1/images 中）
    v1_images = list(DATASET_V1_DIR.glob("**/*.jpg"))
    print(f"正在扫描 V1 数据: {len(v1_images)} 张")
    
    overwrite_count = 0
    
    for img_path in tqdm(v1_images, desc="Merging V1"):
        img_name = img_path.name
        
        # 寻找 V1 label
        parent_dir = img_path.parent.name # 'train' or 'val'
        label_path = DATASET_V1_DIR / "labels" / parent_dir / img_path.with_suffix(".txt").name
        
        final_label = label_path if label_path.exists() else None
        
        if img_name in unique_samples:
            overwrite_count += 1
            
        # 覆盖写入
        unique_samples[img_name] = {
            "img_path": img_path,      # 来自 V1 目录
            "label_path": final_label, # 来自 V1 目录
            "source": "V1"
        }

    print(f"合并统计: V1 覆盖了 {overwrite_count} 个 V2 的样本。")
    print(f"最终数据集总数: {len(unique_samples)}")

    print("\n--- 步骤 C: 复制文件 ---")
    all_items = list(unique_samples.values())
    random.shuffle(all_items)
    
    split_idx = int(len(all_items) * (1 - VAL_RATIO))
    train_items = all_items[:split_idx]
    val_items = all_items[split_idx:]
    
    def copy_batch(items, split_name):
        for item in tqdm(items, desc=f"Gen {split_name}"):
            src_img = item['img_path']
            src_lbl = item['label_path']
            
            dst_img = DATASET_FINAL_DIR / 'images' / split_name / src_img.name
            dst_lbl = DATASET_FINAL_DIR / 'labels' / split_name / src_img.with_suffix(".txt").name
            
            shutil.copy2(src_img, dst_img)
            
            if src_lbl and src_lbl.exists():
                shutil.copy2(src_lbl, dst_lbl)
            else:
                # 创建空标签 (背景)
                with open(dst_lbl, 'w') as f:
                    pass

    copy_batch(train_items, 'train')
    copy_batch(val_items, 'val')

    # 生成配置
    dataset_yaml = {
        'path': str(DATASET_FINAL_DIR.resolve()),
        'train': 'images/train',
        'val': 'images/val',
        'names': {0: 'eye'} 
    }
    
    with open(DATASET_FINAL_DIR / 'dataset_v2.yaml', 'w') as f:
        yaml.dump(dataset_yaml, f, sort_keys=False)

    print(f"\n✅ 完成！请使用 {DATASET_FINAL_DIR / 'dataset_v2.yaml'} 进行训练。")

if __name__ == "__main__":
    main()