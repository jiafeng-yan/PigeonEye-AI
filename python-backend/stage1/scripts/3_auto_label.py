# scripts/3_auto_label_ls.py
import json
import numpy as np
import os
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm
import cv2

# --- 用户配置 ---
# 1. 指向你训练好的 M1 模型
MODEL_V1_PATH = "../runs/detector_v1_train/weights/best.pt"

# 2. 指向你未标注的图片
UNLABELED_IMAGES_DIR = Path("../../../data/images")

# 3. 输出文件路径
OUTPUT_DIR = Path("../pseudolabels_for_review")
OUTPUT_JSON = OUTPUT_DIR / "ls_import_predictions.json"

# 4. 置信度阈值
CONF_THRESHOLD = 0.25 

# --- [新增] Label Studio 配置 ---
# LS 本地存储的访问前缀。
# 如果你在 LS 设置 -> Cloud Storage -> Local files 中添加了存储，
# 这里的路径通常是 "/data/local-files/?d=你的文件夹名/"。
# 假设你挂载后的文件夹叫 "images"，则保留默认即可。
# LOCAL_IMAGES = 'D:/Codefield/Python/PupilDetection/data/images/'
# IMAGE_URL_PREFIX = f"/data/local-files/?d={LOCAL_IMAGES}"
IMAGE_URL_PREFIX = "/data/local-files/?d=images"

# 对应 LS XML 配置中的 name 属性
# <RectangleLabels name="label" ...>
FROM_NAME = "label"
# <Image name="image" ...>
TO_NAME = "image"

# --- 主逻辑 ---
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"加载模型: {MODEL_V1_PATH}")
    model = YOLO(MODEL_V1_PATH)
    
    image_files = list(UNLABELED_IMAGES_DIR.glob("**/*.jpg")) 
    print(f"找到 {len(image_files)} 张未标注图片。")
    
    ls_tasks = [] # 用于存储 Label Studio 任务格式的数据
    
    print("开始进行自动标注并转换为 Label Studio 格式...")

    for img_path in tqdm(image_files):
        
        # --- 图片读取 (保持原有的鲁棒性) ---
        try:
            img_data = np.fromfile(str(img_path), dtype=np.uint8)
            img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
            if img is None:
                raise Exception(f"cv2.imdecode 返回 None")
        except Exception as e:
            print(f"\n警告: 无法读取图片 {img_path.name}。跳过。错误: {e}")
            continue
        
        # --- 预测 ---
        results = model.predict(source=img, conf=CONF_THRESHOLD, verbose=False)
        result = results[0] 
        img_name = img_path.name 
        
        # 获取图片尺寸 (用于坐标归一化计算)
        h_img, w_img = result.orig_shape 
        
        ls_results = [] # 存放当前图片的多个预测框
        
        for box in result.boxes:
            # 1. 获取像素坐标
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
            score = float(box.conf[0].cpu().numpy()) # 转为原生 float
            class_id = int(box.cls[0].cpu().numpy())
            class_name = model.names[class_id]
            
            # 2. [核心] 转换为 Label Studio 的百分比坐标 (0-100)
            # LS 使用 x, y (左上角), width, height
            x_pct = (x1 / w_img) * 100
            y_pct = (y1 / h_img) * 100
            w_pct = ((x2 - x1) / w_img) * 100
            h_pct = ((y2 - y1) / h_img) * 100
            
            # 3. 构造单个预测结果对象
            ls_results.append({
                "original_width": w_img,
                "original_height": h_img,
                "image_rotation": 0,
                "value": {
                    "x": x_pct,
                    "y": y_pct,
                    "width": w_pct,
                    "height": h_pct,
                    "rotation": 0,
                    "rectanglelabels": [class_name]
                },
                "id": f"{img_name}_{len(ls_results)}", # 临时ID，方便前端渲染
                "from_name": FROM_NAME,
                "to_name": TO_NAME,
                "type": "rectanglelabels",
                "score": score
            })
            
        # 4. 构造 Label Studio 任务对象
        # 只有当检测到物体时才保存，或者你可以选择即使没有物体也保存（方便确认空图）
        if ls_results: 
            task = {
                "data": {
                    # 拼接完整的访问路径
                    "image": f"{IMAGE_URL_PREFIX}{img_name}"
                },
                "predictions": [{
                    "model_version": "yolo_v1",
                    "score": 0.5, # 这里可以放整体图片的置信度，或者随便填
                    "result": ls_results
                }]
            }
            ls_tasks.append(task)

    # 5. 保存
    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(ls_tasks, f, indent=2, ensure_ascii=False)
        
    print(f"处理完成！")
    print(f"生成文件: {OUTPUT_JSON}")
    print(f"请确保 Label Studio 项目的 XML 配置中:\n"
          f"<RectangleLabels name=\"{FROM_NAME}\" ...>\n"
          f"<Image name=\"{TO_NAME}\" ...>")

if __name__ == "__main__":
    main()
