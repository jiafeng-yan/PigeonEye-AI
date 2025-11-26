# scripts/4_train_v2.py
from ultralytics import YOLO

def main():
    # 1. 同样从 yolov8n.pt 开始，或者从 M1 (best.pt) 继续训练
    #    从头开始 (yolov8n.pt) 更稳妥，因为数据分布已改变
    model = YOLO("yolov8n.pt") 
    
    # 2. 指向你合并后的 v2 数据集
    dataset_yaml_path = "../yolo_dataset_v2/dataset_v2.yaml"
    
    print("开始训练最终模型 v2...")
    
    # 3. 开始训练 (可以增加 epoch，因为数据更多了)
    model.train(
        data=dataset_yaml_path,
        epochs=10, # 数据量大了，可以多训练几轮
        imgsz=640,
        batch=-1,
        project="../runs",
        name="detector_v2_final" # 新的保存名称
    )
    
    print("模型 v2 训练完成。")
    print("最终模型保存在: ../runs/detector_v2_final/weights/best.pt")

if __name__ == "__main__":
    main()