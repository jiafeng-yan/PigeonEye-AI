# scripts/2_train_v1.py
from ultralytics import YOLO


def main():
    # 1. 加载一个预训练模型
    # yolov8n.pt 是最轻量的 Nano 模型
    model = YOLO("yolov8n.pt") 
    
    # 2. 定义数据集配置文件的路径
    dataset_yaml_path = "../yolo_dataset_v1/dataset.yaml"
    
    print("开始训练模型 v1...")
    
    # 3. 开始训练
    # data: 指向你的 .yaml 文件
    # epochs: 训练轮次，根据你的需求调整
    # imgsz: 图像大小，640 是常用值
    # batch: 批大小，根据你的显存调整，-1 为自动
    # project/name: 定义输出目录
    model.train(
        data=dataset_yaml_path,
        epochs=50,  # 初始可以设少一点，比如50，看效果
        imgsz=640,
        batch=-1,    # 自动调整 batch size
        project="../runs",
        name="detector_v1_train",
        device=0
    )
    
    print("模型 v1 训练完成。")
    print("最佳模型保存在: ../runs/detector_v1_train/weights/best.pt")

if __name__ == "__main__":
    main()