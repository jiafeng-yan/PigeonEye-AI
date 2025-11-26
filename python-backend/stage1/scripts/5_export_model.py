# scripts/5_export_model.py
from ultralytics import YOLO

# --- 用户配置 ---
# FINAL_MODEL_PATH = "../runs/detector_v2_final/weights/best.pt"
FINAL_MODEL_PATH = "../runs/detector_v1_train2/weights/best.pt"
IMG_SIZE = 640 # 必须和你训练时一致
OUTPUT_FORMAT = "tflite" # "tflite", "ncnn", "onnx"
# OUTPUT_FORMAT = "onnx"

def main():
    print(f"加载最终模型: {FINAL_MODEL_PATH}")
    model = YOLO(FINAL_MODEL_PATH)
    
    print(f"开始导出为 {OUTPUT_FORMAT} 格式...")
    
    # 导出
    # int8=True: 开启 INT8 量化，这会极大压缩模型并加速推理
    #          但你需要在导出时提供一个校准数据集 (data=...)
    # half=True: 导出为 FP16 (半精度)
    
    # 方案 A: 导出 TFLite (FP16)
    if OUTPUT_FORMAT == "tflite":
        model.export(
            format="tflite",
            imgsz=IMG_SIZE,
            half=True, # 使用 FP16
            name="detector_v2_fp16"
        )
        print("TFLite (FP16) 导出完成。")

        # 方案 B: 导出 TFLite (INT8 量化)
        # 警告: INT8 量化需要校准数据，指向你的 v2 yaml 文件
        # model.export(
        #     format="tflite",
        #     imgsz=IMG_SIZE,
        #     int8=True,
        #     data="../yolo_dataset_v2/dataset_v2.yaml",
        #     name="detector_v2_int8"
        # )
        # print("TFLite (INT8) 导出完成。")

    # 方案 C: 导出 NCNN
    elif OUTPUT_FORMAT == "ncnn":
        model.export(
            format="ncnn",
            imgsz=IMG_SIZE,
            half=True, # NCNN 推荐使用 FP16
            name="detector_v2_ncnn_fp16"
        )
        print("NCNN 导出完成。")
        
    # 方案 D: 导出 ONNX
    elif OUTPUT_FORMAT == "onnx":
        model.export(
            format="onnx",
            imgsz=IMG_SIZE,
            # simplify=True 会调用 onnxsim 对计算图进行简化，
            # 去除冗余算子。这对移动端部署至关重要！
            simplify=True, 
            # opset=12 是兼容性很好的版本 (Android NNAPI 等通常支持 11-13)
            opset=12,
            # dynamic=False 确保输入尺寸固定为 640x640，
            # 这对 Android 部署通常更稳定，不易报错。
            dynamic=False 
        )
        print("ONNX 导出完成。")

        import onnx
        from onnx_tf.backend import prepare
        # 加载ONNX模型
        onnx_model = onnx.load(FINAL_MODEL_PATH[:-2] + "onnx")
        # 转换为TensorFlow格式并保存
        tf_rep = prepare(onnx_model)
        tf_rep.export_graph(FINAL_MODEL_PATH[-10])
        print("TensorFlow格式导出完成。")

        import tensorflow as tf
        # 加载SavedModel并进行转换
        converter = tf.lite.TFLiteConverter.from_saved_model(FINAL_MODEL_PATH[-10])
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS
        ]
        tflite_model = converter.convert()
        # 保存.tflite文件
        with open("model.tflite", "wb") as f:
            f.write(tflite_model)
        print("TFLite格式导出完成。")
        
    else:
        print(f"不支持的格式: {OUTPUT_FORMAT}")

if __name__ == "__main__":
    main()

# pip install tensorflow-addons==0.18.0
# pip install onnx==1.10.2
# pip install onnx-tf==1.10

# pip install onnxruntime-gpu==1.10
# pip install onnxopset==15