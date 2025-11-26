# python-backend/stage1/scripts/6_onnx_to_tflite.py
import os
import shutil
from pathlib import Path
import subprocess

# --- 配置 ---
# 这里指向日志中显示的那个已经生成好的 ONNX 文件路径
# ONNX_MODEL_PATH = Path("stage1/runs/detector_v1_train2/weights/best.onnx").resolve()
ONNX_MODEL_PATH = Path("stage2/runs/pigeon_recognition.onnx").resolve()
OUTPUT_FOLDER = ONNX_MODEL_PATH.parent / "tflite_model"

def main():
    if not ONNX_MODEL_PATH.exists():
        print(f"❌ 错误: 找不到 ONNX 文件: {ONNX_MODEL_PATH}")
        print("请检查路径，或确认上一步导出是否真的生成了 ONNX 文件。")
        return

    print(f"🔍 发现 ONNX 模型: {ONNX_MODEL_PATH}")
    print(f"🚀 开始转换为 TFLite (使用 onnx2tf)...")

    # 准备输出目录
    if OUTPUT_FOLDER.exists():
        shutil.rmtree(OUTPUT_FOLDER)
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    # 调用 onnx2tf 命令行工具
    # -i: 输入模型
    # -o: 输出文件夹
    # -osd: 尝试覆盖动态形状 (对 Android 很重要)
    # -co: 尝试优化常量
    cmd = [
        "onnx2tf",
        "-i", str(ONNX_MODEL_PATH),
        "-o", str(OUTPUT_FOLDER),
        "-osd", # 覆盖模型输出形状，有时能解决 TFLite 里的维度问题
        # "-v"    # 详细模式
    ]

    try:
        subprocess.run(cmd, check=True)
        
        # 转换完成后，onnx2tf 会在文件夹里生成 _float32.tflite 或 _float16.tflite
        print("\n✅ 转换命令执行完毕！")
        print(f"📂 请检查输出文件夹: {OUTPUT_FOLDER}")
        print("你应该能在那里面找到 .tflite 文件。")
        
        # 尝试自动重命名并提取 FP16 模型 (如果有)
        generated_files = list(OUTPUT_FOLDER.glob("*.tflite"))
        for f in generated_files:
            print(f"  -> 生成文件: {f.name}")

    except subprocess.CalledProcessError as e:
        print(f"\n❌ 转换失败: {e}")
    except FileNotFoundError:
        print("\n❌ 错误: 未找到 'onnx2tf' 命令。请确保你运行了 'pip install onnx2tf'。")

if __name__ == "__main__":
    main()


# # 安装最新版 TensorFlow, onnx2tf 和 onnx
# 这会自动下载适配 Windows 的最新二进制包，避免编译错误
# conda create -n converter python=3.10 -y
# conda activate converter
# pip install tensorflow onnx2tf onnx sng4onnx onnxsim -i https://pypi.tuna.tsinghua.edu.cn/simple