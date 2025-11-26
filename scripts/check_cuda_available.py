import torch
import platform
import os

# 检查NVIDIA驱动（通过CUDA）
# os.system("nvidia-smi") # 这会在控制台打印驱动信息

print(f"--- 诊断开始 ---")
print(f"Python 版本: {platform.python_version()}")
print(f"PyTorch 版本: {torch.__version__}")

print("\n--- CUDA 检查 ---")
is_available = torch.cuda.is_available()
print(f"PyTorch 能否检测到 CUDA?  👉 {is_available}")

if is_available:
    print(f"检测到的 CUDA 版本 (PyTorch 内置): {torch.version.cuda}")
    print(f"GPU 设备数量: {torch.cuda.device_count()}")
    print(f"当前 GPU 设备索引: {torch.cuda.current_device()}")
    print(f"当前 GPU 设备名称: {torch.cuda.get_device_name(0)}")
else:
    print("\n--- ❌ 严重错误 ❌ ---")
    print("PyTorch 无法找到你的 GPU。")
    print("这 99% 是因为你安装了 '仅CPU' 版本的 PyTorch。")
    print("请按如下方式强制重新安装 'GPU' 版本的 PyTorch:")
    print("\n1. 激活你的虚拟环境 (source .venv/bin/activate 或 conda activate ...)")
    print("2. 运行以下命令 (以 CUDA 12.1 为例):")
    print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
    print("\n(如果你的 NVIDIA 驱动较旧, 可能需要 cu118，请自行调整)")

print("\n--- 诊断结束 ---")