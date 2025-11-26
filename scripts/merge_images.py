import os
import shutil

# === 配置区 ===
# 12个源文件夹路径（可以改成你自己的）
source_dirs = [
    f'D:/Codefield/Python/PupilDetection/data/{i}' for i in range(1, 13)
]

# 集中保存的目标文件夹
target_dir = r"D:/Codefield/Python/PupilDetection/data/images"

# === 逻辑区 ===
os.makedirs(target_dir, exist_ok=True)

count = 0
for src_dir in source_dirs:
    if not os.path.exists(src_dir):
        print(f"⚠️ 源目录不存在：{src_dir}")
        continue

    for file in os.listdir(src_dir):
        if file.lower().endswith(".jpg"):
            src_path = os.path.join(src_dir, file)
            base, ext = os.path.splitext(file)
            dst_path = os.path.join(target_dir, file)

            # 如果目标中已存在同名文件，则自动加编号
            i = 1
            while os.path.exists(dst_path):
                dst_path = os.path.join(target_dir, f"{base}_{i}{ext}")
                i += 1

            shutil.copy2(src_path, dst_path)
            count += 1

print(f"✅ 共复制 {count} 张图片到 {target_dir}")
