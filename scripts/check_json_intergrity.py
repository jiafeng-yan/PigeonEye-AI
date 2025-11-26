"""
检查json文件的完整性：是否bbs-label全为‘eye’，是否有对应bbx，是否有label
"""
import os
import json
from collections import defaultdict
import io
import sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# os.chdir("..") # 切换到上一级文件夹

def analyze_json_labels(folder_path):
    label_stats = defaultdict(lambda: {"count": 0, "has_bbx": 0, "no_bbx": 0})

    for filename in os.listdir(folder_path):
        if filename.endswith(".json"):
            file_path = os.path.join(folder_path, filename)
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                # if "img_w" not in data or "img_h" not in data:
                #     print(f"⚠️ 文件 {filename} 中缺少 img_w 或 img_h")
                if "bbs" in data and isinstance(data["bbs"], list):
                    if len(data['bbs']) != 1:
                        print(f"⚠️ 文件 {filename} 中的 bbs 数量不是 1: {len(data['bbs'])}")
                    for item in data["bbs"]:
                        label = item.get("label", "Unknown")
                        if label != 'eye':
                            print(f"⚠️ 文件 {filename} 中的 label 不是 eye: {label}")
                        bbx = item.get("bbx")
                        label_stats[label]["count"] += 1
                        if bbx and isinstance(bbx, list) and len(bbx) > 0:
                            label_stats[label]["has_bbx"] += 1
                        else:
                            label_stats[label]["no_bbx"] += 1
            except Exception as e:
                print(f"⚠️ 读取文件 {filename} 时出错: {e}")

    # 打印结果
    print("\n统计结果：")
    print(f"{'Label':<20}{'总数':<10}{'有bbx':<10}{'无bbx':<10}")
    print("-" * 50)
    for label, stats in label_stats.items():
        print(f"{label:<20}{stats['count']:<10}{stats['has_bbx']:<10}{stats['no_bbx']:<10}")

if __name__ == "__main__":
    # folder = input("请输入要分析的文件夹路径：").strip()
    folder = '../data/xinge_jpg/metadataXG/anotations'
    analyze_json_labels(folder)
