#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
from typing import Tuple, List, Optional
from PIL import Image, ImageDraw, ImageFont
import random
import numpy as np
import matplotlib.pyplot as plt

def _auto_to_xyxy(bbx: List[float], img_w: int, img_h: int) -> Optional[Tuple[float, float, float, float]]:
    """
    将任意 4 元素 bbx 转换为 (x1, y1, x2, y2)。
    兼容两种格式：
      1) [x, y, w, h]
      2) [x1, y1, x2, y2]
    通过是否超界来自动判断。
    """
    if not isinstance(bbx, list) or len(bbx) != 4:
        return None

    x, y, a, b = bbx

    # 假设格式1: [x, y, w, h]
    x2_w = x + a
    y2_h = y + b
    looks_like_wh = (a >= 0 and b >= 0 and x2_w <= img_w + 1 and y2_h <= img_h + 1)

    # 假设格式2: [x1, y1, x2, y2]
    looks_like_xyxy = (a >= x and b >= y and a <= img_w + 1 and b <= img_h + 1)

    # 优先选择更合理的一个
    if looks_like_wh and not looks_like_xyxy:
        x1, y1, x2, y2 = x, y, x2_w, y2_h
    elif looks_like_xyxy and not looks_like_wh:
        x1, y1, x2, y2 = x, y, a, b
    else:
        # 两者都可能/都不太像，做一个稳妥处理：若 (a,b) 很可能是右下角（更大）
        if a > x and b > y:
            x1, y1, x2, y2 = x, y, a, b
        else:
            x1, y1, x2, y2 = x, y, x2_w, y2_h

    # 清理与裁剪
    x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(float(img_w), x2), min(float(img_h), y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)

def _color_for_label(label: str) -> Tuple[int, int, int]:
    """为每个标签生成稳定的颜色"""
    random.seed(hash(label) & 0xFFFFFFFF)
    # 避免过亮/过暗
    r = random.randint(60, 230)
    g = random.randint(60, 230)
    b = random.randint(60, 230)
    return (r, g, b)

def draw_annotations(image_path: str, anno_path: str, line_width: int = 3, font_size: int = 16) -> Image.Image:
    # 读图
    im = Image.open(image_path).convert("RGB")
    W, H = im.size

    # 读 JSON
    with open(anno_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    bbs = data.get("bbs", [])
    draw = ImageDraw.Draw(im)

    # 尝试载入系统字体（如果不可用，退回到默认）
    font = None
    try:
        # 下面路径仅示例，Windows/Linux/Mac 可能不同，可自行替换为常用中文字体
        # 常见可用：Arial.ttf 或者 NotoSansCJK、SimHei、PingFang 等
        # 这里先尝试不指定字体，让 PIL 用默认字体（英文效果更好）
        font = ImageFont.load_default()
        if font_size != 16:  # 如果用户指定了更大字号，尝试 truetype
            # 退而求其次，尝试一个等宽字体；若不可用会抛异常
            font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except:
        font = ImageFont.load_default()

    for item in bbs:
        label = str(item.get("label", "Unknown"))
        bbx = item.get("bbx", None)
        if not bbx:
            continue

        box = _auto_to_xyxy(bbx, W, H)
        if box is None:
            continue

        x1, y1, x2, y2 = box
        color = _color_for_label(label)

        # 画框（用多次画线实现更粗的边）
        for k in range(line_width):
            draw.rectangle([x1 - k, y1 - k, x2 + k, y2 + k], outline=color)

        # 画标签背景 + 文本
        text = label
        text_w, text_h = draw.textbbox((0, 0), text, font=font)[2:]  # (x0,y0,x1,y1) -> w,h
        pad = 4
        bg_x1, bg_y1 = x1, max(0, y1 - text_h - 2 * pad)
        bg_x2, bg_y2 = x1 + text_w + 2 * pad, bg_y1 + text_h + 2 * pad
        draw.rectangle([bg_x1, bg_y1, bg_x2, bg_y2], fill=color)
        draw.text((bg_x1 + pad, bg_y1 + pad), text, fill=(255, 255, 255), font=font)

    return im

def parse_args():
    p = argparse.ArgumentParser(
        description="可视化 JSON 标注到图片上（支持 bbx=[x,y,w,h] 或 [x1,y1,x2,y2]）"
    )
    p.add_argument("--image", help="输入图片路径")
    p.add_argument("--anno", help="对应 annotation 的 JSON 文件路径")
    p.add_argument("--save", default=None, help="保存路径（如 output.png），不填则不保存")
    p.add_argument("--show", action="store_true", default=True, help="是否弹窗显示结果（默认仅保存或静默）")
    p.add_argument("--line-width", type=int, default=3, help="框线粗细")
    p.add_argument("--font-size", type=int, default=16, help="标签字体大小")
    return p.parse_args()

def main():
    args = parse_args()

    ##########
    ## 900
    img = r"D:\Codefield\Python\PupilDetection\data\xinge_jpg\10\298905.jpg"
    ann = r"D:\Codefield\Python\PupilDetection\data\xinge_jpg\metadataXG\anotations\298905.json"

    ## mouse
    # img = r"D:\Codefield\Python\PupilDetection\data\xinge_jpg\10\61810.jpg"
    # ann = r"D:\Codefield\Python\PupilDetection\data\xinge_jpg\metadataXG\anotations\61810.json"

    img = r"D:\Codefield\Python\PupilDetection\data\xinge_jpg\10\56048.jpg"
    ann = r"D:\Codefield\Python\PupilDetection\data\xinge_jpg\metadataXG\anotations\56048.json"

    ## num == 0
    img = r"D:\Codefield\Python\PupilDetection\data\xinge_jpg\12\549584.jpg"
    ann = r"D:\Codefield\Python\PupilDetection\data\xinge_jpg\metadataXG\anotations\549584.json"

    ## num == 3
    img = r"D:\Codefield\Python\PupilDetection\data\xinge_jpg\6\493802.jpg"
    ann = r"D:\Codefield\Python\PupilDetection\data\xinge_jpg\metadataXG\anotations\493802.json"
    ##########

    args.image = img
    args.anno = ann    

    if not os.path.isfile(args.image):
        raise FileNotFoundError(f"找不到图片: {args.image}")
    if not os.path.isfile(args.anno):
        raise FileNotFoundError(f"找不到 JSON: {args.anno}")

    im = draw_annotations(args.image, args.anno, args.line_width, args.font_size)

    if args.save:
        im.save(args.save)
        print(f"✅ 已保存: {args.save}")

    if args.show or not args.save:
        # 若没有保存，默认给用户看一下
        try:
            plt.figure()
            plt.imshow(np.array(im))
            plt.axis('off')
            plt.title("Annotated")
            plt.show()  # 会阻塞，直到你关闭窗口
        except Exception as e:
            print("⚠️ 无法弹窗显示（可能是无图形界面环境）。已完成绘制。", e)

if __name__ == "__main__":
    main()
