# 🕊️ PigeonEye AI: 信鸽虹膜分析系统

> **专业综合实践 - 课程设计**

   

> *"这里有一些信鸽的虹膜和血统的数据，试着找出它们之间的羁绊吧。"*

本项目通过计算机视觉技术，利用信鸽的虹膜图像来分析其血统归属。项目采用 **"Python 训练 + Android 部署"** 的全栈架构，分为目标检测（定位虹膜）和特征提取（血统比对）两个核心阶段，并最终落地为一款可用的 Android 应用。

-----

## 📥 下载体验
[点击这里下载最新 Android APK](https://github.com/jiafeng-yan/PigeonEye-AI/releases/latest)

## 📖 课设概要

### 核心功能

1.  **1:1 血统比对**：拍摄或输入两个虹膜，通过计算特征向量的余弦相似度，判定是否为同一品种。
2.  **1:N 血统搜索**：输入一个虹膜，从本地数据库中检索最相似的已知品种，返回 Top-N 匹配结果。

### 关键技术栈

  * **目标检测 (Localization)**: YOLOv8n (检测与定位虹膜区域)
  * **特征提取 (Recognition)**: ResNet18 + Metric Learning (Triplet Loss)
  * **端侧部署 (Deployment)**: ONNX Runtime for Android (Quantized Inference)
  * **数据处理**: 自动标注 (Pseudo-labeling) + 人机回环 (Human-in-the-Loop)

-----

## 🛠️ Stage 0: Environment Setup

确保安装了带有 GPU 支持的 PyTorch 环境。

```bash
conda create -n iris_detection python=3.10 -y
conda activate iris_detection
pip install --upgrade pip
pip install -r python-backend/requirements.txt
```

-----

## 🚀 Stage 1: Detection Model Training

**目标**：训练一个轻量级模型（YOLOv8n），从整图中精准定位虹膜区域。
**工作流**：采用半监督学习（Semi-supervised Learning）与主动学习（Active Learning）相结合的迭代范式。

**工作目录**: `python-backend/stage1/scripts`

1.  **Data Preparation**: 将原始 JSON 标注转换为 YOLO 格式。
    ```bash
    python 1_prepare_data.py
    ```
2.  **Base Model Training**: 使用初始标注数据微调 YOLOv8n。
    ```bash
    python 2_train_v1.py
    ```
3.  **Pseudo-labeling**: 使用 V1 模型对 2万+ 未标注数据生成伪标签。
    ```bash
    python 3_pseudo_labeling.py
    ```
4.  **Human-in-the-Loop**: 使用 Label Studio 进行人工核验与修正。
    ```bash
    label-studio start
    ```
5.  **Final Training**: 使用全量清洗数据训练最终模型 `detector_v2.pt`。
    ```bash
    python 4_train_model.py
    ```
6.  **Export**: 导出为 ONNX 格式以便移动端部署。
    ```bash
    python 5_export_model.py  # Export to ONNX
    ```

-----

## 🧬 Stage 2: Feature Extraction Model Training

**目标**：训练一个能够将虹膜图像映射为 128维 特征向量的深度网络。

**工作目录**: `python-backend/stage2/scripts`

1.  **Preprocessing**: 基于 Stage 1 的检测结果，裁剪出纯净的虹膜图像并进行归一化处理。
    ```bash
    python 1_crop_and_normalize.py
    ```
2.  **Dataset Construction**: 构建用于度量学习的三元组 (Anchor, Positive, Negative)。
    ```bash
    python 2_build_triplets.py
    ```
3.  **Metric Learning**: 使用 Triplet Loss 训练 ResNet，使同血统特征聚集，异血统特征排斥。
    ```bash
    python 3_train_recognition.py
    ```
4.  **Export**: 导出为 ONNX 格式以便移动端部署。
    ```bash
    python 4_export_model.py  # Export to ONNX
    ```
5.  **Database Generation**: 构建真实血统特征数据库 (`bloodline_db.json`)。
    ```bash
    python 5_build_gallery_json.py
    ```

-----

## 📱 Stage 3: Android Application Development

**目标**：构建 Android 应用，集成 ONNX Runtime，实现离线实时的虹膜分析。

**工作目录**: `android-app`

### 1\. 核心依赖

由于 TFLite 在 Android 15 (16KB Page Size) 上的兼容性问题，本项目最终迁移至 **ONNX Runtime**。

```groovy
dependencies {
    // Inference Engine
    implementation 'com.microsoft.onnxruntime:onnxruntime-android:1.18.0'
    
    // Camera & UI
    implementation "androidx.camera:camera-core:1.3.0"
    implementation 'com.google.android.material:material:1.11.0'
}
```

### 2\. 核心架构 (Pipeline)

  * **Input**: CameraX RGBA Stream (1080p+)
  * **Step 1 (Scan)**: 裁剪屏幕中心正方形 -\> Resize 640x640 -\> **YOLOv8 (ONNX)** -\> 获得检测框。
  * **Step 2 (Interact)**: 用户点击屏幕上的检测框 -\> 锁定当前帧 -\> 裁剪目标虹膜。
  * **Step 3 (Analysis)**: Resize 224x224 -\> Normalize -\> **ResNet (ONNX)** -\> 生成 128维向量。
  * **Step 4 (Match)**: 计算与本地数据库 (`assets/bloodline_db.json`) 的余弦相似度 -\> 输出结果。

-----

## 💡 Design Philosophy & Engineering Decisions

### 设计哲学与工程权衡

在本项目从算法到产品的落地过程中，我们做出了一个关键的交互设计决策：**放弃全量的“多目标同时分析”，转而采用“中心聚焦（Center Focus）”策略。**

**1. 为什么不让 AI 自动分析屏幕内所有的鸽子？**
虽然我们的后端模型（YOLO）完全具备同时检测多个目标的能力，但在移动端落地时，我们发现：

  * **场景悖论**：信鸽血统分析是精细操作，用户通常一次只关注一只鸽子。并不存在“手持多只鸽子同时分析”的真实场景。
  * **UI 噪音**：在狭小的手机屏幕上同时展示多个目标的复杂血统信息（相似度、ID、置信度），会导致信息过载，不仅无法提供便利，反而制造了困惑。
  * **算力瓶颈**：检测（Detection）是低成本的，但识别（Recognition）是昂贵的。对每一帧的每一个目标都运行 ResNet 特征提取，会导致手机发热、掉帧，严重影响体验。

**2. 我们的解决方案：“所见即所得”的中心聚焦**
我们借鉴了微信扫码与 Google Lens 的交互逻辑：

  * **视觉全知**：在预览流中，标记出**所有**检测到的虹膜（展示模型的感知能力）。
  * **按需计算**：
      * **扫描态**：仅进行轻量级的 YOLO 检测。
      * **交互态**：用户通过**物理移动**将目标置于屏幕中心，或通过**点击**选中目标。
      * **分析态**：仅对用户关注的“那一只”进行高算力的特征提取与数据库比对。

**这一决策体现了技术服务于产品的理念：在保留技术先进感的同时，通过合理的交互设计，实现了算力节约与用户体验的双赢。**

-----

### 👨‍💻 Author & Contributors

  * **Project Lead**: 闫家锋 - 中央财经大学 信息学院
  * **Co-Pilot**: Gemini - AI Assistant & Thought Partner