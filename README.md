<p align="center">
  <img src="assets/logo.png" width="350">
</p>

# SARship-det: SAR Image Ship Detection

[English](#english) | [中文](#chinese)

---

<a name="english"></a>
## English

**SARship-det** is a deep learning and traditional computer vision pipeline for ship detection in SAR (Synthetic Aperture Radar) imagery. Built on YOLOX, it targets small-to-medium ship targets typically found in maritime surveillance datasets like **SSDD** and **RSDD-SAR**.

This project serves as a course design in remote sensing object detection and is open-sourced as a reference implementation for two paradigms:

| Method | Pipeline | Key File |
|--------|----------|----------|
| **YOLOX** (deep) | End-to-end anchor-free detector | `exps/example/custom/nano.py`, `exps/example/custom/yolox_s.py` |
| **HOG+SVM** (classical) | Sliding window + image pyramid + NMS | `svm.py` |

### Results

**YOLOX-Nano** trained on RSDD-SAR (single class: ship), CPU inference:

| Metric | Value |
|--------|-------|
| AP@[0.50:0.95] | **60.3%** (best: **61.3%**) |
| AP@0.50 | **95.7%** |
| AP@0.75 | **71.7%** |
| Inference time (CPU) | ~51 ms/image |

### Quick Start

#### 1. Installation

```bash
git clone https://github.com/nonsensechamber/SARship_det.git
cd SARship_det
pip install -r requirements.txt
pip install -e .
```

#### 2. Dataset Preparation

Organize your SAR dataset in COCO format under `datasets/`:

```
datasets/SSDD/
├── annotations/
│   ├── train.json
│   ├── test_offshore.json
│   └── test_inshore.json
└── images/
    ├── 0001.jpg
    ├── 0002.jpg
    ...
```

Set the environment variable (or edit `exps/example/custom/nano.py`):

```bash
export SSDD_DATA_DIR=/path/to/your/SSDD
```

**Supported datasets:**
- [SSDD](https://github.com/TianwenZhang817/SSDD) — SAR Ship Detection Dataset
- [RSDD-SAR](https://github.com/wenhuitan/RSDD-SAR) — Rotated Ship Detection Dataset

> If your labels are in YOLO format, use `python YOLO2COCO.py` to convert.

#### 3. Download Pretrained Weights

Download the COCO-pretrained YOLOX-Nano backbone from the [official YOLOX release](https://github.com/Megvii-BaseDetection/YOLOX/releases):

```bash
wget https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth
```

#### 4. Training

```bash
# YOLOX-Nano on SSDD/RSDD (CPU training supported)
python tools/train.py -f exps/example/custom/nano.py -b 2 -d 0

# YOLOX-S
python tools/train.py -f exps/example/custom/yolox_s.py -b 2 -d 0
```

#### 5. Inference

```bash
# Image
python tools/demo.py image -f exps/example/custom/nano.py \
    -c YOLOX_outputs/nano/best_ckpt.pth --path /path/to/sar_image.png \
    --conf 0.3 --nms 0.65 --device cpu

# Video
python tools/demo.py video -f exps/example/custom/nano.py \
    -c YOLOX_outputs/nano/best_ckpt.pth --path /path/to/video.mp4 \
    --conf 0.3 --nms 0.65 --device cpu --save_result
```

#### 6. HOG+SVM Baseline

```bash
# Train the SVM
python svm.py train --ships_dir /path/to/positive_patches \
                    --nons_dir /path/to/negative_patches \
                    --model_path svm_ship_detector.pkl

# Detect ships
python svm.py detect --sar_image /path/to/sar_image.png \
                     --model_path svm_ship_detector.pkl \
                     --save_result output.png
```

### Utilities

- `YOLO2COCO.py` — Convert YOLO-format labels to COCO JSON
- `test.py` — Visualize COCO annotations on images

### Project Structure

```
SARship_det/
├── exps/example/custom/    # Custom experiment configs (nano, yolox_s)
├── yolox/                  # YOLOX core (modified: CIoU loss, CPU support)
├── tools/                  # Training, eval, demo scripts
├── svm.py                  # HOG+SVM classical baseline
├── YOLO2COCO.py            # Label format converter
├── test.py                 # Annotation visualizer
├── YOLOX_outputs/          # Training artifacts (gitignored)
├── datasets/               # Dataset symlinks (gitignored)
└── requirements.txt
```

### License

This project is licensed under the [Apache License 2.0](LICENSE), inheriting from YOLOX.

### Acknowledgments

- [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) — The base detection framework
- [SSDD](https://github.com/TianwenZhang817/SSDD) — SAR ship detection dataset
- [RSDD-SAR](https://github.com/wenhuitan/RSDD-SAR) — Rotated SAR ship dataset

---

<a name="chinese"></a>
## 中文

**SARship-det** 是一个基于深度学习和传统计算机视觉的 SAR（合成孔径雷达）图像船舶检测项目。以 YOLOX 为深度检测框架，针对 SSDD 和 RSDD-SAR 等海事监控数据集中的中小船舶目标。

本项目为遥感目标检测课程设计，现开源供参考。包含两条技术路线：

| 方法 | 技术路线 | 核心文件 |
|------|----------|----------|
| **YOLOX**（深度学习） | 端到端 Anchor-free 检测器 | `exps/example/custom/nano.py`, `exps/example/custom/yolox_s.py` |
| **HOG+SVM**（传统方法） | 滑动窗口 + 图像金字塔 + NMS | `svm.py` |

### 实验结果

**YOLOX-Nano** 在 RSDD-SAR 数据集上的训练结果（单类别 ship，CPU 推理）：

| 指标 | 数值 |
|------|------|
| AP@[0.50:0.95] | **60.3%**（最优: **61.3%**） |
| AP@0.50 | **95.7%** |
| AP@0.75 | **71.7%** |
| CPU 推理时间 | ~51 ms/张 |

### 快速开始

#### 1. 安装

```bash
git clone https://github.com/nonsensechamber/SARship_det.git
cd SARship_det
pip install -r requirements.txt
pip install -e .
```

#### 2. 数据集准备

将 SAR 数据集按 COCO 格式组织到 `datasets/` 目录下：

```
datasets/SSDD/
├── annotations/
│   ├── train.json
│   ├── test_offshore.json
│   └── test_inshore.json
└── images/
    ├── 0001.jpg
    ├── 0002.jpg
    ...
```

设置环境变量（或直接修改 `exps/example/custom/nano.py` 中的路径）：

```bash
export SSDD_DATA_DIR=/path/to/your/SSDD
```

**支持的数据集：**
- [SSDD](https://github.com/TianwenZhang817/SSDD) — SAR 船舶检测数据集
- [RSDD-SAR](https://github.com/wenhuitan/RSDD-SAR) — 旋转框 SAR 船舶数据集

> 如果你的标注是 YOLO 格式，先用 `python YOLO2COCO.py` 转换成 COCO 格式。

#### 3. 下载预训练权重

从 [YOLOX 官方发布页](https://github.com/Megvii-BaseDetection/YOLOX/releases) 下载 COCO 预训练的 YOLOX-Nano 骨干网络：

```bash
wget https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth
```

#### 4. 训练

```bash
# YOLOX-Nano（支持纯 CPU 训练）
python tools/train.py -f exps/example/custom/nano.py -b 2 -d 0

# YOLOX-S
python tools/train.py -f exps/example/custom/yolox_s.py -b 2 -d 0
```

#### 5. 推理

```bash
# 单张图像
python tools/demo.py image -f exps/example/custom/nano.py \
    -c YOLOX_outputs/nano/best_ckpt.pth --path /path/to/sar_image.png \
    --conf 0.3 --nms 0.65 --device cpu

# 视频
python tools/demo.py video -f exps/example/custom/nano.py \
    -c YOLOX_outputs/nano/best_ckpt.pth --path /path/to/video.mp4 \
    --conf 0.3 --nms 0.65 --device cpu --save_result
```

#### 6. HOG+SVM 传统基线

```bash
# 训练 SVM
python svm.py train --ships_dir /path/to/positive_patches \
                    --nons_dir /path/to/negative_patches \
                    --model_path svm_ship_detector.pkl

# 检测
python svm.py detect --sar_image /path/to/sar_image.png \
                     --model_path svm_ship_detector.pkl \
                     --save_result output.png
```

### 工具脚本

- `YOLO2COCO.py` — YOLO 标注格式转 COCO JSON
- `test.py` — COCO 标注可视化

### 项目结构

```
SARship_det/
├── exps/example/custom/    # 自定义实验配置 (nano, yolox_s)
├── yolox/                  # YOLOX 核心（修改：CIoU 损失、CPU 训练支持）
├── tools/                  # 训练/评估/推理脚本
├── svm.py                  # HOG+SVM 传统方法基线
├── YOLO2COCO.py            # 标注格式转换工具
├── test.py                 # 标注可视化工具
├── YOLOX_outputs/          # 训练产物（已 gitignore）
├── datasets/               # 数据集软链接（已 gitignore）
└── requirements.txt
```

### 致谢

- [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) — 基础检测框架（Apache 2.0）
- [SSDD](https://github.com/TianwenZhang817/SSDD) — SAR 船舶检测数据集
- [RSDD-SAR](https://github.com/wenhuitan/RSDD-SAR) — 旋转框 SAR 船舶数据集

### 许可证

本项目基于 [Apache License 2.0](LICENSE)，继承自 YOLOX。
