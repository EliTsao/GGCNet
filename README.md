# GGCNet

GGCNet（Geometry-Guided Calibration Network）是一个面向少样本目标检测（Few-Shot Object Detection, FSOD）的 Detectron2 项目实现。项目在 Faster R-CNN / ResNet-101 框架上加入几何引导与分类校准机制，用于提升新类别样本极少时的检测效果。

## 主要特性

- **GPA（Geometric Prototype Adapter）**：几何原型适配模块，通过原型记忆库与相似度加权方式辅助边框回归。
- **ACC（Adaptive Classification Calibrator）**：自适应分类校准模块，基于冻结的 CLIP ViT-B/32 图像编码器构建支持集 key-value cache，在测试阶段校准分类分数。
- **GDL（Gradient Decoupling Layer）**：梯度解耦机制，用于控制 RPN 和 ROI Head 中不同分支的反向传播强度。
- 支持 **MS-COCO** 与 **PASCAL VOC** 少样本检测配置。

## 项目结构

```text
GGCNet/
├── configs/
│   ├── Base-RCNN.yaml
│   ├── coco/
│   │   ├── base.yaml
│   │   ├── fsod_10shot_seed0.yaml
│   │   └── gfsod_10shot_seed0.yaml
│   └── voc/
│       ├── base.yaml
│       ├── fsod_10shot_seed0.yaml
│       └── gfsod_10shot_seed0.yaml
├── ggcnet/
│   ├── config/          # 配置扩展
│   ├── data/            # COCO / VOC few-shot 数据集注册
│   ├── dataloader/      # 数据加载与 mapper
│   ├── engine/          # Trainer 与默认训练流程
│   ├── evaluation/      # COCO/VOC 评估与 ACC 校准
│   └── modeling/        # Backbone、RCNN、ROI Heads、GPA、GDL 等
├── main.py              # 训练与评估入口
├── requirements.txt
└── README.md
```

## 环境要求

推荐使用 Linux + Conda 环境。

- Python >= 3.7
- PyTorch >= 1.9
- torchvision 需与 PyTorch 版本匹配
- Detectron2
- OpenCV
- ftfy

示例环境：

```bash
conda create -n ggcnet python=3.7 -y
conda activate ggcnet
```

安装 PyTorch（CUDA 11.1 示例）：

```bash
pip install torch==1.9.1+cu111 torchvision==0.10.1+cu111 torchaudio==0.9.1 \
  -f https://download.pytorch.org/whl/torch_stable.html
```

安装 Detectron2：

```bash
python -m pip install detectron2 -f \
  https://dl.fbaipublicfiles.com/detectron2/wheels/cu111/torch1.9/index.html
```

安装项目依赖：

```bash
pip install -r requirements.txt
```

> 如果你的 CUDA / PyTorch 版本不同，请到 Detectron2 官方文档选择对应 wheel。

## 数据集准备

项目默认从当前工作目录下的 `datasets/` 读取 COCO、VOC 以及 few-shot split 文件。建议目录结构如下：

```text
datasets/
├── coco/
│   ├── trainval2014/
│   ├── val2014/
│   └── annotations/
├── cocosplit/
│   ├── datasplit/
│   │   ├── trainvalno5k.json
│   │   └── 5k.json
│   └── seed0/
│       └── full_box_10shot_*_trainval.json
├── VOC2007/
│   ├── Annotations/
│   ├── ImageSets/
│   └── JPEGImages/
├── VOC2012/
│   ├── Annotations/
│   ├── ImageSets/
│   └── JPEGImages/
└── vocsplit/
    └── seed0/
        └── box_10shot_*_train.txt
```

其中：

- COCO few-shot split 在代码中默认读取 `datasets/cocosplit/seed{seed}/`。
- VOC few-shot split 在代码中默认读取 `datasets/vocsplit/seed{seed}/`。
- 如果数据集不在项目根目录下，请修改数据注册路径或在项目根目录创建软链接：

```bash
ln -s /path/to/your/datasets datasets
```

## 配置说明

常用配置位于 `configs/`：

| 配置文件 | 说明 |
| --- | --- |
| `configs/coco/base.yaml` | COCO base 类训练 |
| `configs/coco/fsod_10shot_seed0.yaml` | COCO novel 类 10-shot 微调 |
| `configs/coco/gfsod_10shot_seed0.yaml` | COCO generalized few-shot 设置 |
| `configs/voc/base.yaml` | VOC base 类训练 |
| `configs/voc/fsod_10shot_seed0.yaml` | VOC novel 类 10-shot 微调 |
| `configs/voc/gfsod_10shot_seed0.yaml` | VOC generalized few-shot 设置 |

少样本微调配置中需要重点检查：

```yaml
MODEL:
  WEIGHTS: "/Path/to/Base/Pretrain/Weight"
OUTPUT_DIR: "/Path/to/Output/Dir"
```

请将 `MODEL.WEIGHTS` 改为第一阶段 base training 得到的模型权重路径，例如：

```yaml
MODEL:
  WEIGHTS: "checkpoints/coco/ggcnet/R-101-base/model_final.pth"
```

## 训练

### 1. COCO base training

```bash
python main.py \
  --num-gpus 1 \
  --config-file configs/coco/base.yaml
```

多卡训练示例：

```bash
python main.py \
  --num-gpus 4 \
  --config-file configs/coco/base.yaml
```

### 2. COCO few-shot fine-tuning

先修改 `configs/coco/fsod_10shot_seed0.yaml` 中的 `MODEL.WEIGHTS` 和 `OUTPUT_DIR`，然后运行：

```bash
python main.py \
  --num-gpus 1 \
  --config-file configs/coco/fsod_10shot_seed0.yaml
```

### 3. VOC base training

```bash
python main.py \
  --num-gpus 1 \
  --config-file configs/voc/base.yaml
```

### 4. VOC few-shot fine-tuning

先修改 `configs/voc/fsod_10shot_seed0.yaml` 中的 `MODEL.WEIGHTS` 和 `OUTPUT_DIR`，然后运行：

```bash
python main.py \
  --num-gpus 1 \
  --config-file configs/voc/fsod_10shot_seed0.yaml
```

## 评估

使用 `--eval-only` 进行评估：

```bash
python main.py \
  --num-gpus 1 \
  --config-file configs/coco/fsod_10shot_seed0.yaml \
  --eval-only \
  MODEL.WEIGHTS /path/to/model.pth
```

VOC 示例：

```bash
python main.py \
  --num-gpus 1 \
  --config-file configs/voc/fsod_10shot_seed0.yaml \
  --eval-only \
  MODEL.WEIGHTS /path/to/model.pth
```

## 常用命令行覆盖参数

Detectron2 支持在命令行末尾覆盖配置项，例如：

```bash
python main.py \
  --num-gpus 1 \
  --config-file configs/coco/fsod_10shot_seed0.yaml \
  SOLVER.BASE_LR 0.005 \
  SOLVER.MAX_ITER 3000 \
  OUTPUT_DIR checkpoints/coco/ggcnet/debug
```

恢复训练：

```bash
python main.py \
  --num-gpus 1 \
  --config-file configs/coco/base.yaml \
  --resume
```

## 关键配置项

### GPA

```yaml
MODEL:
  ROI_HEADS:
    GPA_ENABLE: True
    GPA_EMA_DECAY: 0.9
    GPA_BETA: 0.1
    GPA_BANK_CAPACITY: 500
    GPA_GEO_DIM: 5
```

### ACC

```yaml
TEST:
  ACC_ENABLE: True
  ACC_ALPHA: 0.5
  ACC_UPPER: 1.0
  ACC_LOWER: 0.05
  ACC_TEMPERATURE: 1.0
  ACC_CLIP_MODEL: "ViT-B/32"
```

ACC 会在测试阶段根据训练支持集构建 CLIP 特征缓存，并将检测器分类分数与缓存相似度分数融合：

```text
C_final = α * C_detector + (1 - α) * C_ACC
```

### GDL / 梯度解耦

```yaml
MODEL:
  RPN:
    ENABLE_DECOUPLE: True
    BACKWARD_SCALE: 0.0
  ROI_HEADS:
    ENABLE_DECOUPLE: True
    BACKWARD_SCALE: 0.01
```

`BACKWARD_SCALE` 用于控制反向传播时的梯度缩放强度。

## 常见问题

### 1. `AttributeError: module 'distutils' has no attribute 'version'`

可尝试降低 setuptools 版本：

```bash
pip install setuptools==59.5.0
```

### 2. 找不到 COCO / VOC 数据集

确认当前运行目录下存在 `datasets/`，或创建软链接：

```bash
ln -s /path/to/datasets datasets
```

### 3. few-shot split 文件找不到

检查以下目录是否存在对应 seed 和 shot 文件：

```text
datasets/cocosplit/seed0/
datasets/vocsplit/seed0/
```

例如 COCO 10-shot 需要类似文件：

```text
full_box_10shot_<class>_trainval.json
```

VOC 10-shot 需要类似文件：

```text
box_10shot_<class>_train.txt
```

### 4. CLIP 模型下载失败

ACC 默认使用 `ViT-B/32`。首次运行时可能需要联网下载 CLIP 权重。如果环境无法联网，请提前准备 CLIP 权重或关闭 ACC：

```yaml
TEST:
  ACC_ENABLE: False
```

## 致谢

本项目基于以下开源项目和方法实现：

- [Detectron2](https://github.com/facebookresearch/detectron2)
- [DeFRCN](https://github.com/er-muyue/DeFRCN)
- [CLIP](https://github.com/openai/CLIP)

## License

请查看项目中的 `LICENSE` 文件。
