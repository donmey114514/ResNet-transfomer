# ResNet + Transformer 手写数学公式识别系统

本项目提供一套可训练、可评估、可推理的手写数学公式识别基线系统，模型结构为：

- **视觉编码器**：ResNet-18（可替换）
- **序列解码器**：Transformer Decoder
- **任务形式**：图像到 LaTeX 序列生成

## 目录结构

```text
graduate/
├── checkpoint/          # 训练保存的模型权重
├── data/                # 原始数据与标注
├── dataset/             # 数据处理模块
├── model/               # 模型结构模块
├── results/             # 推理与评估结果
├── script/              # 训练/评估/推理脚本
└── utils/               # 工具函数
```

## 数据格式

推荐使用 `jsonl`：

```json
{"image": "images/0001.png", "formula": "\\frac { a } { b }"}
```

文件约定：

- `data/train_labels.jsonl`
- `data/val_labels.jsonl`
- `data/test_labels.jsonl`

> `image` 支持相对路径（相对 `data/`）。

## 快速开始

1. 安装依赖

```bash
pip install -r graduate/requirements.txt
```

2. 构建词表

```bash
python graduate/script/prepare_data.py \
  --train-labels graduate/data/train_labels.jsonl \
  --vocab-out graduate/data/vocab.json
```

3. 训练

```bash
python graduate/script/train.py \
  --train-labels graduate/data/train_labels.jsonl \
  --val-labels graduate/data/val_labels.jsonl \
  --vocab-path graduate/data/vocab.json \
  --data-root graduate/data \
  --save-dir graduate/checkpoint
```

4. 评估

```bash
python graduate/script/eval.py \
  --checkpoint graduate/checkpoint/best.pt \
  --test-labels graduate/data/test_labels.jsonl \
  --vocab-path graduate/data/vocab.json \
  --data-root graduate/data
```

5. 推理

```bash
python graduate/script/infer.py \
  --checkpoint graduate/checkpoint/best.pt \
  --vocab-path graduate/data/vocab.json \
  --image graduate/data/images/demo.png
```

## 说明

- 默认 tokenizer 使用空格分词，输入标注建议提前进行 LaTeX token 化。
- 该基线适合作为课程设计/毕业设计起点，可继续加入：
  - Beam Search
  - Label Smoothing
  - 混合精度训练
  - Swin/ViT 编码器
