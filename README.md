# AIM: Activation-Informed Merging

基于激活信息引导的模型合并（Activation-Informed Merging）实验项目。

## 项目概述

本项目研究如何利用校准数据的激活信息来改进合并后的大语言模型（LLM）和视觉模型的质量。核心思想是：通过分析基座模型和专家模型在前向传播中的激活模式，识别出重要的参数通道并加以保护，从而在合并多个专家模型能力的同时减少灾难性遗忘。

### 主要方法

| 方法 | 描述 |
|------|------|
| **AIM** | 基于基座模型激活的通道级重要性，对合并后的参数更新进行加权松弛 |
| **Dual-AIM** | 同时考虑基座激活、专家支持和专家间冲突，计算更精细的通道有效重要性 |
| **Layer-wise Omega** | 根据每层的激活集中度、支持度和冲突度，自适应调整合并强度 |

### 合并策略

- **Task Arithmetic (TA)**: 简单任务向量相加
- **TIES**: 修剪低幅值参数、解决符号冲突后合并
- **DARE**: 随机丢弃后重缩放，与 TA/TIES 结合使用

## 使用的原始模型

本项目涉及三个模型系列：**TinyLlama**（文本 LLM）、**Qwen2.5**（文本 LLM）和 **CLIP**（视觉模型）。所有模型均从 Hugging Face Hub 下载。

### 1. TinyLlama-1.1B 系列

保存路径：`tinyllama_models/`

| 简称 | Hugging Face 仓库 | 类型 | 大小 |
|------|-------------------|------|------|
| `base` | [TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T](https://huggingface.co/TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T) | 基础预训练模型（中间 checkpoint） | ~8.8G |
| `chat` | [TinyLlama/TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) | 对话/指令微调 | ~4.4G |
| `mathcode` | [TinyLlama/TinyLlama_v1.1_math_code](https://huggingface.co/TinyLlama/TinyLlama_v1.1_math_code) | 数学+代码专家模型 | ~4.4G |
| `slerp` | [arirajuns/TinyLlama-1.1B-Slerp-v1](https://huggingface.co/arirajuns/TinyLlama-1.1B-Slerp-v1) | SLERP 合并社区模型 | ~4.4G |
| `ta` | [appvoid/dot-v2.0](https://huggingface.co/appvoid/dot-v2.0) | Task Arithmetic 合并社区模型 (DOT v2.0) | ~4.4G |

**模型角色**：
- `base` — 所有 TinyLlama 合并实验的基座模型
- `chat` — 对话/指令跟随能力
- `mathcode` — 数学推理与代码生成能力
- `slerp`、`ta` — 社区合并基线，用于对比

### 2. Qwen2.5-1.5B 系列

保存路径：`models/pure_init/`

| 简称 | Hugging Face 仓库 | 类型 | 大小 |
|------|-------------------|------|------|
| `base` | [Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) | 基础预训练模型 | ~3.1G |
| `instruct` | [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | 指令微调模型 | ~3.1G |
| `coder` | [Qwen/Qwen2.5-Coder-1.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B) | 代码专家模型 | ~3.1G |
| `math` | [Qwen/Qwen2.5-Math-1.5B](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B) | 数学专家模型 | ~3.1G |

**模型角色**：
- `base` — 所有 Qwen 合并实验的基座模型
- `instruct` — 指令跟随/对话能力
- `coder` — 代码生成能力
- `math` — 数学推理能力

### 3. CLIP ViT-B/32

保存路径：`models/clip_merge/`

| 简称 | Hugging Face 仓库 | 类型 | 大小 |
|------|-------------------|------|------|
| `base` | [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32) | CLIP ViT-B/32 基础模型 (OpenAI) | ~600M |
| `eurosat` | [tanganke/clip-vit-base-patch32_eurosat](https://huggingface.co/tanganke/clip-vit-base-patch32_eurosat) | 在 EuroSAT（卫星图像）上微调的专家 | ~600M |
| `gtsrb` | [tanganke/clip-vit-base-patch32_gtsrb](https://huggingface.co/tanganke/clip-vit-base-patch32_gtsrb) | 在 GTSRB（交通标志）上微调的专家 | ~600M |
| `dtd` | [tanganke/clip-vit-base-patch32_dtd](https://huggingface.co/tanganke/clip-vit-base-patch32_dtd) | 在 DTD（纹理）上微调的专家 | ~600M |

**模型角色**：
- `base` — CLIP 合并实验的基座模型（提供 text encoder + logit_scale 等）
- `eurosat`、`gtsrb`、`dtd` — 三个视觉专家模型，各自在特定图像分类任务上微调

### 下载模型

```bash
# 下载全部 3 个系列、共 13 个模型（约 32G）
python scripts/download_models.py

# 只下载某个系列
python scripts/download_models.py --family tinyllama
python scripts/download_models.py --family qwen
python scripts/download_models.py --family clip

# 指定系列中的特定模型
python scripts/download_models.py --family qwen --model base math
python scripts/download_models.py --family tinyllama --model chat mathcode

# 使用代理（默认 127.0.0.1:7897）
python scripts/download_models.py --proxy http://127.0.0.1:7897

# 直连（不使用代理）
python scripts/download_models.py --no-proxy
```

> **注意**: 脚本会自动清除 `HF_ENDPOINT` 环境变量（如 `hf-mirror.com`），因为镜像站的 CDN 可能无法正常下载大文件。

## 项目结构

```
AIM/
├── README.md                          # 项目说明
├── requirements.txt                   # Python 依赖
├── .gitignore                         # Git 忽略配置
├── docs/
│   └── experiment_hyperparameter_audit.md  # 超参数审计文档
├── scripts/
│   ├── download_models.py              # 模型统一下载脚本 (TinyLlama/Qwen/CLIP)
│   ├── merge/                         # 模型合并脚本
│   │   ├── task_arithmetic.py         # Task Arithmetic 合并
│   │   ├── task_arithmetic_dare.py    # DARE + Task Arithmetic 合并
│   │   ├── ties.py                    # TIES 合并
│   │   ├── ties_aim.py                # TIES + AIM 合并
│   │   ├── dare_ta_aim.py             # DARE + TA + AIM 合并
│   │   ├── dare_ties.py               # DARE + TIES 合并
│   │   ├── dare_ties_aim.py           # DARE + TIES + AIM 合并
│   │   └── merge_three_experts.py     # 三专家合并
│   ├── aim/                           # AIM 后处理脚本
│   │   ├── aim_standard.py            # 标准 AIM 后处理（单一 omega）
│   │   ├── aim_clip.py                # CLIP 模型的标准 AIM 后处理
│   │   ├── aim_layerwise.py           # AIM + 逐层 Omega（无 Dual 专家模式）
│   │   ├── dual_aim_full.py           # Dual-AIM + 逐层 Omega（完整方法）
│   │   └── dual_aim_clip.py           # CLIP 模型的 Dual-AIM + 逐层 Omega
│   └── eval/                          # 评估脚本
│       ├── eval_qwen.py               # Qwen 模型评估
│       ├── eval_tinyllama.py          # TinyLlama 模型评估
│       ├── eval_clip.py               # CLIP 模型评估
│       ├── eval_aim_models.py         # AIM 模型评估（支持断点续传）
│       └── test_merge.py              # 合并模型快速测试
├── notebooks/                         # Jupyter Notebook
│   ├── 01_download_models.ipynb       # 模型下载
│   ├── 02_calculate_hv.ipynb          # HyperVolume 计算
│   ├── 03_calculate_clip.ipynb        # CLIP 指标计算与可视化
│   └── 04_postprocess_metrics.ipynb   # 后处理指标对比分析
├── results/                           # 实验结果
│   ├── qwen_eval/                     # Qwen 评估结果
│   ├── qwen_eval_v1/                  # Qwen 评估结果 v1
│   ├── clip_merge_eval/               # CLIP 合并评估结果
│   └── tinyllama_hv_core_eval/        # TinyLlama HV 评估结果
├── models/                            # 模型文件 (gitignored)
└── logs/                              # 运行日志 (gitignored)
```

## 实验环境

- Python 3.10+
- PyTorch 2.x
- CUDA (推荐)

### 安装依赖

```bash
pip install -r requirements.txt
```

## 使用流程

### 1. 模型合并

```bash
# Task Arithmetic 合并
python scripts/merge/task_arithmetic.py

# TIES + AIM 合并
python scripts/merge/ties_aim.py
```

### 2. AIM 后处理

```bash
# 标准 AIM（单一 omega）
python scripts/aim/aim_standard.py

# Dual-AIM + 逐层 Omega（完整方法）
python scripts/aim/dual_aim_full.py

# AIM + 逐层 Omega（无 Dual 专家）
python scripts/aim/aim_layerwise.py

# CLIP 模型版本
python scripts/aim/aim_clip.py
python scripts/aim/dual_aim_clip.py
```

### 3. 模型评估

```bash
# Qwen 模型评估
python scripts/eval/eval_qwen.py

# AIM 模型批量评估（支持断点续传）
python scripts/eval/eval_aim_models.py
```

### 4. 结果分析

使用 `notebooks/` 目录下的 Jupyter Notebook 进行指标计算和可视化分析。

## 关键超参数

详细的超参数审计参见 [docs/experiment_hyperparameter_audit.md](docs/experiment_hyperparameter_audit.md)。

| 参数 | 推荐值 | 作用 |
|------|--------|------|
| `AIM_OMEGA` | 0.2 ~ 0.6 | 基础松弛强度（越小保护越强） |
| `LAMBDA_BASE` | 1.00 | 基座激活保护权重 |
| `LAMBDA_EXPERT` | 0.60 ~ 0.70 | 专家支持项权重 |
| `LAMBDA_CONFLICT` | 0.60 | 专家冲突项权重 |
| `OMEGA_BASE` | 0.20 ~ 0.40 | 逐层基础合并强度 |

## 实验结果

详细实验结果请查看 `results/` 目录下的 CSV/JSON 文件和各 Notebook 中的分析。

## License

本项目仅用于学术研究。
