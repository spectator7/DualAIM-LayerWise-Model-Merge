# 实验超参数审计

本文档根据 `mytest` 中的实验脚本、`result` 中的评测结果和论文表格进行交叉核对。
由于本地未保存远程实验输出模型中的 `dual_aim_config.json` / `merge_config.json`，
部分曾被反复修改的脚本只能恢复“当前代码值”，不能百分之百证明每个远程模型运行时的值。

## 1. Dual-AIM 核心超参数

通道有效重要性为：

`I = clip(lambda_base * B - lambda_expert * S + lambda_conflict * C, 0, 1)`

当前完整 Dual-AIM 脚本中的默认设置如下。

| 参数 | Qwen / TinyLlama 默认值 | CLIP 表 4 最终值 | 作用 |
| --- | ---: | ---: | --- |
| `lambda_base` | 1.00 | 1.00 | 基座激活保护项权重 |
| `lambda_expert` | 0.70 | 0.60 | 专家激活支持项权重 |
| `lambda_conflict` | 0.60 | 0.60 | 专家间激活差异项权重 |
| `base_power` | 1.00 | 1.00 | 基座重要性幂次 |
| `support_power` | 1.00 | 1.00 | 专家支持项幂次 |
| `conflict_power` | 1.00 | 1.00 | 专家差异项幂次 |
| `importance_power` | 1.00 | 1.00 | 最终重要性幂次 |
| `expert_support_mode` | `max_positive_gap` | `max_positive_gap` | 取专家相对基座的最大正激活差 |

其中：

- `B` 是基座模型归一化后的平均绝对输入激活。
- `S = max_k ReLU(A_k - B)`。
- `C` 是多个专家归一化激活在专家维度上的标准差。
- 基座和所有专家在同一模块内使用共同最大值进行归一化。
- 所有幂次均设为 1，因此实验没有额外使用非线性变换。

Qwen 配置来自 `perform_dual_aim_layerwise.py`。TinyLlama 和 CLIP 的改进版实现采用相同
默认核心系数。CLIP 表 4 的 Ours 数据与
`lambda_expert=0.6, omega_base=0.2` 的结果逐项完全吻合，因此 CLIP 最终值可以确定。

## 2. 逐层 Omega 超参数

模块级基础强度为：

`omega_l = clip(omega_base + alpha*S_mean - beta*C_mean - gamma*rho, omega_min, omega_max)`

加入参数偏移后的有效强度为：

`omega_eff = clip(omega_l - eta*D, omega_min, omega_max)`

| 参数 | Qwen / TinyLlama 默认值 | CLIP 表 4 最终值 | 作用 |
| --- | ---: | ---: | --- |
| `omega_base` | 0.40 | 0.20 | 基础合并增量保留强度 |
| `omega_min` | 0.15 | 0.15 | Omega 下界 |
| `omega_max` | 0.75 | 0.75 | Omega 上界 |
| `alpha_support` | 0.20 | 0.20 | 模块平均专家支持的正向系数 |
| `beta_conflict` | 0.20 | 0.20 | 模块平均专家差异的负向系数 |
| `gamma_base_conc` | 0.15 | 0.15 | 基座激活集中度的负向系数 |
| `eta_delta_shift` | 0.10 | 0.10 | 参数相对偏移的负向系数 |
| `base_conc_topk_ratio` | 0.10 | 0.10 | 使用激活最高的前 10% 通道 |
| `base_conc_raw_clip` | 5.00 | 5.00 | 激活集中度原始比值截断上限 |
| `delta_shift_clip` | 1.00 | 1.00 | 参数相对偏移截断上限 |

最终松弛因子为：

`r = omega_eff + (1 - omega_eff) * (1 - I)`

最终权重为：

`W_final = W_base + r * (W_merged - W_base)`

## 3. AIM 对比方法

| 实验 | AIM Omega | 幂次 | 校准设置 |
| --- | ---: | ---: | --- |
| Qwen DARE-TA + AIM | 0.40 | 1.00 | Pile validation，256 个文本样本，block size 512 |
| TinyLlama AIM | 0.40 | 1.00 | Pile validation，256 个 2048-token block |
| CLIP 表 4 AIM | 0.30 | 1.00 | EuroSAT/GTSRB/DTD 各 256 张图像 |

CLIP 表 4 AIM 的五项数据与 `aim_ta_alpha0.5_omega0.3` 完全一致。当前
`perform_aim_clip.py` 中的 `AIM_OMEGA=0.60` 是脚本后续状态，不能用来描述论文表 4。

## 4. 校准数据与运行设置

### Qwen

- 数据集：`mit-han-lab/pile-val-backup`
- split：`validation`
- 随机种子：42
- 旧版完整 Dual-AIM 脚本：最多取 256 个文本样本，block size 为 512
- 激活统计精度：GPU 上使用 `bfloat16`
- 统计量：对所有 token 的输入激活绝对值按通道求平均
- 参数计算精度：`float32`
- 默认只处理线性层权重，跳过 embedding 和 norm

### TinyLlama

- 数据集和随机种子与 Qwen 相同
- AIM 主脚本：256 个 2048-token block
- 当前 NoDual 消融脚本：64 个 2048-token block
- 完整 DualAIM/FixedOmega 输出模型的配置文件未保存在本地，因此不能仅凭当前脚本
  严格证明它们运行时使用 64 还是 256 个 block
- 模型前向精度：`bfloat16`
- 参数计算精度：`float32`

### CLIP

- 校准任务：EuroSAT、GTSRB、DTD
- 每个任务随机抽取 256 张图像，共 768 张
- batch size：32
- seed：42
- worker：4
- 前向精度：`float16`
- 参数计算精度：`float32`
- 只处理视觉编码器中的线性层，不处理 embedding、norm 和文本编码器

## 5. 消融实验开关

| 论文名称 | `ENABLE_DUAL_AIM` | `ENABLE_LAYERWISE_OMEGA` | 含义 |
| --- | --- | --- | --- |
| AIM | 不使用专家统计 | 固定 AIM Omega | 仅使用基座激活 |
| NoDual_Ours | `False` | `True` | 无专家支持/差异项，仅保留逐层调节 |
| NoLayerWise_Ours / FixedOmega | `True` | `False` | 使用专家统计，但 Omega 固定 |
| Ours | `True` | `True` | 完整 Dual-AIM + 逐层 Omega |

当关闭 Dual-AIM 时，`S=C=0`，有效重要性退化为基座激活保护项。
当关闭逐层 Omega 时，所有模块直接使用 `omega_base`。

## 6. 初始模型合并参数

### Qwen DARE-TA

- 专家任务向量权重：每个专家均为 0.10
- DARE drop rate：0.05
- DARE rescale：开启，即保留更新除以 `1-drop_rate`
- DARE seed：42
- 权重载入/保存：`bfloat16`
- 合并累加：`float32`

### Qwen DARE-TIES

当前基线脚本设置为：

- DARE drop rate：0.30
- DARE rescale：开启
- DARE seed：42
- TIES density：0.30，即保留幅值最大的 30% 更新
- 专家权重：均为 1.00
- merged delta scale：0.10
- 合并计算：`float32`

`merge_qwen_dare_ties_aim.py` 当前保存的是某次 Math+Coder 实验状态：
drop rate 0.10、density 0.30、专家权重 `[1.0, 1.3]`、merge scale 0.15、
AIM Omega 0.25。它不能直接代表论文表 2 中所有组合的统一配置。

### 普通 TIES

- density：0.20
- 专家权重：均为 1.00
- merge scale：0.10
- 计算精度：`float32`

### CLIP

- 论文表 4 使用的初始 Task Arithmetic 模型为 `alpha=0.5`
- 表 4 Ours 使用 `lambda_expert=0.6, omega_base=0.2`
- 其余 Dual-AIM 和逐层 Omega 系数采用前述固定值

TinyLlama 初始 TA 模型的合并系数未保留在当前仓库脚本中，仅能确认模型路径为
`TinyLlama-dot-v2.0-TA`，不能可靠写出其 TA alpha。

## 7. 参数敏感性实验

CLIP 参数扫描明确设置为：

- `lambda_expert in {0.2, 0.6, 0.9}`
- `omega_base in {0.20, 0.30, 0.40, 0.55, 0.70}`
- 其余参数固定
- 共 3 x 5 = 15 组

最高平均准确率为：

- `lambda_expert=0.6, omega_base=0.2`
- 平均准确率 `68.1022%`

`lambda_expert=0.9, omega_base=0.3` 得到 `68.1020%`，与最优值非常接近。

Qwen 结果目录中还存在早期扫描模型：

- Lambda：0.3、0.7、1.5、1.10 等
- Omega：0.15、0.25、0.40、0.55、0.70

但生成这些模型的脚本已不在当前仓库中，且 `LAMBDA` 的完整定义没有随输出保存。
结合后续实现，它很可能对应专家支持权重，但论文中不应将这一点写成已完全确认的事实。

## 8. 评测参数

### Qwen

- 推理精度：`bfloat16`
- seed：42
- chat template：关闭
- HumanEval、MBPP、MMLU、MATH 使用完整评测
- GSM8K 限制为 500 条
- IFEval 限制为 300 条
- 生成采用 greedy decoding：`do_sample=False, temperature=0, top_p=1`

### TinyLlama

- HellaSwag：1000 条
- PIQA、ARC-Challenge、MBPP：完整评测
- GSM8K：300 条
- LAMBADA：1000 条
- MathQA 原计划 1000 条，但实际失败，论文最终使用其余六项任务

### CLIP

- SUN397、MNIST、EuroSAT、GTSRB、DTD 均使用完整 test split
- 论文表 4 报告五个任务准确率的算术平均

## 9. 建议写入论文的统一表述

可以写为：

> 对于 Qwen 和 TinyLlama 实验，Dual-AIM 中基座保护项、专家支持项和专家差异项的
> 权重分别设为 1.0、0.7 和 0.6；基础合并强度设为 0.4，并限制在 [0.15, 0.75]
> 区间。专家支持、专家差异、基座激活集中度和参数偏移的调节系数分别设为
> 0.2、0.2、0.15 和 0.1。基座激活集中度取激活最高的前 10% 通道进行计算，各统计量
> 的幂次均设为 1。CLIP 主实验根据参数敏感性结果将专家支持项权重设为 0.6、基础
> 合并强度设为 0.2，其余参数保持不变。

校准规模建议在最终提交前根据远程输出模型中的配置文件再核实一次，尤其是 TinyLlama
完整方法与两个消融模型是否使用了相同数量的 calibration blocks。
