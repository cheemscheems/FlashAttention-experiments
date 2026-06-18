# FlashAttention 数值分析实验

## 脚本说明

- `run_experiments.py` — 主实验脚本，包含实验一、二、四的所有代码。运行：`python3 run_experiments.py`
- `generate_figures.py` — 生成论文中的图1（误差vs N）和图2（block size vs时间）
- `实验三_FP16精度验证/experiment_3_fp16.py` — 独立的FP16精度验证脚本

## 实验与代码对应

| 实验 | 脚本 | 函数 |
|------|------|------|
| 实验一：Softmax数值稳定性 | `run_experiments.py` | `experiment_1_softmax_stability()` |
| 实验二：Online Softmax等价性 | `run_experiments.py` | `experiment_2_equivalence()` |
| 实验三：FP16精度验证 | `实验三_FP16精度验证/experiment_3_fp16.py` | 独立脚本 |
| 实验四：Block Size影响 | `run_experiments.py` | `experiment_4_block_size()` |
| 图1/图2 | `generate_figures.py` | 独立脚本 |

## 环境要求

- Python 3.13+
- NumPy 2.3+
- （可选）PyTorch 2.6+ 用于 GPU 参考对比
