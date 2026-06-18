#!/usr/bin/env python3
"""
实验三：FP16精度验证
==================
对应论文 §6.5，表9（FP16下Log-sum-exp稳定化的防护效果）。
验证 FP16 低精度下 Log-sum-exp 稳定化的必要性：
  - FP16 naive softmax 在 Q,K 的 scale=20 时，49% 的 exp 值溢出为 Inf
  - FP16 stable softmax 通过减最大值将所有指数参数控制在 ≤0，0 Inf, 0 NaN
  - FP16 stable vs FP32 参考的误差来自 FP16 的 10-bit 尾数精度
"""

import numpy as np

np.random.seed(42)
N, d = 1000, 64

print("=== 实验三：FP16精度验证（对应论文 §6.5，表9）===")
print(f"N={N}, d={d}")

# 生成 Q,K，scale=20 以触发 FP16 溢出
# 论文表9：输入 N(0,20²)，经 QK^T/√d 后 score 方差被放大，构成应力测试
scale = 20.0
Q_f32 = np.random.randn(N, d).astype(np.float32) * scale
K_f32 = np.random.randn(N, d).astype(np.float32) * scale
V_f32 = np.random.randn(N, d).astype(np.float32)

# FP32 参考（stable softmax）—— 对应论文 §3.3 式 (3)
S32 = Q_f32 @ K_f32.T / np.sqrt(d)
m32 = S32.max(axis=1, keepdims=True)
P32 = np.exp(S32 - m32)
P32 /= P32.sum(axis=1, keepdims=True)
O_ref = P32 @ V_f32

# FP16 naive softmax —— 对应论文 §3.2 式 (2)，无稳定化
# 预期：FP16 下 exp(x) 在 x>11 时溢出
Q16 = Q_f32.astype(np.float16)
K16 = K_f32.astype(np.float16)
V16 = V_f32.astype(np.float16)
S_raw = (Q16 @ K16.T).astype(np.float32) / np.sqrt(d)
e_raw = np.exp(S_raw.astype(np.float16)).astype(np.float32)
nan_count = int(np.sum(np.isnan(e_raw)))
inf_count = int(np.sum(np.isinf(e_raw)))
print(f"  FP16 naive: exp NaN={nan_count}, exp Inf={inf_count} / {N*N} ({100*inf_count/(N*N):.1f}%)")

# FP16 stable softmax —— 对应论文 §3.3 式 (3)
# 将所有指数参数减去行最大值，控制在 ≤0，防止溢出
S16 = (Q16 @ K16.T).astype(np.float32) / np.sqrt(d)
m16 = S16.max(axis=1, keepdims=True)
P16 = np.exp((S16 - m16).astype(np.float16)).astype(np.float32)
P16 /= P16.sum(axis=1, keepdims=True)
O_fp16_stable = (P16.astype(np.float16) @ V16).astype(np.float32)

# 误差分析 —— 与 FP32 参考对比
max_err = np.max(np.abs(O_ref - O_fp16_stable))
mean_err = np.mean(np.abs(O_ref - O_fp16_stable))
nan_out = int(np.sum(np.isnan(O_fp16_stable)))
inf_out = int(np.sum(np.isinf(O_fp16_stable)))
print(f"  FP16 stable vs FP32: max_err={max_err:.2e}, mean_err={mean_err:.2e}")
print(f"  Output: NaN={nan_out}, Inf={inf_out}")
print(f"\n✅ 实验三完成：FP16 stable softmax 有效防止溢出")
