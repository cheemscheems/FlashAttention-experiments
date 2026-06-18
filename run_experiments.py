#!/usr/bin/env python3
"""
FlashAttention 数值稳定性实验
===============================
对照论文 §6 的四组实验，验证：
  - 实验一：Log-sum-exp 稳定化对 softmax 溢出/下溢的防护
  - 实验二：Online Softmax 分块 attention 与 full attention 的等价性
  - 实验四：Block size 对计算时间和数值误差的影响

每个函数标注了对应论文中的算法/公式和 FlashAttention 原论文的对应部分。
"""

import numpy as np
import time
import sys

# ==============================================================================
# 实现一：Naive Attention（无稳定化）
# 对应论文 §3.1 式 (1) / 算法 1
# FlashAttention 原论文 §2 的 Standard Attention Implementation
# ==============================================================================

def naive_softmax(x, axis=-1):
    """
    普通 softmax，无任何数值稳定化。
    对应论文 §3.2 式 (2): softmax(x_i) = e^{x_i} / Σ_j e^{x_j}
    FlashAttention 原论文中未使用——原论文默认使用 stable softmax。
    """
    e_x = np.exp(x)
    return e_x / np.sum(e_x, axis=axis, keepdims=True)


def naive_attention(Q, K, V):
    """
    标准 attention，显式物化 N×N 矩阵 S 和 P。
    对应论文 §3.1 式 (1): S=QK^T/√d, P=softmax(S), O=PV
    对应 FlashAttention 原论文 Algorithm 0（Standard Attention）。
    """
    d = Q.shape[1]
    S = Q @ K.T / np.sqrt(d)      # [N, N] — 论文图 1 左侧 S 矩阵
    P = naive_softmax(S, axis=-1)  # [N, N] — 论文图 1 左侧 P 矩阵
    O = P @ V                       # [N, d]
    return O


# ==============================================================================
# 实现二：Stable Attention（Log-sum-exp 稳定化）
# 对应论文 §3.3 式 (3)
# FlashAttention 原论文 §2 公式 (2)-(3) 的安全版本
# ==============================================================================

def stable_softmax(x, axis=-1):
    """
    Log-sum-exp 稳定化 softmax。
    对应论文 §3.3 式 (3): softmax(x_i) = e^{x_i - m} / Σ_j e^{x_j - m}, m = max x_j
    对应 FlashAttention 原论文 §2 的 "safe softmax"。
    """
    m = np.max(x, axis=axis, keepdims=True)
    e_x = np.exp(x - m)
    return e_x / np.sum(e_x, axis=axis, keepdims=True)


def stable_attention(Q, K, V):
    """
    使用 stable softmax 的标准 attention。
    对应论文 §3.3，式 (3)。
    FlashAttention 原论文中 Baseline Attention 的实际实现。
    """
    d = Q.shape[1]
    S = Q @ K.T / np.sqrt(d)
    P = stable_softmax(S, axis=-1)
    O = P @ V
    return O


# ==============================================================================
# 实现三：Blocked Online Attention（FlashAttention 机制复现）
# 对应论文 §4.2 命题 1 和算法 2
# FlashAttention 原论文 Algorithm 1 的机制复现（不等价于 CUDA kernel）
# ==============================================================================

def flash_attention_blocked(Q, K, V, B_r, B_c):
    """
    基于 Online Softmax 的分块 attention。

    对应论文：
      - §4.2 命题 1（Online Softmax 递推更新）
      - §4.2 式 (4)-(6): m_new, l_new, O_new 递推式
      - 算法 2（FlashAttention 分块计算伪代码）

    对应 FlashAttention 原论文：
      - Algorithm 1: FlashAttention forward pass
      - 第 3.2 节公式 (4)-(6): online softmax rescaling

    Q,K,V 按行分块（论文 §5.2 外/内循环结构）：
      - 外循环: Q 按 B_r 分块 → 对应 FlashAttention 原论文 Algorithm 1 outer loop (line 3)
      - 内循环: K,V 按 B_c 分块 → 对应 FlashAttention 原论文 Algorithm 1 inner loop (line 5)

    Online Softmax 状态变量（论文 §4.1）：
      - m: running max    → FlashAttention 原论文 line 7-8 的 m_i
      - l: running sum     → FlashAttention 原论文 line 9-10 的 l_i
      - O_block: running output → FlashAttention 原论文 line 11-12 的 o_i
    """
    N, d = Q.shape
    O = np.zeros((N, d), dtype=np.float32)

    for i in range(0, N, B_r):
        i_end = min(i + B_r, N)
        Q_block = Q[i:i_end]                           # [B_r, d] — 论文 §5.2 外循环 Q 分块

        # 初始化 Online Softmax 状态 — 论文 §4.1 状态定义
        m = np.full(i_end - i, -np.inf, dtype=np.float32)   # running max — 论文式 (4)
        l = np.zeros(i_end - i, dtype=np.float32)            # running sum — 论文式 (5)
        O_block = np.zeros((i_end - i, d), dtype=np.float32)  # running output — 论文式 (6)

        for j in range(0, N, B_c):
            j_end = min(j + B_c, N)
            K_block = K[j:j_end]   # [B_c, d] — 论文 §5.2 内循环 K 分块
            V_block = V[j:j_end]   # [B_c, d] — 论文 §5.2 内循环 V 分块

            # 计算局部 score — 论文 §4.2 Step 1
            # 对应 FlashAttention 原论文 Algorithm 1 line 6: S_ij = Q_i K_j^T
            S = Q_block @ K_block.T / np.sqrt(d)           # [B_r, B_c]

            # 局部 block 统计量 — 论文 §4.2 定义
            m_block = np.max(S, axis=1)                    # [B_r] — 论文 §4.2 m_block
            P_block = np.exp(S - m_block[:, np.newaxis])    # [B_r, B_c] — 论文 §4.2 P_block
            l_block = np.sum(P_block, axis=1)               # [B_r] — 论文 §4.2 l_block

            # Online Softmax 递推更新 — 论文命题 1，式 (4)-(6)
            # 对应 FlashAttention 原论文 Algorithm 1 lines 7-12
            m_new = np.maximum(m, m_block)                  # 论文式 (4) / FlashAttn line 7
            scale_old = np.exp(m - m_new)                  # 论文式 (5) 中的 e^{m_old - m_new}
            scale_block = np.exp(m_block - m_new)          # 论文式 (6) 中的 e^{m_block - m_new}

            # 指数和更新 — 论文式 (5) / FlashAttn line 9-10
            l_new = scale_old * l + scale_block * l_block

            # 输出加权和更新 — 论文式 (6) / FlashAttn line 11-12
            # 注：scale_block 因子于 Round 1 评审修正
            O_block = (scale_old[:, np.newaxis] * l[:, np.newaxis] * O_block
                       + scale_block[:, np.newaxis] * (P_block @ V_block)) / l_new[:, np.newaxis]

            m, l = m_new, l_new

        O[i:i_end] = O_block

    return O


# ==============================================================================
# 实验一：Softmax 数值稳定性
# 对应论文 §6.2，表 1
# ==============================================================================

def experiment_1_softmax_stability():
    """
    验证 naive softmax 的溢出行为 vs stable softmax 的防护效果。
    对应论文 §6.2 实验一，表 1（表~\ref{tab:exp1}）。
    """
    print("=" * 70)
    print("实验一：Softmax 数值稳定性")
    print("对应论文 §6.2，表 1")
    print("=" * 70)

    np.random.seed(42)
    N = 1000
    n_repeats = 5
    scales = [1, 10, 50, 100, 200]

    results = []

    for alpha in scales:
        exp_inf_naive_total = 0
        softmax_nan_naive_total = 0
        exp_inf_stable_total = 0
        softmax_nan_stable_total = 0

        for _ in range(n_repeats):
            x = np.random.randn(N).astype(np.float32) * alpha

            # Naive softmax
            e_x_naive = np.exp(x)
            exp_inf_naive = np.sum(np.isinf(e_x_naive))
            sm_naive = e_x_naive / np.sum(e_x_naive)
            softmax_nan_naive = np.sum(np.isnan(sm_naive))

            # Stable softmax
            m = np.max(x)
            e_x_stable = np.exp(x - m)
            exp_inf_stable = np.sum(np.isinf(e_x_stable))
            sm_stable = e_x_stable / np.sum(e_x_stable)
            softmax_nan_stable = np.sum(np.isnan(sm_stable))

            exp_inf_naive_total += exp_inf_naive
            softmax_nan_naive_total += softmax_nan_naive
            exp_inf_stable_total += exp_inf_stable
            softmax_nan_stable_total += softmax_nan_stable

        # 取均值
        exp_inf_naive_avg = int(exp_inf_naive_total / n_repeats)
        softmax_nan_naive_avg = int(softmax_nan_naive_total / n_repeats)
        exp_inf_stable_avg = int(exp_inf_stable_total / n_repeats)
        softmax_nan_stable_avg = int(softmax_nan_stable_total / n_repeats)

        naive_valid = (softmax_nan_naive_avg == 0 and exp_inf_naive_avg == 0)
        stable_valid = (softmax_nan_stable_avg == 0)

        results.append({
            'alpha': alpha,
            'naive_exp_inf': exp_inf_naive_avg,
            'naive_softmax_nan': softmax_nan_naive_avg,
            'naive_valid': naive_valid,
            'stable_exp_inf': exp_inf_stable_avg,
            'stable_softmax_nan': softmax_nan_stable_avg,
            'stable_valid': stable_valid,
        })

        print(f"  α={alpha:>4d}: Naive(expInf={exp_inf_naive_avg:>5d}, smNaN={softmax_nan_naive_avg:>5d}, valid={naive_valid})  "
              f"Stable(expInf={exp_inf_stable_avg:>5d}, smNaN={softmax_nan_stable_avg:>5d}, valid={stable_valid})")

    return results


# ==============================================================================
# 实验二：Online Softmax 与 Full Attention 等价性
# 对应论文 §6.3，表 2
# ==============================================================================

def experiment_2_equivalence():
    """
    验证 blocked online attention 与 full stable attention 的输出等价性。
    对应论文 §6.3 实验二，表 2（表~\ref{tab:exp2}）。
    """
    print("\n" + "=" * 70)
    print("实验二：Online Softmax 与 Full Attention 等价性")
    print("对应论文 §6.3，表 2")
    print("=" * 70)

    np.random.seed(42)

    configs = [
        (64, 32, 16, 16),
        (128, 64, 32, 32),
        (256, 64, 64, 64),
        (512, 128, 64, 64),
    ]

    results = []

    for N, d, B_r, B_c in configs:
        Q = np.random.randn(N, d).astype(np.float32)
        K = np.random.randn(N, d).astype(np.float32)
        V = np.random.randn(N, d).astype(np.float32)

        O_full = stable_attention(Q, K, V)
        O_blocked = flash_attention_blocked(Q, K, V, B_r, B_c)

        abs_error = np.abs(O_full - O_blocked)
        max_err = np.max(abs_error)
        mean_err = np.mean(abs_error)

        results.append({
            'N': N, 'd': d, 'B_r': B_r, 'B_c': B_c,
            'max_error': max_err,
            'mean_error': mean_err,
        })

        print(f"  N={N:>5d}, d={d:>3d}, B_r={B_r:>3d}, B_c={B_c:>3d}: "
              f"max_err={max_err:.2e}, mean_err={mean_err:.2e}")

    return results


# ==============================================================================
# 实验四：Block Size 影响
# 对应论文 §6.5，表 4
# ==============================================================================

def experiment_4_block_size():
    """
    测试不同 block size 对时间和误差的影响。
    对应论文 §6.5 实验四，表 4（表~\ref{tab:exp4}）。
    """
    print("\n" + "=" * 70)
    print("实验四：Block Size 影响")
    print("对应论文 §6.5，表 4")
    print("=" * 70)

    np.random.seed(42)
    N, d = 512, 64
    Q = np.random.randn(N, d).astype(np.float32)
    K = np.random.randn(N, d).astype(np.float32)
    V = np.random.randn(N, d).astype(np.float32)

    O_full = stable_attention(Q, K, V)  # ground truth

    block_sizes = [16, 32, 64, 128, 256]
    n_warmup = 1
    n_timed = 2
    results = []

    # 用最小的 block size 作为 baseline
    _, baseline_time, _ = _measure_flash(Q, K, V, O_full, 16, 16, 0, 2)

    for B in block_sizes:
        n_inner = (N + B - 1) // B   # ceil(N/B)
        _, avg_time, max_err = _measure_flash(Q, K, V, O_full, B, B, n_warmup, n_timed)
        rel_time = avg_time / baseline_time

        results.append({
            'B': B,
            'n_inner': n_inner,
            'rel_time': rel_time,
            'max_error': max_err,
        })

        note = ""
        if B == 16:
            note = "baseline, 内循环次数最多"
        elif B >= 128:
            note = "内循环开销显著降低"
        print(f"  B={B:>3d}: inner_loops={n_inner:>3d}, rel_time={rel_time:.3f}, max_err={max_err:.2e}  {note}")

    return results


def _measure_flash(Q, K, V, O_full, B_r, B_c, n_warmup, n_timed):
    """测量 flash_attention_blocked 的时间和误差。"""
    # Warmup
    for _ in range(n_warmup):
        flash_attention_blocked(Q, K, V, B_r, B_c)

    # Timed runs
    times = []
    for _ in range(n_timed):
        t0 = time.perf_counter()
        O_blocked = flash_attention_blocked(Q, K, V, B_r, B_c)
        times.append(time.perf_counter() - t0)

    avg_time = np.mean(times)
    max_err = np.max(np.abs(O_full - O_blocked))

    return O_blocked, avg_time, max_err


# ==============================================================================
# 生成 LaTeX 表格数据
# ==============================================================================

def generate_latex_tables(exp1, exp2, exp4):
    """输出可直接粘贴到论文 .tex 文件的表格数据。"""

    print("\n\n" + "=" * 70)
    print("LaTeX 表格数据（可直接替换论文中的表格数值）")
    print("=" * 70)

    # 表 1：Softmax 数值稳定性
    print("\n--- 表 1 (tab:exp1): Softmax 数值稳定性 ---")
    for r in exp1:
        naive_check = r'$\checkmark$' if r['naive_valid'] else r'$\times$'
        stable_check = r'$\checkmark$' if r['stable_valid'] else r'$\times$'
        print(f"{r['alpha']:>4} & {r['naive_exp_inf']:>4} & {r['naive_softmax_nan']:>4} & {naive_check} & "
              f"{r['stable_exp_inf']:>4} & {r['stable_softmax_nan']:>4} & {stable_check} \\\\")

    # 表 2：等价性验证
    print("\n--- 表 2 (tab:exp2): 等价性验证 ---")
    for r in exp2:
        print(f"{r['N']:>5} & {r['d']:>3} & {r['B_r']:>3} & {r['B_c']:>3} & "
              f"${r['max_error']:.1e}$ & ${r['mean_error']:.1e}$ \\\\")

    # 表 4：Block Size 影响
    print("\n--- 表 4 (tab:exp4): Block Size 影响 ---")
    for r in exp4:
        note = ""
        if r['B'] == 16:
            note = "baseline"
        elif r['B'] >= 128:
            note = "内循环开销显著降低"
        print(f"{r['B']:>3} & {r['n_inner']:>3} & {r['rel_time']:.2f} & "
              f"${r['max_error']:.1e}$ & {note} \\\\")


# ==============================================================================
# 主函数
# ==============================================================================

if __name__ == '__main__':
    print("FlashAttention 数值稳定性实验")
    print(f"Python: {sys.version}")
    print(f"NumPy:  {np.__version__}")
    print(f"dtype:  float32 (FP32)")
    print()

    # 实验一
    exp1_results = experiment_1_softmax_stability()

    # 实验二
    exp2_results = experiment_2_equivalence()

    # 实验四
    exp4_results = experiment_4_block_size()

    # 输出 LaTeX 表格
    generate_latex_tables(exp1_results, exp2_results, exp4_results)

    print("\n完成。请将上面 LaTeX 表格数据复制到论文中替换原有数值。")
