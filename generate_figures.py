#!/usr/bin/env python3
"""生成论文实验二和实验四的可视化图。"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time

# 中文字体
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['mathtext.fontset'] = 'dejavuserif'

# ============================================================
# 图 1: 实验二 — Online Softmax 误差 vs N
# ============================================================

def stable_attention(Q, K, V):
    d = Q.shape[1]
    S = Q @ K.T / np.sqrt(d)
    m = np.max(S, axis=1, keepdims=True)
    P = np.exp(S - m)
    P /= np.sum(P, axis=1, keepdims=True)
    return P @ V

def flash_attention_blocked(Q, K, V, B_r, B_c):
    N, d = Q.shape
    O = np.zeros((N, d), dtype=np.float32)
    for i in range(0, N, B_r):
        i_end = min(i + B_r, N)
        Q_block = Q[i:i_end]
        m = np.full(i_end - i, -np.inf, dtype=np.float32)
        l = np.zeros(i_end - i, dtype=np.float32)
        O_block = np.zeros((i_end - i, d), dtype=np.float32)
        for j in range(0, N, B_c):
            j_end = min(j + B_c, N)
            K_block = K[j:j_end]
            V_block = V[j:j_end]
            S = Q_block @ K_block.T / np.sqrt(d)
            m_block = np.max(S, axis=1)
            P_block = np.exp(S - m_block[:, np.newaxis])
            l_block = np.sum(P_block, axis=1)
            m_new = np.maximum(m, m_block)
            scale_old = np.exp(m - m_new)
            scale_block = np.exp(m_block - m_new)
            l_new = scale_old * l + scale_block * l_block
            O_block = (scale_old[:, np.newaxis] * l[:, np.newaxis] * O_block
                       + scale_block[:, np.newaxis] * (P_block @ V_block)) / l_new[:, np.newaxis]
            m, l = m_new, l_new
        O[i:i_end] = O_block
    return O

np.random.seed(42)
Ns = [64, 128, 256, 512, 1024]
ds = [32, 64, 64, 128, 128]
max_errs = []
mean_errs = []

for N, d in zip(Ns, ds):
    Q = np.random.randn(N, d).astype(np.float32)
    K = np.random.randn(N, d).astype(np.float32)
    V = np.random.randn(N, d).astype(np.float32)
    B = min(64, N // 4)
    O_full = stable_attention(Q, K, V)
    O_blocked = flash_attention_blocked(Q, K, V, B, B)
    ae = np.abs(O_full - O_blocked)
    max_errs.append(np.max(ae))
    mean_errs.append(np.mean(ae))

fig, ax1 = plt.subplots(figsize=(5.5, 3.2))
ax1.plot(Ns, max_errs, 'o-', color='#d62728', linewidth=1.8, markersize=7, label='Max Abs Error')
ax1.plot(Ns, mean_errs, 's--', color='#1f77b4', linewidth=1.8, markersize=7, label='Mean Abs Error')
ax1.set_xlabel('Sequence Length N', fontsize=11)
ax1.set_ylabel('Absolute Error', fontsize=11)
ax1.set_yscale('log')
ax1.set_title('Online Softmax vs Full Attention Equivalence (FP32)', fontsize=12, fontweight='bold')
ax1.legend(fontsize=10, framealpha=0.9)
ax1.grid(True, alpha=0.3)
ax1.set_xticks(Ns)
fig.tight_layout()
fig.savefig('figures/exp2_error_vs_N.pdf', dpi=150, bbox_inches='tight')
print(f"Figure 1 saved: max_err range [{min(max_errs):.1e}, {max(max_errs):.1e}]")

# ============================================================
# 图 2: 实验四 — Block Size vs 相对时间
# ============================================================

np.random.seed(42)
N, d = 512, 64
Q = np.random.randn(N, d).astype(np.float32)
K = np.random.randn(N, d).astype(np.float32)
V = np.random.randn(N, d).astype(np.float32)
O_full = stable_attention(Q, K, V)

block_sizes = [16, 32, 64, 128, 256]
rel_times = []
max_errs_bs = []
n_inners = []

for B in block_sizes:
    n_inners.append((N + B - 1) // B)
    # warmup
    flash_attention_blocked(Q, K, V, B, B)
    # timed
    t0 = time.perf_counter()
    O = flash_attention_blocked(Q, K, V, B, B)
    t = time.perf_counter() - t0
    rel_times.append(t)
    max_errs_bs.append(np.max(np.abs(O_full - O)))

# Normalize
baseline = rel_times[0]
rel_times = [t / baseline for t in rel_times]

fig, ax2 = plt.subplots(figsize=(5.5, 3.2))
colors = ['#2ca02c' if t > 0.5 else '#ff7f0e' if t > 0.1 else '#d62728' for t in rel_times]
bars = ax2.bar([str(b) for b in block_sizes], rel_times, color=colors, edgecolor='white', linewidth=0.8)

# Add inner loop count labels
for i, (b, t, n) in enumerate(zip(block_sizes, rel_times, n_inners)):
    ax2.text(i, t + 0.03, f'{n} loops', ha='center', fontsize=8, color='#555555')

ax2.set_xlabel('Block Size B (B_r = B_c)', fontsize=11)
ax2.set_ylabel('Relative Time (baseline: B=16)', fontsize=11)
ax2.set_title(f'Block Size Impact on Compute Time (N={N}, d={d}, FP32)', fontsize=12, fontweight='bold')
ax2.axhline(y=1.0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
ax2.grid(True, alpha=0.3, axis='y')

# Add error annotation
ax2_twin = ax2.twinx()
ax2_twin.plot(range(len(block_sizes)), max_errs_bs, 'D-', color='#9467bd', linewidth=1.5, markersize=6, label='Max Abs Error')
ax2_twin.set_ylabel('Max Abs Error', fontsize=11, color='#9467bd')
ax2_twin.tick_params(axis='y', labelcolor='#9467bd')
ax2_twin.set_yscale('log')
ax2_twin.legend(loc='lower left', fontsize=9)

fig.tight_layout()
fig.savefig('figures/exp4_blocksize_vs_time.pdf', dpi=150, bbox_inches='tight')
print(f"Figure 2 saved: rel_times {[f'{t:.3f}' for t in rel_times]}, max_errs {[f'{e:.1e}' for e in max_errs_bs]}")
print("Done.")
