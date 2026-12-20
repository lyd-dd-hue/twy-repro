"""混合阶马尔可夫转移模型（对应论文 3.2 节）。

- 一阶转移矩阵 P1：K×K，拉普拉斯平滑；
- 二阶转移：按状态对 (i,j) -> k 的三元组计数，同样拉普拉斯平滑；
- 混合阶：P(X_t=k | X_{t-1}=j, X_{t-2}=i) = w1*P1[j,k] + w2*P2[i,j,k]，
  权重 w1=0.6, w2=0.4（论文 3.2 节通过敏感性分析确定）。
"""
from collections import defaultdict

import numpy as np

W1 = 0.6
W2 = 0.4
# 拉普拉斯平滑伪计数。论文只写“较小的伪计数 α”，未给数值；
# K 较大时 α=1 会把平稳分布明显抹平（偏向均匀），故取 0.01。
ALPHA = 0.01


def estimate_first_order(states: np.ndarray, K: int, alpha: float = ALPHA) -> np.ndarray:
    """从状态序列估计一阶转移矩阵（含拉普拉斯平滑）。"""
    P = np.zeros((K, K))
    for i, j in zip(states[:-1], states[1:]):
        P[i, j] += 1
    row_sum = P.sum(axis=1, keepdims=True)
    return (P + alpha) / (row_sum + alpha * K)


def estimate_second_order(states: np.ndarray):
    """统计三元组 (i,j,k) 计数，返回 dict: (i,j) -> {k: count}。"""
    counts = defaultdict(lambda: defaultdict(int))
    for i, j, k in zip(states[:-2], states[1:-1], states[2:]):
        counts[(i, j)][k] += 1
    return counts


def hybrid_distribution(P1, pair_counts, i, j, K,
                        w1: float = W1, w2: float = W2, alpha: float = ALPHA) -> np.ndarray:
    """给定前两个状态 (i,j)，返回下一状态的混合概率分布。

    若 (i,j) 在训练记录中从未出现（二阶不可靠），则退回到一阶 P1[j]（阶自适应回退）。
    """
    base = P1[j]                      # 一阶：只看最近一个状态 j
    if (i, j) not in pair_counts:
        return base

    c = pair_counts[(i, j)]
    total = sum(c.values()) + alpha * K
    p2 = np.full(K, alpha / total)    # 未观测到的 k 也有伪计数
    for k, cnt in c.items():
        p2[k] = (cnt + alpha) / total

    return w1 * base + w2 * p2
