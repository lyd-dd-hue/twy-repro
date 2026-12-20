"""蒙特卡洛顺序采样（对应论文 3.3 节）。

从混合转移模型中逐小时采样，生成 8760 小时离散状态序列。
- 链以历史最频繁联合状态初始化（代表盛行风况）；
- t>=3 时从混合分布采样；状态对 (i,j) 未见时自动退回一阶。
"""
import numpy as np

from markov import hybrid_distribution


def sample_sequence(P1, pair_counts, K, n: int = 8760,
                    init_state: int | None = None, rng: np.random.Generator | None = None,
                    w1: float = 0.6, w2: float = 0.4, alpha: float = 0.01) -> np.ndarray:
    rng = rng or np.random.default_rng()
    seq = np.empty(n, dtype=np.int64)

    # X1：最频繁状态（若未显式给出，则由调用方传入）
    seq[0] = init_state

    if n > 1:
        # X2：只有一个前驱，退化为用一阶分布
        seq[1] = rng.choice(K, p=P1[seq[0]])

    for t in range(2, n):
        i, j = seq[t - 2], seq[t - 1]
        p = hybrid_distribution(P1, pair_counts, i, j, K, w1=w1, w2=w2, alpha=alpha)
        seq[t] = rng.choice(K, p=p)

    return seq
