"""离散 -> 连续重构（对应论文 3.4 节）。

风速（线性变量）：
- 箱样本充足(nb>=10)：基础样本 v0 + 高斯扰动（带宽按 Silverman 规则）；
- 箱稀疏(nb<10)：在箱内均匀抽样；
- 分位数映射：使合成序列的边际分布与长期历史分布严格一致。

风向（圆形变量）：
- 有限 von Mises 混合模型，分量数用 BIC 选择；
- 扇区级校准 + 逐点拒绝采样：只接受落在目标扇区内的候选角。
"""
import numpy as np
from scipy.special import iv

from discretize import N_DIR, DIR_WIDTH


# ----------------------------------------------------------------------
# 风速重构
# ----------------------------------------------------------------------
def silverman_bandwidth(sigma: float, n: int) -> float:
    return 1.06 * sigma * (n ** (-1 / 5))


def reconstruct_speed(seq_speed_bin, ws_edges, hist_ws, hist_speed_idx, rng=None):
    """把生成序列里的风速箱索引还原成连续风速（m/s，未做分位数映射）。"""
    rng = rng or np.random.default_rng()
    nspeed = len(ws_edges) - 1
    bin_data = [hist_ws[hist_speed_idx == b] for b in range(nspeed)]

    out = np.empty(len(seq_speed_bin), dtype=float)
    for h, b in enumerate(seq_speed_bin):
        data = bin_data[b]
        nb = len(data)
        if nb >= 10:
            v0 = data[rng.integers(0, nb)]
            sigma = float(np.std(data))
            hband = silverman_bandwidth(sigma, nb)
            out[h] = v0 + rng.normal(0.0, hband)
        else:
            c = (ws_edges[b] + ws_edges[b + 1]) / 2.0
            dv = ws_edges[b + 1] - ws_edges[b]
            out[h] = rng.uniform(c - dv / 2.0, c + dv / 2.0)
    return out


def quantile_map(sim: np.ndarray, hist: np.ndarray) -> np.ndarray:
    """把 sim 的每个值按经验分位数映射到 hist 的对应分位值。"""
    sim_sorted = np.sort(sim)
    hist_sorted = np.sort(hist)
    n = len(sim_sorted)
    quantiles = (np.arange(n) + 0.5) / n
    mapped = np.quantile(hist_sorted, quantiles)
    order = np.argsort(sim)
    out = np.empty_like(sim)
    out[order] = mapped
    return out


# ----------------------------------------------------------------------
# 风向重构：von Mises 混合 + BIC + 拒绝采样
# ----------------------------------------------------------------------
def _A1(kappa: float) -> float:
    return iv(1, kappa) / iv(0, kappa)


def _A1inv(R: float) -> float:
    """反解 A1(kappa)=I1(kappa)/I0(kappa)=R，用近似初值 + 牛顿迭代。"""
    R = min(max(R, 1e-6), 0.999999)
    if R < 0.53:
        k = 2.0 * R + R ** 3 + 5.0 * R ** 5 / 6.0
    elif R < 0.85:
        k = -0.4 + 1.39 * R + 0.43 / (1.0 - R)
    else:
        k = 1.0 / (R ** 3 - 4.0 * R ** 2 + 3.0 * R)
    for _ in range(8):
        f = _A1(k) - R
        df = 1.0 - _A1(k) ** 2 - _A1(k) / k
        k -= f / df
    return max(k, 1e-3)


def _vm_pdf(theta: np.ndarray, mu: float, kappa: float) -> np.ndarray:
    return np.exp(kappa * np.cos(theta - mu)) / (2.0 * np.pi * iv(0, kappa))


def fit_vonmises_mixture(theta, max_k: int = 8, n_restarts: int = 3,
                         max_iter: int = 200, tol: float = 1e-6, rng=None,
                         verbose: bool = False):
    """用 EM + BIC 拟合 von Mises 混合模型。

    返回 (K_best, weights, mus, kappas)。

    说明：E 步全部按 (K, n) 矩阵一次算完，避免逐个分量调用 _vm_pdf；
    对数似然直接在 E 步结果上算，不再重复计算密度。大样本（十几万点）仍可在
    数秒内完成单个 EM 过程。
    """
    rng = rng or np.random.default_rng()
    theta = np.asarray(theta, dtype=float)
    n = len(theta)
    best_overall = None

    for K in range(1, max_k + 1):
        if verbose:
            print(f"[重构]   BIC 选分量：测试 K={K}/{max_k}（共 {n_restarts} 次重启）……",
                  flush=True)
        best_for_K = None
        for _ in range(n_restarts):
            weights = np.full(K, 1.0 / K)
            mus = rng.choice(theta, size=K)
            kappas = np.ones(K)
            prev_ll = -np.inf

            for _ in range(max_iter):
                # ---- E 步（向量化）----
                log_norm = np.log(2.0 * np.pi * iv(0.0, kappas))      # 一次算 K 个归一化常数
                cos_d = np.cos(theta[None, :] - mus[:, None])          # (K, n)
                log_pdf = kappas[:, None] * cos_d - log_norm[:, None]  # (K, n)
                log_mix = log_pdf + np.log(weights)[:, None]           # (K, n)
                log_mix_max = log_mix.max(axis=0, keepdims=True)       # 数值稳定
                mix = np.exp(log_mix - log_mix_max)
                resp = mix / (mix.sum(axis=0, keepdims=True) + 1e-300)

                # ---- M 步 ----
                Nk = resp.sum(axis=1)
                weights = Nk / n
                for j in range(K):
                    if Nk[j] < 1e-9:
                        mus[j] = rng.choice(theta)
                        kappas[j] = 1.0
                        continue
                    C = float((resp[j] * np.cos(theta)).sum())
                    S = float((resp[j] * np.sin(theta)).sum())
                    mus[j] = np.arctan2(S, C)
                    R = np.sqrt(C ** 2 + S ** 2) / Nk[j]
                    kappas[j] = _A1inv(R)

                # ---- 对数似然（复用 E 步的 mix）----
                ll = float((log_mix_max[0] + np.log(mix.sum(axis=0) + 1e-300)).sum())
                if abs(ll - prev_ll) < tol:
                    break
                prev_ll = ll

            num_params = 3 * K - 1
            bic = -2.0 * ll + num_params * np.log(n)
            if best_for_K is None or bic < best_for_K[0]:
                best_for_K = (bic, K, weights.copy(), mus.copy(), kappas.copy())

        if best_overall is None or best_for_K[0] < best_overall[0]:
            best_overall = best_for_K

    _, K, weights, mus, kappas = best_overall
    return K, weights, mus, kappas


def _sample_mixture(weights, mus, kappas, size, rng) -> np.ndarray:
    comps = rng.choice(len(weights), size=size, p=weights)
    out = np.empty(size)
    for c in np.unique(comps):
        m = comps == c
        out[m] = rng.vonmises(mus[c], kappas[c], size=int(m.sum()))
    return out


def reconstruct_direction(seq_dir_sector, weights, mus, kappas,
                          max_tries: int = 500, rng=None) -> np.ndarray:
    """从 von Mises 混合采样连续风向，并用逐点拒绝采样对齐扇区。

    每个小时只接受落在其目标扇区内的候选角；反复失败则在该扇区内均匀抽样兜底。
    """
    rng = rng or np.random.default_rng()
    out = np.empty(len(seq_dir_sector))
    for h, s in enumerate(seq_dir_sector):
        accepted = None
        for _ in range(max_tries):
            ang = _sample_mixture(weights, mus, kappas, 1, rng)[0]
            ang_deg = float(np.rad2deg(ang) % 360.0)
            sec = int(ang_deg // DIR_WIDTH) % N_DIR
            if sec == s:
                accepted = ang_deg
                break
        if accepted is None:  # 兜底：目标扇区均匀
            lo = s * DIR_WIDTH
            accepted = float(rng.uniform(lo, lo + DIR_WIDTH))
        out[h] = accepted
    return out


def round_direction(wd: np.ndarray, resolution: float = 10.0) -> np.ndarray:
    """方向四舍五入到最近 10°，并卷绕到 [0,360)。"""
    return np.round(wd / resolution) * resolution % 360.0
