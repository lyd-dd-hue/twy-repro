"""评价指标（对应论文 3.5 节）。

- 风速：KS 检验、描述性统计、Weibull 参数(c,k)；
- 风向：圆统计、Mardia-Watson-Wheeler(MWW) 检验；
- 联合分布：Jensen-Shannon(JS) 散度；
- 时间依赖：自相关函数 ACF（滞后 1/6/12/24/72/168 h）。
"""
import numpy as np
from scipy import stats

LAGS = [1, 6, 12, 24, 72, 168]


# ----------------------------------------------------------------------
# 风速
# ----------------------------------------------------------------------
def describe_speed(ws: np.ndarray) -> dict:
    ws = np.asarray(ws, dtype=float)
    return {
        "mean": float(np.mean(ws)),
        "std": float(np.std(ws)),
        "skew": float(stats.skew(ws)),
        "kurtosis": float(stats.kurtosis(ws, fisher=False)),  # Pearson 峰度
        "p99": float(np.percentile(ws, 99)),
        "max": float(np.max(ws)),
    }


def weibull_params(ws: np.ndarray) -> dict:
    """用 MLE 拟合 Weibull，返回 k=形状, c=尺度（论文的 c,k）。"""
    shape, _loc, scale = stats.weibull_min.fit(ws, floc=0)
    return {"k": float(shape), "c": float(scale)}


def ks_test(a: np.ndarray, b: np.ndarray):
    stat, p = stats.ks_2samp(a, b)
    return {"statistic": float(stat), "p_value": float(p)}


# ----------------------------------------------------------------------
# 风向（圆统计）
# ----------------------------------------------------------------------
def _circ_moments(rad: np.ndarray):
    """返回 (C, S, 平均合向量长度 R, 平均方向 mu)。"""
    C = float(np.cos(rad).mean())
    S = float(np.sin(rad).mean())
    R = float(np.hypot(C, S))
    mu = float(np.arctan2(S, C))
    return C, S, R, mu


def circ_skewness(rad: np.ndarray) -> float:
    """圆偏度（Pewsey, 2004）。"""
    _, _, R1, mu1 = _circ_moments(rad)
    _, _, R2, mu2 = _circ_moments(2.0 * rad)
    return float(R2 * np.sin(mu2 - 2.0 * mu1) / (1.0 - R1) ** 1.5)


def circ_kurtosis(rad: np.ndarray) -> float:
    """圆峰度（Pewsey, 2004）。"""
    _, _, R1, mu1 = _circ_moments(rad)
    _, _, R2, mu2 = _circ_moments(2.0 * rad)
    return float((R2 * np.cos(mu2 - 2.0 * mu1) - R1 ** 4) / (1.0 - R1) ** 2)


def describe_direction(wd: np.ndarray, n_dir: int = 16) -> dict:
    wd = np.asarray(wd, dtype=float)
    rad = np.deg2rad(wd)
    sec = (np.floor(wd / (360.0 / n_dir)).astype(int)) % n_dir
    counts = np.bincount(sec, minlength=n_dir)
    mode_sec = int(np.argmax(counts))
    mode_center = mode_sec * (360.0 / n_dir) + (360.0 / n_dir) / 2.0
    return {
        "mode_dir": mode_center,
        "mode_freq": float(counts[mode_sec] / counts.sum()),
        "circ_mean": float(np.rad2deg(stats.circmean(rad))),
        "circ_std": float(np.rad2deg(stats.circstd(rad))),
        "circ_skew": circ_skewness(rad),
        "circ_kurtosis": circ_kurtosis(rad),
    }


def mww_test(wd1: np.ndarray, wd2: np.ndarray):
    """Mardia-Watson-Wheeler 双样本圆检验（秩法，渐近 chi2(2)）。

    参考 Mardia & Jupp (2000), Directional Statistics。
    """
    wd1 = np.asarray(wd1, dtype=float)
    wd2 = np.asarray(wd2, dtype=float)
    n1, n2 = len(wd1), len(wd2)
    N = n1 + n2
    ranks = stats.rankdata(np.concatenate([wd1, wd2]))
    theta = 2.0 * np.pi * ranks / N
    C = np.cos(theta)
    S = np.sin(theta)
    C1, S1 = C[:n1].sum(), S[:n1].sum()
    C2, S2 = C[n1:].sum(), S[n1:].sum()
    W = 2.0 * ((C1 ** 2 + S1 ** 2) / n1 + (C2 ** 2 + S2 ** 2) / n2)
    p = 1.0 - stats.chi2.cdf(W, df=2)
    return {"statistic": float(W), "p_value": float(p)}


# ----------------------------------------------------------------------
# 联合分布
# ----------------------------------------------------------------------
def js_divergence_2d(h1: np.ndarray, h2: np.ndarray) -> float:
    """两个归一化二维直方图之间的 Jensen-Shannon 散度。"""
    P = h1 / h1.sum()
    Q = h2 / h2.sum()
    M = (P + Q) / 2.0

    def kl(A, B):
        return float(np.sum(A * np.log((A + 1e-12) / (B + 1e-12))))

    return 0.5 * kl(P, M) + 0.5 * kl(Q, M)


# ----------------------------------------------------------------------
# 时间依赖
# ----------------------------------------------------------------------
def autocorr(x: np.ndarray, lags=LAGS) -> dict:
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    denom = float(np.dot(x, x))
    out = {}
    for lag in lags:
        if lag >= len(x) or denom == 0:
            out[lag] = np.nan
        else:
            out[lag] = float(np.dot(x[:-lag], x[lag:]) / denom)
    return out
