"""离散化（对应论文 3.1 节）。

把逐小时风速、风向映射到有限联合状态：
- 风速：0 到 99 百分位以 0.5 m/s 细切，尾部（99 百分位以上）逐步加宽；
- 风向：16 个等宽 22.5° 扇区；
- 联合状态 = 风速箱索引 * 16 + 方向扇区索引。
"""
import numpy as np

N_DIR = 16
DIR_WIDTH = 360.0 / N_DIR   # 22.5°


def speed_bin_edges(ws: np.ndarray, step: float = 0.5, tail_growth: float = 1.5):
    """构造风速分箱边界（非均匀）。

    论文只规定“0.5 m/s 切到 99 百分位、尾部逐步加宽”，未给出尾部精确宽度，
    这里用几何增长近似，可自行调整。
    """
    p99 = np.percentile(ws, 99)
    wmax = float(np.nanmax(ws))

    fine = np.arange(0.0, p99 + step, step)
    edges = [*fine]

    # 尾部：从 99 百分位开始逐步加宽
    x = p99
    width = step
    while x < wmax - 1e-9:
        width *= tail_growth
        x += width
        edges.append(x)
    edges.append(wmax + 1e-9)  # 确保最大值也被覆盖
    return np.unique(edges)


def discretize(ws: np.ndarray, wd: np.ndarray, ws_edges: np.ndarray):
    """返回 (speed_idx, dir_idx, joint_idx, nspeed)。

    speed_idx ∈ [0, nspeed-1]；dir_idx ∈ [0, 15]；joint_idx = speed_idx*16+dir_idx。
    """
    nspeed = len(ws_edges) - 1
    speed_idx = np.clip(np.digitize(ws, ws_edges) - 1, 0, nspeed - 1)
    dir_idx = (np.floor(wd / DIR_WIDTH).astype(int)) % N_DIR
    joint = speed_idx * N_DIR + dir_idx
    return speed_idx, dir_idx, joint, nspeed
