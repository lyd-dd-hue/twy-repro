"""数据获取与质量控制（对应论文第 2 节）。

数据源：Meteostat（底层主要来自 NOAA ISD、DWD 等）。
质量要点：
- 风速单位 km/h -> m/s（除以 3.6）；
- 剔除 >65 m/s（风杯风速计量程上限）；
- <0.2 m/s 记为静风（0）；
- 风向 360° 转为 0°，超出 [0,360] 的剔除；
- 只保留风速、风向同时有效的时刻；
- 逐年完整率 <85% 的年份剔除。
"""
import calendar
from datetime import datetime

import numpy as np
import pandas as pd
import meteostat

CALM_LIMIT = 0.2      # m/s
MAX_SPEED = 65.0      # m/s
COMPLETENESS = 0.85   # 逐年最低完整率


def find_station_id(site) -> str:
    """按经纬度找最近的 Meteostat 站点，返回站点 ID（WMO/ICAO）。"""
    df = meteostat.stations.nearby(
        meteostat.Point(site.lat, site.lon), radius=50000, limit=1)
    if df.empty:
        raise RuntimeError(f"未找到站点：{site.name}")
    return str(df.index[0])


def fetch_raw(site):
    """从 Meteostat 拉取逐小时数据。返回 (station_id, DataFrame)。"""
    station_id = site.station_id or find_station_id(site)
    start = datetime(site.start_year, 1, 1)
    end = datetime(site.end_year, 12, 31, 23, 59)
    # Meteostat 2.x 默认禁止单次拉取超过 3 年的逐小时数据，论文时段更长，故放开限制
    meteostat.config.block_large_requests = False
    print(f"[数据] 正在从 Meteostat 下载 {site.name} ({site.start_year}-{site.end_year})，"
          f"站号={station_id}，年份越长越慢，请耐心等待……", flush=True)
    df = meteostat.hourly(station_id, start, end).fetch()
    return station_id, df


def quality_control(raw: pd.DataFrame) -> pd.DataFrame:
    """风速风向质量控制，输出两列：ws(m/s)、wd(°)。"""
    df = raw[["wdir", "wspd"]].copy()
    df["ws"] = df["wspd"] / 3.6          # km/h -> m/s
    df["wd"] = df["wdir"].astype(float)

    # 风向有效域
    df.loc[(df["wd"] < 0) | (df["wd"] > 360), "wd"] = np.nan
    df.loc[df["wd"] == 360, "wd"] = 0.0

    # 风速有效域
    df.loc[df["ws"] > MAX_SPEED, "ws"] = np.nan
    df.loc[(df["ws"] >= 0) & (df["ws"] < CALM_LIMIT), "ws"] = 0.0

    df = df.dropna(subset=["ws", "wd"])
    return df[["ws", "wd"]]


def annual_filter(df: pd.DataFrame) -> pd.DataFrame:
    """只保留逐小时完整率 >=85% 的年份。"""
    kept = []
    for year, grp in df.groupby(df.index.year):
        total = 8760 if not calendar.isleap(year) else 8784
        if len(grp) / total >= COMPLETENESS:
            kept.append(grp)
    if not kept:
        raise RuntimeError("没有任何年份通过 85% 完整率门槛")
    return pd.concat(kept)


def load_site(site):
    """完整流程：拉数据 -> 质量控制 -> 逐年筛选。返回清洗后的 DataFrame。"""
    station_id, raw = fetch_raw(site)
    df = quality_control(raw)
    df = annual_filter(df)
    print(f"[数据] {site.name} 站号={station_id} 清洗后样本数={len(df)} 年份={df.index.year.min()}-{df.index.year.max()}")
    return df


def synthetic_data(years: int = 5, seed: int = 0) -> pd.DataFrame:
    """生成合成风数据（用于不联网的演示/冒烟测试）。

    风速 ~ Weibull；风向 ~ 双峰 von Mises 混合（模拟一个主导风向 + 一个次风向）。
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2015-01-01", periods=years * 365 * 24, freq="h")
    n = len(idx)

    # 风速（km/h，符合 Meteostat 原始单位，交给 quality_control 统一换算）
    wspd = rng.weibull(2.0, size=n) * 3.2 * 3.6

    # 风向：两个 von Mises 峰（主导 + 次峰）
    mus = np.deg2rad([60.0, 210.0])
    kappas = [4.0, 2.0]
    weights = [0.75, 0.25]
    comp = rng.choice(2, size=n, p=weights)
    wdir = np.empty(n)
    for c in range(2):
        m = comp == c
        wdir[m] = np.rad2deg(rng.vonmises(mus[c], kappas[c], size=m.sum()))
    wdir = wdir % 360.0

    # 模拟一些缺测与异常
    wdir[rng.random(n) < 0.03] = np.nan
    wspd[rng.random(n) < 0.03] = np.nan

    raw = pd.DataFrame({"wspd": wspd, "wdir": wdir}, index=idx)
    return quality_control(raw)
