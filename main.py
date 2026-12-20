"""主流程：一键复现论文的 TWY 生成 + 验证。

用法：
    # 不联网的合成数据演示（先跑这个验证环境）
    python main.py --synthetic --years 3

    # 用真实 Meteostat 数据复现某个城市（需要联网）
    python main.py --city Haikou

    # 输出到指定目录
    python main.py --city Singapore --outdir output

流程：数据获取 -> 质量控制 -> 离散化 -> 混合阶马尔可夫 -> 蒙特卡洛采样
      -> 连续重构(KDE/von Mises) -> 评价指标 -> 保存结果。
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

import config
import data_fetch
import discretize
import markov
import metrics
import reconstruct
import sampling
from markov import ALPHA, W1, W2


def run_pipeline(ws_hist: np.ndarray, wd_hist: np.ndarray, seed: int = 0,
                 max_k: int = 6) -> dict:
    """核心流水线。输入清洗后的历史风速(m/s)、风向(°)，输出结果字典。"""
    rng = np.random.default_rng(seed)

    # 1. 离散化
    ws_edges = discretize.speed_bin_edges(ws_hist)
    speed_idx, dir_idx, joint, nspeed = discretize.discretize(ws_hist, wd_hist, ws_edges)
    K = nspeed * discretize.N_DIR
    print(f"[离散化] 风速箱数={nspeed} 方向扇区=16 联合状态总数 K={K}")

    # 2. 混合阶马尔可夫
    P1 = markov.estimate_first_order(joint, K, alpha=ALPHA)
    pair_counts = markov.estimate_second_order(joint)

    # 3. 蒙特卡洛采样（初始化 = 历史最频python main.py --city Haikou繁联合状态）
    init_state = int(np.argmax(np.bincount(joint)))
    seq = sampling.sample_sequence(P1, pair_counts, K, n=8760,
                                   init_state=init_state, rng=rng,
                                   w1=W1, w2=W2, alpha=ALPHA)

    seq_speed = seq // discretize.N_DIR
    seq_dir = seq % discretize.N_DIR

    # 4. 连续重构
    ws_raw = reconstruct.reconstruct_speed(seq_speed, ws_edges, ws_hist, speed_idx, rng=rng)
    ws_sim = np.round(reconstruct.quantile_map(ws_raw, ws_hist), 1)
    ws_sim = np.clip(ws_sim, 0.0, None)

    theta_hist = np.deg2rad(wd_hist)
    print("[重构] 正在拟合风向 von Mises 混合模型（BIC 选分量数），大样本会慢一些……",
          flush=True)
    K_mix, vm_weights, vm_mus, vm_kappas = reconstruct.fit_vonmises_mixture(
        theta_hist, max_k=max_k, rng=rng, verbose=True)
    print("[重构] 正在按扇区做逐点拒绝采样，把连续风向对齐到目标扇区……", flush=True)
    wd_sim_raw = reconstruct.reconstruct_direction(seq_dir, vm_weights, vm_mus, vm_kappas, rng=rng)
    # 指标用未取整方向：10° 取整会把角度跨过 22.5° 扇区边界，改变扇区分布
    wd_sim = wd_sim_raw
    wd_sim_rounded = reconstruct.round_direction(wd_sim_raw)
    print(f"[重构] von Mises 混合分量数 K={K_mix}，风向重构完成", flush=True)

    # 5. 评价指标
    speed_obs = metrics.describe_speed(ws_hist)
    speed_sim = metrics.describe_speed(ws_sim)
    wb_obs = metrics.weibull_params(ws_hist)
    wb_sim = metrics.weibull_params(ws_sim)
    ks = metrics.ks_test(ws_hist, ws_sim)

    dir_obs = metrics.describe_direction(wd_hist)
    dir_sim = metrics.describe_direction(wd_sim)
    mww = metrics.mww_test(wd_hist, wd_sim)

    acf_obs = metrics.autocorr(ws_hist)
    acf_sim = metrics.autocorr(ws_sim)

    # 联合分布 JS 散度：公共网格 16 扇区 x 1 m/s
    wsp = np.clip(ws_hist, 0, None)
    speed_edges_js = np.arange(0, min(ws_hist.max(), ws_sim.max()) + 1.0, 1.0)
    if len(speed_edges_js) < 2:
        speed_edges_js = np.linspace(0, max(ws_hist.max(), 1.0), 11)
    h_obs, _, _ = np.histogram2d(wd_hist, wsp, bins=[discretize.N_DIR, speed_edges_js],
                                 range=[[0, 360], [speed_edges_js[0], speed_edges_js[-1]]])
    h_sim, _, _ = np.histogram2d(wd_sim, ws_sim, bins=[discretize.N_DIR, speed_edges_js],
                                 range=[[0, 360], [speed_edges_js[0], speed_edges_js[-1]]])
    js = metrics.js_divergence_2d(h_obs, h_sim)

    return {
        "ws_hist": ws_hist, "wd_hist": wd_hist,
        "ws_sim": ws_sim, "wd_sim": wd_sim, "wd_sim_rounded": wd_sim_rounded,
        "ws_edges": ws_edges, "nspeed": nspeed, "K": K,
        "K_mix": K_mix,
        "speed_obs": speed_obs, "speed_sim": speed_sim,
        "weibull_obs": wb_obs, "weibull_sim": wb_sim,
        "ks": ks, "dir_obs": dir_obs, "dir_sim": dir_sim, "mww": mww,
        "acf_obs": acf_obs, "acf_sim": acf_sim, "js": js,
    }


def report(res: dict):
    print("\n" + "=" * 70)
    print("验证结果（观测 vs 生成）")
    print("=" * 70)
    so, ss = res["speed_obs"], res["speed_sim"]
    print(f"[风速] 均值 {so['mean']:.3f} vs {ss['mean']:.3f} m/s | "
          f"标准差 {so['std']:.3f} vs {ss['std']:.3f} | "
          f"99分位 {so['p99']:.2f} vs {ss['p99']:.2f} | "
          f"最大 {so['max']:.2f} vs {ss['max']:.2f}")
    print(f"[风速] KS 检验 统计量={res['ks']['statistic']:.4f} p={res['ks']['p_value']:.4f}")
    print(f"[风速] Weibull c,k：观测({res['weibull_obs']['c']:.2f},{res['weibull_obs']['k']:.2f}) "
          f"vs 生成({res['weibull_sim']['c']:.2f},{res['weibull_sim']['k']:.2f})")

    do, ds = res["dir_obs"], res["dir_sim"]
    print(f"[风向] 众数方向 {do['mode_dir']:.1f} vs {ds['mode_dir']:.1f}° | "
          f"圆均值 {do['circ_mean']:.1f} vs {ds['circ_mean']:.1f}°")
    print(f"[风向] MWW 检验 统计量={res['mww']['statistic']:.4f} p={res['mww']['p_value']:.4f}")

    print(f"[联合] Jensen-Shannon 散度 = {res['js']:.4f}")
    lags = list(res["acf_obs"].keys())
    print("[时间] ACF 观测 vs 生成：")
    for lag in lags:
        print(f"      滞后{lag:>3}h: {res['acf_obs'][lag]:.3f} vs {res['acf_sim'][lag]:.3f}")


def save_output(res: dict, outdir: Path, tag: str):
    outdir.mkdir(parents=True, exist_ok=True)
    twy = pd.DataFrame({"ws": res["ws_sim"], "wd": res["wd_sim_rounded"]})
    twy.to_csv(outdir / f"TWY_{tag}.csv", index=False)
    print(f"[输出] 已保存 {outdir / f'TWY_{tag}.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", type=str, default=None, help="城市名（见 config.SITES）")
    ap.add_argument("--synthetic", action="store_true", help="使用合成数据演示（不联网）")
    ap.add_argument("--years", type=int, default=5, help="合成数据的年数")
    ap.add_argument("--max-k", type=int, default=6, help="von Mises 混合最大分量数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", type=str, default="output")
    args = ap.parse_args()

    if args.synthetic:
        df = data_fetch.synthetic_data(years=args.years, seed=args.seed)
        tag = f"synthetic_{args.years}y"
    elif args.city:
        site = config.get_site(args.city)
        df = data_fetch.load_site(site)
        tag = site.name.replace(" ", "_").replace("(", "").replace(")", "")
    else:
        ap.error("请指定 --city 或 --synthetic")

    res = run_pipeline(df["ws"].to_numpy(), df["wd"].to_numpy(),
                       seed=args.seed, max_k=args.max_k)
    report(res)
    save_output(res, Path(args.outdir), tag)


if __name__ == "__main__":
    main()
