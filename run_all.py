"""批量跑完 config.py 里的所有城市，并把验证指标汇总成一张 CSV。

用法：
    # 全部城市按顺序跑（联网，耗时较长）
    python run_all.py

    # 只跑指定城市（名字用逗号分隔，带空格的要用引号包住整串）
    python run_all.py --only "Sanya,Dubai"

    # 跳过某些城市（例如之前已经跑过的，或网络失败的）
    python run_all.py --skip "Honolulu,Miami"

    # 其他参数
    python run_all.py --max-k 4 --seed 0 --outdir output

说明：
    - 每个城市跑完都会在终端打印一次验证结果；
    - 最终汇总写入 output\\summary.csv（utf-8-sig，Excel 可直接打开）。
"""
import argparse
import time
import traceback
from pathlib import Path

import pandas as pd

import config
import data_fetch
import main as pipeline


def run_one(site, outdir: Path, seed: int, max_k: int) -> dict:
    df = data_fetch.load_site(site)
    res = pipeline.run_pipeline(df["ws"].to_numpy(), df["wd"].to_numpy(),
                                seed=seed, max_k=max_k)
    pipeline.report(res)
    tag = site.name.replace(" ", "_").replace("(", "").replace(")", "")
    pipeline.save_output(res, outdir, tag)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-k", type=int, default=6, help="von Mises 混合最大分量数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", type=str, default="output")
    ap.add_argument("--only", type=str, default="", help="只跑这些城市（逗号分隔）")
    ap.add_argument("--skip", type=str, default="", help="跳过这些城市（逗号分隔）")
    ap.add_argument("--force", action="store_true", help="已生成结果的城市也重跑")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}

    todo = [s for s in config.SITES if (not only or s.name in only) and s.name not in skip]
    if not todo:
        print("没有要跑的城市（检查 --only/--skip 是否把列表过滤空了）")
        return

    print(f"共 {len(todo)} 个城市待跑。\n")

    summary = []
    for i, site in enumerate(todo, 1):
        print("\n" + "#" * 72)
        print(f"[{i}/{len(todo)}] {site.name} ({site.country}, "
              f"{site.start_year}-{site.end_year}, {site.koppen})")
        print("#" * 72)
        tag = site.name.replace(" ", "_").replace("(", "").replace(")", "")
        out_file = outdir / f"TWY_{tag}.csv"
        if out_file.exists() and not args.force:
            print(f"[跳过] 结果已存在：{out_file}")
            summary.append({
                "城市": site.name, "国家": site.country,
                "时段": f"{site.start_year}-{site.end_year}",
                "样本数": None, "状态": "跳过(已存在)",
                "风速均值_观测": None, "风速均值_生成": None,
                "Weibull_k_观测": None, "Weibull_k_生成": None,
                "风向众数_观测": None, "风向众数_生成": None,
                "JS散度": None, "耗时秒": 0.0,
            })
            continue
        t0 = time.time()
        try:
            res = run_one(site, outdir, seed=args.seed, max_k=args.max_k)
            row = {
                "城市": site.name,
                "国家": site.country,
                "时段": f"{site.start_year}-{site.end_year}",
                "样本数": len(res["ws_hist"]),
                "状态": "成功",
                "风速均值_观测": round(res["speed_obs"]["mean"], 3),
                "风速均值_生成": round(res["speed_sim"]["mean"], 3),
                "Weibull_k_观测": round(res["weibull_obs"]["k"], 3),
                "Weibull_k_生成": round(res["weibull_sim"]["k"], 3),
                "风向众数_观测": round(res["dir_obs"]["mode_dir"], 1),
                "风向众数_生成": round(res["dir_sim"]["mode_dir"], 1),
                "JS散度": round(res["js"], 4),
                "耗时秒": round(time.time() - t0, 1),
            }
        except Exception as e:
            traceback.print_exc()
            row = {
                "城市": site.name,
                "国家": site.country,
                "时段": f"{site.start_year}-{site.end_year}",
                "样本数": None,
                "状态": f"失败: {type(e).__name__}: {e}",
                "风速均值_观测": None, "风速均值_生成": None,
                "Weibull_k_观测": None, "Weibull_k_生成": None,
                "风向众数_观测": None, "风向众数_生成": None,
                "JS散度": None, "耗时秒": round(time.time() - t0, 1),
            }
        summary.append(row)

    df_sum = pd.DataFrame(summary)
    csv_path = outdir / "summary.csv"
    df_sum.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print("\n" + "=" * 72)
    print(f"全部结束，汇总已保存：{csv_path}")
    print("=" * 72)
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    main()
