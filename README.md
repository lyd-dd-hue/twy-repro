# TWY 复现项目

复现 Huo et al. (2026, *Applied Energy* 415:127915) 的核心统计方法：
用**混合阶马尔可夫链—蒙特卡洛框架**生成热带城市典型风年（TWY，8760 小时）。

## 环境

```powershell
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 快速开始

先跑不联网的合成数据演示（验证环境是否 OK）：

```powershell
python main.py --synthetic --years 3
```

再用真实数据复现某个城市（需要联网，Meteostat 会按经纬度自动找最近站点）：

```powershell
python main.py --city Haikou
python main.py --city Singapore
```

结果会打印统计指标，并把生成的 8760 小时 TWY 存到 `output/TWY_*.csv`。

## 项目结构

| 文件 | 作用 | 对应论文 |
|---|---|---|
| `config.py` | 27 个城市的经纬度与数据时段 | 表 1 |
| `data_fetch.py` | Meteostat 取数 + 质量控制 | 第 2 节 |
| `discretize.py` | 风速/风向离散化 | 3.1 |
| `markov.py` | 一阶/二阶/混合阶转移模型 | 3.2 |
| `sampling.py` | 蒙特卡洛顺序采样 | 3.3 |
| `reconstruct.py` | KDE + von Mises 混合重构 | 3.4 |
| `metrics.py` | KS、MWW、Weibull、JS、ACF | 3.5 |
| `main.py` | 主流程 | 全篇 |

## 复现要点（务必读）

1. **数据截止到 2023 年**：论文表 1 所有城市时段都到 2023 年。现在 Meteostat
   已更新 2024/2025 数据，`config.py` 里 `end_year` 已固定为 2023，不要改成“当前年份”。
2. **逐年完整率筛选**：论文只保留完整率 >85% 的年份（`data_fetch.py` 已实现）。
3. **风速单位**：Meteostat 返回 km/h，代码已统一换算为 m/s（除以 3.6）。
4. **站点选择**：默认按经纬度找最近站，可能和作者用的具体站点略有差异；
   若要严格对齐，可在 `config.py` 手动填 `station_id`。

## 与论文的差异说明

- 风速**尾部分箱**论文未给出精确宽度，这里用几何增长近似（`discretize.py` 可调）。
- 风向扇区的**起始角度**为 0°（即 [0°,22.5°) 为第一扇区），论文未明确起始约定，
  如需对齐可微调 `DIR_WIDTH` 的使用方式。
- **拉普拉斯平滑 α**：论文只写“较小的伪计数”，未给数值。默认取 `0.01`
  （`markov.py` 中 `ALPHA`）；若取 `1.0`，在高维状态空间会把平稳分布明显抹平。
- `metrics.mww_test` 为秩法 Mardia-Watson-Wheeler 检验（渐近 χ²(2)），可与
  R 的 `circular::watson.wheeler.test` 交叉核对。注意该检验对样本量极敏感，
  样本量很大时几乎必然给出很小的 p 值，与论文报告 p≈0.99 可能有出入；
  建议结合扇区频率、JS 散度、圆统计一起判断。
- 本文未实现 EnergyPlus 建筑能耗模拟部分（第 5 节），那需要 EnergyPlus 与 EPW 文件。

## 局限

论文验证是**样本内**验证（用同一批多年数据建模型、又用其统计特征当尺子），
本代码与其一致；如需更严格的样本外验证，可自行留出一年做交叉验证。
