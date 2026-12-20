"""绘图：风玫瑰、Weibull 对比、ACF 对比。"""
import numpy as np
import matplotlib.pyplot as plt

from discretize import N_DIR, DIR_WIDTH


def wind_rose(wd_obs, wd_sim, n_dir=N_DIR, ax=None, title="Wind rose"):
    if ax is None:
        ax = plt.subplot(111, projection="polar")
    bins = np.arange(0, 360 + DIR_WIDTH, DIR_WIDTH)
    for wd, label, color in [(wd_obs, "Observed", "tab:blue"),
                             (wd_sim, "Simulated", "tab:red")]:
        h, _ = np.histogram(wd, bins=bins)
        theta = np.deg2rad((bins[:-1] + DIR_WIDTH / 2.0))
        ax.bar(theta, h / h.sum(), width=np.deg2rad(DIR_WIDTH),
               label=label, color=color, alpha=0.5, edgecolor="k", linewidth=0.4)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_title(title)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
    return ax


def weibull_comparison(ws_obs, ws_sim, c_obs, k_obs, c_sim, k_sim, ax=None):
    from scipy.stats import weibull_min
    if ax is None:
        _, ax = plt.subplots()
    x = np.linspace(0, max(ws_obs.max(), ws_sim.max()) * 1.1, 200)
    ax.hist(ws_obs, bins=60, density=True, alpha=0.4, label="Observed", color="tab:blue")
    ax.hist(ws_sim, bins=60, density=True, alpha=0.4, label="Simulated", color="tab:red")
    ax.plot(x, weibull_min.pdf(x, k_obs, 0, c_obs), "b-",
            label=f"Obs Weibull (c={c_obs:.2f}, k={k_obs:.2f})")
    ax.plot(x, weibull_min.pdf(x, k_sim, 0, c_sim), "r--",
            label=f"Sim Weibull (c={c_sim:.2f}, k={k_sim:.2f})")
    ax.set_xlabel("Wind speed (m/s)")
    ax.set_ylabel("Density")
    ax.legend()
    return ax


def acf_comparison(acf_obs, acf_sim, lags, ax=None):
    if ax is None:
        _, ax = plt.subplots()
    ax.plot(lags, acf_obs, "bo-", label="Observed")
    ax.plot(lags, acf_sim, "rs--", label="Simulated")
    ax.set_xscale("log")
    ax.set_xticks(lags)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Lag (h)")
    ax.set_ylabel("ACF")
    ax.legend()
    return ax
