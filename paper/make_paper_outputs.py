"""
Chronos-BSD - single source for all case-study tables and figures of the paper.

Usage:
    python make_paper_outputs.py <data_dir> <output_dir>

<data_dir> must contain
    blocklist_patergassen_metasandstone_m3.txt
    blocklist_obersee_barriers_1988-2017_491_m3.txt

Fitting rules are identical to chronos-bsd.py (MLE on a = V^(1/3); loc set to 0 if
negative; for weibull_min and lognorm loc capped at 0.95*min(a)). Only a location
parameter fixed at 0 is not counted as a free parameter in AIC/BIC; the data-dependent
cap 0.95*min(a) is counted.
All numbers are written to <output_dir>/results.json and printed to the console.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

MODELS = ["genexpon", "weibull_min", "lognorm"]
N_SHAPE = {"genexpon": 3, "weibull_min": 1, "lognorm": 1}
COLORS = {"genexpon": "#800020", "weibull_min": "#C05A3E", "lognorm": "#006400"}
ALPHA = 0.05
T_LIST = [1, 5, 10, 25, 30, 50, 75, 100, 150, 300, 1000]
PCT = [0, 25, 50, 75, 95, 96, 97, 98, 100]

# ---------------- case-study definitions ----------------------------------------
PAT = dict(file="blocklist_patergassen_metasandstone_m3.txt",
           scenarios=[dict(name="A", v_ref=0.38, t_ref=29.0, k=1),
                      dict(name="B", v_ref=0.11, t_ref=10.0, k=3)],
           obs=[(0.01, 38), (0.11, 3), (0.38, 1)], obs_years=29.0)
OBS = dict(file="blocklist_obersee_barriers_1988-2017_491_m3.txt",
           barrier_km=0.279, barrier_years=29.0,              # Laimer, pers. comm. 2026
           anchor=dict(v_ref=1.0, t_ref=25.0, k=2),           # rail record, Laimer (2019)
           rail_max=dict(v_low=2.0, v_high=2.5, exposure=3.4 * 47.0),
           thresholds=[0.0001, 0.001, 0.01, 0.1, 0.3],
           truncations=[0.0001, 0.001, 0.005, 0.01])

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
                     "axes.linewidth": 0.6, "mathtext.default": "regular"})


# ---------------- core functions ------------------------------------------------
def load(path):
    with open(path, encoding="utf-8") as fh:
        return np.array([float(x.replace(",", ".")) for x in fh.read().split()])


def fit(a, name):
    d = getattr(stats, name)
    p = d.fit(a)
    fixed = False   # True only if loc is fixed a priori at the physical origin (loc = 0)
    if p[-2] < 0:
        p, fixed = d.fit(a, floc=0), True
    elif name in ("weibull_min", "lognorm") and p[-2] >= 0.99 * a.min():
        # data-dependent bound 0.95*min(a): loc is still determined from the sample -> counted
        p = d.fit(a, floc=a.min() * 0.95)
    k = N_SHAPE[name] + 1 + (0 if fixed else 1)
    return d, tuple(float(x) for x in p), fixed, k


def gof(a, d, p, k):
    ll = float(np.sum(np.log(np.clip(d.pdf(a, *p), 1e-12, None))))
    D, pv = stats.kstest(a, d.cdf, args=p)
    n = len(a)
    return dict(D=float(D), p=float(pv), AIC=2 * k - 2 * ll, BIC=k * np.log(n) - 2 * ll, k=k)


def garwood(k, t_ref):
    dt = k * t_ref
    return (stats.chi2.ppf(ALPHA / 2, 2 * k) / (2 * dt),
            stats.chi2.ppf(1 - ALPHA / 2, 2 * (k + 1)) / (2 * dt))


def v_t(d, p, lam0, T):
    return float(d.ppf(1 - 1 / (lam0 * T), *p) ** 3) if lam0 * T >= 1 else None


def rate(d, p, lam0, v):
    return lam0 * d.sf(np.cbrt(v), *p)


def sorting(arr_a):
    d10, d16, d30, d60, d84, d90 = arr_a
    return dict(Cu=d60 / d10, Cc=d30 ** 2 / (d10 * d60), d84_d16=d84 / d16, V90_V10=(d90 / d10) ** 3)


def oenorm(V):
    n, v75, vmax = len(V), float(np.percentile(V, 75)), float(V.max())
    rows = []
    for i, al in [(5, 1.5), (4, 1.25), (3, 1.125), (2, 1.0625), (1, 1.0)]:
        eps = 1 + 50 * (i / n) ** 2
        vbb = vmax * (al - 1) + eps * v75 * (2 - al) if v75 < vmax / eps else vmax
        rows.append(dict(cls=i, alpha=al, eps=eps, thr=v75 * eps, VBB=vbb))
    return dict(n=n, V75=v75, Vmax=vmax, rows=rows)


def describe_sample(V, a, fits):
    out = dict(percentiles={}, sorting={})
    out["percentiles"]["sample"] = [float(np.percentile(a, q) ** 3) for q in PCT]
    out["sorting"]["sample"] = sorting(np.percentile(a, [10, 16, 30, 60, 84, 90]))
    for m, (d, p, fixed, k) in fits.items():
        out["percentiles"][m] = [float(d.ppf(q / 100, *p) ** 3) for q in PCT]
        out["sorting"][m] = sorting(np.array([d.ppf(q / 100, *p) for q in [10, 16, 30, 60, 84, 90]]))
    return out


# ---------------- figures ---------------------------------------------------------
def sec_T_axis(ax):
    s = ax.secondary_yaxis("right", functions=(lambda x: 1 / np.clip(x, 1e-12, None),
                                               lambda x: 1 / np.clip(x, 1e-12, None)))
    s.set_ylabel("Return period T [a]")


def fig_fit(a, fits, fname, out):
    """PDF, CDF and exceedance plot in block-axis space (as Step 2 of the app)."""
    fig, ax = plt.subplots(1, 3, figsize=(7.48, 2.4), constrained_layout=True)
    q = np.linspace(0.01, 1.0, 100)
    ea = np.quantile(a, q)
    ax[0].hist(a, bins="auto", density=True, color="tab:blue", alpha=0.25, label="Sample")
    ax[1].plot(ea, q, color="tab:blue", lw=5, alpha=0.25, label="Sample")
    srt = np.sort(a)
    ax[2].plot(srt, 1 - np.arange(1, len(a) + 1) / (len(a) + 1), "o", ms=2, color="tab:blue",
               alpha=0.5, label="Sample")
    for m, (d, p, _, _) in fits.items():
        x = np.linspace(d.ppf(0.001, *p), d.ppf(0.9995, *p), 400)
        ax[0].plot(x, d.pdf(x, *p), color=COLORS[m], lw=1, label=m)
        ax[1].plot(x, d.cdf(x, *p), color=COLORS[m], lw=1, label=m)
        ax[2].plot(x, d.sf(x, *p), color=COLORS[m], lw=1, label=m)
    ax[0].set(xlabel="Block axis a [m]", ylabel="Probability density f(a)")
    ax[1].set(xlabel="Block axis a [m] (log)", ylabel="Cumulative probability F(a)", xscale="log")
    from matplotlib.ticker import FuncFormatter, NullFormatter, LogLocator
    ax[1].xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax[1].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax[1].xaxis.set_minor_formatter(NullFormatter())
    ax[2].set(xlabel="Block axis a [m]", ylabel="Exceedance probability 1 − F(a)", yscale="log",
              ylim=(1 / (len(a) * 5), 1.2))
    for i, t in enumerate(["(a)", "(b)", "(c)"]):
        ax[i].set_title(t, loc="left", fontsize=8, fontweight="normal")
        ax[i].grid(True, ls=":", lw=0.5, color="0.8")
    ax[0].legend(frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{fname}.{ext}", dpi=600)
    plt.close(fig)


def fig_patergassen(V, out, res):
    a = np.cbrt(V)
    d, p, _, _ = fit(a, "lognorm")
    fig, axes = plt.subplots(1, 2, figsize=(7.48, 3.0), sharey=True, constrained_layout=True)
    for ax, sc in zip(axes, PAT["scenarios"]):
        exc = d.sf(np.cbrt(sc["v_ref"]), *p)
        lam0 = (1 / sc["t_ref"]) / exc
        rl, rh = garwood(sc["k"], sc["t_ref"])
        v = np.geomspace(V.min(), 12, 400)
        ax.fill_between(v, rate(d, p, rl / exc, v), rate(d, p, rh / exc, v), color="#9ecae1",
                        alpha=0.45, lw=0, label="95% Poisson–Garwood band")
        ax.plot(v, rate(d, p, lam0, v), color="#1f4e79", lw=1.4, label="Calibrated model (lognorm)")
        ax.axhline(1 / 150, color="0.35", lw=0.7, ls="--")
        ax.text(V.min() * 1.15, 1 / 150 * 1.25, "T = 150 a", fontsize=6.5, color="0.3")
        ax.scatter([o[0] for o in PAT["obs"]], [o[1] / PAT["obs_years"] for o in PAT["obs"]], s=26,
                   facecolor="white", edgecolor="black", lw=0.8, zorder=4,
                   label="Barrier inventory, 940 m (N(≥V)/29 a)")
        ax.scatter([sc["v_ref"]], [1 / sc["t_ref"]], s=34, color="#c62828", edgecolor="black", lw=0.6,
                   zorder=5, label="Calibration anchor")
        ax.set(xscale="log", yscale="log", xlabel="Block volume V [m³]", xlim=(V.min() * 0.9, 12))
        ax.set_title(f"({'ab'[PAT['scenarios'].index(sc)]}) Scenario {sc['name']}  ($V_{{ref}}$ = "
                     f"{sc['v_ref']} m³, $T_{{ref}}$ = {sc['t_ref']:g} a, k = {sc['k']})",
                     loc="left", fontsize=8, fontweight="normal")
        ax.grid(True, ls=":", lw=0.5, color="0.75")
        sec_T_axis(ax)
    axes[0].set(ylabel="Annual exceedance rate λ(V) [a⁻¹]", ylim=(1e-5, 5))
    axes[0].legend(loc="lower left", frameon=True, framealpha=0.9, edgecolor="0.8")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"Fig3_Patergassen.{ext}", dpi=600)
    plt.close(fig)


def fig_obersee(V, fits, out):
    exp = OBS["barrier_km"] * OBS["barrier_years"]
    anc = OBS["anchor"]
    v = np.geomspace(V.min(), 12, 400)
    th = OBS["thresholds"] + [float(V.max())]
    obs_r = [(V >= t).sum() / exp for t in th]
    rm = OBS["rail_max"]; vg = np.sqrt(rm["v_low"] * rm["v_high"])

    def common(ax):
        ax.axhline(1 / 150, color="0.35", lw=0.7, ls="--")
        ax.text(V.min() * 1.15, 1 / 150 * 1.25, "T = 150 a", fontsize=6.5, color="0.3")
        ax.scatter(th, obs_r, s=26, facecolor="white", edgecolor="black", lw=0.8, zorder=4,
                   label="Barrier inventory, 279 m (N(≥V)/29 a)")
        ax.errorbar([vg], [1 / rm["exposure"]], xerr=[[vg - rm["v_low"]], [rm["v_high"] - vg]], fmt="D",
                    ms=5, color="#ef6c00", mec="black", mew=0.6, capsize=2, lw=1, zorder=5,
                    label="Largest rail-recorded block, 2.0–2.5 m³")
        ax.scatter([anc["v_ref"]], [1 / anc["t_ref"]], s=34, color="#c62828", edgecolor="black", lw=0.6,
                   zorder=6, label="Rail anchor (≥1.0 m³, 25 a)")
        ax.set(xscale="log", yscale="log", xlabel="Block volume V [m³]", xlim=(V.min() * 0.8, 12))
        ax.grid(True, ls=":", lw=0.5, color="0.75")
        sec_T_axis(ax)

    fig, axes = plt.subplots(1, 2, figsize=(7.48, 3.1), sharey=True, constrained_layout=True)
    # (a) lognorm: Option 1 with band + Option 2
    d, p, _, _ = fits["lognorm"]
    exc = d.sf(np.cbrt(anc["v_ref"]), *p)
    rl, rh = garwood(anc["k"], anc["t_ref"])
    axes[0].fill_between(v, rate(d, p, rl / exc, v), rate(d, p, rh / exc, v), color="#9ecae1",
                         alpha=0.45, lw=0, label="95% Poisson–Garwood band (Option 1)")
    axes[0].plot(v, rate(d, p, (1 / anc["t_ref"]) / exc, v), color="#1f4e79", lw=1.4,
                 label="Option 1: rail anchor")
    axes[0].plot(v, rate(d, p, len(V) / exp, v), color="#2e7d32", lw=1.2, ls=(0, (4, 2)),
                 label="Option 2: λ₀ from barrier counts")
    common(axes[0])
    axes[0].set_title("(a) lognorm: Option 1 vs. Option 2", loc="left", fontsize=8, fontweight="normal")
    # (b) all models, Option 1
    for m in MODELS:
        dm, pm, _, _ = fits[m]
        em = dm.sf(np.cbrt(anc["v_ref"]), *pm)
        axes[1].plot(v, rate(dm, pm, (1 / anc["t_ref"]) / em, v), color=COLORS[m], lw=1.2,
                     label=f"{m} (Option 1)")
    common(axes[1])
    axes[1].set_title("(b) Candidate models calibrated to the rail anchor", loc="left", fontsize=8,
                      fontweight="normal")
    axes[0].set(ylabel="Exceedance rate λ(V) per 1,000 m [a⁻¹]", ylim=(1e-4, 3e4))
    axes[0].legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="0.8", fontsize=5.8)
    h, l = axes[1].get_legend_handles_labels()
    axes[1].legend(h[:3], l[:3], loc="lower left", frameon=True, framealpha=0.9, edgecolor="0.8",
                   fontsize=5.8)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"Fig5_Obersee.{ext}", dpi=600)
    plt.close(fig)


# ---------------- main --------------------------------------------------------------
def main(data_dir, out):
    res = {}
    # ---- Patergassen (unchanged case; checked here for consistency) ----
    Vp = load(data_dir / PAT["file"]); ap = np.cbrt(Vp)
    fits_p = {m: fit(ap, m) for m in MODELS}
    res["patergassen"] = dict(gof={m: gof(ap, *fits_p[m][:2], fits_p[m][3]) for m in MODELS},
                              params={m: dict(p=fits_p[m][1], loc_fixed=fits_p[m][2]) for m in MODELS})
    fig_fit(ap, fits_p, "Fig2_Patergassen_fit", out)
    fig_patergassen(Vp, out, res)

    # ---- Obersee ----
    V = load(data_dir / OBS["file"]); a = np.cbrt(V)
    exp = OBS["barrier_km"] * OBS["barrier_years"]
    fits = {m: fit(a, m) for m in MODELS}
    r = dict(n=len(V), exposure_km_a=exp, lambda0_barrier=len(V) / exp)
    r.update(describe_sample(V, a, fits))
    r["params"] = {m: dict(p=fits[m][1], loc_fixed=fits[m][2]) for m in MODELS}
    r["gof"] = {m: gof(a, *fits[m][:2], fits[m][3]) for m in MODELS}
    anc = OBS["anchor"]; rl, rh = garwood(anc["k"], anc["t_ref"])
    r["option1"], r["option2"], r["counts"] = {}, {}, {}
    for m, (d, p, _, _) in fits.items():
        exc = d.sf(np.cbrt(anc["v_ref"]), *p)
        lam0 = (1 / anc["t_ref"]) / exc
        r["option1"][m] = dict(lambda0=lam0, VT={T: v_t(d, p, lam0, T) for T in T_LIST},
                               CI150=[v_t(d, p, rl / exc, 150), v_t(d, p, rh / exc, 150)],
                               V_rail_exposure=v_t(d, p, lam0, OBS["rail_max"]["exposure"]))
        l2 = len(V) / exp
        r["option2"][m] = dict(lambda0=l2, VT={T: v_t(d, p, l2, T) for T in T_LIST},
                               T_anchor=float(1 / (l2 * exc)))
        r["counts"][m] = {t: dict(obs_n=int((V >= t).sum()), obs_rate=float((V >= t).sum() / exp),
                                  model=float(rate(d, p, lam0, t)), band=[float(rate(d, p, rl / exc, t)),
                                                                          float(rate(d, p, rh / exc, t))])
                          for t in OBS["thresholds"]}
        rm = OBS["rail_max"]
        r["counts"][m]["rail_max"] = dict(obs_rate=1 / rm["exposure"], band_at_vlow=[
            float(rate(d, p, rl / exc, rm["v_low"])), float(rate(d, p, rh / exc, rm["v_low"]))],
            band_at_vhigh=[float(rate(d, p, rl / exc, rm["v_high"])), float(rate(d, p, rh / exc, rm["v_high"]))])
    # truncation sensitivity (lognorm)
    r["truncation"] = []
    for vmin in OBS["truncations"]:
        Vt = V[V >= vmin]; at = np.cbrt(Vt)
        d, p, _, _ = fit(at, "lognorm")
        exc = d.sf(np.cbrt(anc["v_ref"]), *p); l1 = (1 / anc["t_ref"]) / exc; l2 = len(Vt) / exp
        r["truncation"].append(dict(vmin=vmin, n=len(Vt), lambda0_opt1=l1, lambda0_opt2=l2,
                                    V150_opt1=v_t(d, p, l1, 150), V150_opt2=v_t(d, p, l2, 150),
                                    V1000_opt1=v_t(d, p, l1, 1000), T_anchor_opt2=float(1 / (l2 * exc))))
    r["oenorm"] = oenorm(V)
    res["obersee"] = r
    fig_fit(a, fits, "Fig4_Obersee_fit", out)
    fig_obersee(V, fits, out)

    with open(out / "results.json", "w") as fh:
        json.dump(res, fh, indent=1, default=lambda o: None if o is None else float(o))
    return res


if __name__ == "__main__":
    data_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    res = main(data_dir, out)
    print(json.dumps(res["obersee"]["gof"], indent=1))
