"""Step 4 of the thickness agreement: test for a proportional bias of the total retinal thickness.

Main test (reported in the paper): ordinary least squares (OLS) regression of SELFF-OCT on SD-OCT and two-sided t-test
of the slope against 1 (1 = no proportional bias), with cluster-robust standard errors (eyes clustered within
participants, CR1 correction, t distribution with n_participants - 1 degrees of freedom).
SD-OCT is the regressor because its measurement error is smaller: measurement error in the regressor flattens the OLS
slope (regression dilution), measurement error in the response only widens the CI.

Supplementary statistics (not reported in the paper):
  - slope of the difference (SD-OCT - SELFF-OCT) on the mean: the trend in the Bland-Altman plot. Difference and mean
    share the measurement errors, so their covariance is (Var(SD-OCT) - Var(SELFF-OCT)) / 2, and the larger variance of
    SELFF-OCT alone produces a negative slope (Pitman-Morgan test of equal variances, assumes independent eyes),
  - the reverse regression of SD-OCT on SELFF-OCT, flattened by the measurement error of SELFF-OCT,
  - upper bound of the measurement error of each device from fellow eyes: Var(OD - OS) = Var(true OD - true OS)
    + 2 sigma^2 >= 2 sigma^2 (independent errors of both eyes), and the OLS slope corrected for the largest possible
    regression dilution by the SD-OCT error,
  - Deming regression slopes of SELFF-OCT on SD-OCT for assumed error variance ratios (SELFF-OCT / SD-OCT),
  - slope of the absolute residuals of the Bland-Altman trend on the mean (constant spread of the differences).
95% CIs of these statistics from a cluster bootstrap over participants (10,000 resamples, percentile intervals).

usage: python trend_analysis.py [--thickness csv-files]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
N_BOOT = 10000
LAMBDAS = [1, 4, 16]  # assumed ratio of the error variances, SELFF-OCT / SD-OCT


def ols_slope(x, y):
    return np.cov(x, y)[0, 1] / x.var(ddof=1)


def slope_test(x, y, groups, h0=1.0):
    """OLS slope of y on x, cluster-robust (CR1) SE, two-sided t-test of slope = h0 (df = clusters - 1)."""
    X = np.c_[np.ones_like(x), x]
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    bread = np.linalg.inv(X.T @ X)
    ids = np.unique(groups)
    meat = sum(np.outer(X[groups == g].T @ e[groups == g], X[groups == g].T @ e[groups == g]) for g in ids)
    n, k = len(y), len(ids)
    se = np.sqrt((bread @ meat @ bread)[1, 1] * k / (k - 1) * (n - 1) / (n - 2))
    t = (beta[1] - h0) / se
    tc = stats.t.ppf(0.975, k - 1)
    return beta[1], beta[1] - tc * se, beta[1] + tc * se, t, k - 1, 2 * stats.t.sf(abs(t), k - 1)


def deming_slope(x, y, lam):
    """Deming regression of y on x, lam = error variance of y / error variance of x."""
    sxx, syy, sxy = x.var(ddof=1), y.var(ddof=1), np.cov(x, y)[0, 1]
    return (syy - lam * sxx + np.sqrt((syy - lam * sxx) ** 2 + 4 * lam * sxy ** 2)) / (2 * sxy)


def fellow_eye_bound(df, col):
    """Upper bound of the measurement error SD of one device: SD(OD - OS) / sqrt(2), participants with both eyes."""
    w = df.pivot(index="subject", columns="eye", values=col).dropna()
    return (w["OD"] - w["OS"]).std(ddof=1) / np.sqrt(2)


def estimates(df):
    sd, selff = df["thickness_SD-OCT"].values, df["thickness_SELFF-OCT"].values
    d, m = sd - selff, (sd + selff) / 2
    b = ols_slope(m, d)
    res = np.abs(d - (d.mean() + b * (m - m.mean())))
    b_sd = fellow_eye_bound(df, "thickness_SD-OCT")
    slope = ols_slope(sd, selff)
    return {"slope_SELFF_on_SD": slope,
            "slope_SD_on_SELFF": ols_slope(selff, sd),
            "slope_diff_on_mean": b,
            "slope_absres_on_mean": ols_slope(m, res),
            "sd_SD-OCT": sd.std(ddof=1), "sd_SELFF-OCT": selff.std(ddof=1),
            "error_sd_bound_SD-OCT": b_sd,
            "error_sd_bound_SELFF-OCT": fellow_eye_bound(df, "thickness_SELFF-OCT"),
            "slope_SELFF_on_SD_corrected_max": slope / (1 - b_sd ** 2 / sd.var(ddof=1)),
            **{f"deming_slope_lambda_{lam:g}": deming_slope(sd, selff, lam) for lam in LAMBDAS}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thickness", type=Path, default=HERE / "csv-files", help="output folder of thickness.py")
    a = ap.parse_args()
    df = pd.read_csv(a.thickness / "thickness_ILM-OB_RPE.csv", dtype={"subject": str})
    sd, selff, subj = df["thickness_SD-OCT"].values, df["thickness_SELFF-OCT"].values, df.subject.values
    ids = np.unique(subj)
    print(f"n={len(df)} eyes / {len(ids)} participants")
    rows = []
    for name, x, y in [("SELFF-OCT on SD-OCT", sd, selff), ("SD-OCT on SELFF-OCT", selff, sd)]:
        b, lo, hi, t, dof, p = slope_test(x, y, subj)
        print(f"t-test slope = 1, {name}: slope={b:.3f} [{lo:.3f}, {hi:.3f}] t={t:.2f} df={dof} p={p:.2g}")
        rows.append({"statistic": f"ttest_slope_{name.replace(' ', '_')}", "estimate": b, "ci_lo": lo, "ci_hi": hi,
                     "t": t, "df": dof, "p": p})
    r_pm, p_pm = stats.pearsonr(sd - selff, sd + selff)
    print(f"Pitman-Morgan test: r(diff, sum)={r_pm:.3f}, p={p_pm:.2g}")
    rows.append({"statistic": "pitman_morgan_r", "estimate": r_pm, "p": p_pm})

    est = estimates(df)
    rng = np.random.default_rng(0)
    idx = {s: np.where(subj == s)[0] for s in ids}
    boot = []
    for _ in range(N_BOOT):
        pick = rng.choice(ids, len(ids))
        # resampled participants get new ids, so that duplicates are separate participants
        parts = [df.iloc[idx[s]].assign(subject=str(j)) for j, s in enumerate(pick)]
        boot.append(list(estimates(pd.concat(parts)).values()))
    ci = np.nanpercentile(np.array(boot), [2.5, 97.5], axis=0)
    for k, (name, v) in enumerate(est.items()):
        rows.append({"statistic": name, "estimate": v, "ci_lo": ci[0, k], "ci_hi": ci[1, k]})
        print(f"{name:34s} {v:8.3f}  [{ci[0, k]:.3f}, {ci[1, k]:.3f}]")
    out = a.thickness / "trend_analysis.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("saved to", out)
