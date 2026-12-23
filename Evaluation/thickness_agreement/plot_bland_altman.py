"""Step 3 of the thickness agreement: figure of the total retinal thickness of SD-OCT vs SELFF-OCT (scatter with the identity line and the
OLS regression of SELFF-OCT on SD-OCT, and Bland-Altman plot). LoA: Bland & Altman (2007) method for multiple observations per individual.
Also prints the 95% ranges of the caption and the eyes outside the LoA.
usage: python plot_bland_altman.py [--thickness csv-files] [--out figures]
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from ba_stats import ba_rm

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--thickness", type=Path, default=HERE / "csv-files", help="output folder of thickness.py")
ap.add_argument("--out", type=Path, default=HERE / "figures")
args = ap.parse_args()
CSV = args.thickness / "thickness_ILM-OB_RPE.csv"
OUT = args.out
OUT.mkdir(exist_ok=True)
LIM = (215, 345)

GRID_STYLE = dict(color='#eeeeee', linestyle='solid')
plt.rc('font', size=6); plt.rc('axes', labelsize=8); plt.rc('xtick', labelsize=6); plt.rc('ytick', labelsize=6)

df = pd.read_csv(CSV, dtype={'subject': str})
sp = df["thickness_SD-OCT"].values; ho = df["thickness_SELFF-OCT"].values
avg, diff = (sp + ho) / 2, sp - ho
bias, _, _, (loa_lo, loa_hi) = ba_rm(diff, df.subject.values)
lr = stats.linregress(sp, ho); r = lr.rvalue  # SELFF-OCT on SD-OCT (SD-OCT: smaller measurement error)
print(f"thicknesses: {CSV}")
(sp_lo, sp_hi), (ho_lo, ho_hi) = np.percentile(sp, [2.5, 97.5]), np.percentile(ho, [2.5, 97.5])
print(f"95% ranges (2.5-97.5 percentile): SD-OCT {sp_lo:.0f}-{sp_hi:.0f}, SELFF-OCT {ho_lo:.0f}-{ho_hi:.0f}")
print(f"n={len(df)} eyes / {df.subject.nunique()} participants; r={r:.3f}; bias={bias:.2f}; LoA {loa_lo:.2f} .. {loa_hi:.2f}")
print("outside LoA:", df.loc[(diff < loa_lo) | (diff > loa_hi), ['subject', 'eye']].assign(diff=diff[(diff < loa_lo) | (diff > loa_hi)]).to_string(index=False))

fig, ax = plt.subplots(figsize=(5, 2), dpi=300, ncols=2)
mk = dict(color='b', s=9, edgecolor='k', linewidth=0.3, zorder=3)
ax[0].scatter(sp, ho, **mk)
x = np.linspace(sp.min(), sp.max(), 100)
ax[0].plot(LIM, LIM, color='gray', linestyle=':', linewidth=1, zorder=2, label='Identity')
ax[0].plot(x, lr.intercept + lr.slope * x, color='k', linestyle='--', zorder=4, label='OLS regression')
ax[0].legend(loc='lower right', frameon=True, framealpha=0.9, edgecolor='none')
ax[0].set_xlabel("SD-OCT [µm]"); ax[0].set_ylabel("SELFF-OCT [µm]")
ax[0].set_xlim(LIM); ax[0].set_ylim(LIM)
ax[0].text(0.08, 0.95, f'$r\\,=\\,${r:.2f}\n$r^2\\,=\\,{r**2:.2f}$', transform=ax[0].transAxes, va='top',
           color='k', bbox=dict(facecolor='w', alpha=0.9, linewidth=0., boxstyle='round,pad=0.5'), zorder=11, fontstyle='italic')

ax[1].scatter(avg, diff, **mk)
ax[1].axhline(bias, color='gray', linestyle='--')
ax[1].axhline(loa_hi, color='red', linestyle='--')
ax[1].axhline(loa_lo, color='red', linestyle='--')
ax[1].set_xlim(LIM)
ax[1].set_xlabel('Average [µm]'); ax[1].set_ylabel('Difference [µm]')
box = dict(color='k', zorder=11, bbox=dict(facecolor='w', linewidth=0., boxstyle='round,pad=0.1'), ha='right', va='top',
           xytext=(0, -3), textcoords='offset points', annotation_clip=False)
for y, lab in ((bias, 'Mean'), (loa_hi, 'Upper LoA'), (loa_lo, 'Lower LoA')):
    ax[1].annotate(f'{lab}\n{y:.1f}', (LIM[1], y), **box)

for a in ax:
    a.set_axisbelow(True)
    a.spines['top'].set_visible(False); a.spines['right'].set_visible(False)
    a.xaxis.grid(**GRID_STYLE); a.yaxis.grid(**GRID_STYLE)
plt.tight_layout()
for ext in ("eps", "pdf"):
    fig.savefig(OUT / f"BlandAltman_total_retina.{ext}", bbox_inches='tight', dpi=300)
print("saved to", OUT)
