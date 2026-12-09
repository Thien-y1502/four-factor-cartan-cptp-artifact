"""Generate V2 Fig 5: Exact ordered response surface and joint small-scale log-log law (replaces figure05_ordered_response.pdf)."""

import csv
import shutil
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import NullFormatter

KIT_DIR = Path(r"<LOCAL_WORKSPACE_REDACTED>")
sys.path.insert(0, str(KIT_DIR))
import q1_figure_kit as qk  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[2]
EXP_DIR = PAPER_DIR / "experiments"
OUT_DIR = Path(__file__).resolve().parent
LOCAL_CSV = OUT_DIR / "plot_data.csv"
shutil.copy2(EXP_DIR / "analytical_small_scale.csv", LOCAL_CSV)

surf_rows = list(csv.DictReader((EXP_DIR / "analytical_ordered_surface.csv").open("r", encoding="utf-8")))
h_u = np.sort(np.unique([float(r["h"]) for r in surf_rows]))
eta_u = np.sort(np.unique([float(r["eta"]) for r in surf_rows]))
H_grid, E_grid = np.meshgrid(h_u, eta_u)
Z_surf = np.array([float(r["minus_delta_mz"]) for r in surf_rows]).reshape(len(eta_u), len(h_u))

sc_rows = list(csv.DictReader(LOCAL_CSV.open("r", encoding="utf-8")))
eps = np.array([float(r["epsilon"]) for r in sc_rows])
exact_v = np.array([float(r["exact"]) for r in sc_rows])
lead_v = np.array([float(r["leading"]) for r in sc_rows])
res_v = np.array([float(r["residual"]) for r in sc_rows])

preset = qk.apply_style("elsevier_cassc", base_font=9.8, title_font=10.2, tick_font=9.0, legend_font=8.8)
fig = plt.figure(figsize=(preset["width_2col"], 3.30), constrained_layout=True)
gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0])

# Panel (a): 3D ordered response surface
ax1 = fig.add_subplot(gs[0, 0], projection="3d")
cmap_seq = LinearSegmentedColormap.from_list("oi_seq", ["#EFF6FB", qk.OI["blue"], "#0A3A5E"])
ax1.plot_surface(H_grid, E_grid, Z_surf, cmap=cmap_seq, edgecolor="#1E293B", linewidth=0.22, antialiased=True, alpha=0.95)
ax1.view_init(elev=25, azim=45)
ax1.set_xlim(0.05, 1.5); ax1.set_ylim(0.05, 1.5); ax1.set_zlim(0.0, 0.16)
ax1.set_xticks([0.5, 1.0, 1.5]); ax1.set_yticks([0.5, 1.0, 1.5]); ax1.set_zticks([0.0, 0.05, 0.10, 0.15])
ax1.set_xlabel(r"$h$", labelpad=3)
ax1.set_ylabel(r"$\eta$", labelpad=3)
ax1.zaxis.set_rotate_label(False)
ax1.set_zlabel(r"$-\Delta m_z$", rotation=90, labelpad=6)
ax1.set_title(r"(a) Exact Ordered Response ($31\times 31$)")

# Panel (b): Joint small-scale log-log response
ax2 = fig.add_subplot(gs[0, 1])
ax2.loglog(eps, exact_v, color=qk.OI["blue"], marker="o", markevery=5, linestyle="-", label=r"Exact $-\Delta m_z$")
ax2.loglog(eps, lead_v, color=qk.OI["orange"], linestyle="--", label=r"Leading $\varepsilon^3/3$")
ax2.loglog(eps, res_v, color=qk.OI["slate"], linestyle=":", linewidth=1.8, label=r"Absolute difference")

qk.style_axes(ax2, grid="major")
ax2.set_xlim(0.03, 1.45)
ax2.set_ylim(1.0e-8, 12.0)
ax2.set_xticks([0.05, 0.1, 0.2, 0.5, 1.0])
ax2.set_xticklabels(["0.05", "0.10", "0.20", "0.50", "1.00"])
ax2.xaxis.set_minor_formatter(NullFormatter())
ax2.set_xlabel(r"Joint scale $h = \eta = \varepsilon$")
ax2.set_ylabel(r"Magnitude")
ax2.set_title(r"(b) Joint Small-Scale Response")
qk.place_panel_top_legend(ax2, ncol=2, fontsize=8.5, title_above=False)

qk.add_clean_lateral_callout(
    ax2,
    xy=(eps[8], res_v[8]),
    xytext=(0.35, 3.0e-7),
    text=r"$O(\varepsilon^4)$ residual tail",
    color=qk.OI["slate"],
    side="right",
    ha="center",
    shrinkB=6.0,
    fontsize=8.6,
    bold=False,
)

qk.export_figure(
    fig,
    OUT_DIR,
    "fig5",
    overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig5.pdf",
    source_csvs=[LOCAL_CSV, EXP_DIR / "analytical_ordered_surface.csv"],
    preset="elsevier_cassc",
    dpi=600,
    notes="V2 Fig 5 ordered response surface and small-scale convergence (elsevier_cassc STIX)",
)
print("Generated 17_J27 fig5 cleanly.")
