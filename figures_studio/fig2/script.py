"""Generate V2 Fig 2: Exact moment-based replacement of analytical cubic control (replaces figure01_reconstruction.pdf)."""

import csv
import math
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

KIT_DIR = Path(r"<LOCAL_WORKSPACE_REDACTED>")
sys.path.insert(0, str(KIT_DIR))
import q1_figure_kit as qk  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

r_src = np.linspace(0.0, 1.0, 201)
c_src = -4.0 * r_src**3 + 5.5 * r_src**2 - 1.5 * r_src

c0 = 1.0 / 12.0 - 1.0 / 5.0 - math.sqrt(3759.0) / 420.0
cm = 1.0 / 12.0 + math.sqrt(3759.0) / 420.0
cend = 1.0 / 12.0 + 1.0 / 5.0 - math.sqrt(3759.0) / 420.0
r_rep = np.array([0.0, 0.5, 1.0])
c_rep = np.array([c0, cm, cend])

csv_path = OUT_DIR / "plot_data.csv"
with csv_path.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["r", "c_source", "c_hat_piecewise"])
    c_hat_grid = np.interp(r_src, r_rep, c_rep)
    for rr, cs, ch in zip(r_src, c_src, c_hat_grid):
        w.writerow([f"{rr:.6f}", f"{cs:.8f}", f"{ch:.8f}"])

preset = qk.apply_style("elsevier_cassc", base_font=9.8, title_font=10.2, tick_font=9.2, legend_font=8.8)
fig, ax = plt.subplots(figsize=(preset["width_1col"] * 1.15, 3.10), constrained_layout=True)

ax.plot(r_src, c_src, color=qk.OI["blue"], linewidth=2.1, label=r"Analytical source $c(r) = -4r^3 + \frac{11}{2}r^2 - \frac{3}{2}r$")
ax.plot(r_rep, c_rep, color=qk.OI["orange"], marker="s", linestyle="-", linewidth=1.9, label=r"Two-piece representative $\widehat{c}(r)$")
ax.plot([0.0, 0.0], [0.0, c0], color=qk.OI["orange"], linestyle=":", linewidth=1.4)
ax.plot([1.0, 1.0], [cend, 0.0], color=qk.OI["orange"], linestyle=":", linewidth=1.4)
ax.scatter([0.0, 1.0], [0.0, 0.0], color=qk.OI["black"], s=34, zorder=6)

qk.add_clean_lateral_callout(ax, xy=(0.0, c0), xytext=(0.18, -0.29), text=r"$c_0 \approx -0.2626$", color=qk.OI["orange"], side="right", shrinkB=6.0, fontsize=8.6, bold=False)
qk.add_clean_lateral_callout(ax, xy=(0.5, cm), xytext=(0.28, 0.25), text=r"$c_m \approx +0.2293$", color=qk.OI["orange"], side="left", shrinkB=6.0, fontsize=8.6, bold=False)
qk.add_clean_lateral_callout(ax, xy=(1.0, cend), xytext=(0.68, -0.22), text=r"Matched $(h,x,q,M,d)$" + "\n" + r"$(1,0,\frac{1}{12},\frac{23}{840},\frac{1}{30})$", color=qk.OI["blue"], side="left", ha="center", shrinkB=6.0, fontsize=8.5, bold=False)

qk.style_axes(ax, grid="major")
ax.set_xlim(-0.06, 1.06)
ax.set_ylim(-0.39, 0.43)
ax.set_xticks([0.0, 0.5, 1.0])
ax.set_xticklabels([r"$0$", r"$h/2$", r"$h=1$"])
ax.set_yticks([-0.3, 0.0, 0.3])
ax.set_xlabel(r"Nondimensionalized physical time $r$")
ax.set_ylabel(r"Cumulative control")
ax.set_title(r"Exact Step-Three Signature Replacement ($\beta > 0$)")
qk.place_top_legend(fig, ncol=1, y=1.01, fontsize=8.8)

qk.export_figure(
    fig,
    OUT_DIR,
    "fig2",
    overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig2.pdf",
    source_csvs=[csv_path],
    preset="elsevier_cassc",
    dpi=600,
    notes="V2 Fig 2 exact moment-based replacement (elsevier_cassc STIX)",
)
print("Generated 17_J27 fig2 cleanly.")
