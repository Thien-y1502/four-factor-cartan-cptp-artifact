"""Generate V2 Fig 1: Normalized feasibility disk and analytical representatives (replaces raster PNG)."""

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

# Generate exact analytical coordinates for plot_data.csv traceability
theta = np.linspace(0, 2 * math.pi, 361)
Q_circ = np.cos(theta)
Dn_circ = np.sin(theta)

# Panel (b) representatives: h=M=1, q=0, x=0 -> mu=0, sigma=1
r_grid = np.array([0.0, 0.5, 1.0])
def rep_knots(alpha: float, beta: float):
    c0 = -math.sqrt(3.0) * alpha - math.sqrt(3.0) * beta
    cm = math.sqrt(3.0) * beta
    c1 = math.sqrt(3.0) * alpha - math.sqrt(3.0) * beta
    return np.array([c0, cm, c1])

k_bnd = rep_knots(1.0, 0.0)
b_int = math.sqrt(1.0 - 0.55**2)
k_int = rep_knots(0.55, b_int)

csv_path = OUT_DIR / "plot_data.csv"
with csv_path.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["r", "c_boundary_1_0", "c_interior_055"])
    for rr, kb, ki in zip(r_grid, k_bnd, k_int):
        w.writerow([f"{rr:.2f}", f"{kb:.8f}", f"{ki:.8f}"])

preset = qk.apply_style("elsevier_cassc", base_font=9.8, title_font=10.2, tick_font=9.2, legend_font=8.8)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(preset["width_2col"], 3.30), constrained_layout=True)

# Panel (a): Normalized exact image Q^2 + Dn^2 <= 1
ax1.fill(Q_circ, Dn_circ, color=qk.OI["blue_bg"], alpha=0.9, zorder=1)
ax1.plot(Q_circ, Dn_circ, color=qk.OI["blue"], linewidth=1.9, zorder=2)
ax1.axhline(0, color="#94A3B8", linestyle=":", linewidth=0.8)
ax1.axvline(0, color="#94A3B8", linestyle=":", linewidth=0.8)
ax1.scatter([0.0], [1.0], color=qk.OI["blue"], marker="o", s=54, zorder=5)
ax1.scatter([0.0], [0.55], color=qk.OI["orange"], marker="s", s=54, zorder=5)
ax1.text(0.0, -0.56, r"Feasible:" + "\n" + r"$Q^2 + D_{\mathrm{n}}^2 \leq 1$", ha="center", va="center", fontsize=9.2, color=qk.OI["slate"])

qk.add_clean_lateral_callout(ax1, xy=(0.0, 1.0), xytext=(0.75, 1.12), text=r"Boundary $(0,1)$", color=qk.OI["blue"], side="right", shrinkB=6.0, fontsize=8.6, bold=False)
qk.add_clean_lateral_callout(ax1, xy=(0.0, 0.55), xytext=(0.05, 0.16), text=r"Interior $(0,0.55)$", color=qk.OI["orange"], side="right", ha="center", shrinkB=6.0, fontsize=8.6, bold=False)

qk.style_axes(ax1, grid="")
ax1.set_aspect("equal", adjustable="box")
ax1.set_xlim(-1.25, 1.75)
ax1.set_ylim(-1.22, 1.38)
ax1.set_xticks([-1, 0, 1])
ax1.set_yticks([-1, 0, 1])
ax1.set_xlabel(r"Normalized mean $Q$")
ax1.set_ylabel(r"Normalized ordered moment $D_{\mathrm{n}}$")
ax1.set_title(r"(a) Exact Normalized Image ($h, M > 0$)")

# Panel (b): Analytical representatives with vertical boundary jumps
ax2.plot([0.0, 0.0], [0.0, k_bnd[0]], linestyle=":", color=qk.OI["blue"], linewidth=1.3)
ax2.plot([1.0, 1.0], [k_bnd[2], 0.0], linestyle=":", color=qk.OI["blue"], linewidth=1.3)
ax2.plot([0.0, 0.0], [0.0, k_int[0]], linestyle=":", color=qk.OI["orange"], linewidth=1.3)
ax2.plot([1.0, 1.0], [k_int[2], 0.0], linestyle=":", color=qk.OI["orange"], linewidth=1.3)

ax2.plot(r_grid, k_bnd, color=qk.OI["blue"], marker="o", linestyle="-", label=r"$\alpha=1,\;\beta=0$ (boundary)")
ax2.plot(r_grid, k_int, color=qk.OI["orange"], marker="s", linestyle="--", label=r"$\alpha=0.55,\;\beta=\sqrt{1-0.55^2}$ (interior)")

qk.style_axes(ax2, grid="major")
ax2.set_xlim(-0.08, 1.08)
ax2.set_ylim(-2.80, 2.55)
ax2.set_xticks([0.0, 0.5, 1.0])
ax2.set_yticks([-2, 0, 2])
ax2.set_xlabel(r"Physical time $r$")
ax2.set_ylabel(r"Representative $\widehat{c}(r)$")
ax2.set_title(r"(b) Analytical Representatives ($h=M=1$)")
qk.place_panel_top_legend(ax2, ncol=1, fontsize=8.4, title_above=False)

qk.export_figure(
    fig,
    OUT_DIR,
    "fig1",
    overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig1.pdf",
    source_csvs=[csv_path],
    preset="elsevier_cassc",
    dpi=600,
    notes="V2 Fig 1 vector replacement of figure1_preview.png (elsevier_cassc STIX)",
)
print("Generated 17_J27 fig1 cleanly.")
