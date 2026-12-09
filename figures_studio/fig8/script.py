"""Generate V2 Fig 8: Inclusive CPU ratio step3 / PL4 by block count (replaces R2)."""

import csv
import shutil
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

KIT_DIR = Path(r"<LOCAL_WORKSPACE_REDACTED>")
sys.path.insert(0, str(KIT_DIR))
import q1_figure_kit as qk  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[2]
SRC_CSV = PAPER_DIR / "experiments" / "recorded_cpu_by_mesh.csv"
OUT_DIR = Path(__file__).resolve().parent
LOCAL_CSV = OUT_DIR / "plot_data.csv"
shutil.copy2(SRC_CSV, LOCAL_CSV)

rows = list(csv.DictReader(LOCAL_CSV.open("r", encoding="utf-8")))
mesh = np.array([float(r["mesh"]) for r in rows])
med = np.array([float(r["median"]) for r in rows])
q25 = np.array([float(r["q25"]) for r in rows])
q75 = np.array([float(r["q75"]) for r in rows])
vmin = np.array([float(r["minimum"]) for r in rows])
vmax = np.array([float(r["maximum"]) for r in rows])

preset = qk.apply_style("elsevier_cassc", base_font=9.8, title_font=10.2, tick_font=9.2, legend_font=8.8)
fig, ax = plt.subplots(figsize=(preset["width_1col"] * 1.15, 3.15), constrained_layout=True)

ax.axhline(1.0, color=qk.OI["slate"], linestyle="--", linewidth=1.3, zorder=1)
ax.text(6.1, 1.07, "Runtime parity (ratio = 1)", ha="left", va="bottom", fontsize=8.8, color=qk.OI["slate"])

# Thin whiskers (min-max) and thick IQR bars
ax.vlines(mesh, vmin, vmax, color=qk.OI["grey"], linewidth=1.3, label="Minimum\u2013maximum range", zorder=2)
ax.scatter(mesh, vmin, color=qk.OI["grey"], marker="_", s=70, zorder=3)
ax.scatter(mesh, vmax, color=qk.OI["grey"], marker="_", s=70, zorder=3)
ax.vlines(mesh, q25, q75, color=qk.OI["sky"], linewidth=6.0, label="Interquartile range (25th\u201375th)", zorder=4)
ax.plot(mesh, med, color=qk.OI["blue"], marker="o", linestyle="-", linewidth=1.9, markersize=6.5, label="Median ratio", zorder=5)

qk.add_clean_lateral_callout(ax, xy=(8.0, med[0]), xytext=(16.5, 3.45), text=r"Median $3.087$", color=qk.OI["blue"], side="right", shrinkB=6.0, fontsize=8.8, bold=False)
qk.add_clean_lateral_callout(ax, xy=(32.0, med[1]), xytext=(48.0, 2.95), text=r"Median $1.556$", color=qk.OI["blue"], side="right", shrinkB=6.0, fontsize=8.8, bold=False)
qk.add_clean_lateral_callout(ax, xy=(128.0, med[2]), xytext=(106.0, 2.05), text=r"Median $1.133$", color=qk.OI["blue"], side="left", ha="center", shrinkB=6.0, fontsize=8.8, bold=False)

qk.style_axes(ax, grid="major")
ax.set_xscale("log", base=2)
ax.set_xlim(5.6, 178.0)
ax.set_ylim(0.0, 4.85)
ax.set_xticks([8, 32, 128])
ax.set_xticklabels(["8", "32", "128"])
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_yticks([0, 1, 2, 3, 4])
ax.set_xlabel(r"Number of blocks $N$")
ax.set_ylabel(r"Inclusive CPU ratio ($\mathrm{Step\text{-}3} / \mathrm{PL4}$)")
ax.set_title("Observed Computational Overhead by Block Mesh")
qk.place_top_legend(fig, ncol=3, y=1.01, fontsize=8.6)

qk.export_figure(
    fig,
    OUT_DIR,
    "fig8",
    overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig8.pdf",
    source_csvs=[LOCAL_CSV],
    preset="elsevier_cassc",
    dpi=600,
    notes="V2 Fig 8 inclusive CPU ratio by mesh (elsevier_cassc STIX)",
)
print("Generated 17_J27 fig8 cleanly.")
