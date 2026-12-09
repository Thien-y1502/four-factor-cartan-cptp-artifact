"""Generate V2 Fig 6: Recorded finite-grid error contrasts with seed-clustered 95% CIs (replaces R1)."""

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
SRC_CSV = PAPER_DIR / "experiments" / "recorded_error_contrasts.csv"
OUT_DIR = Path(__file__).resolve().parent
LOCAL_CSV = OUT_DIR / "plot_data.csv"
shutil.copy2(SRC_CSV, LOCAL_CSV)

rows = list(csv.DictReader(LOCAL_CSV.open("r", encoding="utf-8")))
y_vals = np.array([float(r["y"]) for r in rows])
folds = np.array([float(r["fold"]) for r in rows])
minus = np.array([float(r["minus"]) for r in rows])
plus = np.array([float(r["plus"]) for r in rows])

preset = qk.apply_style("elsevier_cassc", base_font=9.8, title_font=10.2, tick_font=9.2, legend_font=8.8)
fig, ax = plt.subplots(figsize=(preset["width_1col"] * 1.15, 2.75), constrained_layout=True)

ax.axvline(1.0, color=qk.OI["slate"], linestyle="--", linewidth=1.3, zorder=1)
ax.text(1.07, 2.50, r"Parity ($G=1$)", ha="left", va="bottom", fontsize=9.0, color=qk.OI["slate"])

ax.errorbar(
    folds, y_vals, xerr=[minus, plus],
    fmt="o", color=qk.OI["blue"], ecolor=qk.OI["blue"],
    elinewidth=1.9, capsize=4.5, markersize=6.8, zorder=5,
)

for r, f_val, lo, hi, y in zip(rows, folds, [float(r["lower"]) for r in rows], [float(r["upper"]) for r in rows], y_vals):
    seeds = int(r["seeds"])
    pairs = int(r["pairs"])
    ax.text(f_val, y + 0.14, rf"${f_val:.2f}\;[{lo:.2f},\,{hi:.2f}]$", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=qk.OI["blue"])
    ax.text(f_val, y - 0.16, rf"{seeds} seed clusters ({pairs:,} pairs)", ha="center", va="top", fontsize=8.8, color=qk.OI["slate"])

qk.style_axes(ax, grid="major")
ax.set_xscale("log")
ax.set_xlim(0.70, 22.0)
ax.set_ylim(0.45, 2.75)
ax.set_xticks([1, 2, 5, 10, 20])
ax.set_xticklabels(["1", "2", "5", "10", "20"])
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_yticks([1.0, 2.0])
ax.set_yticklabels(["Perturbed word\nvs. Step-3", "PL4 replay\nvs. Step-3"])
ax.set_xlabel(r"Aggregate error-reduction factor $G = 10^{-\widehat{\theta}}$ (log scale)")
ax.set_title(r"Recorded Finite-Grid Contrasts (95% Seed-Clustered CIs)")

qk.export_figure(
    fig,
    OUT_DIR,
    "fig6",
    overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig6.pdf",
    source_csvs=[LOCAL_CSV],
    preset="elsevier_cassc",
    dpi=600,
    notes="V2 Fig 6 recorded error contrasts (elsevier_cassc STIX)",
)
print("Generated 17_J27 fig6 cleanly.")
