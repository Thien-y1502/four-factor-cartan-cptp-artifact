"""Generate V2 Fig 7: Numerical complete-positivity and trace-preservation flags (replaces R3)."""

import csv
import shutil
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

KIT_DIR = Path(r"<LOCAL_WORKSPACE_REDACTED>")
sys.path.insert(0, str(KIT_DIR))
import q1_figure_kit as qk  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[2]
SRC_CSV = PAPER_DIR / "experiments" / "recorded_physicality_counts.csv"
OUT_DIR = Path(__file__).resolve().parent
LOCAL_CSV = OUT_DIR / "plot_data.csv"
shutil.copy2(SRC_CSV, LOCAL_CSV)

rows = list(csv.DictReader(LOCAL_CSV.open("r", encoding="utf-8")))
cp_x = np.array([float(r["cp_fail"]) for r in rows])
tp_x = np.array([float(r["tp_fail"]) for r in rows])
y_base = np.array([float(r["y"]) for r in rows])
# Dodge CP and TP vertically when both lie at x=0 so markers never overlap
cp_y = np.where(cp_x == 0, y_base + 0.14, y_base + 0.12)
tp_y = np.where(cp_x == 0, y_base - 0.14, y_base - 0.14)

preset = qk.apply_style("elsevier_cassc", base_font=9.8, title_font=10.2, tick_font=9.2, legend_font=8.8)
fig, ax = plt.subplots(figsize=(preset["width_1col"] * 1.15, 3.05), constrained_layout=True)

ax.scatter(cp_x, cp_y, color=qk.OI["blue"], marker="o", s=54, label="CP diagnostic flags", zorder=5)
ax.scatter(tp_x, tp_y, color=qk.OI["orange"], marker="s", s=50, label="TP diagnostic flags", zorder=5)

for r, yb in zip(rows, y_base):
    cp_f = int(r["cp_fail"])
    tp_f = int(r["tp_fail"])
    if cp_f == 0:
        ax.text(1.2, yb, "0 CP flags, 0 TP flags", va="center", ha="left", fontsize=9.0, color=qk.OI["slate"])
    else:
        ax.text(1.2, yb - 0.14, "0 TP flags", va="center", ha="left", fontsize=9.0, color=qk.OI["slate"])
        qk.add_clean_lateral_callout(
            ax,
            xy=(26.0, yb + 0.12),
            xytext=(18.5, 2.75),
            text=r"$26$ CP flags" + "\n" + r"($0$ TP flags)",
            color=qk.OI["blue"],
            side="left",
            ha="center",
            shrinkB=6.0,
            fontsize=8.8,
            bold=False,
        )

qk.style_axes(ax, grid="major")
ax.set_xlim(-1.4, 29.0)
ax.set_ylim(0.45, 5.65)
ax.set_xticks([0, 5, 10, 15, 20, 25])
ax.set_yticks([1, 2, 3, 4, 5])
ax.set_yticklabels(["Joint-log\ndiagnostic", "Exponential\nmidpoint", "PL4 replay", "Step-2\ncompiler", "Step-3\ncompiler"])
ax.set_xlabel("Recorded diagnostic flags (out of 2,250 outcomes per method)")
ax.set_title("Numerical Complete-Positivity and Trace-Preservation Checks")
qk.place_top_legend(fig, ncol=2, y=1.01, fontsize=8.8)

qk.export_figure(
    fig,
    OUT_DIR,
    "fig7",
    overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig7.pdf",
    source_csvs=[LOCAL_CSV],
    preset="elsevier_cassc",
    dpi=600,
    notes="V2 Fig 7 recorded physicality diagnostic counts (elsevier_cassc STIX)",
)
print("Generated 17_J27 fig7 cleanly.")
