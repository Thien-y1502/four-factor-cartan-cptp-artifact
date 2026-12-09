"""Generate V2 Fig 4: Bloch-channel action and spin phase-space contrast (replaces figure04_state_geometry.pdf)."""

import csv
import shutil
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

KIT_DIR = Path(r"<LOCAL_WORKSPACE_REDACTED>")
sys.path.insert(0, str(KIT_DIR))
import q1_figure_kit as qk  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[2]
EXP_DIR = PAPER_DIR / "experiments"
OUT_DIR = Path(__file__).resolve().parent
LOCAL_CSV = OUT_DIR / "plot_data.csv"
shutil.copy2(EXP_DIR / "analytical_spin_phase.csv", LOCAL_CSV)

def load_xyz(name: str):
    rows = list(csv.DictReader((EXP_DIR / name).open("r", encoding="utf-8")))
    return (
        np.array([float(r["x"]) for r in rows]),
        np.array([float(r["y"]) for r in rows]),
        np.array([float(r["z"]) for r in rows]),
    )

preset = qk.apply_style("elsevier_cassc", base_font=9.8, title_font=10.2, tick_font=9.0, legend_font=8.8)
fig = plt.figure(figsize=(preset["width_2col"], 3.30), constrained_layout=True)
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15])

# Panel (a): 3D Bloch sphere transformed great circles
ax1 = fig.add_subplot(gs[0, 0], projection="3d")
for k in range(3):
    rx, ry, rz = load_xyz(f"analytical_reference_circle{k}.csv")
    ax1.plot(rx, ry, rz, color="#CBD5E1", linewidth=0.8, zorder=1)
    px, py, pz = load_xyz(f"analytical_plus_circle{k}.csv")
    ax1.plot(px, py, pz, color=qk.OI["blue"], linewidth=1.55, label=r"$F_+$" if k == 0 else None, zorder=3)
    mx, my, mz = load_xyz(f"analytical_minus_circle{k}.csv")
    ax1.plot(mx, my, mz, color=qk.OI["orange"], linestyle="--", linewidth=1.55, label=r"$F_-$" if k == 0 else None, zorder=3)

out_rows = list(csv.DictReader((EXP_DIR / "analytical_output_states.csv").open("r", encoding="utf-8")))
for r in out_rows:
    lbl = int(float(r["label"]))
    if lbl == 1:
        ax1.scatter([float(r["x"])], [float(r["y"])], [float(r["z"])], color=qk.OI["blue"], marker="o", s=46, zorder=6)
    elif lbl == -1:
        ax1.scatter([float(r["x"])], [float(r["y"])], [float(r["z"])], color=qk.OI["orange"], marker="s", s=46, zorder=6)

ax1.view_init(elev=23, azim=38)
ax1.set_xlim(-1.0, 1.0); ax1.set_ylim(-1.0, 1.0); ax1.set_zlim(-1.0, 1.0)
ax1.set_xticks([-1, 0, 1]); ax1.set_yticks([-1, 0, 1]); ax1.set_zticks([-1, 0, 1])
ax1.set_xlabel(r"$r_x$", labelpad=2)
ax1.set_ylabel(r"$r_y$", labelpad=2)
ax1.zaxis.set_rotate_label(False)
ax1.set_zlabel(r"$r_z$", rotation=0, labelpad=4)
ax1.set_title(r"(a) Bloch-Channel Action ($\rho_y$ outputs)")
qk.place_panel_top_legend(ax1, ncol=2, fontsize=8.6, title_above=False)

# Panel (b): Spin phase-space contrast 4*pi*Delta Q
ax2 = fig.add_subplot(gs[0, 1])
sp_rows = list(csv.DictReader(LOCAL_CSV.open("r", encoding="utf-8")))
phi_u = np.sort(np.unique([float(r["phi_over_pi"]) for r in sp_rows]))
th_u = np.sort(np.unique([float(r["theta_over_pi"]) for r in sp_rows]))
Z = np.array([float(r["four_pi_delta_Q"]) for r in sp_rows]).reshape(len(th_u), len(phi_u))

cmap_oi = LinearSegmentedColormap.from_list("oi_div", [qk.OI["blue"], "#F8FAFC", qk.OI["orange"]])
pcm = ax2.pcolormesh(phi_u, th_u, Z, cmap=cmap_oi, vmin=-0.1303811366, vmax=0.1303811366, shading="auto", rasterized=True, edgecolor="none", linewidth=0)
cbar = fig.colorbar(pcm, ax=ax2, fraction=0.048, pad=0.04)
cbar.set_label(r"$4\pi\,\Delta Q$", fontsize=9.5)
cbar.ax.tick_params(labelsize=8.8)

qk.style_axes(ax2, grid="")
ax2.set_xlim(0.0, 2.0)
ax2.set_ylim(0.0, 1.0)
ax2.set_xticks([0.0, 1.0, 2.0])
ax2.set_yticks([0.0, 0.5, 1.0])
ax2.set_xlabel(r"$\varphi / \pi$")
ax2.set_ylabel(r"$\vartheta / \pi$")
ax2.set_title(r"(b) Spin Phase-Space Contrast ($49\times 25$)")

qk.export_figure(
    fig,
    OUT_DIR,
    "fig4",
    overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig4.pdf",
    source_csvs=[LOCAL_CSV],
    preset="elsevier_cassc",
    dpi=600,
    notes="V2 Fig 4 Bloch action and spin phase contrast (elsevier_cassc STIX)",
)
print("Generated 17_J27 fig4 cleanly.")
