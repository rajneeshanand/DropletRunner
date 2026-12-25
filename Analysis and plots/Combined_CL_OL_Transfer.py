#!/usr/bin/env python3

# Combined figure (1 x 3)
# Panel (a): Open- vs closed-loop trajectory     (from Closed_vs_Open_Loop.py, panel a)
# Panel (b): Open- vs closed-loop progress       (from Closed_vs_Open_Loop.py, panel c)
# Panel (c): Success rate / episode max progress (from TransferLearning.py, panel d)

import os
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D


DATA_ROOT = Path(os.environ.get(
    "DROPLET_DATA_ROOT",
    "C:/Users/rajne/Lehigh University Dropbox/Rajneesh Anand/Labyrinth Transfer Learning/progress data"
))

# The transfer panel was originally drawn on a 7.2-in-wide figure; this figure
# uses the 16-in scale of the open/closed-loop figure. All transfer-panel sizes
# (fonts, markers, line widths, pads) are multiplied by S so they look the same.
S = 16 / 7.2

DT = 0.05              # 20 Hz control loop
SUCCESS_THRESH = 0.90  # fraction of path length


# Open/closed-loop data and styling

cl = pd.read_csv(DATA_ROOT / 'closed_loop.csv')
ol = pd.read_excel(DATA_ROOT / 'open_loop.xlsx')

L_PATH_X = [87, 87, -26]
L_PATH_Y = [-64, 3, 3]

print(f"Closed-loop: {len(cl)} steps, progress={cl['progress'].iloc[-1]:.1f}mm")
print(f"Open-loop:   {len(ol)} sampled points")

BG_COLOR = 'white'
GRID_COLOR = '#E5E5E5'
CL_COLOR = '#0077B6'
OL_COLOR = '#E63946'


# Transfer-learning data and styling

DATASETS = {
    # key: (label, glob pattern, path_length_mm)
    "I_scratch":      ("I\n(scratch)",     str(DATA_ROOT / "mbrl_actions_Ishape_ep20"   / "*.csv"), 113.0),
    "L_scratch":      ("L\n(scratch)",     str(DATA_ROOT / "mbrl_actions_ep20"          / "*.csv"), 173.8),
    "L_transfer":     ("L\n(I->L)",        str(DATA_ROOT / "ItoL_transferLearning"      / "*.csv"), 173.8),
    "Arc_scratch":    ("Arc\n(scratch)",   str(DATA_ROOT / "mbrl_actions_arc"           / "*.csv"), 208.3),
    "Arc_transfer":   ("Arc\n(I->Arc)",    str(DATA_ROOT / "ItoArc_transferLearning"    / "*.csv"), 208.3),
    "Stair_scratch":  ("Stair\n(scratch)", str(DATA_ROOT / "mbrl_actions_Stairs"        / "*.csv"), 220.0),
    "Stair_transfer": ("Stair\n(I->Stair)",str(DATA_ROOT / "ItoStairs_transferLearning" / "*.csv"), 220.0),
}

GROUPS = [
    ("I",       ["I_scratch"]),
    ("L-in",    ["L_scratch",     "L_transfer"]),
    ("Arc-in",  ["Arc_scratch",   "Arc_transfer"]),
    ("Stair",   ["Stair_scratch", "Stair_transfer"]),
]

SCRATCH_COLOR  = "#264653"   # dark teal
TRANSFER_COLOR = "#580F41"   # dark purple

#SUCCESS_FACE = "#58D68D"
#SUCCESS_EDGE = "#145A32"
#FAIL_FACE    = "#F4A261"
#FAIL_EDGE    = "#333333"


SUCCESS_FACE = "#2D6A4F"
SUCCESS_EDGE = "white"
FAIL_FACE    = "white"
FAIL_EDGE    = "#333333"

def load_episodes(pattern, name):
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"WARNING: no files for {name}\n  pattern: {pattern}")
        return []
    episodes = []
    for f in files:
        df = pd.read_csv(f)
        if "progress" not in df.columns:
            raise ValueError(f"'progress' column not found in {f}")
        df["time_s"] = np.arange(len(df)) * DT
        episodes.append(df)
    print(f"{name}: {len(files)} episodes")
    return episodes


def episode_stats(episodes, path_length):
    rows = []
    for ep in episodes:
        max_prog = float(ep["progress"].max())
        rows.append({
            "max_progress": max_prog,
            "steps": len(ep),
            "time_s": len(ep) * DT,
            "success": max_prog >= path_length * SUCCESS_THRESH,
            "progress_pct": min(100.0, 100.0 * max_prog / path_length),
        })
    return pd.DataFrame(rows)


print("\nLoading transfer data...\n")
all_stats = {}
for key, (label, pattern, path_len) in DATASETS.items():
    eps = load_episodes(pattern, key)
    if eps:
        stats = episode_stats(eps, path_len)
        all_stats[key] = stats
        sr = 100.0 * (stats["progress_pct"] >= 90.0).mean()
        print(f"  -> {key}: success {sr:.0f}%  "
              f"({int((stats['progress_pct'] >= 90.0).sum())}/{len(stats)}), "
              f"median {stats['time_s'].median():.1f} s")


plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 18,
    'axes.labelsize': 16,
    'axes.titlesize': 16,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'legend.fontsize': 16,
    'figure.dpi': 600,
    'savefig.dpi': 600,
    'axes.linewidth': 0.7,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
})


fig = plt.figure(figsize=(17, 5))
gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 1.15], wspace=0.35)

# panel a: Trajectory comparison

ax_a = fig.add_subplot(gs[0, 0])
ax_a.set_facecolor(BG_COLOR)

# L-shape path
for i in range(len(L_PATH_X) - 1):
    ax_a.plot([L_PATH_X[i], L_PATH_X[i+1]], [L_PATH_Y[i], L_PATH_Y[i+1]], '-', color='gray', linewidth=8, alpha=0.25, solid_capstyle='round')

# Closed-loop trajectory
ax_a.plot(cl['x_mm'].values, cl['y_mm'].values,
          color=CL_COLOR, linewidth=1.8, alpha=0.85, zorder=4,
          label=f'Closed-loop ')

# Open-loop trajectory
ax_a.plot(ol['x_mm'].values, ol['y_mm'].values,
          color=OL_COLOR, linewidth=1.8, alpha=0.85, zorder=3,
          linestyle='-', label=f'Open-loop')

# Stuck marker
stuck_x, stuck_y = ol['x_mm'].iloc[-1], ol['y_mm'].iloc[-1]
ax_a.scatter(stuck_x, stuck_y, s=120, c=OL_COLOR, marker='X', edgecolors='white', linewidth=1.2, zorder=8)
ax_a.annotate('stuck at \ncorner', xy=(stuck_x, stuck_y), xytext=(stuck_x-8, stuck_y + 8),
                fontsize=11, color=OL_COLOR, fontweight='bold', arrowprops=dict(arrowstyle='->', color=OL_COLOR, lw=1.5))

# Start marker
#ax_a.plot(cl['x_mm'].iloc[0], cl['y_mm'].iloc[0], 'o', color='#2D6A4F', markersize=12, zorder=10)
#ax_a.text(cl['x_mm'].iloc[0] - 5, cl['y_mm'].iloc[0] - 8, 'Start', fontsize=10, color='#2D6A4F', fontweight='bold')

# End marker (closed-loop)
#ax_a.plot(cl['x_mm'].iloc[-1], cl['y_mm'].iloc[-1], '*', color=CL_COLOR, markersize=14, zorder=10)

# Start and goal markers (same as Fig. 2e) and direction arrow
ax_a.scatter(L_PATH_X[0], L_PATH_Y[0], s=150, c='#2D6A4F', zorder=10, marker='o')
ax_a.scatter(L_PATH_X[-1], L_PATH_Y[-1], s=250, c='#E63946', zorder=10, marker='*')
_p0, _p1 = np.array([L_PATH_X[0], L_PATH_Y[0]]), np.array([L_PATH_X[1], L_PATH_Y[1]])
ax_a.annotate("", xy=_p0 + 0.62 * (_p1 - _p0), xytext=_p0 + 0.48 * (_p1 - _p0),
              arrowprops=dict(arrowstyle="-|>", color="#333333", lw=2.0, mutation_scale=14),
              zorder=9)


ax_a.set_xlabel('X (mm)')
ax_a.set_ylabel('Y (mm)')
ax_a.set_title('Trajectory', fontsize=18)
ax_a.legend(loc='lower left', frameon = False)
ax_a.set_xlim(-35, 115)
ax_a.set_ylim(-75, 20)
ax_a.text(-0.2, 1.15, 'a', transform=ax_a.transAxes, fontsize=24, fontweight='bold', va='top')

# panel b: Progress along path vs time

ax_b = fig.add_subplot(gs[0, 1])
ax_b.set_facecolor(BG_COLOR)

# Closed-loop progress
cl_time = np.arange(len(cl)) * DT
ax_b.plot(cl_time, cl['progress'].values, color=CL_COLOR, linewidth=2.5,
          label='Closed-loop', zorder=4)

# Open-loop progress: interpolate open-loop positions to all steps
ol_steps_all = np.arange(0, int(ol['step'].iloc[-1]) + 1)
ol_x_all = np.interp(ol_steps_all, ol['step'].values, ol['x_mm'].values)
ol_y_all = np.interp(ol_steps_all, ol['step'].values, ol['y_mm'].values)

# Project onto the L-shape path segments
wp = np.array([[87, -64], [87, 3], [-26, 3]])  # L-shape waypoints
seg_lengths = [np.linalg.norm(wp[i+1] - wp[i]) for i in range(len(wp)-1)]
cum_lengths = np.concatenate([[0], np.cumsum(seg_lengths)])

ol_progress = []
for xi, yi in zip(ol_x_all, ol_y_all):
    p = np.array([xi, yi])
    best_prog = 0
    for s in range(len(wp) - 1):
        a, b = wp[s], wp[s+1]
        ab = b - a
        ap = p - a
        t = np.clip(np.dot(ap, ab) / np.dot(ab, ab), 0, 1)
        proj_dist = cum_lengths[s] + t * seg_lengths[s]
        proj_point = a + t * ab
        dist_to_path = np.linalg.norm(p - proj_point)
        if dist_to_path < 60:  # within reasonable range
            if proj_dist > best_prog:
                best_prog = proj_dist
    ol_progress.append(best_prog)

ol_time = ol_steps_all * DT
ax_b.plot(ol_time, ol_progress, color=OL_COLOR, linewidth=2.5,
          label='Open-loop', zorder=3)

# Corner line
corner_progress = seg_lengths[0]  # ~67mm (first segment length)
ax_b.axhline(y=corner_progress, color='gray', linestyle='--', linewidth=1.0, alpha=0.6)
ax_b.text(0.82, 0.28, 'corner', transform=ax_b.transAxes, fontsize=14, color='gray', fontstyle='italic')

# Goal line
total_path = sum(seg_lengths)
ax_b.axhline(y=total_path, color='#2D6A4F', linestyle='--', linewidth=3, alpha=0.6)

ax_b.set_xlabel('Time (s)')
ax_b.set_ylabel('Progress along path (mm)')
ax_b.set_title('Progress', fontsize=18)
ax_b.set_xlim(0, max(cl_time[-1], ol_time[-1]) * 1.02)
ax_b.set_ylim(0, total_path * 1.15)
ax_b.legend(loc='lower right', frameon=False)
ax_b.text(-0.2, 1.15, 'b', transform=ax_b.transAxes,
          fontsize=24, fontweight='bold', va='top')

# panel c: Success rate / episode max progress (transfer learning)

ax_c = fig.add_subplot(gs[0, 2])
_p = ax_c.get_position()
_c_x_shift = 0.025  # extra left margin for the two-line y-axis label
_a_box = ax_a.get_position()   # match panels a-b's top and bottom edges
ax_c.set_position([_p.x0 + _c_x_shift, _a_box.y0,
                   _p.width - _c_x_shift, _a_box.height])
ax_c.set_facecolor(BG_COLOR)
ax_c.tick_params(axis="y", labelsize=7 * S)

bar_width = 0.03
gap_within_group = bar_width * 0.5
gap_between_groups = bar_width * 1.6

x_positions, group_centers = [], []
x = 0.0
for gi, (glabel, keys) in enumerate(GROUPS):
    group_start = x
    for key in keys:
        color = TRANSFER_COLOR if "transfer" in key else SCRATCH_COLOR
        x_positions.append((x, key, color))
        x += bar_width + gap_within_group
    x -= gap_within_group
    group_centers.append((group_start + x - bar_width) / 2)
    x += gap_between_groups

np.random.seed(1)
bar_handles = {}

for xp, key, color in x_positions:
    stats = all_stats.get(key)
    if stats is None:
        continue

    progress_vals = stats["progress_pct"].values
    success_mask = progress_vals >= 90.0
    fail_mask = ~success_mask
    sr = 100.0 * success_mask.sum() / len(stats)

    bar = ax_c.bar(xp, sr, width=bar_width, color=color, alpha=0.85,
                   edgecolor=color, linewidth=0.8 * S, zorder=1)

    jitter = np.random.uniform(-0.35 * bar_width, 0.35 * bar_width, len(stats))
    if fail_mask.any():
        ax_c.scatter(xp + jitter[fail_mask], progress_vals[fail_mask],
                     s=10 * S**2, facecolors=FAIL_FACE, edgecolors=FAIL_EDGE,
                     linewidth=0.5 * S, zorder=6, marker="o")
    if success_mask.any():
        ax_c.scatter(xp + jitter[success_mask], progress_vals[success_mask],
                     s=11 * S**2, facecolors=SUCCESS_FACE, edgecolors=SUCCESS_EDGE,
                     linewidth=0.5 * S, zorder=7, alpha=0.95, marker="o")

    ctype = "Transfer (I→target)" if "transfer" in key else "From scratch"
    bar_handles.setdefault(ctype, bar[0])

ax_c.axhline(y=90, color="#333333", linestyle="--", linewidth=1.0 * S,
             zorder=4, alpha=0.7)

ax_c.set_xticks(group_centers)
ax_c.set_xticklabels([g for g, _ in GROUPS], fontsize=8.5 * S)
ax_c.tick_params(axis="x", length=0, pad=32 * S)   # room for the scratch/transfer sub-labels

for xp, key, color in x_positions:
    ax_c.text(xp, -4, "transfer" if "transfer" in key else "scratch",
              ha="center", va="top", fontsize=8 * S, color=color, rotation=90)

ax_c.set_ylabel("Success rate /\nEpisode max progress (%)", fontsize=7 * S)
ax_c.set_ylim(0, 135)   # headroom above 100% for the in-axes legend
ax_c.set_yticks(range(0, 101, 20))
ax_c.set_xlim(-bar_width, x_positions[-1][0] + bar_width / 2 + 0.2 * gap_between_groups)

# Shrink panel c from the bottom (top stays level with a-b) so its lowest
# labels (scratch/transfer + group names) end level with a-b's x-axis labels.
for _ in range(3):
    _r = fig.canvas.get_renderer()
    _inv_fig = fig.transFigure.inverted()
    _a_bottom = _inv_fig.transform((0, ax_a.get_tightbbox(_r).y0))[1]
    _c_bottom = _inv_fig.transform((0, ax_c.get_tightbbox(_r).y0))[1]
    _cb = ax_c.get_position()
    _dy = _a_bottom - _c_bottom
    ax_c.set_position([_cb.x0, _cb.y0 + _dy, _cb.width, _cb.height - _dy])

# Panel letter at the same height as a and b
_a_pos = ax_a.get_position()
_c_pos = ax_c.get_position()
_a_label_abs_y = _a_pos.y0 + 1.15 * _a_pos.height
_c_label_dy = (_a_label_abs_y - _c_pos.y0) / _c_pos.height
ax_c.text(-0.13, _c_label_dy, 'c', transform=ax_c.transAxes,
          fontsize=24, fontweight='bold', va='top', ha='left')

legend_elements, legend_labels = [], []
for ctype in ("From scratch", "Transfer (I→target)"):
    if ctype in bar_handles:
        legend_elements.append(bar_handles[ctype])
        legend_labels.append(ctype)
legend_elements += [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=SUCCESS_FACE,
           markeredgecolor=SUCCESS_EDGE, markersize=4 * S),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=FAIL_FACE,
           markeredgecolor=FAIL_EDGE, markersize=4 * S),
]
#legend_labels += ["Success (>=90%)", "Failure (<90%)"]
legend_labels += ["Success (≥ 90%)", "Failure (< 90%)"]

ax_c.legend(legend_elements, legend_labels, loc="upper center",
            bbox_to_anchor=(0.5, 1.00), frameon=False, borderpad=0.2,
            fontsize=6.1 * S, handletextpad=0.3, ncol=2, columnspacing=0.5,
            handlelength=1.2)


out_dir = Path(os.environ.get("DROPLET_OUT_DIR", Path(__file__).resolve().parent))
out_png = out_dir / "fig_cl_ol_transfer_1x3.png"
out_pdf = out_dir / "fig_cl_ol_transfer_1x3.pdf"

fig.savefig(out_png, format="png", bbox_inches="tight", dpi=600)
fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
plt.close(fig)

print(f"\nSaved: {out_png}")
print(f"Saved: {out_pdf}")
