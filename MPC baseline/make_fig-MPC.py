import sys, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9,
    "axes.linewidth": 0.8, "axes.edgecolor": "#444444",
    "xtick.color": "#444444", "ytick.color": "#444444",
    "axes.spines.top": False, "axes.spines.right": False,
})

C_MBRL = "#2E86C1"
C_PID0 = "#D7333C"
C_PIDL = "#8E5BB5"
C_MPC = "#E67E22"
C_SUCC = "#2E7D32"
C_GOAL = "#2E7D32"
DT, T_MAX = 0.05, 30.0


class Path:
    def __init__(self, wp_file):
        self.w = np.array(json.load(open(wp_file)), float)
        seg = np.linalg.norm(np.diff(self.w, axis=0), axis=1)
        self.cum = np.r_[0, np.cumsum(seg)]
        self.L = self.cum[-1]

    def progress(self, p):
        p = np.asarray(p, float)
        k = int(np.argmin(np.linalg.norm(self.w - p, axis=1)))
        best_prog, best_d = self.cum[k], np.linalg.norm(p - self.w[k])
        for i in (max(0, k - 1), k):
            if i >= len(self.w) - 1:
                continue
            a, b = self.w[i], self.w[i + 1]
            ab = b - a
            t = np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-8), 0, 1)
            d = np.linalg.norm(p - (a + t * ab))
            if d < best_d:
                best_d, best_prog = d, self.cum[i] + t * np.linalg.norm(ab)
        return best_prog, best_d


def load(log_dir, res_json, P):
    res = json.load(open(res_json))
    outcome = {e["episode"]: e["success"] for e in res["episodes"]}
    jmax = {e["episode"]: e["max_progress_mm"] for e in res["episodes"]}   # includes the terminal step
    eps = []
    for f in sorted(glob.glob(os.path.join(log_dir, "mpc_Ishape_ep*.csv"))):
        k = int(os.path.basename(f).split("_ep")[1][:2])
        hdr = open(f).readline().strip().split(",")
        A = np.loadtxt(f, delimiter=",", skiprows=1, ndmin=2)
        col = {h: i for i, h in enumerate(hdr)}
        det = A[:, col["detected"]]
        prog = np.empty(len(A)); last = 0.0; mx = 0.0
        for i in range(len(A)):
            if det[i] >= 1.0:
                last, _ = P.progress(A[i, 1:3]); mx = max(mx, last)
            prog[i] = last
        eps.append(dict(k=k, t=np.arange(1, len(A) + 1) * DT, prog=prog,
                        a_s=A[:, col["a_s"]], success=outcome[k], maxpct=100 * (max(mx, jmax[k]) if outcome[k] else mx) / P.L))
    return eps


def main(log_dir, res_json, wp_file, out_stem):
    P = Path(wp_file)
    eps = load(log_dir, res_json, P)
    ns = sum(e["success"] for e in eps)

    fig = plt.figure(figsize=(7.2, 2.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 0.95, 1.3], wspace=0.45,
                          left=0.075, right=0.99, top=0.88, bottom=0.30)

    # a: progress vs time
    ax = fig.add_subplot(gs[0, 0])
    tgrid = np.arange(1, int(T_MAX / DT) + 1) * DT
    M = np.full((len(eps), len(tgrid)), np.nan)
    for i, e in enumerate(eps):
        ax.plot(e["t"], e["prog"], color=C_MPC, lw=0.5, alpha=0.35, zorder=1)
        n = min(len(e["prog"]), len(tgrid))
        M[i, :n] = e["prog"][:n]; M[i, n:] = e["prog"][n - 1]
    mu, sd = M.mean(0), M.std(0)
    ax.fill_between(tgrid, mu - sd, mu + sd, color=C_MPC, alpha=0.15, lw=0, zorder=2)
    ax.plot(tgrid, mu, color=C_MPC, lw=2.0, zorder=3)
    #ax.axhline(P.L - 10, color=C_GOAL, ls="--", lw=1.0, zorder=0)
    ax.axhline(0.9 * P.L, color=C_GOAL, ls="--", lw=1.0, zorder=0)
    ax.set_xlim(0, T_MAX); ax.set_ylim(0, P.L * 1.05)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Path progress (mm)")
    ax.set_title(f"MPC, I-shape ({ns}/20 success)", pad=4)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    ax.text(-0.27, 1.06, "a", transform=ax.transAxes, fontweight="bold", fontsize=11)

    # b: one failed episode, progress (top) and along-path command (bottom)
    sub = gs[0, 1].subgridspec(2, 1, hspace=0.12)
    e = next(x for x in eps if x["k"] == 17)
    b1 = fig.add_subplot(sub[0]); b2 = fig.add_subplot(sub[1], sharex=b1)
    b1.plot(e["t"], e["prog"], color=C_MPC, lw=1.2)
    #b1.axhline(P.L - 10, color=C_GOAL, ls="--", lw=1.0)
    b1.axhline(0.9 * P.L, color=C_GOAL, ls="--", lw=1.0)
    b1.set_ylim(0, P.L * 1.05); b1.set_ylabel("Progress\n(mm)")
    b1.tick_params(labelbottom=False)
    b1.set_title("Failed episode (episode 17)", pad=4)
    b2.plot(e["t"], e["a_s"], color="#555555", lw=0.8)
    b2.axhline(150, color="#999999", ls=":", lw=0.9)
    b2.text(T_MAX, 155, "limit", ha="right", va="bottom", fontsize=7, color="#666666")
    b2.set_ylim(0, 175); b2.set_yticks([0, 75, 150]); b2.set_ylabel("Command\nalong path (mA)")
    b2.set_xlabel("Time (s)"); b2.set_xlim(0, T_MAX)
    for b in (b1, b2):
        b.grid(axis="y", color="#e6e6e6", lw=0.6); b.set_axisbelow(True)
    b1.text(-0.30, 1.12, "b", transform=b1.transAxes, fontweight="bold", fontsize=11)

    # c: success rate on the I-shape
    ax = fig.add_subplot(gs[0, 2])
    vals = [((20, 20), C_MBRL, "MBRL"), ((1, 10), C_PID0, "Original\nPID"),
            ((2, 20), C_PIDL, "Lookahead\nPID"), ((ns, 20), C_MPC, "MPC")]
    for x, (v, c, _) in enumerate(vals):
        ax.bar(x, 100 * v[0] / v[1], width=0.62, color=c, edgecolor="none", zorder=2)
        ax.text(x, -3, f"{v[0]}/{v[1]}", ha="center", va="top",
                fontsize=7.5, color="#333333", clip_on=False)
    rng = np.random.default_rng(5)
    for e in eps:
        xj = 3 + rng.uniform(-0.2, 0.2)
        if e["success"]:
            ax.scatter(xj, e["maxpct"], s=20, facecolor=C_SUCC, edgecolor="white", lw=0.8, zorder=5)
        else:
            ax.scatter(xj, e["maxpct"], s=20, facecolor="white", edgecolor="#555555", lw=0.8, zorder=5)
    ax.set_xticks(range(4)); ax.set_xticklabels([v[2] for v in vals], fontsize=7.5)
    ax.tick_params(axis="x", length=0, pad=13)
    ax.set_ylim(0, 115); ax.set_xlim(-0.6, 3.6)
    ax.set_ylabel("Success rate / episode max progress (%)", fontsize=8)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    ax.text(-0.30, 1.06, "c", transform=ax.transAxes, fontweight="bold", fontsize=11)

    handles = [Line2D([], [], color=C_MPC, lw=2, label="MPC, mean"),
               Line2D([], [], color=C_MPC, lw=0.6, alpha=0.6, label="MPC, single episode"),
               Line2D([], [], color=C_GOAL, ls="--", lw=1, label="Success threshold"),
               Line2D([], [], ls="", marker="o", ms=5, mfc=C_SUCC, mec="white", label="MPC episode, success"),
               Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec="#555555", label="MPC episode, failure")]
    fig.legend(handles=handles, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               frameon=False, handlelength=1.6, columnspacing=1.1)
    fig.savefig(out_stem + ".png", dpi=300); 
    #fig.savefig(out_stem + ".pdf")
    print("saved", out_stem, "successes", ns, "max% range",
          round(min(e["maxpct"] for e in eps), 1), round(max(e["maxpct"] for e in eps), 1))


if __name__ == "__main__":
    # Defaults: everything relative to this script's folder (fft analysis/)
    _here = os.path.dirname(os.path.abspath(__file__))
    defaults = [
        os.path.join(_here, "mpc_logs"),                              # log_dir
        os.path.join(_here, "Ishape_N15_v2_20261224_110429.json"),    # res_json
        os.path.join(_here, "path_waypoints_mm_Ishape.json"),         # wp_file
        os.path.join(_here, "Fig_S12_MPC"),                           # out_stem
    ]
    args = sys.argv[1:5] + defaults[len(sys.argv[1:5]):]
    main(*args)

# 