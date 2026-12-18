"""Generate SVG figures for README.md from verified experiment tables."""

from pathlib import Path
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

OUT = Path(__file__).resolve().parent

BLUE = "#0072B2"
BLUE_MID = "#6BA3CE"
BLUE_LIGHT = "#D2E3F0"
BLACK = "#111111"
CHARCOAL = "#444444"
GRAY = "#777777"
GRID = "#EAEAEA"


def setup_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "svg.fonttype": "path",
        "font.size": 8.2,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.2,
        "axes.edgecolor": BLACK,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "xtick.color": BLACK,
        "ytick.color": BLACK,
        "text.color": BLACK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _save_svg(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / f"{name}.svg", metadata={"Creator": "", "Date": None})
    plt.close(fig)


def plot_groups() -> None:
    fig = plt.figure(figsize=(6.75, 2.20))
    ax1 = fig.add_axes([0.105, 0.21, 0.470, 0.58])
    ax2 = fig.add_axes([0.665, 0.06, 0.308, 0.64])

    engines = ["1.5B BF16", "7B INT4", "7B FP8", "7B BF16\n(target)"]
    aw = np.array([732, 495, 486, 483]) / 1536.0 * 100.0
    mx = np.array([744, 608, 577, 601]) / 1536.0 * 100.0
    ac = np.array([60, 433, 473, 452]) / 1536.0 * 100.0
    tv_txt = ["43.4%", "14.0%", "8.1%", "10.3% noise"]
    y = np.arange(len(engines))

    ax1.barh(y, aw, height=0.56, color=BLUE_LIGHT, edgecolor="white", lw=0.8, label="All-wrong")
    ax1.barh(y, mx, left=aw, height=0.56, color=BLUE_MID, edgecolor="white", lw=0.8, label="Mixed")
    ax1.barh(y, ac, left=aw + mx, height=0.56, color=BLUE, edgecolor="white", lw=0.8, label="All-correct")
    for yi, a, m, c, tv in zip(y, aw, mx, ac, tv_txt):
        ax1.text(a / 2, yi, f"{a:.0f}%", ha="center", va="center", fontsize=7.3, color=BLACK)
        ax1.text(a + m / 2, yi, f"{m:.0f}%", ha="center", va="center", fontsize=7.3, color="white")
        if c >= 12:
            ax1.text(a + m + c / 2, yi, f"{c:.0f}%", ha="center", va="center", fontsize=7.3, color="white")
        ax1.text(142.0, yi, tv, ha="right", va="center", fontsize=7.3,
                 color=BLACK if yi != 3 else CHARCOAL, fontweight="bold" if yi == 0 else "normal")
    ax1.text(142.0, 3.50, "TV over\nprompts", ha="right", va="bottom", fontsize=6.9,
             style="italic", color=CHARCOAL, linespacing=1.05)
    ax1.set_yticks(y, engines)
    ax1.set_xlim(0, 145)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.spines["bottom"].set_bounds(0, 100)
    ax1.spines["left"].set_visible(False)
    ax1.tick_params(axis="y", length=0, pad=4)
    ax1.set_xlabel("Share of 1,536 groups (%)")
    ax1.xaxis.set_label_coords(0.345, -0.22)
    ax1.set_ylim(-0.55, 3.85)
    ax1.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.15), ncol=3,
               fontsize=7.2, handlelength=0.95, handletextpad=0.35, columnspacing=0.85)
    fig.text(0.105, 0.915, "(a) Frozen policies before RL", ha="left", va="bottom", fontsize=8.5, color=BLACK)

    mat = np.array([[59, 50, 28], [1, 12, 41], [0, 1, 0]], dtype=float)
    row_sums, col_sums = [137, 54, 1], [60, 63, 69]
    cmap = mcolors.LinearSegmentedColormap.from_list("paper_gray", ["#FFFFFF", "#E0E0E0", "#AEAEAE"])
    ax2.imshow(mat, cmap=cmap, vmin=0, vmax=62, extent=(-0.5, 2.5, 2.5, -0.5), aspect="equal")
    for s in ax2.spines.values():
        s.set_visible(False)
    for k in [0.5, 1.5]:
        ax2.plot([-0.5, 2.5], [k, k], color="#CCCCCC", lw=0.45, zorder=2)
        ax2.plot([k, k], [-0.5, 2.5], color="#CCCCCC", lw=0.45, zorder=2)
    ax2.add_patch(Rectangle((-0.5, -0.5), 3.0, 3.0, fill=False, edgecolor=BLACK, lw=0.65, zorder=3))
    ax2.plot([2.5, 2.5], [-0.5, 3.42], color=BLACK, lw=0.55, zorder=3)
    ax2.plot([-0.5, 3.42], [2.5, 2.5], color=BLACK, lw=0.55, zorder=3)
    for r in range(3):
        for c in range(3):
            v = int(mat[r, c])
            hi = (r == 0 and c in (1, 2)) or (r == 1 and c == 2)
            ax2.text(c, r, str(v), ha="center", va="center", fontsize=8.0,
                     color=BLACK, fontweight="bold" if hi else "normal", zorder=4)
            if hi:
                ax2.add_patch(Rectangle((c - 0.48, r - 0.48), 0.96, 0.96,
                                        fill=False, edgecolor=BLUE, lw=1.0, zorder=5))
    for r, rs in enumerate(row_sums):
        ax2.text(2.98, r, str(rs), ha="center", va="center", fontsize=7.6, color=CHARCOAL)
    for c, cs in enumerate(col_sums):
        ax2.text(c, 2.98, str(cs), ha="center", va="center", fontsize=7.6, color=CHARCOAL)
    ax2.text(2.98, 2.98, "192", ha="center", va="center", fontsize=7.6, fontweight="bold", color=BLACK)
    ax2.set_xlim(-0.52, 3.46)
    ax2.set_ylim(3.46, -0.52)
    cats = ["All-wrong", "Mixed", "All-correct", "Sum"]
    ax2.xaxis.tick_top()
    ax2.xaxis.set_label_position("top")
    ax2.set_xticks([0, 1, 2, 2.98], cats, fontsize=7.0)
    ax2.set_yticks([0, 1, 2, 2.98], cats, fontsize=7.0)
    ax2.tick_params(length=0, pad=3)
    ax2.set_xlabel("SAKI-RL group", labelpad=4)
    ax2.xaxis.set_label_coords(0.38, 1.15)
    ax2.set_ylabel("TIS-2 group")
    ax2.yaxis.set_label_coords(-0.34, 0.62)
    fig.text(0.635, 0.915, r"(b) 0.5B $\to$ 7B transitions", ha="left", va="bottom",
             fontsize=8.5, color=BLACK)
    _save_svg(fig, "groups")


def plot_systems() -> None:
    fig = plt.figure(figsize=(6.75, 2.22))
    ax1 = fig.add_axes([0.082, 0.20, 0.390, 0.67])
    ax2 = fig.add_axes([0.585, 0.20, 0.385, 0.67])

    C = np.array([16, 32, 48, 64, 96, 128])
    scored = [0.7562, 0.5036, 0.4089, 0.3785, 0.3482, 0.2971]
    bf16 = [0.6498, 0.3895, 0.2964, 0.2564, 0.2225, 0.1727]
    saki = [0.3750, 0.2275, 0.1872, 0.1725, 0.1475, 0.1346]
    ax1.plot(C, scored, color=CHARCOAL, ls="--", marker="s", ms=3.6, lw=1.0, label="BF16 + score")
    ax1.plot(C, bf16, color=GRAY, ls="-", marker="^", ms=3.6, lw=0.95, label="BF16 (gen)")
    ax1.plot(C, saki, color=BLUE, ls="-", marker="o", ms=3.9, lw=1.25, zorder=5,
             label=r"SAKI-RL (0.5B$\to$7B)")
    ax1.set_xticks(C)
    ax1.set_xlim(10, 134)
    ax1.set_ylim(0.08, 0.82)
    ax1.set_xlabel(r"Concurrency $C$ ($N{=}128$, cap $256$)")
    ax1.set_ylabel("Time per committed tok (ms)")
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=6.9, handlelength=1.5, labelspacing=0.25)
    ax1.set_title("(a) H800 concurrency scaling", pad=8, loc="left")

    ax2.axhline(0.5699, color=CHARCOAL, ls="--", lw=0.85, zorder=1)
    ax2.text(26.8, 0.578, "BF16 + score (0.570)", ha="right", va="bottom", fontsize=6.5, color=CHARCOAL)
    ax2.axhline(0.4681, color=GRAY, ls=":", lw=0.9, zorder=1)
    ax2.text(26.8, 0.476, "BF16 gen (0.468)", ha="right", va="bottom", fontsize=6.5, color=GRAY)
    tv = np.array([2.79, 4.96, 18.26, 24.34])
    ms = np.array([0.4380, 0.4374, 0.3464, 0.2767])
    ax2.scatter(tv, ms, color=BLUE, marker="o", s=34, edgecolors="white", linewidths=0.55, zorder=4)
    for x0, y0, lbl, off, ha, arrow in [
        (2.79, 0.4380, "7B FP8\n(0.438)", (-4, -18), "left", None),
        (4.96, 0.4374, "7B INT8\n(0.437)", (8, 22), "left",
         dict(arrowstyle="-", color=GRAY, lw=0.45, shrinkA=1.0, shrinkB=2.8)),
        (18.26, 0.3464, "1.5B BF16\n(0.346)", (-6, -18), "right", None),
        (24.34, 0.2767, "0.5B BF16\n(0.277)", (-4, 15), "center", None),
    ]:
        ax2.annotate(lbl, (x0, y0), xytext=off, textcoords="offset points",
                     fontsize=6.6, ha=ha, va="center", color=BLACK, linespacing=1.08,
                     fontweight="bold" if "0.5B" in lbl else "normal", arrowprops=arrow)
    ax2.set_xlim(0, 27.5)
    ax2.set_ylim(0.22, 0.62)
    ax2.set_xticks([0, 5, 10, 15, 20, 25])
    ax2.set_yticks([0.25, 0.35, 0.45, 0.55])
    ax2.set_xlabel(r"Proposer $Q$ TV vs. target (%)")
    ax2.set_ylabel(r"Time per tok (ms, $C{=}32, B{=}4$)")
    ax2.grid(True)
    ax2.set_title("(b) Proposal fidelity and rollout cost", pad=8, loc="left")
    _save_svg(fig, "systems")


if __name__ == "__main__":
    setup_style()
    plot_groups()
    plot_systems()
