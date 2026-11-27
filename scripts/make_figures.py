"""Generate publication-grade vector PDF figures for the ququad QMDS manuscript:
  1. paper/fig1_rigidity_transition.pdf — Sharp symplectic rigidity transition (m = 5 vs. m = 6,
     all 4/4 canonical tuples directly verified) and comparison with classical additive MDS rigidity.
  2. paper/fig2_q4_qmds_map.pdf — Complete (n, d) classification map of F_16- and F_4-linear
     q = 4 quantum MDS codes (5 <= d <= 9, 9 <= n <= 17, all 29 Singleton-admissible cells).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_fig1(out_pdf: Path) -> None:
    """Complete (n, d) landscape of q = 4 quantum MDS codes for 5 <= d <= 9, 9 <= n <= 17."""
    # Exact status of all 29 cells with k = n - 2d + 2 >= 0
    existing = {(9, 5), (10, 6), (17, 5)}
    new_sporadic = {(11, 5)}
    shadow_dead = {(11, 6), (12, 7), (14, 7), (15, 8), (16, 9), (17, 8)}
    f16_f4_dead = {
        (10, 5),
        (12, 6), (13, 7), (14, 8),
        (12, 5), (13, 6),
        (13, 5), (14, 6), (15, 7), (16, 8), (17, 9),
        (14, 5), (15, 6), (16, 7),
        (15, 5), (16, 6), (17, 7),
        (16, 5), (17, 6),
    }
    assert len(existing | new_sporadic | shadow_dead | f16_f4_dead) == 29
    assert len(f16_f4_dead) == 19

    # Colorblind-safe muted academic palette
    colors = {
        "existing": "#1B9E77",      # teal green
        "new": "#E69F00",           # rich amber/gold
        "f16_f4": "#3B75AF",        # steel blue
        "shadow": "#EFEFEF",        # very light gray
    }

    fig, ax = plt.subplots(figsize=(9.6, 4.9))

    # Draw diagonal guide lines for constant m = n - d + 1 (puncturing towers!)
    for m_val in range(5, 14):
        xs = []
        ys = []
        for d in range(5, 10):
            n = m_val + d - 1
            if 9 <= n <= 17 and n - 2 * d + 2 >= 0:
                xs.append(n)
                ys.append(d)
        if len(xs) >= 2:
            ax.plot(xs, ys, color="#AAAAAA", linestyle="--", linewidth=0.9, zorder=1)
        if xs:
            # Label m cleanly just below d = 5 row
            ax.text(m_val + 4, 4.30, f"$m={m_val}$", ha="center", va="center",
                    fontsize=8.2, color="#555555")

    # Draw each valid QMDS cell as a crisp rounded rectangle
    w, h = 0.86, 0.72
    for d in range(5, 10):
        for n in range(9, 18):
            k = n - 2 * d + 2
            if k < 0:
                continue
            key = (n, d)
            if key in existing:
                fc, tc, ec, lw, hatch = colors["existing"], "white", "#0F5E46", 1.1, None
                sub = "GRS" if n == 17 else "known"
            elif key in new_sporadic:
                fc, tc, ec, lw, hatch = colors["new"], "#111111", "#8C510A", 2.2, None
                sub = "unique non-GRS"
            elif key in f16_f4_dead:
                fc, tc, ec, lw, hatch = colors["f16_f4"], "white", "#21466B", 1.0, None
                sub = r"no $\Gamma\mathrm{L}_2$" if key == (10, 5) else r"no $\mathbb{F}_4,\mathbb{F}_{16}$"
            else:
                fc, tc, ec, lw, hatch = colors["shadow"], "#444444", "#B5B5B5", 0.9, "///"
                sub = "shadow"

            box = mpatches.FancyBboxPatch(
                (n - w / 2, d - h / 2), w, h,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=fc, edgecolor=ec, linewidth=lw, hatch=hatch, zorder=3,
            )
            ax.add_patch(box)
            lbl = f"$[[{n},{k},{d}]]_4$"
            txt_kw = dict(bbox=dict(boxstyle="round,pad=0.10", facecolor="#EFEFEF", edgecolor="none", alpha=0.88)) if key in shadow_dead else {}
            ax.text(n, d + 0.12, lbl, ha="center", va="center",
                    fontsize=7.8, fontweight="bold" if key in new_sporadic else "normal",
                    color=tc, zorder=4, **txt_kw)
            ax.text(n, d - 0.17, sub, ha="center", va="center",
                    fontsize=6.4, color=tc, zorder=4, **txt_kw)

    # Mark AME(10,4) and AME(14,4) cleanly with subtle outer tag above top cells (zero overlap!)
    ax.annotate("AME(10,4)", xy=(10, 6 + h / 2 + 0.03), xytext=(10, 6.72),
                ha="center", va="bottom", fontsize=7.6, color="#0F5E46",
                arrowprops=dict(arrowstyle="->", color="#0F5E46", lw=0.9))
    ax.annotate("AME(14,4)", xy=(14, 8 + h / 2 + 0.03), xytext=(14, 8.72),
                ha="center", va="bottom", fontsize=7.6, color="#21466B",
                arrowprops=dict(arrowstyle="->", color="#21466B", lw=0.9))

    ax.set_xlim(8.35, 17.65)
    ax.set_ylim(4.05, 9.65)
    ax.set_xticks(range(9, 18))
    ax.set_yticks(range(5, 10))
    ax.set_xlabel("Code length $n$", fontsize=10.5, labelpad=6)
    ax.set_ylabel("Minimum distance $d$", fontsize=10.5, labelpad=6)
    ax.tick_params(labelsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Clean legend placed above the plot with generous spacing (zero overlap!)
    handles = [
        mpatches.Patch(facecolor=colors["new"], edgecolor="#8C510A", lw=1.8,
                       label=r"New unique non-GRS $[[11,3,5]]_4$ (plus children $[[11,2,5]]_4$, $[[12,3,5]]_4$)"),
        mpatches.Patch(facecolor=colors["existing"], edgecolor="#0F5E46", lw=1.0,
                       label=r"Previously known QMDS ($[[9,1,5]]_4$, $\mathrm{AME}(10,4)$, GRS $[[17,9,5]]_4$)"),
        mpatches.Patch(facecolor=colors["f16_f4"], edgecolor="#21466B", lw=1.0,
                       label=r"Ruled out over $\mathbb{F}_{16}$ & $\mathbb{F}_4$ (all 19 cells; $[[10,2,5]]_4$ also $\Gamma\mathrm{L}_2$-block)"),
        mpatches.Patch(facecolor=colors["shadow"], edgecolor="#888888", lw=0.9, hatch="///",
                       label=r"Ruled out by Rains / Huber–Grassl shadow bounds (6 cells)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.19),
              ncol=2, frameon=True, facecolor="white", edgecolor="#CCCCCC",
              fontsize=8.1, handlelength=1.8, columnspacing=1.2)

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def make_fig2(out_pdf: Path) -> None:
    """Two-panel figure showing the sharp symplectic rigidity transition across ALL 4/4 m=5 and 4/4 m=6 tuples."""
    rig = json.loads(Path("results/f4_rigidity_theorem.json").read_text())

    labels = [
        r"$m=5$" + "\n" + r"$(1^5)$",
        r"$m=5$" + "\n" + r"$(1^3,2^2)$",
        r"$m=5$" + "\n" + r"$(1,2^4)$",
        r"$m=5$" + "\n" + r"$(1,2^2,3^2)$",
        r"$m=6$" + "\n" + r"$(1^4,2,3)$",
        r"$m=6$" + "\n" + r"$(1^2,2^3,3)$",
        r"$m=6$" + "\n" + r"$(2^5,3)$",
        r"$m=6$" + "\n" + r"$(2^3,3^3)$",
    ]
    keys = [
        "m5_(1, 1, 1, 1, 1)",
        "m5_(1, 1, 1, 2, 2)",
        "m5_(1, 2, 2, 2, 2)",
        "m5_(1, 2, 2, 3, 3)",
        "m6_(1, 1, 1, 1, 2, 3)",
        "m6_(1, 1, 2, 2, 2, 3)",
        "m6_(2, 2, 2, 2, 2, 3)",
        "m6_(2, 2, 2, 3, 3, 3)",
    ]
    fracs = []
    counts = []
    for k in keys:
        pf = rig[k]["pairs_f16"]
        pn = rig[k]["pairs_non_f16"]
        fracs.append(100.0 * pn / (pf + pn))
        counts.append((pn, pf + pn))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.05), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Panel (a): Exact non-F16 percentage of compatible 3-row-block pairs (all 4+4 canonical d-tuples)
    x = np.arange(len(labels))
    bar_colors = ["#1B9E77"] * 4 + ["#3B75AF"] * 4
    ax1.bar(x, fracs, width=0.62, color=bar_colors, edgecolor="#222222", linewidth=0.8, zorder=3)
    ax1.axvline(3.5, color="#888888", linestyle=":", linewidth=1.1, zorder=2)

    for i, (pct, (pn, tot)) in enumerate(zip(fracs, counts)):
        if pn > 0:
            ax1.text(i, pct + 1.8, f"{pct:.1f}%\n({pn:,})", ha="center", va="bottom",
                     fontsize=6.9, color="#111111")
        else:
            ax1.text(i, 2.2, f"0.0%\n(0 /\n{tot:,})", ha="center", va="bottom",
                     fontsize=6.5, fontweight="bold", color="#21466B")

    ax1.text(1.5, 65.5, r"$[[9,1,5]]_4$ ($m=5$): 1,536 non-$\mathbb{F}_{16}$ codes",
             ha="center", va="center", fontsize=7.9, color="#0F5E46",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#EBF7F3", edgecolor="#1B9E77", lw=0.7))
    ax1.text(5.5, 43.0, "Rigidity collapse (all 4/4 $m=6$ tuples)\n" + r"$0$ non-$\mathbb{F}_{16}$ pairs (out of 305,856)" + "\n" + r"$0$ $\Gamma\mathrm{L}_2$ antilinear pairs",
             ha="center", va="center", fontsize=7.6, color="#21466B",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#EDF3FA", edgecolor="#3B75AF", lw=0.7))

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.3)
    ax1.set_ylabel(r"Strictly non-$\mathbb{F}_{16}$-linear pairs (%)", fontsize=9.5)
    ax1.set_ylim(0, 74)
    ax1.set_title("(a) Compatible 3-row-block pairs in $\\mathrm{GL}(2,\\mathbb{F}_4)$", fontsize=9.8, pad=8)
    ax1.grid(axis="y", color="#E5E5E5", linewidth=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Exact per-length rigidity status (complete for all symplectic lengths n=8..17!)
    y_rows = [1.45, 1.0, 0.45, 0.0]
    row_labels = [
        "Classical MDS\n($k=3$, BGL 2023)",
        "Symplectic MDS\n($k=3$, This work)",
        "Classical MDS\n($k=4$, BGL 2023)",
        "Symplectic MDS\n($k=4$, This work)",
    ]
    # Exact status per length n in 8..17:
    # 'N' = non-F16 exists, 'R_bgl' = rigid (BGL 2023), 'R_new' = rigid (This work), 'O' = open
    row_maps = [
        {8: "N", 9: "N", 10: "N", 11: "N", 12: "R_bgl", 13: "R_bgl", 14: "R_bgl", 15: "R_bgl", 16: "R_bgl", 17: "R_bgl"},
        {8: "N", 9: "R_new", 10: "N", 11: "R_new", 12: "R_bgl", 13: "R_bgl", 14: "R_bgl", 15: "R_bgl", 16: "R_bgl", 17: "R_bgl"},
        {8: "N", 9: "N", 10: "O", 11: "O", 12: "R_bgl", 13: "R_bgl", 14: "R_bgl", 15: "R_bgl", 16: "R_bgl", 17: "R_bgl"},
        {9: "N", 10: "R_new", 11: "R_new", 12: "R_bgl", 13: "R_bgl", 14: "R_bgl", 15: "R_bgl", 16: "R_bgl", 17: "R_bgl"},
    ]

    for y, rmap in zip(y_rows, row_maps):
        ax2.axhline(y, color="#EAEAEA", linewidth=1.2, zorder=1)
        for nv, st in rmap.items():
            if st == "N":
                ax2.scatter([nv], [y], color="#D95F02", s=54, zorder=4, marker="o", edgecolor="#222222", lw=0.7)
            elif st == "R_new":
                ax2.scatter([nv], [y], color="#3B75AF", s=60, zorder=5, marker="s", edgecolor="#222222", lw=0.8)
            elif st == "R_bgl":
                ax2.scatter([nv], [y], color="#777777", s=50, zorder=4, marker="s", edgecolor="#222222", lw=0.7)
            else:
                ax2.scatter([nv], [y], color="white", s=54, zorder=4, marker="o", edgecolor="#555555", lw=1.1)

    ax2.set_yticks(y_rows)
    ax2.set_yticklabels(row_labels, fontsize=8.0)
    ax2.set_xlim(7.4, 17.6)
    ax2.set_ylim(-0.35, 2.15)
    ax2.set_xticks(range(8, 18))
    ax2.set_xlabel("Code length $n$", fontsize=9.5)
    ax2.set_title("(b) $\\mathbb{F}_{16}$-linearity rigidity by length ($\\mathbb{F}_4$-linear codes)", fontsize=9.8, pad=8)
    ax2.grid(axis="x", color="#EEEEEE", linewidth=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    leg_h = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#D95F02",
                   markeredgecolor="#222222", markersize=6.0, label=r"Non-$\mathbb{F}_{16}$ exists"),
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor="#3B75AF",
                   markeredgecolor="#222222", markersize=6.0, label=r"Rigid (This work)"),
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor="#777777",
                   markeredgecolor="#222222", markersize=5.8, label=r"Rigid (BGL 2023)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
                   markeredgecolor="#555555", markersize=6.0, label=r"Open (non-$\mathbb{F}_{16}$)"),
    ]
    ax2.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=2,
               frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.1,
               handletextpad=0.3, columnspacing=0.8)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = Path("paper")
    out_dir.mkdir(exist_ok=True)
    make_fig2(out_dir / "fig1_rigidity_transition.pdf")
    make_fig1(out_dir / "fig2_q4_qmds_map.pdf")
    print("Generated paper/fig1_rigidity_transition.pdf and paper/fig2_q4_qmds_map.pdf")


if __name__ == "__main__":
    main()
