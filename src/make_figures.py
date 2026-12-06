"""Figures for the repro Space and results dataset. Reads only results/*.json (no model calls).

  fig_a_table2.png      paper vs archive vs fresh, Table 2 arms, 2-stage and 1-stage panels
  fig_b_callers.png     1-stage vs 2-stage over no memory -> epoch 1 -> epoch 10; 33-task and 19-task panels
  fig_c_overwrite.png   entry family vs streamed-task family over the 330 steps, both fresh consolidations
  fig_d_swap.png        entry-swap matrix heat map (pass@1), diagonal outlined

Palette: validated categorical slots (blue, orange, aqua) for series; one-hue blue ramp for the heat map; text in
neutral inks; every series direct-labeled (contrast relief rule). Error bars: archive = population std over 10
samples; fresh = binomial SE of one sample on 33 tasks.
Usage: python src/make_figures.py   -> results/figures/
"""
from __future__ import annotations

import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from common import RESULTS  # noqa: E402

OUT = RESULTS / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FAMILIES = ["compose_horizontal", "detect_color_property", "detect_inside_frame_relation",
            "detect_key_marker_rule", "detect_largest_objects_select", "group_by_shape_then_select"]
SHORT = {"compose_horizontal": "compose", "detect_color_property": "color", "detect_inside_frame_relation": "inside-frame",
         "detect_key_marker_rule": "key-marker", "detect_largest_objects_select": "largest",
         "group_by_shape_then_select": "group-by-shape"}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.dpi": 150, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def load(name):
    return json.loads((RESULTS / name).read_text())


def se(p, n=33):
    return 100 * math.sqrt(p / 100 * (1 - p / 100) / n)


def data():
    cells = load("printed_vs_archive.json")["cells"]
    runs = load("fresh_gpt54_fresh_check.json")["runs"]
    a = lambda k: (cells[k]["pass1"], cells[k]["std"])
    f = lambda run, arm: runs[run]["arms"][arm]["pass1"]
    return {
        "paper": {"two": {"No memory": 58.5, "Epoch 1": 55.1, "Epoch 10": 38.5}},
        "archive": {"two": {"No memory": a("zero_shot/33task_pool"), "Epoch 1": a("eval/33task_ep1_2stage"),
                            "Epoch 10": a("eval/33task_ep10_2stage")},
                    "one": {"No memory": a("zero_shot/33task_pool"), "Epoch 1": a("eval/33task_ep1_1stage"),
                            "Epoch 10": a("eval/33task_ep10_1stage")}},
        "fresh1": {"two": {"No memory": f("full33", "zero_shot"), "Epoch 1": f("full33", "ep1"), "Epoch 10": f("full33", "ep10")},
                   "one": {"No memory": f("full33", "zero_shot"), "Epoch 1": f("full33", "ep1_1s"), "Epoch 10": f("full33", "ep10_1s")}},
        "fresh2": {"two": {"Epoch 10": f("consol2", "ep10")}, "one": {"Epoch 10": f("consol2", "ep10_1s")}},
        "a19": {"two": {"No memory": a("zero_shot/19task_pool"), "Epoch 1": a("eval/19task_ep1_2stage"),
                        "Epoch 10": a("eval/19task_ep10_2stage")},
                "one": {"No memory": a("zero_shot/19task_pool"), "Epoch 1": a("eval/19task_ep1_1stage"),
                        "Epoch 10": a("eval/19task_ep10_1stage")}},
    }


def fig_a(d):
    conds = ["No memory", "Epoch 1", "Epoch 10"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, cal, title in ((axes[0], "two", "2-stage caller (matches Table 2)"), (axes[1], "one", "1-stage caller (§3 description)")):
        series = [("Archive (10 samples)", BLUE, -0.26, {c: d["archive"][cal][c] for c in conds}),
                  ("Fresh 1 (1 sample)", ORANGE, 0.0, {c: (d["fresh1"][cal][c], se(d["fresh1"][cal][c])) for c in conds}),
                  ("Fresh 2 (1 sample)", AQUA, 0.26, {c: (v, se(v)) for c, v in d["fresh2"][cal].items()})]
        for label, col, dx, vals in series:
            xs = [conds.index(c) + dx for c in vals]
            ys = [v[0] for v in vals.values()]
            es = [v[1] for v in vals.values()]
            ax.errorbar(xs, ys, yerr=es, fmt="o", color=col, ms=8, lw=2, capsize=0, mec="white", mew=1.5, label=label)
            left = label.startswith("Archive")
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.1f}", (x, y), xytext=(-9 if left else 7, 0), textcoords="offset points", va="center",
                            ha="right" if left else "left", fontsize=8, color=INK)
        if cal == "two":
            for c, v in d["paper"]["two"].items():
                x = conds.index(c) - 0.26
                ax.plot([x], [v], marker="D", ms=11, mfc="none", mec=INK, mew=1.5, ls="none",
                        label="Paper, Table 2" if c == "No memory" else None)
        ax.set_xticks(range(3), conds)
        ax.set_xlim(-0.6, 2.6)
        ax.set_ylim(0, 100)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("pass@1 (%) on 33 tasks")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Table 2 arms: paper vs archive vs fresh GPT-5.4 runs", x=0.06, ha="left", fontsize=12, color=INK)
    fig.text(0.06, -0.12, "Error bars: archive = population std over 10 samples on one memory; fresh = binomial SE of one "
             "sample (33 tasks). Fresh 2 was evaluated at epoch 10 only;\nboth fresh runs share the fresh no-memory arm. "
             "Archive no memory is in-sample (the pool was selected on those samples).", fontsize=8, color=INK2)
    fig.savefig(OUT / "fig_a_table2.png")
    plt.close(fig)


def fig_b(d):
    conds = ["No memory", "Epoch 1", "Epoch 10"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    panels = ((axes[0], "33 tasks", (("archive", "Archive"), ("fresh1", "Fresh 1"))),
              (axes[1], "19 tasks (archive only)", (("a19", "Archive"),)))
    for ax, title, srcs in panels:
        for src, name in srcs:
            for cal, col, cname in (("two", BLUE, "2-stage"), ("one", ORANGE, "1-stage")):
                v = d[src][cal]
                ys = [v[c][0] if isinstance(v[c], tuple) else v[c] for c in conds]
                ls = "-" if src != "fresh1" else (0, (4, 2))
                ax.plot(range(3), ys, ls=ls, color=col, lw=2, marker="o" if src != "fresh1" else "s", ms=8,
                        mec="white", mew=1.5)
                ax.annotate(f"{name} {cname} {ys[-1]:.1f}", (2, ys[-1]), xytext=(8, 0), textcoords="offset points",
                            va="center", fontsize=8, color=INK)
        if src == "a19":
            ax.plot([0], [100], marker="D", ms=10, mfc="none", mec=INK, mew=1.5, ls="none")
            ax.annotate("paper: \u201csolves at 100% without memory\u201d\n(Fig. 2 caption, p.3; \u00a74.1, p.6)", (0, 100), xytext=(10, -2), textcoords="offset points",
                        fontsize=8, color=INK2, va="top")
        ax.set_xticks(range(3), conds)
        ax.set_xlim(-0.3, 3.4)
        ax.set_ylim(0, 105)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("pass@1 (%)")
    fig.suptitle("Same memories, two callers: 1-stage (orange) vs 2-stage (blue)", x=0.06, ha="left", fontsize=12, color=INK)
    fig.text(0.06, -0.08, "Solid lines, circles: archive (10 samples on one memory). Dashed lines, squares: fresh "
             "consolidation 1 (1 sample). Line ends are labeled with the epoch-10 value.\n19-task no memory = the "
             "archived zero-shot file restricted to the 19-task pool (72.6, pass@10 19/19); the paper says GPT-5.4 "
             "\u201csolves at 100% without memory\u201d (Fig. 2 caption, p.3).", fontsize=8, color=INK2)
    fig.savefig(OUT / "fig_b_callers.png")
    plt.close(fig)


def fig_c():
    runs = (("Fresh consolidation 1", load("finding_overwrite.json")),
            ("Fresh consolidation 2", load("finding_overwrite_consol2.json")))
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True)
    y = {f: i for i, f in enumerate(FAMILIES)}
    for ax, (name, ow) in zip(axes, runs):
        rows = ow["fresh_gpt54_all_steps"]["rows"]
        hit = sum(r["predicted_strategy"] == r["lag0_strategy"] for r in rows)
        xs = [r["step"] for r in rows]
        ax.scatter(xs, [y[r["lag0_strategy"]] for r in rows], s=34, marker="s", facecolors="none",
                   edgecolors="#9c9c9c", linewidths=1, label="family of the task streamed at this step", zorder=2)
        m = [r for r in rows if r["predicted_strategy"] == r["lag0_strategy"]]
        mm = [r for r in rows if r["predicted_strategy"] != r["lag0_strategy"]]
        ax.scatter([r["step"] for r in m], [y[r["predicted_strategy"]] for r in m], s=10, color=BLUE,
                   label="memory entry's family (matches)", zorder=3)
        ax.scatter([r["step"] for r in mm], [y[r["predicted_strategy"]] for r in mm], s=22, marker="x", color=ORANGE,
                   linewidths=1.3, label="memory entry's family (does not match)", zorder=3)
        for e in range(33, 330, 33):
            ax.axvline(e + 0.5, color=GRID, lw=1, zorder=1)
        ax.set_yticks(range(6), [SHORT[f] for f in FAMILIES])
        ax.set_ylim(-0.6, 5.6)
        ax.grid(False)
        ax.set_title(f"{name}: entry family = streamed-task family at {hit}/330 steps", fontsize=10, color=INK, loc="left")
    axes[1].set_xlabel("consolidation step (vertical lines: epoch boundaries, 33 steps each)")
    axes[1].set_xlim(0, 331)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.05), fontsize=9)
    fig.suptitle("Which family does the single memory entry describe? (automatic TF-IDF matcher, misses not corrected)",
                 x=0.06, ha="left", fontsize=12, color=INK)
    fig.savefig(OUT / "fig_c_overwrite.png")
    plt.close(fig)


def fig_d():
    sm = load("swap_matrix.json")
    t, n = sm["table_pass1_entry_family_x_task_family"], sm["tasks_per_family"]
    ramp = LinearSegmentedColormap.from_list("blue", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    M = [[t[e][f] for f in FAMILIES] for e in FAMILIES]
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    im = ax.imshow(M, cmap=ramp, vmin=0, vmax=100)
    ax.grid(False)
    for i in range(6):
        for j in range(6):
            v = M[i][j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9.5,
                    color="white" if v >= 60 else INK, fontweight="bold" if i == j else "normal")
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=2.2))
    ax.set_xticks(range(6), [f"{SHORT[f]}\n({n[f]} tasks)" for f in FAMILIES], fontsize=8.5)
    ax.set_yticks(range(6), [SHORT[f] for f in FAMILIES], fontsize=9)
    ax.set_xlabel("task family")
    ax.set_ylabel("family of the frozen memory entry")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("pass@1 (%)", color=INK2)
    cb.outline.set_visible(False)
    p = sm["primary_within_task"]
    ax.set_title(f"Entry-swap matrix: one frozen entry per family × 33 tasks (1-stage, 1 sample)\n"
                 f"diagonal {sm['diagonal_pass1']} vs off-diagonal {sm['off_diagonal_pass1']}; pre-registered "
                 f"within-task test {p['mean_own_minus_mean_other5_pts']:+.1f} pts, p = {p['p_sign_flip_permutation_two_sided']:.3f}",
                 fontsize=10, color=INK, loc="left")
    fig.text(0.02, -0.02, "Outlined: entry used on its own family. Cells are descriptive (3–8 tasks, 1 sample each).",
             fontsize=8, color=INK2)
    fig.savefig(OUT / "fig_d_swap.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = data()
    fig_a(d)
    fig_b(d)
    fig_c()
    fig_d()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
