"""Plot calibration and paired native-baseline contrasts from deposited summaries."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CELLS = [
    ("gemma-3-270m__L15__pronoun", "Gemma 3 270M  ·  L15 pronoun"),
    ("gemma-2-2b__L22__sva", "Gemma 2 2B  ·  L22 SVA"),
    ("Llama-3.2-1B__L14__ioi", "Llama 3.2 1B  ·  L14 IOI"),
    ("Qwen3-0.6B-Instruct__L22__capital", "Qwen3 0.6B  ·  L22 capital"),
    ("Llama-3.2-1B__L11__sva", "Llama 3.2 1B  ·  L11 SVA"),
]


def plot(checkout):
    base = checkout / "v36" / "analysis" / "B_sec4_multi_20261129"
    ctrl = json.loads((base / "results_b_review_controls.json").read_text())["cells"]
    gen = json.loads((base / "results_b_gentext_and_vecangle.json").read_text())["cells"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.05), sharey=True,
                                     gridspec_kw={"width_ratios": [1, 1.16]})
    colors = ["#6c777c", "#128072", "#944a28"]
    labels = ["Uncentered", "General text", "Task FIT"]
    for row, (key, _) in enumerate(CELLS):
        slope = ctrl[key]["ctrl1_scale_dir"]["top4_enc"]
        raw, opt = slope["raw_rms"], slope["opt_alpha_rms"]
        interval = slope["opt_alpha_rms_ci"]
        left.plot([opt, raw], [row, row], color="#95a7aa", lw=1.5)
        left.plot(raw, row, marker="o", markerfacecolor="white", markeredgecolor="#235473", ms=5)
        left.errorbar(opt, row, xerr=[[opt - interval["lo"]], [interval["hi"] - opt]],
                      fmt="D", color="#174a65", ms=3.5, capsize=2)
        native = ctrl[key]["ctrl2_sparsity_paired"]["baselines"]
        choices = [native["state_L0_wnorm"], gen[key]["gentext_sparsity"]["baselines"]["gentext_L0_wnorm"],
                   native["centered_L0_wnorm"]]
        for j, (entry, color) in enumerate(zip(choices, colors)):
            val, ci = entry["diff_vs_tc"], entry["paired_diff_ci"]
            right.errorbar(val, row+(j-1)*.19, xerr=[[val-ci["lo"]],[ci["hi"]-val]],
                          fmt=["o", "s", "^"][j], ms=3.4, capsize=2, color=color)
    left.set(yticks=list(range(len(CELLS))), yticklabels=[c[1] for c in CELLS],
             xlabel="Relative RMS readout error", xlim=(0, 1.34), ylim=(4.5, -.5))
    right.set(xlabel="Native minus transcoder error", xlim=(-.6,.52))
    right.axvline(0, color="#486575", lw=.85, linestyle="--")
    left.set_title("A   Local derivative, active directions", loc="left", fontsize=9, weight="bold")
    right.set_title("B   Full patch, matched gated count", loc="left", fontsize=9, weight="bold")
    left.legend([Line2D([], [], marker="o", mfc="white", color="#235473", lw=0),
                 Line2D([], [], marker="D", color="#174a65", lw=0)], ["Raw", "Rescaled"],
                loc="upper left", bbox_to_anchor=(0, -.26), ncol=2, fontsize=8, frameon=False)
    right.legend([Line2D([], [], marker=m, color=c, lw=0) for m,c in zip(["o","s","^"],colors)],
                 labels, loc="upper left", bbox_to_anchor=(0,-.26), ncol=3, fontsize=8,
                 handletextpad=.2, columnspacing=.7, frameon=False)
    for ax in (left,right):
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(labelsize=8, axis="both", length=0, pad=5)
        ax.grid(axis="x", alpha=.13)
        ax.set_axisbelow(True)
    fig.subplots_adjust(left=.245, bottom=.32, right=.985, top=.87, wspace=.16)
    (Path(__file__).parent / "figures").mkdir(exist_ok=True)
    fig.savefig(Path(__file__).parent / "figures/calibration_and_centers.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    plot(p.parse_args().checkout)
