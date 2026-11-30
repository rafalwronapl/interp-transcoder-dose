"""Generate Figure 3 for Article B v47:
Panel A: Scale vs. direction decomposition of frozen-mask TC Jacobian (c=0.01, top-4 active encoder directions).
Panel B: Three-level sparsity baseline hierarchy at c=1 (Public TC vs. Uncentered State vs. Mean-Centered State vs. Oracle Delta).
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT.parents[1] / "analysis" / "B_sec4_multi_20261129"
D_MULTI = json.load(open(DATA_DIR / "results_sec4_multi.json", encoding="utf-8"))
D_CTRL = json.load(open(DATA_DIR / "results_b_review_controls.json", encoding="utf-8"))

ORDER = [
    ("gemma-3-270m__L15__pronoun", "Gemma-3-270M\nL15 pronoun"),
    ("gemma-2-2b__L22__sva", "Gemma-2-2B\nL22 SVA"),
    ("Llama-3.2-1B__L14__ioi", "Llama-3.2-1B\nL14 IOI"),
    ("Qwen3-0.6B-Instruct__L22__capital", "Qwen3-0.6B\nL22 capital"),
    ("Llama-3.2-1B__L11__sva", "Llama-3.2-1B\nL11 SVA (fail)"),
]

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 0.8})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4))
x = np.arange(len(ORDER))

# Panel A: Scale vs Direction at c=0.01 (top-4 active encoder directions)
w = 0.25
nat_lin = [D_MULTI["cells"][k]["exp_a"]["dense"]["0.01"]["linearity_nat_vs_tay"] for k, _ in ORDER]
raw_top4 = np.array([D_CTRL["cells"][k]["ctrl1_scale_dir"]["top4_enc"]["raw_rms"] for k, _ in ORDER])
opt_top4 = np.array([D_CTRL["cells"][k]["ctrl1_scale_dir"]["top4_enc"]["opt_alpha_rms"] for k, _ in ORDER])
opt_lo = np.array([D_CTRL["cells"][k]["ctrl1_scale_dir"]["top4_enc"]["opt_alpha_rms_ci"]["lo"] for k, _ in ORDER])
opt_hi = np.array([D_CTRL["cells"][k]["ctrl1_scale_dir"]["top4_enc"]["opt_alpha_rms_ci"]["hi"] for k, _ in ORDER])
opt_err = np.vstack([opt_top4 - opt_lo, opt_hi - opt_top4])
slopes = [D_CTRL["cells"][k]["ctrl1_scale_dir"]["top4_enc"]["shrinkage_slope"] for k, _ in ORDER]
rs = [D_CTRL["cells"][k]["ctrl1_scale_dir"]["top4_enc"]["pearson_r"] for k, _ in ORDER]

ax1.axhline(1.0, color="#555555", linestyle="--", linewidth=0.9, label="Zero-change (1.0)")
ax1.bar(x - w, nat_lin, width=w, color="#2ca02c", alpha=0.88, label="Native nonlinearity")
ax1.bar(x, raw_top4, width=w, color="#ff7f0e", alpha=0.82, label="Raw TC Jacobian (top-4 enc)")
ax1.bar(
    x + w, opt_top4, width=w, color="#1f77b4", alpha=0.90,
    yerr=opt_err, capsize=2.8, error_kw={"elinewidth": 1.0, "ecolor": "#0e3c5c"},
    label=r"Optimal-$\alpha$ rescaled (95% CI)",
)
for i in range(len(x)):
    ax1.text(
        x[i] + 0.08, max(raw_top4[i], opt_hi[i]) * 1.15,
        f"r={rs[i]:.2f}\n$\\hat{{\\beta}}$={slopes[i]:.2f}",
        ha="center", va="bottom", fontsize=6.9, color="#222222",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.80, "pad": 0.4},
    )

ax1.set_yscale("log")
ax1.set_ylim(0.002, 5.0)
ax1.set_xticks(x)
ax1.set_xticklabels([lbl for _, lbl in ORDER], fontsize=7.8)
ax1.set_ylabel("Relative readout RMS error at c = 0.01 (log)", fontsize=9.0)
ax1.set_title("A. Scale vs. direction in frozen-mask TC Jacobian", fontsize=9.6, fontweight="bold")
ax1.grid(axis="y", linestyle=":", alpha=0.5)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.92)

# Panel B: Three-level sparsity baseline hierarchy at c=1.0
w2 = 0.19
tc_vals = [D_CTRL["cells"][k]["ctrl2_sparsity_paired"]["tc_rms"] for k, _ in ORDER]
st_vals = [D_CTRL["cells"][k]["ctrl2_sparsity_paired"]["baselines"]["state_L0_wnorm"]["rms"] for k, _ in ORDER]
ce_vals = [D_CTRL["cells"][k]["ctrl2_sparsity_paired"]["baselines"]["centered_L0_wnorm"]["rms"] for k, _ in ORDER]
or_vals = [D_MULTI["cells"][k]["exp_c1"]["native_sparse_by_wnorm_rms"] for k, _ in ORDER]

ax2.axhline(1.0, color="#555555", linestyle="--", linewidth=0.9)
ax2.bar(x - 1.5 * w2, tc_vals, width=w2, color="#d62728", alpha=0.90, label="Public TC")
ax2.bar(x - 0.5 * w2, st_vals, width=w2, color="#7f7f7f", alpha=0.85, label=r"Uncentered State Top-$L_0(h)$")
ax2.bar(x + 0.5 * w2, ce_vals, width=w2, color="#1f77b4", alpha=0.90, label=r"Mean-centered Top-$L_0(h-\bar{h})$")
ax2.bar(x + 1.5 * w2, or_vals, width=w2, color="#9467bd", alpha=0.85, label=r"Oracle Delta Top-$L_0(\Delta h)$")

for i in range(len(x)):
    ax2.text(x[i] - 1.5 * w2, tc_vals[i] + 0.02, f"{tc_vals[i]:.2f}", ha="center", va="bottom", fontsize=6.6, color="#a81d1d", fontweight="bold")
    ax2.text(x[i] + 0.5 * w2, ce_vals[i] + 0.02, f"{ce_vals[i]:.2f}", ha="center", va="bottom", fontsize=6.6, color="#124e78", fontweight="bold")

ax2.set_ylim(0.0, 1.38)
ax2.set_xticks(x)
ax2.set_xticklabels([lbl for _, lbl in ORDER], fontsize=7.8)
ax2.set_ylabel("Relative readout RMS error at c = 1", fontsize=9.0)
ax2.set_title("B. Matched-$L_0$ sparsity baselines at full patch", fontsize=9.6, fontweight="bold")
ax2.grid(axis="y", linestyle=":", alpha=0.5)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(loc="upper left", fontsize=7.1, frameon=True, framealpha=0.92)

plt.tight_layout()
out = ROOT / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "fig3_v47_controls.pdf", dpi=300, bbox_inches="tight")
fig.savefig(out / "fig3_v47_controls.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Generated fig3_v47_controls.pdf")
