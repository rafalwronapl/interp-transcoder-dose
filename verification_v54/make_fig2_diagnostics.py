"""Five-cell local response and error-direction nulls, using the public archive."""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA_PATH = Path(sys.argv[1]) / "v36" / "analysis" / "B_sec4_multi_20261129" / "results_sec4_multi.json"
D = json.load(open(DATA_PATH, encoding="utf-8"))

ORDER = [
    ("gemma-3-270m__L15__pronoun", "Gemma-3-270M\nL15 pronoun"),
    ("gemma-2-2b__L22__sva", "Gemma-2-2B\nL22 SVA"),
    ("Llama-3.2-1B__L14__ioi", "Llama-3.2-1B\nL14 IOI"),
    ("Qwen3-0.6B-Instruct__L22__capital", "Qwen3-0.6B\nL22 capital"),
    ("Llama-3.2-1B__L11__sva", "Llama-3.2-1B\nL11 SVA (fail)"),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.linewidth": 0.8,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

x = np.arange(len(ORDER))
w = 0.25

tay_lin = [D["cells"][k]["exp_a"]["dense"]["0.01"]["linearity_nat_vs_tay"] for k, _ in ORDER]
jtc_dense = np.array([D["cells"][k]["exp_a"]["dense"]["0.01"]["jtc_vs_tay_rms"] for k, _ in ORDER])
jtc_dense_lo = np.array([D["cells"][k]["exp_a"]["dense"]["0.01"]["jtc_vs_tay_ci"]["lo"] for k, _ in ORDER])
jtc_dense_hi = np.array([D["cells"][k]["exp_a"]["dense"]["0.01"]["jtc_vs_tay_ci"]["hi"] for k, _ in ORDER])
dense_err = np.vstack([jtc_dense - jtc_dense_lo, jtc_dense_hi - jtc_dense])

jtc_fdir = np.array([D["cells"][k]["exp_a"]["feature_dir"]["0.01"]["jtc_vs_tay_rms"] for k, _ in ORDER])
jtc_fdir_lo = np.array([D["cells"][k]["exp_a"]["feature_dir"]["0.01"]["jtc_vs_tay_ci"]["lo"] for k, _ in ORDER])
jtc_fdir_hi = np.array([D["cells"][k]["exp_a"]["feature_dir"]["0.01"]["jtc_vs_tay_ci"]["hi"] for k, _ in ORDER])
fdir_err = np.vstack([jtc_fdir - jtc_fdir_lo, jtc_fdir_hi - jtc_fdir])

sign_dense = [100.0 * D["cells"][k]["exp_a"]["dense"]["0.01"]["jtc_vs_tay_sign"]["all"] for k, _ in ORDER]
sign_fdir = [100.0 * D["cells"][k]["exp_a"]["feature_dir"]["0.01"]["sign_all"] for k, _ in ORDER]

ax1.axhline(1.0, color="#555555", linestyle="--", linewidth=0.9, label="Zero-change baseline (1.0)")
ax1.bar(x - w, tay_lin, width=w, color="#2ca02c", alpha=0.88, label="Native Taylor vs. finite")
ax1.bar(
    x, jtc_dense, width=w, color="#1f77b4", alpha=0.88,
    yerr=dense_err, capsize=2.8, error_kw={"elinewidth": 1.0, "ecolor": "#0e3c5c"},
    label="TC Jacobian (dense, 95% CI)",
)
ax1.bar(
    x + w, jtc_fdir, width=w, color="#ff7f0e", alpha=0.88,
    yerr=fdir_err, capsize=2.8, error_kw={"elinewidth": 1.0, "ecolor": "#7a3b00"},
    label="TC Jacobian (top-4 enc, 95% CI)",
)

for i in range(len(x)):
    ax1.text(
        x[i] - 0.02, jtc_dense_hi[i] * 1.13, f"{sign_dense[i]:.0f}%",
        ha="center", va="bottom", fontsize=7.2, color="#1f77b4", fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.5},
    )
    ax1.text(
        x[i] + w + 0.02, jtc_fdir_hi[i] * 1.13, f"{sign_fdir[i]:.0f}%",
        ha="center", va="bottom", fontsize=7.2, color="#c45100", fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.5},
    )

ax1.set_yscale("log")
ax1.set_ylim(0.002, 5.5)
ax1.set_xticks(x)
ax1.set_xticklabels([lbl for _, lbl in ORDER], fontsize=8.0)
ax1.set_ylabel("Relative readout RMS error at c = 0.01 (log)", fontsize=9.2)
ax1.set_title("A. Frozen-mask TC Jacobian vs. native Jacobian (c = 0.01)", fontsize=9.8, fontweight="bold")
ax1.grid(axis="y", linestyle=":", alpha=0.5)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.92)

# Panel B: Error geometry (TC / Isotropic & Permutation Null MSE)
iso_ratios = [D["cells"][k]["exp_b"]["nulls_c1"]["tc"]["iso_ratio"] for k, _ in ORDER]
perm_ratios = [D["cells"][k]["exp_b"]["nulls_c1"]["tc"]["perm_ratio"] for k, _ in ORDER]

ax2.axhline(1.0, color="#222222", linestyle="--", linewidth=0.9, label="Null median (1.0)")
ax2.bar(x - 0.18, iso_ratios, width=0.34, color="#c44e52", alpha=0.88, label="TC MSE / isotropic null")
ax2.bar(x + 0.18, perm_ratios, width=0.34, color="#8172b2", alpha=0.88, label="TC MSE / permutation null")

for i in range(len(x)):
    ax2.text(
        x[i] - 0.18, iso_ratios[i] * 1.14, f"{iso_ratios[i]:.2f}x",
        ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#8f292d",
    )
    p_y = perm_ratios[i] * (0.76 if 0.72 <= perm_ratios[i] <= 1.05 else 1.14)
    p_va = "top" if 0.72 <= perm_ratios[i] <= 1.05 else "bottom"
    ax2.text(
        x[i] + 0.18, p_y, f"{perm_ratios[i]:.2f}x",
        ha="center", va=p_va, fontsize=7.2, color="#4c3f7a", fontweight="bold",
    )

ax2.set_yscale("log")
ax2.set_ylim(0.05, 50.0)
ax2.set_xticks(x)
ax2.set_xticklabels([lbl for _, lbl in ORDER], fontsize=8.0)
ax2.set_ylabel("Actual TC MSE / median null MSE at c = 1 (log)", fontsize=9.2)
ax2.set_title("B. Error geometry: isotropic vs. permutation null", fontsize=9.8, fontweight="bold")
ax2.grid(axis="y", linestyle=":", alpha=0.5)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92)

plt.tight_layout()
fig_dir = ROOT / "figures"
fig_dir.mkdir(exist_ok=True)
plt.savefig(fig_dir / "fig2_diagnostics.pdf", dpi=300, bbox_inches="tight")

plt.close()
print("Generated fig2_diagnostics.pdf")
