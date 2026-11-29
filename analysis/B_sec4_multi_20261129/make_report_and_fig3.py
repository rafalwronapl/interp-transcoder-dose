"""Generate Figure 3 (fig3_multi_cell_diagnostics.pdf/.png), WYNIKI_SEKCJA4_MULTI.md, and sec4_multi_cell.tex."""
import json, shutil
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

H = Path(__file__).resolve().parent
PAPER_DIR = H.parents[1] / "papers/B_v28_20261126"
D = json.load(open(H / "results_sec4_multi.json", encoding="utf-8"))

ORDER = [
    ("gemma-3-270m__L15__pronoun", "Gemma-3-270M\nL15 pronoun", "Gemma-3-270M L15 pronoun"),
    ("gemma-2-2b__L22__sva", "Gemma-2-2B\nL22 SVA", "Gemma-2-2B L22 SVA"),
    ("Llama-3.2-1B__L14__ioi", "Llama-3.2-1B\nL14 IOI", "Llama-3.2-1B L14 IOI"),
    ("Qwen3-0.6B-Instruct__L22__capital", "Qwen3-0.6B\nL22 capital", "Qwen3-0.6B L22 capital"),
    ("Llama-3.2-1B__L11__sva", "Llama-3.2-1B\nL11 SVA (fail)", "Llama-3.2-1B L11 SVA"),
]

# ============================================================
# 1. Generate Figure 3
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

x = np.arange(len(ORDER))
w = 0.25

tay_lin = [D["cells"][k]["exp_a"]["dense"]["0.01"]["linearity_nat_vs_tay"] for k, _, _ in ORDER]
jtc_dense = [D["cells"][k]["exp_a"]["dense"]["0.01"]["jtc_vs_tay_rms"] for k, _, _ in ORDER]
jtc_fdir = [D["cells"][k]["exp_a"]["feature_dir"]["0.01"]["jtc_vs_tay_rms"] for k, _, _ in ORDER]
sign_dense = [100 * D["cells"][k]["exp_a"]["dense"]["0.01"]["jtc_vs_tay_sign"]["all"] for k, _, _ in ORDER]
sign_fdir = [100 * D["cells"][k]["exp_a"]["feature_dir"]["0.01"]["sign_all"] for k, _, _ in ORDER]

ax1.axhline(1.0, color="#555555", linestyle="--", linewidth=0.9, label="Zero predictor (1.0)")
ax1.bar(x - w, tay_lin, width=w, color="#2ca02c", alpha=0.88, label="Native Taylor vs. finite")
ax1.bar(x, jtc_dense, width=w, color="#1f77b4", alpha=0.88, label="TC Jacobian (dense)")
ax1.bar(x + w, jtc_fdir, width=w, color="#ff7f0e", alpha=0.88, label="TC Jacobian (top-4 enc)")

for i in range(len(x)):
    ax1.text(x[i], jtc_dense[i] * 1.12, f"{sign_dense[i]:.0f}%", ha="center", va="bottom", fontsize=7.3, color="#1f77b4", fontweight="bold")
    ax1.text(x[i] + w, jtc_fdir[i] * 1.12, f"{sign_fdir[i]:.0f}%", ha="center", va="bottom", fontsize=7.3, color="#cc5500", fontweight="bold")

ax1.set_yscale("log")
ax1.set_ylim(0.002, 4.5)
ax1.set_xticks(x)
ax1.set_xticklabels([lbl for _, lbl, _ in ORDER], fontsize=8.0)
ax1.set_ylabel("Relative readout RMS error at c = 0.01 (log)", fontsize=9.2)
ax1.set_title("A. Frozen-mask TC Jacobian fails across 5 cells", fontsize=9.8)
ax1.grid(axis="y", linestyle=":", alpha=0.5)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(loc="lower left", fontsize=7.4, frameon=True)

# Panel B: Error geometry (TC / Isotropic Null MSE) & Matched-L0 Native Sparse MLP vs TC
iso_ratios = [D["cells"][k]["exp_b"]["nulls_c1"]["tc"]["iso_ratio"] for k, _, _ in ORDER]
perm_ratios = [D["cells"][k]["exp_b"]["nulls_c1"]["tc"]["perm_ratio"] for k, _, _ in ORDER]

ax2.axhline(1.0, color="black", linestyle="--", linewidth=0.9, label="Null median (1.0)")
b1 = ax2.bar(x - 0.18, iso_ratios, width=0.34, color="#c44e52", alpha=0.88, label="TC MSE / isotropic null")
b2 = ax2.bar(x + 0.18, perm_ratios, width=0.34, color="#8172b2", alpha=0.88, label="TC MSE / permutation null")
for i in range(len(x)):
    ax2.text(x[i] - 0.18, iso_ratios[i] * 1.12, f"{iso_ratios[i]:.2f}x", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.text(x[i] + 0.18, perm_ratios[i] * 1.12, f"{perm_ratios[i]:.2f}x", ha="center", va="bottom", fontsize=7.3, color="#4c3f7a")

ax2.set_yscale("log")
ax2.set_ylim(0.05, 45.0)
ax2.set_xticks(x)
ax2.set_xticklabels([lbl for _, lbl, _ in ORDER], fontsize=8.0)
ax2.set_ylabel("Actual TC MSE / median null MSE at c = 1 (log)", fontsize=9.2)
ax2.set_title("B. Error-direction alignment is cell-specific", fontsize=9.8)
ax2.grid(axis="y", linestyle=":", alpha=0.5)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(loc="upper left", fontsize=7.6, frameon=True)

plt.tight_layout()
plt.savefig(H / "fig3_multi_cell_diagnostics.pdf", dpi=300)
plt.savefig(H / "fig3_multi_cell_diagnostics.png", dpi=300)
shutil.copy2(H / "fig3_multi_cell_diagnostics.pdf", PAPER_DIR / "figures/fig3_multi_cell_diagnostics.pdf")
plt.close()

# ============================================================
# 2. Write WYNIKI_SEKCJA4_MULTI.md
# ============================================================
md = ["# Wyniki rozszerzenia Sekcji 4 Artykułu B ($N=1 \\to N=5$ komórek)\n"]
md.append("## Eksperyment A: Wielomodelowy test własnego jakobianu transkodera ($c = 0.01$)\n")
md.append("| Komórka | L0 | s = ||d||/||z|| (med) | Lin. Nat vs Tay | TC Jac dense RMS [95% CI] | Sign dense (%) | TC Jac top-4 enc RMS [95% CI] | Sign enc (%) |")
md.append("| :--- | :-: | :-: | :-: | :--- | :-: | :--- | :-: |")
for k, _, name in ORDER:
    c = D["cells"][k]
    a01 = c["exp_a"]["dense"]["0.01"]
    f01 = c["exp_a"]["feature_dir"]["0.01"]
    md.append(
        f"| {name} | {c['exp_a']['mean_l0']:.1f} | {a01['s_median']:.4f} | {a01['linearity_nat_vs_tay']:.4f} | "
        f"{a01['jtc_vs_tay_rms']:.3f} [{a01['jtc_vs_tay_ci']['lo']:.3f}, {a01['jtc_vs_tay_ci']['hi']:.3f}] | "
        f"{100*a01['jtc_vs_tay_sign']['all']:.1f}% | "
        f"{f01['jtc_vs_tay_rms']:.3f} [{f01['jtc_vs_tay_ci']['lo']:.3f}, {f01['jtc_vs_tay_ci']['hi']:.3f}] | "
        f"{100*f01['sign_all']:.1f}% |"
    )

md.append("\n## Eksperyment B: Geometria błędu przy $c = 1.0$ (wektor vs odczyt i nulle kierunkowe)\n")
md.append("| Komórka | Vec RMS (TC / Ridge) | Readout RMS (TC / Ridge) | Inwersja? | TC / Iso null (p) | TC / Perm null (p) |")
md.append("| :--- | :---: | :---: | :-: | :--- | :--- |")
for k, _, name in ORDER:
    b1 = D["cells"][k]["exp_b"]["doses"]["1.0"]
    ntc = D["cells"][k]["exp_b"]["nulls_c1"]["tc"]
    md.append(
        f"| {name} | {b1['tc']['vec_rel_rms']:.3f} / {b1['ridge']['vec_rel_rms']:.3f} | "
        f"{b1['tc']['readout_rel_rms']:.3f} / {b1['ridge']['readout_rel_rms']:.3f} | "
        f"{'TAK' if b1['inversion'] else 'NIE'} | "
        f"{ntc['iso_ratio']:.3f}x (p={ntc['iso_p_lower']:.3f}) | "
        f"{ntc['perm_ratio']:.3f}x (p={ntc['perm_p_lower']:.3f}) |"
    )

md.append("\n## Eksperyment C1: Natywny rzadki baseline MLP przy dopasowanym $L_0$ ($c = 1.0$)\n")
md.append("| Komórka | Dopasowane L0 | Publiczny TC (RMS) | Natywny top-L0 wg |dh| (RMS) | Natywny top-L0 wg |dh|·||w_down|| (RMS) |")
md.append("| :--- | :-: | :-: | :-: | :-: |")
for k, _, name in ORDER:
    c1 = D["cells"][k]["exp_c1"]
    md.append(
        f"| {name} | {c1['matched_l0']} | {c1['tc_readout_rms']:.3f} | "
        f"{c1['native_sparse_by_dh_rms']:.3f} | {c1['native_sparse_by_wnorm_rms']:.3f} |"
    )

(H / "WYNIKI_SEKCJA4_MULTI.md").write_text("\n".join(md) + "\n", encoding="utf-8")

# ============================================================
# 3. Generate LaTeX snippet sec4_multi_cell.tex for Article B
# ============================================================
tex = r"""\subsection{Multi-cell extension of Jacobian, error-geometry, and native-sparsity diagnostics}\label{sec:sec4-multi}

To test whether the single-cell findings above generalize across model families and failure modes, we evaluated five prespecified cells spanning four model families/generations, four tasks, and one transcoder failure cell (\texttt{Llama-3.2-1B L11 SVA}), using the exact pre-norm operator for both Llama cells (Figure~\ref{fig:multi-sec4}, Table~\ref{tab:sec4-multi}).

\begin{figure}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig3_multi_cell_diagnostics.pdf}
\caption{Multi-cell diagnostics across five cells spanning four model families. \textbf{A:} At $c = 0.01$, native Taylor tracks finite native changes closely (green), whereas the transcoder's own frozen-mask Jacobian fails across all five cells under both dense edits (blue) and top-4 active encoder-direction edits (orange); percentages above bars show sign agreement with native Taylor. \textbf{B:} At $c = 1.0$, benign error-direction alignment (\texttt{TC MSE / isotropic null} $= 0.11\times$) is specific to \texttt{Gemma-3-270M L15}; in all four other cells, transcoder error aligns worse than isotropic random directions ($1.89\times$--$15.83\times$), peaking in the failure cell (\texttt{Llama-3.2-1B L11 SVA}).}
\label{fig:multi-sec4}
\end{figure}

\paragraph{Local Jacobian failure generalizes (5/5 cells).}
At $c = 0.01$, native Taylor is locally linear across all five cells (finite-vs-Taylor relative RMS $0.004$--$0.036$). By contrast, the transcoder's own frozen-mask Jacobian $J_T(z)\delta$---which has zero reconstruction offset at $c = 0$---exhibits large relative readout errors ($0.388$--$1.232$ on dense edits, sign agreement $65.2$--$82.8\%$; $0.453$--$1.178$ on top-4 active encoder-direction edits, sign agreement $58.2$--$81.5\%$). Small-dose transcoder failure is therefore not merely a trivial $O(c)$ reconstruction-floor artifact; the public transcoders' local linearizations fail across all four tested model families.

\paragraph{Benign error-direction alignment does not generalize (1/5 cells).}
At $c = 1.0$, equal-norm error-direction controls (32 isotropic draws, 64 cross-record permutations) show that the benign alignment observed in \texttt{Gemma-3-270M L15} ($0.111\times$ isotropic null MSE) is not a universal property of transcoders. In all four remaining cells, transcoder error produces $1.89\times$--$15.83\times$ \emph{higher} readout MSE than isotropic random directions of the same norm, peaking at $15.83\times$ in the failure cell (\texttt{Llama-3.2-1B L11 SVA}). Vector-versus-readout inversion between ridge and transcoder occurred in 2/5 cells (\texttt{Gemma-3-270M L15} and \texttt{Llama-3.2-1B L11}).

\paragraph{Matched-$L_0$ native sparse MLP baseline.}
Comparing each public transcoder at $c = 1.0$ against a simple native MLP predictor that retains only the top-$L_0$ native hidden neurons per record (ranked by $|\Delta h_j|\,\|w_{\mathrm{down},j}\|_2$, matching the transcoder's mean active $L_0 \in [10, 45]$), the matched-$L_0$ native sparse baseline outperforms the public transcoder in 4/5 cells and ties in the fifth (Table~\ref{tab:sec4-multi}).

\begin{table}[htbp]\centering\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
Cell & $L_0$ & \shortstack{TC Jac RMS\\(dense, $c{=}.01$)} & \shortstack{Sign\\(\%)} & \shortstack{TC Jac RMS\\(top-4 enc)} & \shortstack{TC / Iso\\MSE ($c{=}1$)} & \shortstack{TC RMS\\($c{=}1$)} & \shortstack{Native top-$L_0$\\RMS ($c{=}1$)} \\
\midrule
"""

for k, _, name in ORDER:
    c = D["cells"][k]
    a01 = c["exp_a"]["dense"]["0.01"]
    f01 = c["exp_a"]["feature_dir"]["0.01"]
    ntc = c["exp_b"]["nulls_c1"]["tc"]
    c1 = c["exp_c1"]
    tex += (
        f"{name} & {c1['matched_l0']} & {a01['jtc_vs_tay_rms']:.3f} & {100*a01['jtc_vs_tay_sign']['all']:.1f} & "
        f"{f01['jtc_vs_tay_rms']:.3f} & {ntc['iso_ratio']:.2f}$\\times$ & {c1['tc_readout_rms']:.3f} & {c1['native_sparse_by_wnorm_rms']:.3f} \\\\\n"
    )

tex += r"""\bottomrule
\end{tabular}
\caption{Multi-cell extension of Section~4 diagnostics across five prespecified cells ($N=5$). Native top-$L_0$ retains the same number of active native MLP neurons per record as the transcoder's mean $L_0$, ranked by $|\Delta h_j|\,\|w_{\mathrm{down},j}\|_2$.}\label{tab:sec4-multi}
\end{table}
"""

(PAPER_DIR / "sec4_multi_cell.tex").write_text(tex, encoding="utf-8")
print("DONE: Figure 3, WYNIKI_SEKCJA4_MULTI.md, and sec4_multi_cell.tex generated.")
