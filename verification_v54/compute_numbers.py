"""Derive the grid, IG4, ridge, five-cell and affine numbers used in manuscript v54 from deposited result files.
No model runs. Usage: python verification_v54/compute_numbers.py [checkout] [output.json]
Defaults: repository root; writes numbers.json next to this script. Compare with numbers_reference.json."""
import json, sys, statistics as st
from pathlib import Path
H = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else H.parent
A = ROOT / "v36" / "analysis"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else H / "numbers.json"
def load(p): return json.load(open(p, encoding="utf-8"))
out = {}

# --- primary grid with exact-operator Llama rows -------------------------------------------
T = [c for c in load(A / "B_wide_20261121/result_T123.json")["cells"] if c["testable"]]
C = {(c["L"], c["readout"]): c for c in load(A / "B_wide2_20261125/result_close_cells.json")["cells"]}
R = [c for c in load(A / "B_wide2_20261125/result_cells.json")["cells"] if c["testable"]]
prim = [C[(c["L"], c["readout"])] if c["model"].startswith("Llama") else c for c in T]
def row(c):
    r = c["rel_rms"]
    return dict(cell=f"{c['model']} L{c['L']} {c['readout']}", dy=c["median_abs_dy"],
                tay05=r["0.05"]["taylor"], tc05=r["0.05"]["tc"], tay1=r["1.0"]["taylor"], tc1=r["1.0"]["tc"],
                ridge1=r["1.0"]["ridge"], tay2=r["2.0"]["taylor"], tc2=r["2.0"]["tc"], strict=bool(c["R"]),
                ci_small_taylor_tc=c["ci_small_taylor_tc"], ci_large_tc_taylor=c["ci_large_tc_taylor"],
                ci_large_tc_zero=c["ci_large_tc_zero"])
P = [row(c) for c in prim]; Q = [row(c) for c in R]; PA = [row(c) for c in T]
def summ(rows):
    return dict(n=len(rows), taylor_wins_005=sum(r["tay05"] < r["tc05"] for r in rows),
                tc_beats_taylor_1=sum(r["tc1"] < r["tay1"] for r in rows), strict=sum(r["strict"] for r in rows),
                ridge_beats_tc_1=sum(r["ridge1"] < r["tc1"] for r in rows),
                median_taylor_005=st.median(r["tay05"] for r in rows), median_tc_005=st.median(r["tc05"] for r in rows),
                median_tc_1=st.median(r["tc1"] for r in rows), median_taylor_1=st.median(r["tay1"] for r in rows),
                median_tc_2=st.median(r["tc2"] for r in rows), median_taylor_2=st.median(r["tay2"] for r in rows),
                tc_beats_taylor_2=sum(r["tc2"] < r["tay2"] for r in rows), tc_below_zero_2=sum(r["tc2"] < 1 for r in rows),
                tc_below_zero_1=sum(r["tc1"] < 1 for r in rows),
                taylor005_range=[min(r["tay05"] for r in rows), max(r["tay05"] for r in rows)])
out["primary_exact_llama"] = dict(rows=P, summary=summ(P))
out["primary_adapter_llama_v48"] = dict(summary=summ(PA))
out["replication"] = dict(rows=Q, summary=summ(Q))
out["all29"] = summ(P + Q)

# --- IG4 ------------------------------------------------------------------------------------
for tag, f in [("ig4_primary6", "B_native_cmp_20261125/result.json"), ("ig4_replication17", "B_natcmp17_20261126/result.json")]:
    d = load(A / f); rows = []
    for c in d["cells"]:
        r = c["rel_rms"]["1.0"]
        ci = c.get("ci", {})
        rows.append(dict(cell=f"{c['model']} L{c['L']} {c['readout']}", tc=r["tc"], ig4=r["ig4"], taylor=r["taylor"],
                         ratio=r["tc"] / r["ig4"], ci_keys=list(ci.keys())[:12] if isinstance(ci, dict) else None,
                         ci_ig4_minus_tc=ci.get("ig4-tc@1.0") if isinstance(ci, dict) else None))
    out[tag] = dict(rows=rows, ratio_range=[min(r["ratio"] for r in rows), max(r["ratio"] for r in rows)],
                    ig4_range=[min(r["ig4"] for r in rows), max(r["ig4"] for r in rows)],
                    main=[(g["hipoteza"], g["k"], g["n"]) for g in d["glowne"]])

# --- five-cell diagnostics: nulls, level-4 marginal CIs, 2L0 bounds, error split ----------------
M = load(A / "B_sec4_multi_20261129/results_sec4_multi.json")["cells"]
K = load(A / "B_sec4_multi_20261129/results_b_review_controls.json")["cells"]
G = load(A / "B_sec4_multi_20261129/results_b_gentext_and_vecangle.json")["cells"]
five = {}
for k in M:
    n = M[k]["exp_b"]["nulls_c1"]["tc"]; e = M[k]["exp_c1"]; b = K[k]["ctrl2_sparsity_paired"]["baselines"]
    g = G[k]["gentext_sparsity"]["baselines"]; s = K[k]["ctrl1_scale_dir"]
    five[k] = dict(
        nulls=dict(n, iso_draws_le_actual=round(n["iso_p_lower"] * 33) - 1, perm_draws_le_actual=round(n["perm_p_lower"] * 65) - 1,
                   iso_over_perm=n["iso_median_mse"] / n["perm_median_mse"]),
        vec_vs_readout_c1=M[k]["exp_b"]["doses"]["1.0"],
        oracle=dict(rms=e["native_sparse_by_wnorm_rms"], marginal_ci=e["native_sparse_by_wnorm_ci"], tc=e["tc_readout_rms"],
                    l0_mean=M[k]["exp_a"]["mean_l0"]),
        gen_2L0=g["gentext_2L0_wnorm"], fit_2L0=b["centered_2L0_wnorm"], fit_L0=b["centered_L0_wnorm"], gen_L0=g["gentext_L0_wnorm"],
        state_L0=b["state_L0_wnorm"], state_2L0=b["state_2L0_wnorm"],
        scale_dir={fam: dict(raw=s[fam]["raw_rms"], r=s[fam]["pearson_r"], beta=s[fam]["shrinkage_slope"], opt=s[fam]["opt_alpha_rms"],
                             opt_ci=s[fam]["opt_alpha_rms_ci"],
                             # exact algebra: raw^2 = (beta-1)^2 + resid^2 (resid = part of m_T orthogonal across records to m_N)
                             scale_share_of_sq_err=(s[fam]["shrinkage_slope"] - 1) ** 2 / s[fam]["raw_rms"] ** 2)
                   for fam in ("dense", "top4_enc")},
        vec_angle=dict(dense=G[k]["vec_angle_dense"], top4=G[k]["vec_angle_top4"]),
        nat_lin=dict(dense=M[k]["exp_a"]["dense"]["0.01"]["linearity_nat_vs_tay"], top4=G[k]["nat_lin_top4"]),
        sign=dict(dense=M[k]["exp_a"]["dense"]["0.01"]["jtc_vs_tay_sign"]["all"], top4=M[k]["exp_a"]["feature_dir"]["0.01"]["sign_all"],
                  top4_top_half=M[k]["exp_a"]["feature_dir"]["0.01"]["sign_top_half"]),
        s_median=M[k]["exp_a"]["dense"]["0.01"]["s_median"], jac_fd=M[k]["exp_a"]["jac_fd_chk"],
        ridge_cv=K[k]["ctrl3_ridge_cv"])
out["five_cells"] = five

# --- affine skip (confirmation sample, 64 blocks / 256 records) --------------------------------
aff = load(A / "ext_B_affine_20261120/result.json")
out["affine"] = dict(rel_rms={d: {m: aff["analysis"]["rel_rms"][d][m] for m in ("tc", "tc_aff", "taylor", "ridge")} for d in ("0.05", "1.0", "2.0")},
                     aff_minus_noskip_ci=aff["analysis"]["aff_vs_noskip"],
                     vec_mse={d: {m: aff["TEST"][d]["vec_mse"][m] for m in ("tc", "tc_aff")} for d in ("0.05", "0.1", "0.25", "0.5", "1.0", "2.0")},
                     n_records=len(aff["TEST"]["_blocks"]), n_blocks=len(set(aff["TEST"]["_blocks"])))
json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)

print("PRIMARY exact", json.dumps(out["primary_exact_llama"]["summary"]))
print("PRIMARY adapter", json.dumps(out["primary_adapter_llama_v48"]["summary"]))
print("REPL", json.dumps(out["replication"]["summary"])); print("ALL29", json.dumps(out["all29"]))
for r in P: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if not k.startswith("ci")})
for t in ("ig4_primary6", "ig4_replication17"):
    print(t, out[t]["ratio_range"], out[t]["ig4_range"]); print("   ", out[t]["rows"][0])
for k, v in five.items():
    print(k); print("  nulls", {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v["nulls"].items()})
    print("  oracle", v["oracle"]); print("  gen2L0", v["gen_2L0"]["rms"], v["gen_2L0"]["paired_diff_ci"], "fit2L0", v["fit_2L0"]["rms"], v["fit_2L0"]["paired_diff_ci"])
    print("  scale", {f: {a: (round(b, 3) if isinstance(b, float) else b) for a, b in x.items()} for f, x in v["scale_dir"].items()})
    print("  vec", v["vec_vs_readout_c1"]["tc"], v["vec_vs_readout_c1"]["ridge"])
print(json.dumps(out["affine"], indent=0))
