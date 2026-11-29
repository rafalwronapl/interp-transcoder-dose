"""Unified Section 4 Multi-Cell Extension (N=5 cells):
- Experiment A: Multi-model TC frozen-mask Jacobian (dense c in {0.005,0.01,0.02,0.05} + feature-dir top-4 enc at c=0.01,0.02)
- Experiment B: Multi-model error geometry (vector vs readout RMS for TC/Ridge/Taylor at c=0.05,1.0; isotropic 64 & perm 256 nulls at c=1.0)
- Experiment C1: Native sparse MLP baseline at matched L0 (top-L0 by |dh| and by |dh|*||w_down|| at c=1.0)
Resumable per cell; saves atomically to results_sec4_multi.json.
"""
import sys, os, json, time, math, gc, importlib.util
from pathlib import Path
import numpy as np
import torch

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
BW2_PATH = ROOT / "analysis/B_wide2_20261125/bwide2.py"
sp = importlib.util.spec_from_file_location("bw2", BW2_PATH)
BW2 = importlib.util.module_from_spec(sp)
sp.loader.exec_module(BW2)
BW = BW2.BW
XB = BW2.XB
T3 = BW2.T3
Stream = BW2.Stream
Patcher = BW2.Patcher
save_json = BW2.save_json

OUT_PATH = H / "results_sec4_multi.json"
LOG_PATH = H / "log.txt"

CELLS = [
    ("gemma-3-270m", 15, "pronoun"),
    ("Qwen3-0.6B-Instruct", 22, "capital"),
    ("Llama-3.2-1B", 14, "ioi"),
    ("Llama-3.2-1B", 11, "sva"),
    ("gemma-2-2b", 22, "sva"),
]

SMALL_DOSES = [0.005, 0.01, 0.02, 0.05]
SEED = 20261129


def log(msg):
    line = f"{time.strftime('%F %T')} {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def rel_rms(p, t):
    p = np.asarray(p, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    denom = np.sqrt(np.mean(t ** 2))
    return float(np.sqrt(np.mean((p - t) ** 2)) / denom) if denom > 0 else float("nan")


def vec_rms(p, t):
    p = np.asarray(p, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    return float(np.sqrt(np.mean(np.sum((p - t) ** 2, axis=-1))))


def vec_rel_rms(p, t):
    p = np.asarray(p, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    num = np.sqrt(np.mean(np.sum((p - t) ** 2, axis=-1)))
    den = np.sqrt(np.mean(np.sum(t ** 2, axis=-1)))
    return float(num / den) if den > 0 else float("nan")


def block_ci(fn, blocks, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    ub = sorted(set(blocks))
    bl_arr = np.asarray(blocks)
    bi = [np.where(bl_arr == b)[0] for b in ub]
    vals = []
    for _ in range(B):
        idx = np.concatenate([bi[j] for j in rng.choice(len(ub), len(ub))])
        v = fn(idx)
        if v is not None and np.isfinite(v):
            vals.append(v)
    return dict(lo=float(np.percentile(vals, 2.5)), hi=float(np.percentile(vals, 97.5)))


def sign_stats(pred, target, blocks):
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    med = np.median(np.abs(t))
    top = np.abs(t) >= med
    bot = ~top
    ag = (np.sign(p) == np.sign(t)).astype(float)
    return dict(
        all=float(ag.mean()),
        all_ci=block_ci(lambda i: float(ag[i].mean()), blocks),
        top_half=float(ag[top].mean()) if top.any() else float("nan"),
        bot_half=float(ag[bot].mean()) if bot.any() else float("nan"),
    )


def make_site_exact(S, m, L):
    if m == "gemma-3-270m" and L == 15:
        return XB.Site(S, L, XB.CFG["gemma-3-270m"]["tc"])
    return BW2.make_site(S, m, L, tc=True)


def set_conv_by_fit(site, z_fit, y_nat_fit):
    """Select site.conv by min FVU on FIT, matching BW.fit_stage."""
    if isinstance(site, BW2.Site3R):
        cands = ("skipT", "skipN") if "Ws" in site.T else ("skipT",)
    else:
        cands = ("with_gain", "no_gain")
    best_c, best_e = cands[0], float("inf")
    for cv in cands:
        site.conv = cv
        with torch.no_grad():
            pred = site.tc(z_fit)
        e = float(((pred - y_nat_fit) ** 2).mean())
        if e < best_e:
            best_e, best_c = e, cv
    site.conv = best_c
    return best_c


def tc_pre_and_mask(site, z):
    """Return (x_in, pre, mask, active_vals, l0_mean) for site at z."""
    T = site.T
    is_gemma = not isinstance(site, T3.Site3)
    if is_gemma:
        x_in = z if site.conv == "with_gain" else z * site.gain_inv
        pre = x_in @ T["We"] + T["be"]
        m = (pre > T["th"]).float()
        act = pre * m
    else:
        x_in = z if site.mode == "resid" else (z if site.conv == "with_gain" else z * site.gain_inv)
        pre = x_in @ T["We"] + T["be"]
        m = (pre > 0).float()
        act = pre * m
    return x_in, pre, m, act, float(m.sum(-1).mean().item())


def jac_tc_exact(site, z, dx):
    """Exact frozen-mask Jacobian J_T(z) dx for Gemma JumpReLU and Llama/Qwen ReLU+W_skip."""
    T = site.T
    is_gemma = not isinstance(site, T3.Site3)
    with torch.no_grad():
        _, _, m, _, _ = tc_pre_and_mask(site, z)
        if is_gemma:
            dx_in = dx if site.conv == "with_gain" else dx * site.gain_inv
            out = ((dx_in @ T["We"]) * m) @ T["Wd"]
        else:
            dx_in = dx if site.mode == "resid" else (dx if site.conv == "with_gain" else dx * site.gain_inv)
            out = ((dx_in @ T["We"]) * m) @ T["Wd"]
            if "Ws" in T:
                skip = "T" if site.conv == "skipT" else "N"
                out = out + (dx_in @ T["Ws"].T if skip == "T" else dx_in @ T["Ws"])
    return out


def fit_ridge(z_fit, d_fit, dy_fit):
    """Exact ridge regression on FIT (matching BW: CV over logspace alphas on delta -> dy)."""
    X = d_fit.double().numpy()
    Y = dy_fit.double().numpy()
    n = X.shape[0]
    # Standardize/LOO or 4-fold CV over alphas matching ext_B
    alphas = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4]
    idx = np.arange(n)
    best_a, best_loss = 1.0, float("inf")
    for a in alphas:
        losses = []
        for f in range(4):
            va = idx[f::4]
            tr = np.setdiff1d(idx, va)
            XtX = X[tr].T @ X[tr] + a * np.eye(X.shape[1])
            W = np.linalg.solve(XtX, X[tr].T @ Y[tr])
            losses.append(np.mean((X[va] @ W - Y[va]) ** 2))
        ml = float(np.mean(losses))
        if ml < best_loss:
            best_loss, best_a = ml, a
    W = np.linalg.solve(X.T @ X + best_a * np.eye(X.shape[1]), X.T @ Y)
    return W, best_a


def native_sparse_mlp(site, z, d, k_l0):
    """Compute native MLP delta keeping only top-k_l0 native neurons (by |dh| and by |dh|*||w_down||)."""
    with torch.no_grad():
        if isinstance(site, BW2.Site3R):
            x0 = site.norm(z)
            x1 = site.norm(z + d)
        else:
            x0 = z
            x1 = z + d
        mlp = site.mlp
        h0 = mlp.act_fn(mlp.gate_proj(x0)) * mlp.up_proj(x0)
        h1 = mlp.act_fn(mlp.gate_proj(x1)) * mlp.up_proj(x1)
        dh = h1 - h0  # (N, d_ff)
        w_down = mlp.down_proj.weight  # (d_model, d_ff)
        w_norm = torch.linalg.norm(w_down, dim=0)  # (d_ff,)

        k = max(1, min(int(round(k_l0)), dh.shape[1]))
        outs = {}
        for name, score in [("by_dh", dh.abs()), ("by_dh_wnorm", dh.abs() * w_norm[None, :])]:
            top_idx = torch.topk(score, k, dim=1).indices
            dh_sparse = torch.zeros_like(dh)
            dh_sparse.scatter_(1, top_idx, dh.gather(1, top_idx))
            # Apply down_proj (+ post_feedforward_layernorm for Gemma)
            y0_raw = mlp.down_proj(h0)
            y1_raw = mlp.down_proj(h0 + dh_sparse)
            if hasattr(site, "post") and site.post is not None:
                dy = site.post(y1_raw) - site.post(y0_raw)
            else:
                dy = y1_raw - y0_raw
            outs[name] = dy.numpy()
    return outs


def run_cell(S, P, m, L, rd):
    t0 = time.time()
    site = make_site_exact(S, m, L)
    single = lambda t: S.tid(t)[1] == 1
    Rf = BW.task_records(rd, "FIT", single)
    Rt = BW.task_records(rd, "TEST", single)

    # FIT stage: set conv & fit Ridge
    BW.set_readout(Rf)
    Cf = XB.collect(P, site, Rf)
    zf, df = Cf["z"], Cf["d"]
    y_nat_f = site.f(zf)
    conv = set_conv_by_fit(site, zf, y_nat_f)
    dy_nat_f = site.f(zf + df) - y_nat_f
    W_ridge, ridge_alpha = fit_ridge(zf, df, dy_nat_f)

    # TEST stage
    BW.set_readout(Rt)
    Ct = XB.collect(P, site, Rt)
    z, d = Ct["z"], Ct["d"]
    blocks = [r["block"] for r in Rt]
    n_rec = len(Rt)

    # Sanity check: frozen-mask Jacobian vs finite difference at eps=1e-4
    eps = 1e-4
    jt_chk = jac_tc_exact(site, z[:16], eps * d[:16])
    fd_chk = site.tc(z[:16] + eps * d[:16]) - site.tc(z[:16])
    jac_fd_err = vec_rel_rms(jt_chk.numpy(), fd_chk.numpy())

    _, pre, m_act, act, mean_l0 = tc_pre_and_mask(site, z)
    log(f"[{m} L{L} {rd}] conv={conv} ridge_alpha={ridge_alpha} L0={mean_l0:.1f} jac_fd_chk={jac_fd_err:.2e}")

    # ============================================================
    # EXPERIMENT A: Multi-cell TC frozen-mask Jacobian
    # ============================================================
    exp_a = dict(dense={}, feature_dir={}, jac_fd_chk=jac_fd_err, mean_l0=mean_l0)
    z_norm = np.linalg.norm(z.double().numpy(), axis=1)
    d_norm = np.linalg.norm(d.double().numpy(), axis=1)

    for c in SMALL_DOSES:
        x = c * d
        s_ratio = (c * d_norm) / np.maximum(z_norm, 1e-12)
        with torch.no_grad():
            nat_v = (site.f(z + x) - site.f(z)).numpy()
            tay_v = site.taylor(z, x).numpy()
            jtc_v = jac_tc_exact(site, z, x).numpy()
            ftc_v = (site.tc(z + x) - site.tc(z)).numpy()
        y_nat, y_tay, y_jtc, y_ftc = XB.ys(P, site, Ct, [nat_v, tay_v, jtc_v, ftc_v])
        y_nat, y_tay, y_jtc, y_ftc = map(lambda a: np.asarray(a, float), (y_nat, y_tay, y_jtc, y_ftc))

        exp_a["dense"][str(c)] = dict(
            s_median=float(np.median(s_ratio)),
            s_iqr=[float(np.percentile(s_ratio, 25)), float(np.percentile(s_ratio, 75))],
            linearity_nat_vs_tay=rel_rms(y_tay, y_nat),
            jtc_vs_tay_rms=rel_rms(y_jtc, y_tay),
            jtc_vs_tay_ci=block_ci(lambda i: rel_rms(y_jtc[i], y_tay[i]), blocks),
            jtc_vs_nat_rms=rel_rms(y_jtc, y_nat),
            ftc_vs_nat_rms=rel_rms(y_ftc, y_nat),
            ftc_vs_nat_ci=block_ci(lambda i: rel_rms(y_ftc[i], y_nat[i]), blocks),
            tay_vs_nat_rms=rel_rms(y_tay, y_nat),
            jtc_vs_tay_sign=sign_stats(y_jtc, y_tay, blocks),
            ftc_vs_nat_sign=sign_stats(y_ftc, y_nat, blocks),
            vec_jtc_vs_tay_rms=vec_rel_rms(jtc_v, tay_v),
        )

    # Arm 2: Feature-direction edits (top-4 active encoder directions at c=0.01 and c=0.02)
    act_np = act.numpy()
    K_TOP = 4
    F_top = -np.ones((n_rec, K_TOP), dtype=np.int64)
    for i in range(n_rec):
        idx = np.where(act_np[i] > 0)[0]
        top = idx[np.argsort(-act_np[i, idx], kind="stable")][:K_TOP]
        F_top[i, :len(top)] = top

    We_np = site.T["We"].double().numpy()
    for c_fd in (0.01, 0.02):
        tay_all, jtc_all, ok_all = [], [], []
        for slot in range(K_TOP):
            f_idx = F_top[:, slot]
            ok = f_idx >= 0
            fs = np.where(ok, f_idx, 0)
            U = We_np[:, fs].T.copy()
            U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
            U[~ok] = 0.0
            x_fd = torch.tensor(c_fd * U * d_norm[:, None], dtype=torch.float32)
            tay_v = site.taylor(z, x_fd).numpy()
            jtc_v = jac_tc_exact(site, z, x_fd).numpy()
            yt, yj = XB.ys(P, site, Ct, [tay_v, jtc_v])
            tay_all.append(np.asarray(yt, float))
            jtc_all.append(np.asarray(yj, float))
            ok_all.append(ok)
        T_mat = np.stack(tay_all)  # (4, n)
        J_mat = np.stack(jtc_all)
        OK_mat = np.stack(ok_all)
        t_flat, j_flat = T_mat[OK_mat], J_mat[OK_mat]
        med = np.median(np.abs(t_flat))
        top_m = np.abs(t_flat) >= med
        exp_a["feature_dir"][str(c_fd)] = dict(
            n_valid=int(OK_mat.sum()),
            jtc_vs_tay_rms=rel_rms(j_flat, t_flat),
            jtc_vs_tay_ci=block_ci(lambda i: rel_rms(J_mat[:, i][OK_mat[:, i]], T_mat[:, i][OK_mat[:, i]]), blocks),
            sign_all=float(np.mean(np.sign(j_flat) == np.sign(t_flat))),
            sign_all_ci=block_ci(lambda i: float(np.mean(np.sign(J_mat[:, i][OK_mat[:, i]]) == np.sign(T_mat[:, i][OK_mat[:, i]]))), blocks),
            sign_top_half=float(np.mean(np.sign(j_flat[top_m]) == np.sign(t_flat[top_m]))),
            sign_bot_half=float(np.mean(np.sign(j_flat[~top_m]) == np.sign(t_flat[~top_m]))),
        )
        if c_fd == 0.01:
            T01, J01, OK01 = T_mat, J_mat, OK_mat
        else:
            exp_a["feature_dir"]["linearity_002_tay"] = rel_rms(T_mat[OK01], 2.0 * T01[OK01])
            exp_a["feature_dir"]["linearity_002_jtc"] = rel_rms(J_mat[OK01], 2.0 * J01[OK01])

    # ============================================================
    # EXPERIMENT B: Multi-model Error Geometry (c=0.05 and c=1.0)
    # ============================================================
    exp_b = dict(doses={}, nulls_c1={})
    for c in (0.05, 1.0):
        x = c * d
        with torch.no_grad():
            nat_v = (site.f(z + x) - site.f(z)).numpy()
            tay_v = site.taylor(z, x).numpy()
            tc_v = (site.tc(z + x) - site.tc(z)).numpy()
            ridge_v = (x.double().numpy() @ W_ridge).astype(np.float32)
        y_nat, y_tay, y_tc, y_ridge = XB.ys(P, site, Ct, [nat_v, tay_v, tc_v, ridge_v])
        y_nat, y_tay, y_tc, y_ridge = map(lambda a: np.asarray(a, float), (y_nat, y_tay, y_tc, y_ridge))

        v_tc, v_ridge, v_tay = vec_rms(tc_v, nat_v), vec_rms(ridge_v, nat_v), vec_rms(tay_v, nat_v)
        vr_tc, vr_ridge, vr_tay = vec_rel_rms(tc_v, nat_v), vec_rel_rms(ridge_v, nat_v), vec_rel_rms(tay_v, nat_v)
        r_tc, r_ridge, r_tay = rel_rms(y_tc, y_nat), rel_rms(y_ridge, y_nat), rel_rms(y_tay, y_nat)

        exp_b["doses"][str(c)] = dict(
            tc=dict(vec_rms=v_tc, vec_rel_rms=vr_tc, readout_rel_rms=r_tc),
            ridge=dict(vec_rms=v_ridge, vec_rel_rms=vr_ridge, readout_rel_rms=r_ridge),
            taylor=dict(vec_rms=v_tay, vec_rel_rms=vr_tay, readout_rel_rms=r_tay),
            ridge_over_tc_vec=float(v_ridge / v_tc) if v_tc > 0 else float("nan"),
            ridge_over_tc_readout=float(r_ridge / r_tc) if r_tc > 0 else float("nan"),
            inversion=bool((v_ridge < v_tc and r_ridge > r_tc) or (v_ridge > v_tc and r_ridge < r_tc)),
        )
        if c == 1.0:
            nat_v_c1, tc_v_c1, ridge_v_c1, y_nat_c1, y_tc_c1, y_ridge_c1 = nat_v, tc_v, ridge_v, y_nat, y_tc, y_ridge

    # Equal-norm error-direction nulls at c=1.0 (32 isotropic, 64 cross-record permutations)
    log(f"[{m} L{L} {rd}] Exp A & B-doses done in {time.time()-t0:.1f}s; running nulls (32 iso + 64 perm)...")
    rng = np.random.default_rng(SEED)
    for method, pred_v, y_pred in [("tc", tc_v_c1, y_tc_c1), ("ridge", ridge_v_c1, y_ridge_c1)]:
        err_v = (pred_v - nat_v_c1).astype(np.float64)
        e_norm = np.linalg.norm(err_v, axis=1, keepdims=True)
        actual_mse = float(np.mean((y_pred - y_nat_c1) ** 2))

        # 32 isotropic draws
        iso_vecs = []
        for _ in range(32):
            g = rng.standard_normal(err_v.shape)
            g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12) * e_norm
            iso_vecs.append((nat_v_c1 + g).astype(np.float32))
        y_iso_list = XB.ys(P, site, Ct, iso_vecs)
        iso_mses = np.array([float(np.mean((np.asarray(yi, float) - y_nat_c1) ** 2)) for yi in y_iso_list])

        # 64 cross-record permutations
        perm_vecs = []
        e_unit = err_v / np.maximum(e_norm, 1e-12)
        for _ in range(64):
            p_idx = rng.permutation(n_rec)
            g = e_unit[p_idx] * e_norm
            perm_vecs.append((nat_v_c1 + g).astype(np.float32))
        y_perm_list = XB.ys(P, site, Ct, perm_vecs)
        perm_mses = np.array([float(np.mean((np.asarray(yp, float) - y_nat_c1) ** 2)) for yp in y_perm_list])

        exp_b["nulls_c1"][method] = dict(
            actual_mse=actual_mse,
            iso_median_mse=float(np.median(iso_mses)),
            iso_ratio=float(actual_mse / np.median(iso_mses)),
            iso_p_lower=float((np.sum(iso_mses <= actual_mse) + 1) / (len(iso_mses) + 1)),
            perm_median_mse=float(np.median(perm_mses)),
            perm_ratio=float(actual_mse / np.median(perm_mses)),
            perm_p_lower=float((np.sum(perm_mses <= actual_mse) + 1) / (len(perm_mses) + 1)),
        )

    # ============================================================
    # EXPERIMENT C1: Native sparse MLP baseline at matched L0 (c=1.0)
    # ============================================================
    sparse_vecs = native_sparse_mlp(site, z, d, mean_l0)
    y_sp_dh, y_sp_wn = XB.ys(P, site, Ct, [sparse_vecs["by_dh"], sparse_vecs["by_dh_wnorm"]])
    exp_c1 = dict(
        matched_l0=int(round(mean_l0)),
        tc_readout_rms=rel_rms(y_tc_c1, y_nat_c1),
        native_sparse_by_dh_rms=rel_rms(y_sp_dh, y_nat_c1),
        native_sparse_by_dh_ci=block_ci(lambda i: rel_rms(np.asarray(y_sp_dh)[i], y_nat_c1[i]), blocks),
        native_sparse_by_wnorm_rms=rel_rms(y_sp_wn, y_nat_c1),
        native_sparse_by_wnorm_ci=block_ci(lambda i: rel_rms(np.asarray(y_sp_wn)[i], y_nat_c1[i]), blocks),
        native_sparse_by_dh_vec_rms=vec_rel_rms(sparse_vecs["by_dh"], nat_v_c1),
        native_sparse_by_wnorm_vec_rms=vec_rel_rms(sparse_vecs["by_dh_wnorm"], nat_v_c1),
    )

    BW2.close_site(site)
    sec = round(time.time() - t0, 1)
    log(f"[{m} L{L} {rd}] DONE in {sec}s | A(c=0.01) jtc_rms={exp_a['dense']['0.01']['jtc_vs_tay_rms']:.3f} sign={100*exp_a['dense']['0.01']['jtc_vs_tay_sign']['all']:.1f}% | B(c=1) inv={exp_b['doses']['1.0']['inversion']} iso_ratio={exp_b['nulls_c1']['tc']['iso_ratio']:.3f} | C1 sp_wnorm={exp_c1['native_sparse_by_wnorm_rms']:.3f} vs tc={exp_c1['tc_readout_rms']:.3f}")
    return dict(model=m, layer=L, readout=rd, conv=conv, ridge_alpha=ridge_alpha, n_test=n_rec, sec=sec, exp_a=exp_a, exp_b=exp_b, exp_c1=exp_c1)


def main():
    BW2.lowprio()
    out = json.load(open(OUT_PATH, encoding="utf-8")) if OUT_PATH.exists() else dict(created=time.strftime("%F %T"), cells={})
    # Group by model to avoid reloading
    by_model = {}
    for m, L, rd in CELLS:
        key = f"{m}__L{L}__{rd}"
        if key not in out["cells"]:
            by_model.setdefault(m, []).append((L, rd, key))

    for m, items in by_model.items():
        log(f"Loading model {m} for {len(items)} cell(s)...")
        S = Stream(m)
        P = Patcher(S)
        for L, rd, key in items:
            out["cells"][key] = run_cell(S, P, m, L, rd)
            save_json(OUT_PATH, out)
        del S, P
        gc.collect()
    log("ALL 5 CELLS COMPLETE.")


if __name__ == "__main__":
    main()
