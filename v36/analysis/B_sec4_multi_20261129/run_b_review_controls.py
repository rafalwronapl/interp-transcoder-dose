"""Article B Reviewer Controls (N=5 diagnostic cells, CPU-safe, resumable):
1. Section 4 (c=0.01): Scale vs. direction decomposition of frozen-mask TC Jacobian
   (Pearson r, cosine, shrinkage slope m_T/m_N, optimal-alpha rescaled RMS + 95% block CIs)
   for both dense edits and top-4 active encoder directions.
2. Section 5.2 (c=1.0): Paired 95% block-bootstrap CIs for State Top-L0 / Top-2L0 vs. TC,
   plus centered fair state-sparsity Top-L0(h - h_bar) and Top-2L0(h - h_bar) where h_bar
   is computed strictly on FIT records.
3. Ridge CV-lambda vs. fixed lambda=0.01 at c=0.05 and c=1.0 via 4-fold lexical-block CV
   on FIT (fast dual N x N solve, N=128).
"""
import json, time, gc, importlib.util
from pathlib import Path
import numpy as np
import torch

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
BW2_PATH = ROOT / "analysis/B_wide2_20261125/bwide2.py"
sp = importlib.util.spec_from_file_location("bw2", BW2_PATH)
BW2 = importlib.util.module_from_spec(sp)
sp.loader.exec_module(BW2)
BW, XB, T3, Stream, Patcher, save_json = (
    BW2.BW, BW2.XB, BW2.T3, BW2.Stream, BW2.Patcher, BW2.save_json
)

PREV = json.load(open(H / "results_sec4_multi.json", encoding="utf-8"))
OUT_PATH = H / "results_b_review_controls.json"

CELLS = [
    ("gemma-3-270m", 15, "pronoun"),
    ("Qwen3-0.6B-Instruct", 22, "capital"),
    ("Llama-3.2-1B", 14, "ioi"),
    ("Llama-3.2-1B", 11, "sva"),
    ("gemma-2-2b", 22, "sva"),
]


def rel_rms(p, t):
    p, t = np.asarray(p, float), np.asarray(t, float)
    denom = float(np.sqrt(np.mean(t ** 2)))
    return float(np.sqrt(np.mean((p - t) ** 2)) / max(denom, 1e-12))


def scale_dir_metrics(p, t):
    p, t = np.asarray(p, float), np.asarray(t, float)
    raw = rel_rms(p, t)
    p_norm = float(np.linalg.norm(p))
    t_norm = float(np.linalg.norm(t))
    dot = float(np.dot(p, t))
    cos = dot / max(p_norm * t_norm, 1e-12)
    pc, tc = p - p.mean(), t - t.mean()
    r = float(np.dot(pc, tc) / max(np.linalg.norm(pc) * np.linalg.norm(tc), 1e-12))
    # shrinkage_slope: p ~ beta * t; opt_alpha: alpha * p ~ t
    beta = dot / max(t_norm ** 2, 1e-12)
    alpha = dot / max(p_norm ** 2, 1e-12)
    opt_rms = rel_rms(alpha * p, t)
    return dict(
        raw_rms=raw,
        pearson_r=r,
        cosine=cos,
        shrinkage_slope=beta,
        opt_alpha=alpha,
        opt_alpha_rms=opt_rms,
    )


def block_ci(fn, blocks, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    ub = sorted(set(blocks))
    bl = np.asarray(blocks)
    bi = [np.where(bl == b)[0] for b in ub]
    vals = []
    for _ in range(B):
        idx = np.concatenate([bi[j] for j in rng.choice(len(ub), len(ub))])
        v = fn(idx)
        if np.isfinite(v):
            vals.append(v)
    return dict(lo=float(np.percentile(vals, 2.5)), hi=float(np.percentile(vals, 97.5)))


def make_site_exact(S, m, L):
    if m == "gemma-3-270m" and L == 15:
        return XB.Site(S, L, XB.CFG["gemma-3-270m"]["tc"])
    return BW2.make_site(S, m, L, tc=True)


def tc_pre_and_mask(site, z):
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
    return x_in, pre, m, act


def jac_tc_exact(site, z, dx):
    T = site.T
    is_gemma = not isinstance(site, T3.Site3)
    with torch.no_grad():
        _, _, m, _ = tc_pre_and_mask(site, z)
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


def topk_vec(v, w_norm, k, mode="wnorm"):
    score = v.abs() * w_norm[None, :] if mode == "wnorm" else v.abs()
    idx = torch.topk(score, k, dim=1).indices
    out = torch.zeros_like(v)
    out.scatter_(1, idx, v.gather(1, idx))
    return out


def dual_ridge_predict(X_tr, Y_tr, X_te, lam):
    """Exact centered, FIT-RMS-scaled ridge via fast dual N x N solve (N << d)."""
    mx = X_tr.mean(axis=0, keepdims=True)
    my = Y_tr.mean(axis=0, keepdims=True)
    Xc = X_tr - mx
    Yc = Y_tr - my
    scale = float(np.sqrt(np.mean(Xc ** 2))) + 1e-12
    Xs = Xc / scale
    Xt = (X_te - mx) / scale
    n = Xs.shape[0]
    K = Xs @ Xs.T + lam * np.eye(n)
    alpha = np.linalg.solve(K, Yc)
    return (Xt @ Xs.T) @ alpha + my


def fit_ridge_cv(X_fit, Y_fit, blocks_fit, X_test, lambdas=None):
    if lambdas is None:
        lambdas = [float(x) for x in np.logspace(-2, 5, 15)]
    ub = sorted(set(blocks_fit))
    bl = np.asarray(blocks_fit)
    folds = [ub[f::4] for f in range(4)]
    best_lam, best_mse = lambdas[0], float("inf")
    for lam in lambdas:
        mses = []
        for fb in folds:
            va = np.isin(bl, fb)
            tr = ~va
            if tr.sum() < 4 or va.sum() < 1:
                continue
            pred = dual_ridge_predict(X_fit[tr], Y_fit[tr], X_fit[va], lam)
            mses.append(float(np.mean((pred - Y_fit[va]) ** 2)))
        m = float(np.mean(mses))
        if m < best_mse:
            best_mse, best_lam = m, lam
    pred_fixed = dual_ridge_predict(X_fit, Y_fit, X_test, 0.01)
    pred_cv = dual_ridge_predict(X_fit, Y_fit, X_test, best_lam)
    return pred_fixed, pred_cv, best_lam


def run_cell(S, P, m, L, rd, key):
    t0 = time.time()
    site = make_site_exact(S, m, L)
    site.conv = PREV["cells"][key]["conv"]
    k_l0 = PREV["cells"][key]["exp_c1"]["matched_l0"]
    single = lambda t: S.tid(t)[1] == 1

    Rf = BW.task_records(rd, "FIT", single)
    Rt = BW.task_records(rd, "TEST", single)
    BW.set_readout(Rf)
    Cf = XB.collect(P, site, Rf)
    zf, df = Cf["z"], Cf["d"]
    blocks_f = [r["block"] for r in Rf]

    BW.set_readout(Rt)
    Ct = XB.collect(P, site, Rt)
    z, d = Ct["z"], Ct["d"]
    blocks_t = [r["block"] for r in Rt]
    n_rec = len(Rt)

    # ------------------------------------------------------------
    # CONTROL 1: Section 4 Scale vs. Direction at c=0.01
    # ------------------------------------------------------------
    c_sm = 0.01
    x_sm = c_sm * d
    with torch.no_grad():
        tay_v = site.taylor(z, x_sm).numpy()
        jtc_v = jac_tc_exact(site, z, x_sm).numpy()
    yt_d, yj_d = [np.asarray(a, float) for a in XB.ys(P, site, Ct, [tay_v, jtc_v])]
    c1_dense = scale_dir_metrics(yj_d, yt_d)
    c1_dense["opt_alpha_rms_ci"] = block_ci(lambda i: scale_dir_metrics(yj_d[i], yt_d[i])["opt_alpha_rms"], blocks_t)
    c1_dense["pearson_r_ci"] = block_ci(lambda i: scale_dir_metrics(yj_d[i], yt_d[i])["pearson_r"], blocks_t)

    # Top-4 active encoder directions at c=0.01
    _, _, _, act = tc_pre_and_mask(site, z)
    act_np = act.numpy()
    K_TOP = 4
    F_top = -np.ones((n_rec, K_TOP), dtype=np.int64)
    for i in range(n_rec):
        idx = np.where(act_np[i] > 0)[0]
        top = idx[np.argsort(-act_np[i, idx], kind="stable")][:K_TOP]
        F_top[i, :len(top)] = top
    We_np = site.T["We"].double().numpy()
    d_norm = np.linalg.norm(d.double().numpy(), axis=1)
    tay_all, jtc_all, ok_all = [], [], []
    for slot in range(K_TOP):
        f_idx = F_top[:, slot]
        ok = f_idx >= 0
        fs = np.where(ok, f_idx, 0)
        U = We_np[:, fs].T.copy()
        U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
        U[~ok] = 0.0
        x_fd = torch.tensor(c_sm * U * d_norm[:, None], dtype=torch.float32)
        tv = site.taylor(z, x_fd).numpy()
        jv = jac_tc_exact(site, z, x_fd).numpy()
        yt, yj = XB.ys(P, site, Ct, [tv, jv])
        tay_all.append(np.asarray(yt, float))
        jtc_all.append(np.asarray(yj, float))
        ok_all.append(ok)
    T_mat = np.stack(tay_all)
    J_mat = np.stack(jtc_all)
    OK_mat = np.stack(ok_all)
    c1_fdir = scale_dir_metrics(J_mat[OK_mat], T_mat[OK_mat])
    c1_fdir["opt_alpha_rms_ci"] = block_ci(
        lambda i: scale_dir_metrics(J_mat[:, i][OK_mat[:, i]], T_mat[:, i][OK_mat[:, i]])["opt_alpha_rms"], blocks_t
    )
    c1_fdir["pearson_r_ci"] = block_ci(
        lambda i: scale_dir_metrics(J_mat[:, i][OK_mat[:, i]], T_mat[:, i][OK_mat[:, i]])["pearson_r"], blocks_t
    )

    # ------------------------------------------------------------
    # CONTROL 2: Paired CIs + Centered State-Sparsity (h - h_bar)
    # ------------------------------------------------------------
    with torch.no_grad():
        nat_v = (site.f(z + d) - site.f(z)).numpy()
        tc_v = (site.tc(z + d) - site.tc(z)).numpy()
        mlp = site.mlp
        xf0 = site.norm(zf) if isinstance(site, BW2.Site3R) else zf
        xf1 = site.norm(zf + df) if isinstance(site, BW2.Site3R) else (zf + df)
        hf0 = mlp.act_fn(mlp.gate_proj(xf0)) * mlp.up_proj(xf0)
        hf1 = mlp.act_fn(mlp.gate_proj(xf1)) * mlp.up_proj(xf1)
        h_bar = 0.5 * (hf0.mean(dim=0, keepdim=True) + hf1.mean(dim=0, keepdim=True))

        x0 = site.norm(z) if isinstance(site, BW2.Site3R) else z
        x1 = site.norm(z + d) if isinstance(site, BW2.Site3R) else (z + d)
        h0 = mlp.act_fn(mlp.gate_proj(x0)) * mlp.up_proj(x0)
        h1 = mlp.act_fn(mlp.gate_proj(x1)) * mlp.up_proj(x1)
        w_norm = torch.linalg.norm(mlp.down_proj.weight, dim=0)

        vecs = [nat_v, tc_v]
        names = ["nat", "tc"]
        for mult, tag in [(1, "L0"), (2, "2L0")]:
            k = max(1, min(int(k_l0 * mult), h0.shape[1]))
            for centered in (False, True):
                pref = "centered" if centered else "state"
                for mode in ("wnorm", "abs"):
                    if centered:
                        h0_s = h_bar + topk_vec(h0 - h_bar, w_norm, k, mode)
                        h1_s = h_bar + topk_vec(h1 - h_bar, w_norm, k, mode)
                    else:
                        h0_s = topk_vec(h0, w_norm, k, mode)
                        h1_s = topk_vec(h1, w_norm, k, mode)
                    y0 = mlp.down_proj(h0_s)
                    y1 = mlp.down_proj(h1_s)
                    dy = (site.post(y1) - site.post(y0)) if (hasattr(site, "post") and site.post is not None) else (y1 - y0)
                    vecs.append(dy.numpy())
                    names.append(f"{pref}_{tag}_{mode}")

    ys = [np.asarray(y, float) for y in XB.ys(P, site, Ct, vecs)]
    ymap = dict(zip(names, ys))
    yn, ytc = ymap["nat"], ymap["tc"]
    tc_rms = rel_rms(ytc, yn)
    c2 = dict(matched_l0=k_l0, tc_rms=tc_rms, baselines={})
    for nm in names[2:]:
        yb = ymap[nm]
        b_rms = rel_rms(yb, yn)
        c2["baselines"][nm] = dict(
            rms=b_rms,
            ci=block_ci(lambda i, a=yb: rel_rms(a[i], yn[i]), blocks_t),
            diff_vs_tc=b_rms - tc_rms,
            paired_diff_ci=block_ci(lambda i, a=yb: rel_rms(a[i], yn[i]) - rel_rms(ytc[i], yn[i]), blocks_t),
        )

    # ------------------------------------------------------------
    # CONTROL 3: Ridge CV-lambda vs. fixed lambda=0.01 (c=0.05, c=1.0)
    # ------------------------------------------------------------
    c3 = {}
    for dose in (0.05, 1.0):
        with torch.no_grad():
            yf_nat = (site.f(zf + dose * df) - site.f(zf)).double().numpy()
            yt_nat_v = (site.f(z + dose * d) - site.f(z)).numpy()
        Xf = (dose * df).double().numpy()
        Xt = (dose * d).double().numpy()
        pred_fix, pred_cv, best_lam = fit_ridge_cv(Xf, yf_nat, blocks_f, Xt)
        yr_nat, yr_fix, yr_cv = [
            np.asarray(a, float) for a in XB.ys(P, site, Ct, [yt_nat_v, pred_fix.astype(np.float32), pred_cv.astype(np.float32)])
        ]
        fix_rms = rel_rms(yr_fix, yr_nat)
        cv_rms = rel_rms(yr_cv, yr_nat)
        c3[str(dose)] = dict(
            fixed_001_rms=fix_rms,
            cv_rms=cv_rms,
            cv_lambda=best_lam,
            diff_cv_minus_fixed=cv_rms - fix_rms,
            paired_diff_ci=block_ci(lambda i: rel_rms(yr_cv[i], yr_nat[i]) - rel_rms(yr_fix[i], yr_nat[i]), blocks_t),
        )

    sec = round(time.time() - t0, 1)
    BW2.close_site(site)
    return dict(
        sec=sec,
        ctrl1_scale_dir=dict(dense=c1_dense, top4_enc=c1_fdir),
        ctrl2_sparsity_paired=c2,
        ctrl3_ridge_cv=c3,
    )


def main():
    BW2.lowprio()
    out = json.load(open(OUT_PATH, encoding="utf-8")) if OUT_PATH.exists() else dict(created=time.strftime("%F %T"), cells={})
    by_model = {}
    for m, L, rd in CELLS:
        key = f"{m}__L{L}__{rd}"
        if key not in out["cells"]:
            by_model.setdefault(m, []).append((L, rd, key))

    for m, items in by_model.items():
        print(f"Loading {m}...", flush=True)
        S = Stream(m)
        P = Patcher(S)
        for L, rd, key in items:
            res = run_cell(S, P, m, L, rd, key)
            out["cells"][key] = res
            save_json(OUT_PATH, out)
            d1 = res["ctrl1_scale_dir"]["dense"]
            f1 = res["ctrl1_scale_dir"]["top4_enc"]
            c2b = res["ctrl2_sparsity_paired"]["baselines"]
            r05 = res["ctrl3_ridge_cv"]["0.05"]
            r10 = res["ctrl3_ridge_cv"]["1.0"]
            print(
                f"[{key}] ({res['sec']}s) | "
                f"dense r={d1['pearson_r']:.3f} optRMS={d1['opt_alpha_rms']:.3f} (raw {d1['raw_rms']:.3f}) | "
                f"top4 r={f1['pearson_r']:.3f} optRMS={f1['opt_alpha_rms']:.3f} (raw {f1['raw_rms']:.3f}) | "
                f"TC={res['ctrl2_sparsity_paired']['tc_rms']:.3f} centL0={c2b['centered_L0_wnorm']['rms']:.3f} "
                f"cent2L0={c2b['centered_2L0_wnorm']['rms']:.3f} | "
                f"Ridge0.05 fix={r05['fixed_001_rms']:.3f}->cv={r05['cv_rms']:.3f}(lam={r05['cv_lambda']:g}) "
                f"Ridge1.0 fix={r10['fixed_001_rms']:.3f}->cv={r10['cv_rms']:.3f}(lam={r10['cv_lambda']:g})",
                flush=True,
            )
        del S, P
        gc.collect()
    print("ALL ARTICLE B REVIEWER CONTROLS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
