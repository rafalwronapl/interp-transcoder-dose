"""Fair State-Sparsity Top-L0 Native MLP Comparator (N=5 cells, c=1.0).
Sparsifies h(z) and h(z+d) INDEPENDENTLY to top-L0 active native neurons (matching TC mean L0),
then computes down_proj(h_sparse(z+d) - h_sparse(z)) (+ post_ffn_ln for Gemma),
comparing apples-to-apples against public transcoders (state sparsity vs state sparsity).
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
BW, XB, Stream, Patcher, save_json = BW2.BW, BW2.XB, BW2.Stream, BW2.Patcher, BW2.save_json

PREV = json.load(open(H / "results_sec4_multi.json", encoding="utf-8"))
OUT_PATH = H / "results_state_sparsity.json"

CELLS = [
    ("gemma-3-270m", 15, "pronoun"),
    ("Qwen3-0.6B-Instruct", 22, "capital"),
    ("Llama-3.2-1B", 14, "ioi"),
    ("Llama-3.2-1B", 11, "sva"),
    ("gemma-2-2b", 22, "sva"),
]


def rel_rms(p, t):
    p, t = np.asarray(p, float), np.asarray(t, float)
    return float(np.sqrt(np.mean((p - t) ** 2)) / np.sqrt(np.mean(t ** 2)))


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


def topk_state(h, w_norm, k, mode="wnorm"):
    score = h.abs() * w_norm[None, :] if mode == "wnorm" else h.abs()
    idx = torch.topk(score, k, dim=1).indices
    out = torch.zeros_like(h)
    out.scatter_(1, idx, h.gather(1, idx))
    return out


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
        single = lambda t: S.tid(t)[1] == 1
        for L, rd, key in items:
            t0 = time.time()
            site = make_site_exact(S, m, L)
            site.conv = PREV["cells"][key]["conv"]
            k_l0 = PREV["cells"][key]["exp_c1"]["matched_l0"]
            Rt = BW.task_records(rd, "TEST", single)
            BW.set_readout(Rt)
            Ct = XB.collect(P, site, Rt)
            z, d = Ct["z"], Ct["d"]
            blocks = [r["block"] for r in Rt]

            with torch.no_grad():
                nat_v = (site.f(z + d) - site.f(z)).numpy()
                tc_v = (site.tc(z + d) - site.tc(z)).numpy()
                x0 = site.norm(z) if isinstance(site, BW2.Site3R) else z
                x1 = site.norm(z + d) if isinstance(site, BW2.Site3R) else (z + d)
                mlp = site.mlp
                h0 = mlp.act_fn(mlp.gate_proj(x0)) * mlp.up_proj(x0)
                h1 = mlp.act_fn(mlp.gate_proj(x1)) * mlp.up_proj(x1)
                w_norm = torch.linalg.norm(mlp.down_proj.weight, dim=0)

                # Fair state-sparsity: independently sparsify h0 and h1 to top-k_l0 (and also 2*k_l0)
                vecs = [nat_v, tc_v]
                names = ["nat", "tc"]
                for mult, tag in [(1, "L0"), (2, "2L0")]:
                    k = max(1, min(int(k_l0 * mult), h0.shape[1]))
                    for mode in ("wnorm", "abs"):
                        h0_s = topk_state(h0, w_norm, k, mode)
                        h1_s = topk_state(h1, w_norm, k, mode)
                        y0 = mlp.down_proj(h0_s)
                        y1 = mlp.down_proj(h1_s)
                        if hasattr(site, "post") and site.post is not None:
                            dy = site.post(y1) - site.post(y0)
                        else:
                            dy = y1 - y0
                        vecs.append(dy.numpy())
                        names.append(f"state_{tag}_{mode}")

            ys = [np.asarray(y, float) for y in XB.ys(P, site, Ct, vecs)]
            ymap = dict(zip(names, ys))
            yn = ymap["nat"]
            res = dict(matched_l0=k_l0, tc_rms=rel_rms(ymap["tc"], yn))
            for nm in names[2:]:
                res[nm + "_rms"] = rel_rms(ymap[nm], yn)
                res[nm + "_ci"] = block_ci(lambda i, a=ymap[nm]: rel_rms(a[i], yn[i]), blocks)
            res["delta_L0_wnorm_rms"] = PREV["cells"][key]["exp_c1"]["native_sparse_by_wnorm_rms"]
            res["sec"] = round(time.time() - t0, 1)
            out["cells"][key] = res
            save_json(OUT_PATH, out)
            print(f"[{m} L{L} {rd}] L0={k_l0} | TC={res['tc_rms']:.3f} | state_L0_wnorm={res['state_L0_wnorm_rms']:.3f} | state_L0_abs={res['state_L0_abs_rms']:.3f} | state_2L0_wnorm={res['state_2L0_wnorm_rms']:.3f} | (oracle delta_L0={res['delta_L0_wnorm_rms']:.3f}) [{res['sec']}s]", flush=True)
            BW2.close_site(site)
        del S, P
        gc.collect()
    print("STATE SPARSITY COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
