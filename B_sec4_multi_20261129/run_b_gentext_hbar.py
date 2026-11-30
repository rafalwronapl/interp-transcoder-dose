"""Article B Step-2 Controls (N=5 diagnostic cells, CPU-safe, resumable):
1. General-text mean-centered state-sparsity Top-L0(h - h_bar_gen) & Top-2L0(h - h_bar_gen),
   where h_bar_gen is computed on 64 diverse task-independent English sentences (analogous to
   a pretrained transcoder's task-blind b_dec), with paired 95% block-bootstrap CIs vs. TC.
2. Per-record MLP-output vector cosine similarity & relative perpendicular error for J_T(z)d
   vs. J_f(z)d at c=0.01 (both dense edits and top-4 active encoder directions).
3. Exact native nonlinearity (Taylor vs. finite) separately for top-4 active encoder directions.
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
OUT_PATH = H / "results_b_gentext_and_vecangle.json"

CELLS = [
    ("gemma-3-270m", 15, "pronoun"),
    ("Qwen3-0.6B-Instruct", 22, "capital"),
    ("Llama-3.2-1B", 14, "ioi"),
    ("Llama-3.2-1B", 11, "sva"),
    ("gemma-2-2b", 22, "sva"),
]

# 64 diverse task-independent general English passages (zero overlap with Capital/Pronoun/SVA/IOI templates)
GENERAL_TEXTS = [
    "Photosynthesis converts solar radiation into chemical energy stored within glucose molecules inside plant chloroplasts.",
    "During the nineteenth century, railway networks transformed industrial supply chains across northern Europe.",
    "Oceanic trenches form where dense tectonic plates subduct beneath lighter continental crust along convergent boundaries.",
    "A well-calibrated barometer detects subtle drops in atmospheric pressure several hours before an approaching storm front.",
    "In classical counterpoint, independent melodic lines weave together while respecting strict harmonic intervals.",
    "Fermentation relies on anaerobic yeast metabolism to break simple sugars into ethanol and carbon dioxide.",
    "Modern lithographic scanners project extreme ultraviolet light through reflective mirrors onto silicon wafers.",
    "Migratory seabirds navigate vast stretches of open water using geomagnetic cues and celestial bearings.",
    "Thermal expansion causes steel bridge decks to lengthen measurably during hot summer afternoons.",
    "Archaeological stratigraphy dates buried artifacts by analyzing the sequence of sedimentary soil layers.",
    "Superconducting magnets require liquid helium cooling to sustain high current densities without resistive losses.",
    "Boreal forests store substantial organic carbon within frozen peatlands and slow-decaying needle litter.",
    "In statistical thermodynamics, entropy quantifies the number of microscopic configurations compatible with a macroscopic state.",
    "Sourdough starters maintain a symbiotic culture of wild lactobacilli and acid-tolerant yeasts.",
    "Tidal turbines harvest kinetic energy from predictable coastal currents driven by lunar gravitational pull.",
    "Ancient Roman concrete incorporated volcanic ash that reacted with seawater to strengthen marine harbors over centuries.",
    "Acoustic resonance amplifies specific overtones inside a wooden violin body depending on plate thickness.",
    "Glacial moraines consist of unsorted gravel and boulders deposited along the margins of retreating ice sheets.",
    "Adaptive optics systems deform secondary telescope mirrors hundreds of times per second to cancel atmospheric turbulence.",
    "Enzyme catalysts lower activation energy barriers by stabilizing transition-state geometries inside active pockets.",
    "Urban heat islands develop where dark asphalt surfaces absorb daytime insolation and release warmth overnight.",
    "Cryptographic hash functions map arbitrary binary inputs to fixed-length digests with collision resistance.",
    "Coral polyps secrete calcium carbonate skeletons that gradually accumulate into complex reef ecosystems.",
    "Ceramic glazes vitrify inside high-temperature kilns, forming an impermeable glassy coat over porous clay.",
    "Monsoon winds reverse direction seasonally because landmasses heat and cool faster than adjacent oceans.",
    "In linear algebra, singular value decomposition factors any rectangular matrix into orthogonal bases and scaling weights.",
    "Honeybees communicate foraging distances through rhythmic waggle dances performed on vertical wax combs.",
    "Hydroelectric reservoirs buffer seasonal runoff variations while providing rapid frequency regulation to power grids.",
    "Deep-sea hydrothermal vents support chemosynthetic bacteria that oxidize dissolved hydrogen sulfide without sunlight.",
    "Paper conservationists monitor relative humidity carefully to slow acid hydrolysis in archival manuscripts.",
    "Ballistic pendulums measure projectile momentum by converting horizontal impulse into gravitational potential energy.",
    "Permafrost thaw releases trapped methane bubbles as microbial communities resume decomposing ancient plant matter.",
    "Double-entry bookkeeping records every financial transaction across offsetting debit and credit ledgers.",
    "Volcanic basalt cools rapidly at the surface, producing fine-grained crystalline textures and hexagonal columns.",
    "Fiber-optic cables transmit modulated laser pulses over transoceanic distances via total internal reflection.",
    "Alpine wildflowers complete their entire blooming cycle within a few short weeks following snowmelt.",
    "Electroplating deposits thin protective metallic films onto conductive substrates immersed in electrolyte baths.",
    "Seismographs separate fast compressional primary waves from slower transverse shear waves to triangulate epicenters.",
    "Traditional Japanese joinery interlocks cedar beams using carved mortises and wedges without iron fasteners.",
    "Antibiotic resistance spreads rapidly through bacterial populations via horizontal plasmid transfer.",
    "Wind tunnels visualize boundary-layer separation using fine smoke streams and pressure taps along airfoils.",
    "Dry-stone walls endure freeze-thaw cycles because open gaps allow rainwater to drain freely without cracking mortar.",
    "Radio interferometry links widely spaced dish antennas to achieve angular resolution matching a planet-sized aperture.",
    "In organic chemistry, chirality determines how mirror-image molecules interact with polarized light and biological receptors.",
    "Estuarine marshes filter agricultural runoff and buffer coastal towns against storm surge flooding.",
    "Precision horology relies on temperature-compensated balance springs to maintain steady oscillation periods.",
    "Satellite altimetry measures millimeter-scale sea surface height anomalies by timing radar pulse reflections.",
    "Mycorrhizal fungi extend threadlike hyphae through forest soils, trading mineral phosphorus for plant carbohydrates.",
    "Ultrasonic welding joins thermoplastic components by generating localized frictional heat at high-frequency interfaces.",
    "Cartographic projections inevitably distort either area, distance, or local angles when flattening a sphere.",
    "Ice core samples preserve tiny bubbles of prehistoric air that record atmospheric carbon dioxide fluctuations.",
    "Catalytic converters oxidize carbon monoxide and unburned hydrocarbons over platinum-group metal honeycombs.",
    "Bioluminescent plankton emit brief flashes of blue light when agitated by breaking waves at night.",
    "Finite element meshes approximate partial differential equations over irregular engineering geometries.",
    "Coffee roasting triggers Maillard browning reactions that synthesize hundreds of volatile aromatic compounds.",
    "Canyon erosion accelerates where uplifted sandstone strata meet fast-flowing rivers carrying abrasive sediment.",
    "Phase-change materials absorb latent heat during melting, stabilizing interior building temperatures passively.",
    "Stellar nucleosynthesis fuses lighter atomic nuclei into heavier elements inside dense stellar cores.",
    "Botanical herbariums press and catalog dried plant specimens to document regional biodiversity over decades.",
    "Hydraulic presses multiply applied force according to Pascal's principle across connected fluid cylinders.",
    "Acoustic telemetry tracks tagged river fish as they pass automated underwater listening stations.",
    "Linen fibers spun from flax stalks offer high tensile strength and rapid moisture evaporation.",
    "Error-correcting codes append redundant parity bits so noisy communication channels can reconstruct corrupted packets.",
    "Subterranean aquifers recharge slowly as rainwater percolates downward through permeable limestone beds.",
]


def rel_rms(p, t):
    p, t = np.asarray(p, float), np.asarray(t, float)
    return float(np.sqrt(np.mean((p - t) ** 2)) / max(float(np.sqrt(np.mean(t ** 2))), 1e-12))


def vec_angle_stats(P_mat, T_mat):
    """Per-record cosine similarity and perpendicular error ||P - proj_T(P)|| / ||T||."""
    P = np.asarray(P_mat, float)
    T = np.asarray(T_mat, float)
    p_n = np.linalg.norm(P, axis=1)
    t_n = np.linalg.norm(T, axis=1)
    dot = np.sum(P * T, axis=1)
    cos = dot / np.maximum(p_n * t_n, 1e-12)
    # Projection of P onto T: (dot / t_n^2) * T
    proj = (dot / np.maximum(t_n ** 2, 1e-12))[:, None] * T
    perp_rel = np.linalg.norm(P - proj, axis=1) / np.maximum(t_n, 1e-12)
    return dict(
        cos_median=float(np.median(cos)),
        cos_iqr=[float(np.percentile(cos, 25)), float(np.percentile(cos, 75))],
        cos_mean=float(np.mean(cos)),
        perp_rel_median=float(np.median(perp_rel)),
        perp_rel_iqr=[float(np.percentile(perp_rel, 25)), float(np.percentile(perp_rel, 75))],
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


def collect_general_hbar(S, P, site):
    """Compute h_bar_gen across 64 task-independent general English sentences (last-token MLP hidden)."""
    # Build dummy records compatible with XB.collect (uses r['rec'] and r['don'] or just S forward)
    # Simplest & exact: use dummy records where rec == don == general text, pos/neg any valid single token
    tok_a = S.tok.decode([100])
    tok_b = S.tok.decode([101])
    dummy_recs = [dict(text=txt, donor=txt, pos=tok_a, neg=tok_b, block=i) for i, txt in enumerate(GENERAL_TEXTS)]
    BW.set_readout(dummy_recs)
    Cg = XB.collect(P, site, dummy_recs)
    zg = Cg["z"]
    with torch.no_grad():
        xg = site.norm(zg) if isinstance(site, BW2.Site3R) else zg
        mlp = site.mlp
        hg = mlp.act_fn(mlp.gate_proj(xg)) * mlp.up_proj(xg)
    return hg.mean(dim=0, keepdim=True)


def run_cell(S, P, m, L, rd, key):
    t0 = time.time()
    site = make_site_exact(S, m, L)
    site.conv = PREV["cells"][key]["conv"]
    k_l0 = PREV["cells"][key]["exp_c1"]["matched_l0"]
    single = lambda t: S.tid(t)[1] == 1

    # 1. General-text h_bar_gen
    h_bar_gen = collect_general_hbar(S, P, site)

    Rt = BW.task_records(rd, "TEST", single)
    BW.set_readout(Rt)
    Ct = XB.collect(P, site, Rt)
    z, d = Ct["z"], Ct["d"]
    blocks_t = [r["block"] for r in Rt]
    n_rec = len(Rt)

    # 2. General-text mean-centered Top-L0(h - h_bar_gen) & Top-2L0(h - h_bar_gen)
    with torch.no_grad():
        nat_v = (site.f(z + d) - site.f(z)).numpy()
        tc_v = (site.tc(z + d) - site.tc(z)).numpy()
        mlp = site.mlp
        x0 = site.norm(z) if isinstance(site, BW2.Site3R) else z
        x1 = site.norm(z + d) if isinstance(site, BW2.Site3R) else (z + d)
        h0 = mlp.act_fn(mlp.gate_proj(x0)) * mlp.up_proj(x0)
        h1 = mlp.act_fn(mlp.gate_proj(x1)) * mlp.up_proj(x1)
        w_norm = torch.linalg.norm(mlp.down_proj.weight, dim=0)

        vecs = [nat_v, tc_v]
        names = ["nat", "tc"]
        for mult, tag in [(1, "L0"), (2, "2L0")]:
            k = max(1, min(int(k_l0 * mult), h0.shape[1]))
            h0_s = h_bar_gen + topk_vec(h0 - h_bar_gen, w_norm, k, "wnorm")
            h1_s = h_bar_gen + topk_vec(h1 - h_bar_gen, w_norm, k, "wnorm")
            y0 = mlp.down_proj(h0_s)
            y1 = mlp.down_proj(h1_s)
            dy = (site.post(y1) - site.post(y0)) if (hasattr(site, "post") and site.post is not None) else (y1 - y0)
            vecs.append(dy.numpy())
            names.append(f"gentext_{tag}_wnorm")

    ys = [np.asarray(y, float) for y in XB.ys(P, site, Ct, vecs)]
    ymap = dict(zip(names, ys))
    yn, ytc = ymap["nat"], ymap["tc"]
    tc_rms = rel_rms(ytc, yn)
    gen_res = dict(matched_l0=k_l0, tc_rms=tc_rms, baselines={})
    for nm in names[2:]:
        yb = ymap[nm]
        b_rms = rel_rms(yb, yn)
        gen_res["baselines"][nm] = dict(
            rms=b_rms,
            ci=block_ci(lambda i, a=yb: rel_rms(a[i], yn[i]), blocks_t),
            diff_vs_tc=b_rms - tc_rms,
            paired_diff_ci=block_ci(lambda i, a=yb: rel_rms(a[i], yn[i]) - rel_rms(ytc[i], yn[i]), blocks_t),
        )

    # 3. Per-record MLP-output vector angle (c=0.01 dense & top-4 encoder) + top-4 native nonlinearity
    c_sm = 0.01
    with torch.no_grad():
        tay_d = site.taylor(z, c_sm * d).numpy()
        jtc_d = jac_tc_exact(site, z, c_sm * d).numpy()
    vec_dense = vec_angle_stats(jtc_d, tay_d)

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

    tay_vecs, jtc_vecs = [], []
    tay_read, nat_read = [], []
    for slot in range(K_TOP):
        f_idx = F_top[:, slot]
        ok = f_idx >= 0
        fs = np.where(ok, f_idx, 0)
        U = We_np[:, fs].T.copy()
        U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
        U[~ok] = 0.0
        x_fd = torch.tensor(c_sm * U * d_norm[:, None], dtype=torch.float32)
        with torch.no_grad():
            nat_fd = (site.f(z + x_fd) - site.f(z)).numpy()
            tay_fd = site.taylor(z, x_fd).numpy()
            jtc_fd = jac_tc_exact(site, z, x_fd).numpy()
        tay_vecs.append(tay_fd[ok])
        jtc_vecs.append(jtc_fd[ok])
        yn_fd, yt_fd = XB.ys(P, site, Ct, [nat_fd, tay_fd])
        nat_read.append(np.asarray(yn_fd, float)[ok])
        tay_read.append(np.asarray(yt_fd, float)[ok])

    vec_top4 = vec_angle_stats(np.concatenate(jtc_vecs, axis=0), np.concatenate(tay_vecs, axis=0))
    nat_lin_top4 = rel_rms(np.concatenate(tay_read), np.concatenate(nat_read))

    sec = round(time.time() - t0, 1)
    BW2.close_site(site)
    return dict(
        sec=sec,
        gentext_sparsity=gen_res,
        vec_angle_dense=vec_dense,
        vec_angle_top4=vec_top4,
        nat_lin_top4=nat_lin_top4,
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
            g = res["gentext_sparsity"]["baselines"]
            vd = res["vec_angle_dense"]
            vt = res["vec_angle_top4"]
            print(
                f"[{key}] ({res['sec']}s) | "
                f"TC={res['gentext_sparsity']['tc_rms']:.3f} genL0={g['gentext_L0_wnorm']['rms']:.3f} "
                f"[{g['gentext_L0_wnorm']['paired_diff_ci']['lo']:+.3f},{g['gentext_L0_wnorm']['paired_diff_ci']['hi']:+.3f}] "
                f"gen2L0={g['gentext_2L0_wnorm']['rms']:.3f} | "
                f"vecCos dense={vd['cos_median']:.3f} top4={vt['cos_median']:.3f} | natLinTop4={res['nat_lin_top4']:.4f}",
                flush=True,
            )
        del S, P
        gc.collect()
    print("ALL B STEP-2 CONTROLS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
