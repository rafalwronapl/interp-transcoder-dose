"""B-JAC-DECDIR (PREREG.md). Edycja wzdluz kierunkow cech transkodera zamiast roznicy dawcy, ta sama komorka co lead_jac_001.
python run.py            -> bieg (wymaga FROZEN.json z commit); zapis po kazdej jednostce, wznawialny, linia 'decdir unit k/32 '
python run.py --selftest -> test bez modelu (syntetyczny TC + liniowy 'model'), sprawdza kierunki, jtc, analize
Importuje zamrozone run_jac.py (lead_jac_001) i ext_B run.py tylko do wczytania kohorty/TC/predykcji."""
import sys, json, time, argparse
from pathlib import Path
import numpy as np, torch
H = Path(__file__).parent; LJ = H.parent / 'lead_jacobian_edges_20261120'
DOSES = (0.01, 0.02); ARMS = ('enc', 'dec'); MAIN = 'enc'; K_TOP = 4; K_RND = 4; SLOTS = [f'top{j}' for j in range(K_TOP)] + [f'rnd{j}' for j in range(K_RND)]  # RECENZJA_PRE pkt 1: enc glowne
SEED = 20261126; UNITS = len(DOSES) * len(ARMS) * len(SLOTS)

def choose_features(pre, th, seed=SEED):
    """per rekord: K_TOP aktywnych o najwiekszej aktywacji + K_RND losowych aktywnych spoza top (ziarno stale). -1 = brak."""
    act = pre * (pre > th); n = pre.shape[0]; F = -np.ones((n, K_TOP + K_RND), dtype=np.int64); rng = np.random.default_rng(seed)
    for i in range(n):
        a = act[i]; idx = np.where(a > 0)[0]
        top = idx[np.argsort(-a[idx], kind='stable')][:K_TOP]; F[i, :len(top)] = top
        rest = np.setdiff1d(idx, top)
        if len(rest): r = rng.choice(rest, size=min(K_RND, len(rest)), replace=False); F[i, K_TOP:K_TOP + len(r)] = r
    return F

def directions(T, F, slot, arm, dnorm):
    """macierz (n, d): jednostkowy kierunek cechy F[:,slot] (dekoder: wiersz W_dec; enkoder: kolumna W_enc) * ||d_i||; brak cechy -> 0"""
    f = F[:, slot]; ok = f >= 0; fs = np.where(ok, f, 0)
    U = (T['Wd'][fs] if arm == 'dec' else T['We'][:, fs].T).double().numpy()
    U = U / np.linalg.norm(U, axis=1, keepdims=True); U[~ok] = 0; return U * dnorm[:, None], ok

def jac_tc(T, z, x):  # identyczne z run_jac.jac_tc (zamrozone); powtorzone, by selftest nie importowal modelu
    pre = z @ T['We'] + T['be']; m = (pre > T['th']).float(); return ((x @ T['We']) * m) @ T['Wd']

def rel_rms(p, t): p = np.asarray(p, float); t = np.asarray(t, float); return float(np.sqrt(np.mean((p - t) ** 2)) / np.sqrt(np.mean(t ** 2)))

def analyze(res, blocks, dense_sign=None, B=4999):
    """res[dose][arm][slot] = dict(taylor=[n], jtc=[n], ok=[n]). Zwraca bramki i doradcze."""
    from_ext = None
    try:
        sys.path.insert(0, str(H.parent / 'ext_B_20261119')); from extlib import block_ci as from_ext
    except Exception: pass
    def block_ci(fn, bl, B=B, seed=0):
        if from_ext: return from_ext(fn, bl, B=B, seed=seed)
        rng = np.random.default_rng(seed); ub = sorted(set(bl)); bi = {b: np.where(np.asarray(bl) == b)[0] for b in ub}; v = []
        for _ in range(B):
            r = fn(np.concatenate([bi[ub[j]] for j in rng.choice(len(ub), len(ub))]))
            if r is not None and np.isfinite(r): v.append(r)
        return dict(lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)), n=len(v))
    def arr(c, arm, slots, k): return np.stack([np.asarray(res[str(c)][arm][s][k], float) for s in slots])  # (S, n)
    def sign_agree(c, arm, slots, i=slice(None)):
        t, j, ok = arr(c, arm, slots, 'taylor')[:, i], arr(c, arm, slots, 'jtc')[:, i], arr(c, arm, slots, 'ok')[:, i] > 0
        return float(np.mean((np.sign(t) == np.sign(j))[ok]))
    def sign_rec(c, arm, slots, i=slice(None)):  # pkt 4: srednia per rekord, potem po rekordach
        t, j, ok = arr(c, arm, slots, 'taylor')[:, i], arr(c, arm, slots, 'jtc')[:, i], arr(c, arm, slots, 'ok')[:, i] > 0
        a = ((np.sign(t) == np.sign(j)) & ok).sum(0) / np.maximum(ok.sum(0), 1); return a, ok.any(0)
    def rr(c, arm, slots, i=slice(None)):
        t, j, ok = arr(c, arm, slots, 'taylor')[:, i], arr(c, arm, slots, 'jtc')[:, i], arr(c, arm, slots, 'ok')[:, i] > 0
        return rel_rms(j[ok], t[ok])
    TOP, RND = SLOTS[:K_TOP], SLOTS[K_TOP:]; c0 = DOSES[0]; A = {}
    for arm in ARMS:
        for nm, sl in (('top', TOP), ('rnd', RND)):
            A[f'sign_{arm}_{nm}'] = sign_agree(c0, arm, sl); A[f'relrms_{arm}_{nm}'] = rr(c0, arm, sl)
            A[f'n_{arm}_{nm}'] = int((arr(c0, arm, sl, 'ok') > 0).sum())
    A['HD1_arm'] = MAIN; A['HD1_ci'] = block_ci(lambda i: sign_agree(c0, MAIN, TOP, i), blocks)
    lo, hi = A['HD1_ci']['lo'], A['HD1_ci']['hi']
    A['WERDYKT'] = 'CECHY_DZIALAJA' if lo >= 0.90 else ('NIE_ZALEZY_OD_TYPU_EDYCJI' if hi <= 0.70 else 'NIEROZSTRZYGNIETE')
    A['HD1_relrms_ci'] = block_ci(lambda i: rr(c0, MAIN, TOP, i), blocks); A['dec_top_ci'] = block_ci(lambda i: sign_agree(c0, 'dec', TOP, i), blocks)
    if dense_sign is not None:  # dense_sign: per rekord 0/1 zgodnosc znaku gestej edycji (lead_jac_001 @0,01), te same rekordy
        ds = np.asarray(dense_sign, float)
        for arm in ARMS:
            def f(i=slice(None), a=arm):
                v, m = sign_rec(c0, a, TOP, i); return float(v[m].mean() - ds[i][m].mean())
            A[f'HD2_{arm}_diff_vs_dense'] = f(); A[f'HD2_{arm}_ci'] = block_ci(lambda i, f=f: f(i), blocks)
    for arm in ARMS:
        A[f'HD3_{arm}_rnd_ci'] = block_ci(lambda i, a=arm: sign_agree(c0, a, RND, i), blocks)
    A['enc_top_ci'] = block_ci(lambda i: sign_agree(c0, 'enc', TOP, i), blocks)
    lin = {}
    for arm in ARMS:
        for k in ('taylor', 'jtc'):
            y1 = arr(DOSES[0], arm, SLOTS, k); y2 = arr(DOSES[1], arm, SLOTS, k); ok = arr(c0, arm, SLOTS, 'ok') > 0
            lin[f'{arm}_{k}'] = rel_rms(y2[ok], 2 * y1[ok])
    A['linearity_002'] = lin; A['linear_ok'] = bool(max(lin.values()) < 0.05)
    for arm in ARMS:
        t = arr(c0, arm, TOP, 'taylor'); ok = arr(c0, arm, TOP, 'ok') > 0; med = np.median(np.abs(t[ok]))
        j = arr(c0, arm, TOP, 'jtc'); big = ok & (np.abs(t) >= med)
        A[f'sign_{arm}_top_large_target'] = float(np.mean((np.sign(t) == np.sign(j))[big])); A[f'zeros_taylor_{arm}_top'] = int(((t == 0) & ok).sum())
    return A

def main():
    assert (H / 'FROZEN.json').exists() and json.load(open(H / 'FROZEN.json', encoding='utf-8')).get('commit'), 'brak FROZEN.json z commit'
    sys.path.insert(0, str(LJ)); import run_jac as J
    from run_jac import RB, Stream, Patcher, save_json, lowprio, MODEL
    path = H / 'result.json'; out = json.load(open(path, encoding='utf-8')) if path.exists() else dict(model=MODEL, started=time.strftime('%F %T'))
    lowprio(); S = Stream(MODEL); P = Patcher(S); site = RB.Site(S, RB.CFG[MODEL]['L'], RB.CFG[MODEL]['tc']); site.conv = 'with_gain'
    R = RB.records(RB.name_blocks()[1]); C = RB.collect(P, site, R); T = site.T; z = C['z']
    blocks = [r['block'] for r in R]; out['_blocks'] = blocks
    with torch.no_grad(): pre = (z @ T['We'] + T['be']).numpy()
    F = choose_features(pre, T['th'].numpy()); out['_features'] = F.tolist(); out['_n_active'] = (pre > T['th'].numpy()).sum(1).tolist()
    dnorm = np.linalg.norm(C['d'].double().numpy(), axis=1); res = out.setdefault('res', {}); log = H / 'log.txt'; log.touch()
    k = sum(1 for c in res for a in res[c] for s in res[c][a]); t0 = time.time(); k0 = k
    for c in DOSES:
        for arm in ARMS:
            for si, slot in enumerate(SLOTS):
                if slot in res.get(str(c), {}).get(arm, {}): continue
                J.ram_wait(log); U, ok = directions(T, F, si, arm, dnorm); x = torch.tensor(c * U, dtype=torch.float32)
                tay = site.taylor(z, x).numpy()
                with torch.no_grad(): jt = jac_tc(T, z, x).numpy()
                yt, yj = RB.ys(P, site, C, [tay, jt])
                res.setdefault(str(c), {}).setdefault(arm, {})[slot] = dict(taylor=np.asarray(yt).tolist(), jtc=np.asarray(yj).tolist(), ok=ok.astype(int).tolist(),
                                                                             vec_relrms=rel_rms(jt[ok], tay[ok]))
                save_json(path, out); k += 1; el = time.time() - t0; eta = el / (k - k0) * (UNITS - k)
                line = f"{time.strftime('%F %T')} decdir unit {k}/{UNITS} ({100*k/UNITS:.0f}%) dose={c} arm={arm} slot={slot} ETA {eta/60:.0f} min"
                print(line, flush=True); open(log, 'a', encoding='utf-8').write(line + '\n')
    r1 = json.load(open(LJ / 'result_001.json', encoding='utf-8'))['TEST']; y = r1['0.01']['y']
    assert r1['_blocks'] == blocks, 'inna kohorta niz lead_jac_001'
    dense = (np.sign(np.array(y['jtc'])) == np.sign(np.array(y['taylor']))).astype(float)
    out['analysis'] = analyze(res, blocks, dense_sign=dense); save_json(path, out)
    A = out['analysis']; ci = lambda d: f"[{100*d['lo']:.1f}; {100*d['hi']:.1f}]"
    L = [f"# B-JAC-DECDIR — WYNIK automatyczny ({time.strftime('%F %T')}) — werdykt {A['WERDYKT']} (HD1 na ramieniu {A['HD1_arm']})", '',
         f"HD1 znak J_TC vs JVP, enc top-{K_TOP}, dawka {DOSES[0]}: {100*A['sign_enc_top']:.1f}% CI {ci(A['HD1_ci'])} (n={A['n_enc_top']})",
         f"dec top: {100*A['sign_dec_top']:.1f}% CI {ci(A['dec_top_ci'])} (n={A['n_dec_top']}); rnd: enc {100*A['sign_enc_rnd']:.1f}% CI {ci(A['HD3_enc_rnd_ci'])}, dec {100*A['sign_dec_rnd']:.1f}% CI {ci(A['HD3_dec_rnd_ci'])}",
         f"HD2 vs gesta (per rekord): enc {100*A['HD2_enc_diff_vs_dense']:+.1f} pp CI {ci(A['HD2_enc_ci'])}; dec {100*A['HD2_dec_diff_vs_dense']:+.1f} pp CI {ci(A['HD2_dec_ci'])}",
         f"rel_rms enc top {A['relrms_enc_top']:.3f} CI [{A['HD1_relrms_ci']['lo']:.3f}; {A['HD1_relrms_ci']['hi']:.3f}]; dec top {A['relrms_dec_top']:.3f}",
         f"|taylor|>=mediana: enc {100*A['sign_enc_top_large_target']:.1f}%, dec {100*A['sign_dec_top_large_target']:.1f}%; zera enc {A['zeros_taylor_enc_top']} dec {A['zeros_taylor_dec_top']}",
         f"liniowosc {A['linearity_002']} ok={A['linear_ok']}", 'Interpretacja i recenzja post: WYNIK.md.']
    (H / 'out').mkdir(exist_ok=True); (H / 'out' / 'RESULT.md').write_text('\n'.join(L) + '\n', encoding='utf-8'); print('\n'.join(L))

def selftest():
    """tiny: syntetyczny TC (d=8, F=32); 'model' liniowy => taylor = W x, odczyt = sum; sprawdza: wybor cech, kierunki, jtc==recznie, analiza."""
    g = torch.Generator().manual_seed(0); d, Fn, n = 8, 32, 16
    T = dict(We=torch.randn(d, Fn, generator=g), be=torch.zeros(Fn), th=torch.full((Fn,), 0.5), Wd=torch.randn(Fn, d, generator=g), bd=torch.zeros(d))
    z = torch.randn(n, d, generator=g); pre = (z @ T['We'] + T['be']).numpy(); F = choose_features(pre, T['th'].numpy())
    act = pre * (pre > 0.5)
    for i in range(n):
        top = [f for f in F[i, :K_TOP] if f >= 0]
        assert all(act[i, f] > 0 for f in F[i] if f >= 0), 'cecha nieaktywna'
        assert len(set(F[i][F[i] >= 0])) == (F[i] >= 0).sum(), 'duplikat'
        if top: assert act[i, top[0]] == act[i].max(), 'top0 != max'
    dn = np.ones(n) * 2.0; U, ok = directions(T, F, 0, 'dec', dn)
    assert np.allclose(np.linalg.norm(U[ok], axis=1), 2.0), 'norma'
    U2, _ = directions(T, F, 0, 'enc', dn); f0 = F[ok.nonzero()[0][0], 0]
    assert np.allclose(U2[ok][0] / 2.0, (T['We'][:, f0] / T['We'][:, f0].norm()).double().numpy()), 'enc kierunek'
    x = torch.tensor(U, dtype=torch.float32); jt = jac_tc(T, z, x)
    m = (z @ T['We'] + T['be'] > T['th']).float(); ref = torch.stack([((x[i] @ T['We']) * m[i]) @ T['Wd'] for i in range(n)]); assert torch.allclose(jt, ref)
    # analiza: perfekcyjny predyktor -> 100%; odwrocony -> 0%; werdykty
    rng = np.random.default_rng(1); blocks = [i // 2 for i in range(n)]
    def mk(flip):
        res = {}
        for c in DOSES:
            for arm in ARMS:
                for s in SLOTS:
                    t = rng.standard_normal(n) * c
                    res.setdefault(str(c), {}).setdefault(arm, {})[s] = dict(taylor=t.tolist(), jtc=((-t) if flip else t).tolist(), ok=[1] * n)
        return res
    A = analyze(mk(False), blocks, dense_sign=np.zeros(n), B=200); assert A['WERDYKT'] == 'CECHY_DZIALAJA' and abs(A['HD2_enc_diff_vs_dense'] - 1) < 1e-9, A
    A = analyze(mk(True), blocks, B=200); assert A['WERDYKT'] == 'NIE_ZALEZY_OD_TYPU_EDYCJI' and A['sign_enc_top'] == 0.0, A
    print('SELFTEST OK')

if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--selftest', action='store_true'); x = a.parse_args()
    selftest() if x.selftest else main()
