"""U-RULE predict (PREREG.md): energie bledu w U (z natywnych delt FIT) i prognozy rang metod. NIE liczy szkody odczytu (brak wywolan ys).
--cohort aff (gemma-3-270m, wariant afiniczny)  |  --cohort g2 (gemma-2-2b L22, B0). Zapis: predictions_<cohort>.json, log.txt."""
import sys, json, time, argparse
from pathlib import Path
import numpy as np, torch
H = Path(__file__).parent; ROOT = H.parents[1]; B = ROOT / 'analysis/ext_B_20261119'; AF = ROOT / 'analysis/ext_B_affine_20261120'
sys.path.insert(0, str(B)); sys.path.insert(0, str(AF))
import run as RB  # noqa: E402
from extlib import Stream, Patcher, save_json, lowprio, ridge_fit, ridge_pred  # noqa: E402
torch.set_num_threads(2); SEED = 20261121; KR = 200; K = 8

def log(*a):
    with open(H / 'log.txt', 'a', encoding='utf-8') as f: f.write(time.strftime('%F %T ') + ' '.join(map(str, a)) + '\n')
def haar(rng, d, k): return np.linalg.qr(rng.standard_normal((d, k)))[0]
def ranks(E): return sorted(E, key=E.get)
def energies(Pm, nat, U, rand):
    out = {}
    for m, p in Pm.items():
        e = p - nat
        out[m] = dict(E_U=float(((e @ U) ** 2).sum(1).mean()), E_tot=float((e ** 2).sum(1).mean()),
                      E_rand=[float(((e @ Q) ** 2).sum(1).mean()) for Q in rand])
    return out

def main(cohort):
    lowprio(); t0 = time.time(); log('start', cohort)
    if cohort == 'aff':
        import run_affine as RA
        S, P, site, A, G = RA.setup(); meta = dict(model='gemma-3-270m', L=15, gate=G, conv=site.conv)
        Fz = np.load(B / 'fit_gemma-3-270m.npz'); methods = ['taylor', 'tc', 'tc_aff', 'tc_aff_small', 'ridge', 'zero']
        getp = lambda C, c: RA.preds(site, A, C, c)
    else:
        S = Stream('gemma-2-2b'); P = Patcher(S); site = RB.Site(S, RB.CFG['gemma-2-2b']['L'], RB.CFG['gemma-2-2b']['tc']); Fz = None
        methods = ['taylor', 'tc', 'ridge', 'zero']; getp = lambda C, c: RB.predictions(site, C, c)
        meta = dict(model='gemma-2-2b', L=RB.CFG['gemma-2-2b']['L'])
    RF = RB.records(RB.name_blocks()[0]); CF = RB.collect(P, site, RF); log('FIT collect', len(RF), round(time.time() - t0))
    if cohort == 'g2': meta['conv'] = site.choose_conv(CF['z'])
    N = np.concatenate([RB.predictions(site, CF, c)['native'] for c in RB.DOSES]); _, s, Vt = np.linalg.svd(N, full_matrices=False)
    U = Vt[:K].T; meta['U_energy_frac_fit'] = float((s[:K] ** 2).sum() / (s ** 2).sum())
    ridge = {}
    if cohort == 'g2':   # replika fit_stage z ext_B run.py (lambda 0.01, per szablon, x/rms)
        tplF = np.array([r['tpl'] for r in RF])
        for c in RB.DOSES:
            pr = RB.predictions(site, CF, c); rms = float(np.sqrt((pr['x'] ** 2).mean()))
            for t in RB.FRAMES_B:
                i = tplF == t; ridge[f'{t}|{c}'] = (ridge_fit(pr['x'][i] / rms, pr['native'][i], 0.01), rms)
    RT = RB.records(RB.name_blocks()[1]); C = RB.collect(P, site, RT); tpl = np.array([r['tpl'] for r in RT])
    log('TEST collect', len(RT), round(time.time() - t0))
    rng = np.random.default_rng(SEED); rand = [haar(rng, U.shape[0], K) for _ in range(KR)]
    out = dict(meta=meta, methods=methods, doses=list(RB.DOSES), per_dose={})
    for c in RB.DOSES:
        pr = getp(C, c); rid = np.zeros_like(pr['native'])
        for t in RB.FRAMES_B:
            i = tpl == t; k = f'{t}|{c}'
            if cohort == 'aff': rid[i] = ridge_pred((Fz[f'ridge_{k}_W'], Fz[f'ridge_{k}_mx'], Fz[f'ridge_{k}_my']), pr['x'][i] / float(Fz[f'rms_{k}']))
            else: m, rms = ridge[k]; rid[i] = ridge_pred(m, pr['x'][i] / rms)
        Pm = {m: (rid if m == 'ridge' else np.zeros_like(rid) if m == 'zero' else pr[m]) for m in methods}
        E = energies(Pm, pr['native'], U, rand)
        out['per_dose'][str(c)] = dict(E=E, pred_rank_U=ranks({m: E[m]['E_U'] for m in methods}),
                                       pred_rank_tot=ranks({m: E[m]['E_tot'] for m in methods}),
                                       pred_best_rand=[min(methods, key=lambda m: E[m]['E_rand'][j]) for j in range(KR)])
        log('dawka', c, 'pred_U', out['per_dose'][str(c)]['pred_rank_U'])
    out['elapsed_s'] = time.time() - t0; save_json(H / f'predictions_{cohort}.json', out); log('DONE', cohort, round(out['elapsed_s']))

if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--cohort', choices=['aff', 'g2'], required=True); main(a.parse_args().cohort)
