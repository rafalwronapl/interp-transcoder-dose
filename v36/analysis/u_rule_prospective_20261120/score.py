"""U-RULE score (PREREG.md): sprawdza sha predictions_<k>.json z FROZEN_PRED.json, DOPIERO potem czyta szkode odczytu z wyniku ext_B.
--cohort aff|g2 | --selftest. Zapis score_<k>.json."""
import json, hashlib, argparse
from math import comb
from pathlib import Path
import numpy as np
H = Path(__file__).parent; ROOT = H.parents[1]
SRC = dict(aff=ROOT / 'analysis/ext_B_affine_20261120/result.json', g2=ROOT / 'analysis/ext_B_20261119/result_gemma-2-2b.json')
def rel_rms(p, t): p = np.asarray(p, float); t = np.asarray(t, float); return float(np.sqrt(np.mean((p - t) ** 2)) / np.sqrt(np.mean(t ** 2)))
def spearman(a, b): ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])
def binom_ge(k, n, p): return sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))

def score(pred, T):
    M = pred['methods']; R = {}; hu = ht = 0
    hr = np.zeros(len(next(iter(pred['per_dose'].values()))['pred_best_rand']), int)
    for c, q in pred['per_dose'].items():
        yn = T[c]['y']['native']; rr = {m: rel_rms(T[c]['y'][m], yn) for m in M}; best = min(rr, key=rr.get)
        u = q['pred_rank_U'][0] == best; t = q['pred_rank_tot'][0] == best; hu += u; ht += t
        hr += np.array([b == best for b in q['pred_best_rand']])
        R[c] = dict(rel_rms=rr, actual_best=best, pred_U=q['pred_rank_U'][0], pred_tot=q['pred_rank_tot'][0], hit_U=bool(u), hit_tot=bool(t),
                    spearman_U=spearman([q['E'][m]['E_U'] for m in M], [rr[m] for m in M]),
                    spearman_tot=spearman([q['E'][m]['E_tot'] for m in M], [rr[m] for m in M]),
                    vec_mse_ext=T[c].get('vec_mse'), vec_mse_pred={m: q['E'][m]['E_tot'] for m in M})
    n = len(R); p0 = 1 / len(M); p95 = float(np.percentile(hr, 95))
    v = 'WSPARTE (małe n)' if hu >= 5 else ('CZĘŚCIOWO' if hu == 4 else 'NIE WSPARTE')
    return dict(per_dose=R, hits_U=int(hu), hits_tot=int(ht), n=n, p_chance=p0, P_ge_hits_U_chance=binom_ge(int(hu), n, p0),
                rand_hits_mean=float(hr.mean()), rand_hits_p95=p95, rand_p_rank=float((1 + (hr >= hu).sum()) / (len(hr) + 1)),
                advantage=bool(hu > ht and hu > p95), verdict=v)

def main(k):
    fz = json.load(open(H / 'FROZEN_PRED.json', encoding='utf-8')); f = H / f'predictions_{k}.json'
    if hashlib.sha256(f.read_bytes()).hexdigest() != fz['sha256'][f.name]: raise SystemExit('sha prognoz niezgodne z FROZEN_PRED.json')
    pred = json.load(open(f, encoding='utf-8')); T = json.load(open(SRC[k], encoding='utf-8'))['TEST']
    r = score(pred, T); r['cohort'] = k; r['source'] = str(SRC[k].relative_to(ROOT))
    json.dump(r, open(H / f'score_{k}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps({x: r[x] for x in r if x != 'per_dose'}, ensure_ascii=False, indent=1))

def selftest():
    rng = np.random.default_rng(0); M = ['a', 'b', 'c', 'zero']; pd = {}; T = {}
    for c in ['0.05', '0.1', '0.25', '0.5', '1.0', '2.0']:
        y = rng.standard_normal(64); noise = {'a': 0.1, 'b': 0.5, 'c': 1.0}
        Y = {m: (y + s * rng.standard_normal(64)).tolist() for m, s in noise.items()}; Y['zero'] = [0.0] * 64; Y['native'] = y.tolist(); T[c] = dict(y=Y)
        E = {m: dict(E_U=v, E_tot=w, E_rand=[0] * 10) for m, v, w in zip(M, [1, 2, 3, 9], [3, 2, 1, 9])}
        pd[c] = dict(E=E, pred_rank_U=['a', 'b', 'c', 'zero'], pred_rank_tot=['c', 'b', 'a', 'zero'], pred_best_rand=['b'] * 10)
    r = score(dict(methods=M, per_dose=pd), T)
    ok = r['hits_U'] == 6 and r['hits_tot'] == 0 and r['verdict'].startswith('WSPARTE') and abs(binom_ge(5, 6, .25) - 0.004638671875) < 1e-12
    print(json.dumps(dict(ok=ok, hits_U=r['hits_U'], hits_tot=r['hits_tot']))); assert ok

if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--cohort', choices=['aff', 'g2']); a.add_argument('--selftest', action='store_true'); x = a.parse_args()
    selftest() if x.selftest else main(x.cohort)
