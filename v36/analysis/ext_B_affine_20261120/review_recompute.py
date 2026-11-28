"""Niezalezne przeliczenie EXT-B-AFF (recenzja). Nie importuje run_affine.py, extlib ani recompute_gates_20261120.py."""
import json, hashlib
from pathlib import Path
import numpy as np
H = Path(__file__).parent
R = json.load(open(H / 'result.json', encoding='utf-8'))
T = R['TEST']; blocks = np.array(T['_blocks']); doses = [k for k in T if not k.startswith('_')]
ub = sorted(set(blocks.tolist())); idx = [np.where(blocks == b)[0] for b in ub]
out = dict(n_rec=len(blocks), n_blocks=len(ub), block_sizes=sorted(set(len(i) for i in idx)), doses=doses, gate=R.get('gate'))
def y(c, k): return np.asarray(T[c]['y'][k], float)
def relrms(c, k, i=None):
    p, t = y(c, k), y(c, 'native')
    if i is not None: p, t = p[i], t[i]
    return float(np.sqrt(np.mean((p - t) ** 2)) / np.sqrt(np.mean(t ** 2)))
names = ['taylor', 'tc', 'tc_aff', 'tc_aff_small', 'ridge', 'zero']
out['rel_rms'] = {c: {k: relrms(c, k) for k in names} for c in doses}
out['vec_mse'] = {c: T[c].get('vec_mse') for c in doses}
out['lens'] = {c: {k: len(T[c]['y'][k]) for k in T[c]['y']} for c in doses}
out['zero_all_equal'] = {c: float(np.ptp(y(c, 'zero'))) for c in doses}
def ci(c, a, b, seed, B=4999):
    rng = np.random.default_rng(seed); v = np.empty(B)
    for j in range(B):
        i = np.concatenate([idx[q] for q in rng.integers(0, len(ub), len(ub))])
        v[j] = relrms(c, a, i) - relrms(c, b, i)
    return dict(point=relrms(c, a) - relrms(c, b), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)), frac_ge0=float((v >= 0).mean()))
tests = {'HA1 tc_aff-zero@0.05': ('0.05', 'tc_aff', 'zero'), 'HA2 taylor-tc_aff@0.05': ('0.05', 'taylor', 'tc_aff'),
         'HB1b tc_aff-taylor@1.0': ('1.0', 'tc_aff', 'taylor'), 'HB2a tc_aff-zero@1.0': ('1.0', 'tc_aff', 'zero'),
         'HB2b tc_aff-ridge@1.0': ('1.0', 'tc_aff', 'ridge'), 'opis tc_aff-tc@0.05': ('0.05', 'tc_aff', 'tc'),
         'opis tc_aff-tc@1.0': ('1.0', 'tc_aff', 'tc'), 'opis small-zero@0.05': ('0.05', 'tc_aff_small', 'zero'),
         'opis tc-zero@0.05': ('0.05', 'tc', 'zero'), 'opis tc_aff-zero@0.25': ('0.25', 'tc_aff', 'zero'),
         'opis tc_aff-tc@2.0': ('2.0', 'tc_aff', 'tc')}
out['ci'] = {s: {n: ci(*a, seed=s) for n, a in tests.items() if a[0] in doses} for s in (12345, 2026)}
c = out['ci'][12345]
out['verdict'] = dict(HA1=c['HA1 tc_aff-zero@0.05']['hi'] < 0, HA2=c['HA2 taylor-tc_aff@0.05']['hi'] < 0)
out['verdict']['HB1_aff'] = bool(out['verdict']['HA2'] and c['HB1b tc_aff-taylor@1.0']['hi'] < 0)
out['verdict']['HB2_aff'] = bool(c['HB2a tc_aff-zero@1.0']['hi'] < 0 and c['HB2b tc_aff-ridge@1.0']['hi'] < 0)
# per-szablon/kierunek nie sa w result.json; stabilnosc: polowki blokow
h = len(ub) // 2
out['HA1_halves'] = [relrms('0.05', 'tc_aff', np.concatenate(idx[:h])) - 1, relrms('0.05', 'tc_aff', np.concatenate(idx[h:])) - 1]
# ile blokow ma tc_aff gorszy od zera przy 0.05
out['blocks_aff_worse_than_zero_005'] = int(sum(relrms('0.05', 'tc_aff', i) > 1 for i in idx))
out['stored_analysis'] = R.get('analysis')
out['sha256'] = {f: hashlib.sha256((H / f).read_bytes()).hexdigest() for f in ('PREREG.md', 'run_affine.py', '../ext_B_20261119/run.py')}
out['frozen'] = json.load(open(H / 'FROZEN.json', encoding='utf-8'))['sha256']
# replikacja B0
p = H.parent / 'ext_B_20261119' / 'result_gemma-3-270m.json'
if p.exists():
    B0 = json.load(open(p, encoding='utf-8')); out['B0_keys'] = list(B0.keys())[:20]
    try:
        TB = B0['TEST']; out['B0_test_keys'] = list(TB.keys())[:12]
        rep = {}
        for cc in doses:
            if cc in TB and 'y' in TB[cc]:
                yb = TB[cc]['y']; rep[cc] = {k: float(np.max(np.abs(np.asarray(yb[k], float) - y(cc, k)))) for k in ('native', 'taylor', 'tc', 'ridge') if k in yb and len(yb[k]) == len(blocks)}
        out['B0_maxabs_diff_y'] = rep; out['B0_blocks_equal'] = TB.get('_blocks') == T['_blocks']
    except Exception as e: out['B0_err'] = repr(e)
json.dump(out, open(H / 'review_recompute.json', 'w', encoding='utf-8'), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
