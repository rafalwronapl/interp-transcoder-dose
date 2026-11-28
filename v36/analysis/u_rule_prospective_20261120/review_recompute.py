"""Niezalezne przeliczenie U-RULE K2 (recenzja Fable, 20.11.2026). NIE importuje score.py ani predict.py; bez modeli.
Wejscie: predictions_aff.json, ../ext_B_affine_20261120/result.json, ../fable_leads_20261120/tc_u/result.json (kontrola krzyzowa U),
score_aff.json (tylko do porownania na koncu). Wyjscie: review_recompute.json."""
import json, hashlib
from math import comb
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, binomtest

H = Path(__file__).parent; A = H.parent
pred = json.load(open(H / 'predictions_aff.json', encoding='utf-8'))
ext = json.load(open(A / 'ext_B_affine_20261120/result.json', encoding='utf-8'))
tcu = json.load(open(A / 'fable_leads_20261120/tc_u/result.json', encoding='utf-8'))
sc = json.load(open(H / 'score_aff.json', encoding='utf-8'))
fz = json.load(open(H / 'FROZEN.json', encoding='utf-8')); fzp = json.load(open(H / 'FROZEN_PRED.json', encoding='utf-8'))
M = pred['methods']; T = ext['TEST']; blocks = np.array(T['_blocks']); DOSES = [str(c) for c in pred['doses']]
out = {}

# 0. sha zamrozonych plikow
sha = lambda f: hashlib.sha256((H / f).read_bytes()).hexdigest()
out['sha_ok'] = {f: sha(f) == h for f, h in {**fz['sha256'], **fzp['sha256']}.items()}

# 1. trafienia top-1, Spearman, Haar -- wszystko z surowych energii (nie z pol pred_rank_*)
def relrms(y, yn): return float(np.sqrt(np.mean((y - yn) ** 2) / np.mean(yn ** 2)))
def argmin(d): return min(d, key=d.get)
KR = len(pred['per_dose'][DOSES[0]]['E'][M[0]]['E_rand']); hr = np.zeros(KR, int); per = {}; hu = ht = 0
stored_rank_ok = True; vec_maxrel = 0.0
for c in DOSES:
    q = pred['per_dose'][c]; E = q['E']; yn = np.array(T[c]['y']['native'])
    rr = {m: relrms(np.array(T[c]['y'][m]), yn) for m in M}
    mse = {m: float(np.mean((np.array(T[c]['y'][m]) - yn) ** 2)) for m in M}
    best = argmin(rr); assert best == argmin(mse)
    eu = {m: E[m]['E_U'] for m in M}; et = {m: E[m]['E_tot'] for m in M}
    pu, pt = argmin(eu), argmin(et)
    stored_rank_ok &= (sorted(M, key=eu.get) == q['pred_rank_U'] and sorted(M, key=et.get) == q['pred_rank_tot'])
    pr_ = [min(M, key=lambda m: E[m]['E_rand'][j]) for j in range(KR)]; stored_rank_ok &= (pr_ == q['pred_best_rand'])
    hr += np.array([p == best for p in pr_]); hu += pu == best; ht += pt == best
    for m in M: vec_maxrel = max(vec_maxrel, abs(et[m] - T[c]['vec_mse'][m]) / max(abs(T[c]['vec_mse'][m]), 1e-30))
    srt = sorted(rr, key=rr.get)
    per[c] = dict(rel_rms=rr, actual_best=best, runner_up=srt[1], gap_best_vs_second=rr[srt[1]] - rr[srt[0]],
                  pred_U=pu, pred_tot=pt, hit_U=bool(pu == best), hit_tot=bool(pt == best),
                  rank_of_actual_best_in_U=sorted(M, key=eu.get).index(best) + 1,
                  regret_U_rel_rms=rr[pu] - rr[best], regret_tot_rel_rms=rr[pt] - rr[best],
                  spearman_U=float(spearmanr([eu[m] for m in M], [rr[m] for m in M]).statistic),
                  spearman_tot=float(spearmanr([et[m] for m in M], [rr[m] for m in M]).statistic),
                  haar_hit_rate=float(np.mean([p == best for p in pr_])),
                  haar_mean_energy_ratio_to_tot_times_d_over_8={m: float(np.mean(E[m]['E_rand']) / et[m]) for m in M})
n = len(DOSES); p0 = 1 / len(M)
bin_ge = lambda k, n_, p: sum(comb(n_, j) * p ** j * (1 - p) ** (n_ - j) for j in range(k, n_ + 1))
out['K2'] = dict(per_dose=per, hits_U=int(hu), hits_tot=int(ht), n=n, p_chance=p0, P_ge_hits_U=bin_ge(int(hu), n, p0),
                 P_scipy=float(binomtest(int(hu), n, p0, alternative='greater').pvalue),
                 P_ge5_of6_p_quarter=bin_ge(5, 6, 0.25), haar_hits_mean=float(hr.mean()), haar_hits_p95=float(np.percentile(hr, 95)),
                 haar_hits_hist={int(k): int(v) for k, v in zip(*np.unique(hr, return_counts=True))},
                 haar_p_rank=float((1 + (hr >= hu).sum()) / (KR + 1)), advantage=bool(hu > ht and hu > np.percentile(hr, 95)),
                 verdict='WSPARTE (male n)' if hu >= 5 else 'CZESCIOWO' if hu == 4 else 'NIE WSPARTE',
                 stored_rank_fields_consistent=bool(stored_rank_ok), vec_mse_max_rel_diff_vs_ext=vec_maxrel,
                 mean_regret_U=float(np.mean([per[c]['regret_U_rel_rms'] for c in DOSES])),
                 mean_regret_tot=float(np.mean([per[c]['regret_tot_rel_rms'] for c in DOSES])))

# 2. porownanie ze score_aff.json
d = {}
for k in ('hits_U', 'hits_tot', 'P_ge_hits_U_chance', 'rand_hits_mean', 'rand_hits_p95', 'rand_p_rank', 'advantage'):
    mine = dict(hits_U=int(hu), hits_tot=int(ht), P_ge_hits_U_chance=out['K2']['P_ge_hits_U'], rand_hits_mean=out['K2']['haar_hits_mean'],
                rand_hits_p95=out['K2']['haar_hits_p95'], rand_p_rank=out['K2']['haar_p_rank'], advantage=out['K2']['advantage'])[k]
    d[k] = dict(score=sc[k], recompute=mine, ok=bool(abs(float(sc[k]) - float(mine)) < 1e-9))
mx = 0.0; cat_ok = True
for c in DOSES:
    s = sc['per_dose'][c]; r = per[c]
    cat_ok &= all(s[k] == r[k] for k in ('actual_best', 'pred_U', 'pred_tot', 'hit_U', 'hit_tot'))
    mx = max(mx, abs(s['spearman_U'] - r['spearman_U']), abs(s['spearman_tot'] - r['spearman_tot']), *[abs(s['rel_rms'][m] - r['rel_rms'][m]) for m in M])
out['vs_score_aff'] = dict(scalars=d, per_dose_categorical_ok=bool(cat_ok), max_abs_diff_spearman_relrms=mx)

# 3. stabilnosc "prawdy" top-1: bootstrap blokowy (bloki = pary imion, 64) roznicy rel_rms najlepsza vs druga oraz vs prognoza U
def block_boot(c, a, b, B=4999, seed=1):
    yn = np.array(T[c]['y']['native']); ya = np.array(T[c]['y'][a]); yb = np.array(T[c]['y'][b]); ub = sorted(set(blocks)); idx = {u: np.where(blocks == u)[0] for u in ub}
    rng = np.random.default_rng(seed); v = []
    for _ in range(B):
        i = np.concatenate([idx[u] for u in rng.choice(ub, len(ub))]); v.append(relrms(ya[i], yn[i]) - relrms(yb[i], yn[i]))
    v = np.array(v); return dict(a=a, b=b, point=relrms(ya, yn) - relrms(yb, yn), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)), frac_a_better=float((v < 0).mean()))
out['truth_stability'] = {c: block_boot(c, per[c]['actual_best'], per[c]['runner_up']) for c in DOSES}
# bootstrap blokowy liczby trafien (prognozy stale, "prawda" z resamplowanych blokow)
rng = np.random.default_rng(2); ub = sorted(set(blocks)); idx = {u: np.where(blocks == u)[0] for u in ub}; HU = []; HT = []
Y = {c: {m: np.array(T[c]['y'][m]) for m in M + ['native']} for c in DOSES}
for _ in range(4999):
    i = np.concatenate([idx[u] for u in rng.choice(ub, len(ub))]); a = b = 0
    for c in DOSES:
        best = min(M, key=lambda m: np.mean((Y[c][m][i] - Y[c]['native'][i]) ** 2)); a += per[c]['pred_U'] == best; b += per[c]['pred_tot'] == best
    HU.append(a); HT.append(b)
HU = np.array(HU); HT = np.array(HT)
out['hits_block_bootstrap'] = dict(U_hist={int(k): int(v) for k, v in zip(*np.unique(HU, return_counts=True))},
                                   tot_hist={int(k): int(v) for k, v in zip(*np.unique(HT, return_counts=True))},
                                   P_U_ge5=float((HU >= 5).mean()), P_U_gt_tot=float((HU > HT).mean()), P_U_lt_tot=float((HU < HT).mean()))

# 4. podzbior tropu (tc/taylor/ridge) + kontrola krzyzowa z tc_u/result.json (niezalezna implementacja U: mean eU, vec_mse, mse)
M3 = ['tc', 'taylor', 'ridge']; h3u = h3t = 0; emax = vmax = hmax = 0.0; ord_u = ord_t = 0
for c in DOSES:
    E = pred['per_dose'][c]['E']; rr = {m: per[c]['rel_rms'][m] for m in M3}; best = argmin(rr)
    h3u += argmin({m: E[m]['E_U'] for m in M3}) == best; h3t += argmin({m: E[m]['E_tot'] for m in M3}) == best
    ord_u += sorted(M3, key=lambda m: E[m]['E_U']) == sorted(M3, key=rr.get); ord_t += sorted(M3, key=lambda m: E[m]['E_tot']) == sorted(M3, key=rr.get)
    yn = np.array(T[c]['y']['native'])
    for m in M3:
        q = tcu['TEST'][c][m]
        emax = max(emax, abs(np.mean(q['eU']) - E[m]['E_U']) / E[m]['E_U']); vmax = max(vmax, abs(q['vec_mse'] - E[m]['E_tot']) / E[m]['E_tot'])
        ms = float(np.mean((np.array(T[c]['y'][m]) - yn) ** 2)); hmax = max(hmax, abs(q['mse'] - ms) / max(ms, 1e-30))
out['trop_subset_3methods'] = dict(top1_hits_U=int(h3u), top1_hits_tot=int(h3t), full_order_match_U=int(ord_u), full_order_match_tot=int(ord_t))
out['crosscheck_tc_u'] = dict(max_rel_diff_E_U_vs_mean_eU=emax, max_rel_diff_E_tot_vs_vec_mse=vmax, max_rel_diff_readout_mse=hmax,
                              U_energy_frac_fit_pred=pred['meta']['U_energy_frac_fit'], U_energy_frac_fit_tc_u=tcu['U_energy_frac_fit'],
                              U_frac_equal=bool(pred['meta']['U_energy_frac_fit'] == tcu['U_energy_frac_fit']))

# 5. heurystyki bez zadnej energii (czy "losowo z 6" to sensowna baza?)
heur = {'taylor gdy c<=0.25, inaczej tc': lambda c: 'taylor' if float(c) <= 0.25 else 'tc',
        'taylor gdy c<=0.25, inaczej tc_aff': lambda c: 'taylor' if float(c) <= 0.25 else 'tc_aff',
        'zawsze taylor': lambda c: 'taylor'}
out['prior_heuristics_hits'] = {k: int(sum(f(c) == per[c]['actual_best'] for c in DOSES)) for k, f in heur.items()}

json.dump(out, open(H / 'review_recompute.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
k2 = out['K2']
print(json.dumps(dict(sha_ok=out['sha_ok'], hits_U=k2['hits_U'], hits_tot=k2['hits_tot'], P=k2['P_ge_hits_U'], P_scipy=k2['P_scipy'], haar_mean=k2['haar_hits_mean'],
                      haar_p95=k2['haar_hits_p95'], haar_hist=k2['haar_hits_hist'], haar_p_rank=k2['haar_p_rank'], advantage=k2['advantage'], stored_ok=k2['stored_rank_fields_consistent'],
                      vec_maxrel=k2['vec_mse_max_rel_diff_vs_ext'], regret=(k2['mean_regret_U'], k2['mean_regret_tot']), vs_score=out['vs_score_aff'],
                      truth=out['truth_stability'], boot=out['hits_block_bootstrap'], trop=out['trop_subset_3methods'], cross=out['crosscheck_tc_u'], heur=out['prior_heuristics_hits'],
                      per={c: {k: per[c][k] for k in ('actual_best', 'pred_U', 'pred_tot', 'rank_of_actual_best_in_U', 'spearman_U', 'spearman_tot', 'haar_hit_rate', 'regret_U_rel_rms', 'regret_tot_rel_rms')} for c in DOSES}),
                 ensure_ascii=False, indent=1))
