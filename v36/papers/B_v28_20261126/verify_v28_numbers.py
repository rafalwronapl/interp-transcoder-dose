"""verify_v28_numbers.py -- check that v28 (a rewrite for readability) changes no number.

Part A (provenance): every numeric token in the v28 text (main.tex, appendix.tex and included tables) must
occur as a numeric token in the verified v27 sources (main_v27.tex, section and table files), which were checked
against result files by verify_v23..v27 scripts. The only allowed new tokens are listed in ALLOWED with a reason
(e.g. 3-digit rounding of the fixed-norm table, requested by the readability review).
Part B (results): headline numbers and all table entries of the multi-model sections are recomputed directly from
result JSON files and must occur in the v28 text. Writes verify_v28_numbers.json. No model runs."""
from pathlib import Path
import json, math, re, statistics
H = Path(__file__).resolve().parent; ROOT = H.parents[1]; V27 = ROOT / 'papers/B_v22_20261125'

def strip(t):
    t = '\n'.join(l.split('%')[0] if not l.lstrip().startswith('%') else '' for l in t.replace('\\%', 'PCT').splitlines())
    t = re.sub(r'\\(label|ref|cite|input|includegraphics|url|nolinkurl|bibliography\w*|setlength|begin|end)\{[^}]*\}(\{[^}]*\})?', ' ', t)
    t = re.sub(r'\\documentclass.*?\\maketitle', ' ', t, flags=re.S)
    t = re.sub(r'p\{\.\d+\\textwidth\}|\{\d*\.?\d+pt\}|\{[lrc|]+\}|\\\[\d+pt\]', ' ', t)
    return t
NUM = re.compile(r'(?<![A-Za-z\\])[-+]?\d[\d,{}]*\.?\d*|(?<![\w.])\.\d+')
def toks(t):
    out = set()
    for m in NUM.findall(strip(t)):
        m = m.replace('{,}', ',').replace('{', '').replace('}', '').lstrip('+-').rstrip('.,')
        if m: out.add(m)
    return out

v28_files = ['main.tex', 'appendix.tex', 'matrix_fullgrid.tex', 'complete_grid.tex', 'second_artifact_tables.tex']
TXT = '\n'.join((H / f).read_text(encoding='utf-8') for f in v28_files)
v27_files = ['main_v27.tex', 'bwide_section_v27.tex', 'bwide2_natcmp_v27.tex', 'bwide_tables.tex', 'bwide_fullgrid_v24.tex',
             'complete_grid.tex', 'second_artifact_tables.tex']
REF = toks('\n'.join((V27 / f).read_text(encoding='utf-8') for f in v27_files))
# also accept leading-zero/without-zero variants (0.059 vs .059)
def norm(x):
    return x[1:] if x.startswith('0.') else x
REFN = {norm(x) for x in REF}
ALLOWED = {
    '.166': 'fixed-norm table rounded to 3 digits: .165807', '.198': 'rounded .198352', '.084': 'rounded .083652',
    '.014': 'rounded .013883', '1.1': 'table column separation (layout, not a result)',
}
# v28 R5: single-cell relative RMS converted from percent to fraction (same value, x/100, 4 decimals);
# accept a token whose exact x100 rescaling (2 decimals) is a verified v27 token.
from decimal import Decimal
def pct_of(t):
    try:
        return format((Decimal(t) * 100).quantize(Decimal('0.01')), 'f') if '.' in t and len(t.split('.')[1]) == 4 else None
    except Exception:
        return None
from verify_natcmp17 import recompute
nat_counts, nat_ratios, nat_times, _, _ = recompute(ROOT)
ig4_k, nat_n, ig4_lo, ig4_hi = nat_counts['ig4-tc@1.0']
ig8_k = nat_counts['ig8-tc@1.0'][0]
hvp_k, _, hvp_lo, hvp_hi = nat_counts['hvp2-tc@1.0']
factor_range = f"{min(nat_ratios.values()):.0f} to {max(nat_ratios.values()):.0f}"
ig_interval = f"{100*ig4_lo:.1f}--{100*ig4_hi:.0f}"
hvp_interval = f"{100*hvp_lo:.1f}--{100*hvp_hi:.1f}"
# The new result postdates v27. Permit only its recomputed numerical tokens.
extension_tokens = toks(" ".join([factor_range, ig_interval, hvp_interval] +
                                 [f"{v:.2f}" for v in nat_times.values()]))
new = sorted(t for t in toks(TXT) if norm(t) not in REFN and t not in ALLOWED and t not in extension_tokens and pct_of(t) not in REF)
partA = dict(n_tokens=len(toks(TXT)), not_in_v27=new)
for k, src in [('.166', '.165807'), ('.198', '.198352'), ('.084', '.083652'), ('.014', '.013883')]:
    assert f"{float(src):.3f}"[1:] == k

checks = []
def chk(name, s):
    checks.append(dict(name=name, string=s, found=s in TXT))
def wil(k, n, z=1.959963984540054):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return round(100 * (c - h) / d), round(100 * (c + h) / d)

# ---- first matrix (B-WIDE) ----
R = json.load(open(ROOT / 'analysis/B_wide_20261121/result_T123.json', encoding='utf-8'))
T = [c for c in R['cells'] if c['testable']]; assert len(R['cells']) == 28 and len(T) == 12
rr = lambda c, d, m: c['rel_rms'][d][m]
small = sum(rr(c, '0.05', 'taylor') < rr(c, '0.05', 'tc') for c in T); full = sum(rr(c, '1.0', 'tc') < rr(c, '1.0', 'taylor') for c in T)
tz = sum(rr(c, '1.0', 'tc') < 1 for c in T); rid = sum(rr(c, '1.0', 'ridge') < rr(c, '1.0', 'tc') for c in T)
assert (small, full, tz, rid) == (12, 11, 12, 4)
chk('matrix small', f"all 12 testable cells (Wilson interval {wil(12,12)[0]}--{wil(12,12)[1]}\\%)")
chk('matrix full', f"11 of 12 cells ({wil(11,12)[0]}--{wil(11,12)[1]}\\%)"); chk('ridge 4/12', 'in 4 of 12 cells')
tcs = sorted(rr(c, '1.0', 'tc') for c in T)
chk('tc min/median', f"(.{round(tcs[0]*1000):03d}; median {statistics.median(tcs):.3f}"[0:] .replace('0.', '.', 1) if False else f"median {statistics.median(tcs):.3f}".replace(' 0.', ' .'))
chk('tc range', f"range {tcs[0]:.3f}--{tcs[-1]:.3f}".replace('range 0.', 'range .').replace('--0.', '--.'))
chk('median taylor', f"median Taylor error of {statistics.median(rr(c,'0.05','taylor') for c in T):.3f}".replace('of 0.', 'of .'))
nice = {'gemma-3-270m': 'Gemma-3-270M', 'gemma-3-1b-pt': 'Gemma-3-1B', 'gemma-2-2b': 'Gemma-2-2B', 'Llama-3.2-1B': 'Llama-3.2-1B', 'Qwen3-0.6B-Instruct': 'Qwen3-0.6B'}
L = json.load(open(ROOT / 'analysis/B_lomo_20261125/lomo_result.json', encoding='utf-8'))['rows']
lom = {r['cell']: r for r in L}
for c in T:
    name = f"{nice[c['model']]} L{c['L']} {c['readout']}"; r = lom[f"{c['model']} L{c['L']} {c['readout']}"]; tm = c['test_mean_rel_rms']
    # main-text table: errors at c=.05 and c=1, FIT rule and best fixed; LOMO columns live in the appendix table (tab:lomo)
    vals = [rr(c, '0.05', 'taylor'), rr(c, '0.05', 'tc'), rr(c, '1.0', 'taylor'), rr(c, '1.0', 'tc'), rr(c, '1.0', 'ridge'),
            tm['rule'], r['e_best_fixed_posthoc']]
    lomo_vals = [r['e_best_fixed_posthoc'], r['e_transfer_rule'], r['e_transfer_fixed']]
    chk('lomo row ' + name, name + ' & ' + ' & '.join(f"{v:.3f}" for v in lomo_vals) + '\\\\')
    chk('matrix row ' + name, name + ' & ' + ('post hoc' if c['model'][0] in 'LQ' else 'prereg.') + f" & {c['median_abs_dy']:.2f} & " + ' & '.join(f"{v:.3f}" for v in vals) + '\\\\')
# dose rule
gain = sum(c['test_mean_rel_rms']['rule'] < min(c['test_mean_rel_rms'][k] for k in ('taylor', 'tc', 'ridge', 'zero')) - 1e-9 for c in T); assert gain == 11
lw = sum(r['e_transfer_rule'] < r['e_best_fixed_posthoc'] - 1e-9 for r in L); assert lw == 10
chk('lomo 10/12', 'in 10 of 12 held-out cells')

# ---- replication (B-WIDE2) ----
W2 = json.load(open(ROOT / 'analysis/B_wide2_20261125/result.json', encoding='utf-8'))
cells = [c for c in W2['cells'] if c['testable']]; assert len(W2['cells']) == 26 and len(cells) == 17
cnt = lambda cs, k: sum(bool(c[k]) for c in cs); nonl = [c for c in cells if not c['model'].startswith('Llama')]
assert (cnt(cells, 'small'), cnt(cells, 'full'), cnt(nonl, 'full'), cnt(cells, 'R'), cnt(nonl, 'R'), cnt(cells, 'UT'), cnt(cells, 'U'), cnt(cells, 'ridge_full'), cnt(cells, 'P')) == (17, 14, 10, 12, 9, 12, 16, 9, 7)
cl = W2['kryteria']['glowne']
chk('rep full', f"14 of 17 cells (82\\%, CI {wil(14,17)[0]}--{wil(14,17)[1]}\\%; bootstrap over the five models {round(cl['full']['ci95_klaster_modele'][0])}--{round(cl['full']['ci95_klaster_modele'][1])}\\%)")
chk('rep R', f"12 of 17 cells (71\\%, CI {wil(12,17)[0]}--{wil(12,17)[1]}\\%)")
chk('rep R cluster', f"{round(cl['R']['ci95_klaster_modele'][0])}--{round(cl['R']['ci95_klaster_modele'][1])}\\%")
chk('lower bounds', f"lower bounds {round(cl['R']['ci95'][0])}\\%, {round(cl['UT']['ci95'][0])}\\% and {round(cl['P']['ci95'][0])}\\%")
pd = [sum(c['rel_rms'][d]['tc'] < c['rel_rms'][d]['taylor'] for c in cells) for d in ('0.05', '0.1', '0.25', '0.5', '1.0', '2.0')]
chk('per dose', f"{pd[0]}, {pd[1]}, {pd[2]}, {pd[3]}, {pd[4]} and {pd[5]} of 17")
rv = json.load(open(ROOT / 'docs/audyty_2026-11-26/recenzja_bwide2_bnatcmp_out.json', encoding='utf-8'))['bwide2']['wszystkie']
assert rv['ridge_sig_better']['k'] == 6; chk('ridge sig', 'in 6/17 with an interval excluding zero')
pg = W2['prognozy']['procent_punkt_i_przedzial_80']; assert pg['R'][0] == 85 and pg['ridge_lt_TC_c1'][0] == 35
d = W2['domykajacy_llama']; assert d['R_k'] == 4 and round(d['ci95'][0]) == 51 and sum(r['tc_c005_new'] > r['tc_c005_old'] for r in d['rows']) == 3
pp = W2['kryteria']['tylko_primary']; chk('primary', f"in {pp['full']['k']}/12, dose reversal {pp['R']['k']}/12, transferred rule {pp['UT']['k']}/12")
for c in cells:
    name = f"{nice.get(c['model'], c['model'])} & L{c['L']} & {c['readout']}"
    v = [c['rel_rms']['0.05']['taylor'], c['rel_rms']['0.05']['tc'], c['rel_rms']['1.0']['taylor'], c['rel_rms']['1.0']['tc'], c['rel_rms']['1.0']['ridge']]
    f = lambda x: (f"{x:.3f}"[1:] if x < 1 else f"{x:.3f}")
    chk('rep row ' + name, name + ' & ' + ' & '.join(map(f, v)) + f" & {'yes' if c['R'] else 'no'} & {'yes' if c['UT'] else 'no'}")

# ---- native-access comparison ----
NC = json.load(open(ROOT / 'analysis/B_native_cmp_20261125/result.json', encoding='utf-8'))
g = [c['rel_rms']['1.0'] for c in NC['cells']]
assert sum(v['ig4'] < v['tc'] for v in g) == 6 and sum(v['ig8'] < v['tc'] for v in g) == 6 and sum(v['hvp2'] < v['tc'] for v in g) == 1
ig4 = [v['ig4'] for v in g]; tc = [v['tc'] for v in g]
chk('ig4 range', f"{min(ig4):.3f}"[1:] + '--' + f"{max(ig4):.3f}"[1:] + ' against ' + f"{min(tc):.2f}"[1:] + '--' + f"{max(tc):.2f}"[1:])
rat = [v['tc'] / v['ig4'] for v in g]; assert 24 < min(rat) < 26 and 440 < max(rat) < 455; chk('25-450', 'about 25 to 450 times')
cs = NC['koszt_zmierzony_s_mediana']
chk('cost', f"{cs['native']:.2f} s for the native change itself, {cs['taylor']:.2f} s for Taylor, {cs['hvp2']:.2f} s for HVP2, {cs['ig4']:.2f} s for IG4, {cs['tc']:.2f} s for the transcoder and {cs['ig8']:.2f} s for IG8")
tr = [statistics.median(c['sec'][dd]['ig4'] for dd in c['sec']) / statistics.median(c['sec'][dd]['tc'] for dd in c['sec']) for c in NC['cells']]
assert 0.15 < min(tr) < 0.25 and 5 < max(tr) < 7; chk('time ratio', 'from about one fifth to six')

# ---- Jacobian feature-direction arm and label-free selection ----
a = json.load(open(ROOT / 'analysis/lead_jac_decdir_20261126/result.json', encoding='utf-8'))['analysis']
chk('decdir sign', f"{100*a['sign_enc_top']:.1f}\\% (CI {100*a['HD1_ci']['lo']:.1f}--{100*a['HD1_ci']['hi']:.1f}\\%)")
chk('decdir rms', f"relative RMS {a['relrms_enc_top']:.2f}, CI {a['HD1_relrms_ci']['lo']:.2f}--{a['HD1_relrms_ci']['hi']:.2f}")
chk('decdir large', f"{100*a['sign_enc_top_large_target']:.1f}\\%")
chk('decdir lin', f"{a['linearity_002']['enc_taylor']:.3f} against the 0.05")
k = json.load(open(ROOT / 'analysis/u_rule_prospective_20261120/score_g2.json', encoding='utf-8'))
assert (k['hits_U'], k['hits_tot'], k['n']) == (4, 4, 6)
chk('urule', f"(mean {k['rand_hits_mean']:.2f}, 95th percentile {k['rand_hits_p95']:.0f})")

abstract = TXT.split(r'\begin{abstract}')[1].split(r'\end{abstract}')[0]
paragraph = TXT.split(r'\paragraph{All signal-qualified replication cells.}')[1].split('\n')[0]
def check_extension(name, claim, section):
    checks.append(dict(name=name, string=claim, found=claim in section))
assert ig4_k == ig8_k and nat_counts['ig4-tc@1.0'] == nat_counts['ig8-tc@1.0']
check_extension('native replication abstract', f'in {ig4_k}/{nat_n} replication cells, by factors of {factor_range}', abstract)
check_extension('IG4 and IG8 paired wins', f'IG4 and IG8 each beat the transcoder in {ig4_k}/{nat_n} cells', paragraph)
check_extension('IG Wilson', 'interval for each count, '+ig_interval+r'\%', paragraph)
check_extension('IG error ratio', f'ratio ranged from {factor_range}.', paragraph)
check_extension('HVP2 wins and Wilson', f'HVP2 beat TC in {hvp_k}/{nat_n} cells (Wilson '+hvp_interval+r'\%)', paragraph)
cost_order = [('native','native evaluation'),('taylor','Taylor'),('hvp2','HVP2'),('tc','TC'),('ig4','IG4'),('ig8','IG8')]
times = [f'{nat_times[k]:.2f} s for {label}' for k,label in cost_order]
check_extension('replication median times', ', '.join(times[:-1])+' and '+times[-1], paragraph)

out = dict(partA=partA, partA_ok=not new, checks=checks, partB_ok=all(c['found'] for c in checks))
(H / 'verify_v28_numbers.json').write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
print('A ok:', not new, new); print('B ok:', out['partB_ok'], [c for c in checks if not c['found']])

if not (out['partA_ok'] and out['partB_ok']):
    raise SystemExit(1)
