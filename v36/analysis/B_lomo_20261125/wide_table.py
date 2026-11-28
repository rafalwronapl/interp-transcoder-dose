"""Tabela 12 komorek B-WIDE + liczniki z CI Wilsona (opis, bez forwardow). Wyjscie: wide_summary.json, ../../papers/B_v22_20261125/bwide_tables.tex"""
import json, math, os
BS=chr(92)*2
H=os.path.dirname(os.path.abspath(__file__)); R=os.path.join(H,'..','..')
d=json.load(open(os.path.join(R,'analysis/B_wide_20261121/result_T123.json')))
lomo=json.load(open(os.path.join(H,'lomo_result.json')))
def wil(k,n,z=1.96):
    p=k/n;den=1+z*z/n;c=(p+z*z/(2*n))/den;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den;return [round(100*(c-h),1),round(100*(c+h),1)]
T=[c for c in d['cells'] if c['testable']]; N=len(d['cells'])
s={}
def cnt(name,k): s[name]=dict(k=k,n=len(T),N=N,pct=round(100*k/len(T),1),ci95_wilson_pct=wil(k,len(T)),pct_of_N=round(100*k/N,1))
cnt('taylor_lt_tc_c005',sum(c['rel_rms']['0.05']['taylor']<c['rel_rms']['0.05']['tc'] for c in T))
cnt('tc_lt_taylor_c1',sum(c['rel_rms']['1.0']['tc']<c['rel_rms']['1.0']['taylor'] for c in T))
cnt('tc_lt_zero_c1',sum(c['rel_rms']['1.0']['tc']<1 for c in T))
cnt('ridge_lt_tc_c1',sum(c['rel_rms']['1.0']['ridge']<c['rel_rms']['1.0']['tc'] for c in T))
for k in ['R','P','U']: cnt(k+'_TAK',sum(c[k+'_cls']=='TAK' for c in T))
med=lambda x:(sorted(x)[len(x)//2]+sorted(x)[(len(x)-1)//2])/2
s['median_tc_c1']=round(med([c['rel_rms']['1.0']['tc'] for c in T]),3); s['median_taylor_c005']=round(med([c['rel_rms']['0.05']['taylor'] for c in T]),3)
s['median_rule_mean']=round(med([c['test_mean_rel_rms']['rule'] for c in T]),3)
from collections import Counter
s['untestable_reasons']=Counter(('G3-TEST' if c['why'].startswith('G3 brak') else c['why'].split(' ')[0]) for c in d['cells'] if not c['testable'])
json.dump(s,open(os.path.join(H,'wide_summary.json'),'w'),indent=1)
nm={'Llama-3.2-1B':'Llama-3.2-1B','Qwen3-0.6B-Instruct':'Qwen3-0.6B','gemma-2-2b':'Gemma-2-2B','gemma-3-1b-pt':'Gemma-3-1B','gemma-3-270m':'Gemma-3-270M'}
lr={r['cell']:r for r in lomo['rows']}
L=[r'\begin{table}[ht]\centering\scriptsize\setlength{\tabcolsep}{1.6pt}',r'\begin{tabular}{llrrrrrrrrrr}\toprule',
 r'Cell & Tier & $|\Delta y|$ & \multicolumn{2}{c}{$c=.05$} & \multicolumn{3}{c}{$c=1$} & \multicolumn{4}{c}{mean over 6 doses}'+BS,
 r' & & median & Taylor & TC & Taylor & TC & ridge & FIT rule & best fixed$^\ast$ & LOMO rule & LOMO fixed'+BS+r'\midrule']
for c in T:
    key=f"{c['model']} L{c['L']} {c['readout']}"; r=lr[key]; q=c['rel_rms']
    tier='T3' if c['model'] in ('Llama-3.2-1B','Qwen3-0.6B-Instruct') else 'T1/T2'
    f=lambda v:f'{v:.3f}'
    L.append(f"{nm[c['model']]} L{c['L']} {c['readout']} & {tier} & {c['median_abs_dy']:.2f} & {f(q['0.05']['taylor'])} & {f(q['0.05']['tc'])} & {f(q['1.0']['taylor'])} & {f(q['1.0']['tc'])} & {f(q['1.0']['ridge'])} & {f(r['e_local_fit'])} & {f(r['e_best_fixed_posthoc'])} & {f(r['e_transfer_rule'])} & {f(r['e_transfer_fixed'])}"+BS)
L+=[r'\bottomrule\end{tabular}',
 r'\caption{All 12 testable B-WIDE cells (TEST, relative RMS error of the predicted readout change; zero-change baseline $=1$). $^\ast$Best single method for all doses chosen \emph{after} seeing this cell\textquotesingle s TEST (retrospective, favours the baseline). LOMO = leave-one-model-out: a per-dose rule (LOMO rule) or one fixed method (LOMO fixed) chosen on the TEST errors of the other models\textquotesingle{} cells only and applied unchanged to the held-out model; exploratory, computed after TEST from saved values, no new forward passes.}\label{tab:bwide}',r'\end{table}']
open(os.path.join(R,'papers/B_v22_20261125/bwide_tables.tex'),'w',encoding='utf-8').write('\n'.join(L)+'\n')
print(json.dumps(s,indent=1))
