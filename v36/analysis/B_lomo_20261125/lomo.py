"""Leave-one-model-out kalibracji reguly dawki (eksploracja, CPU, zapisane dane, bez forwardow).
Wejscie: analysis/B_wide_20261121/result_T123.json (TEST rel_rms per komorka x dawka x metoda).
Dla kazdego modelu M: z komorek testowalnych pozostalych modeli wybieramy (a) regule per-dawka (metoda o min sredniej rel RMS),
(b) jedna stala metode wspolna dla dawek. Oceniamy na komorkach M i porownujemy z: najlepsza stala metoda wybrana post hoc
na TEST danej komorki (Astra), lokalna regula z FIT (fit_choice)."""
import json, math, os
H=os.path.dirname(os.path.abspath(__file__))
d=json.load(open(os.path.join(H,'..','B_wide_20261121','result_T123.json')))
cells=[c for c in d['cells'] if c['testable']]
D=['0.05','0.1','0.25','0.5','1.0','2.0']; M4=['taylor','tc','ridge','zero']
def wilson(k,n,z=1.96):
    p=k/n; den=1+z*z/n; c=(p+z*z/(2*n))/den; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den; return (round(c-h,3),round(c+h,3))
def mean(x): return sum(x)/len(x)
def err(c,choice): return mean([c['rel_rms'][k][choice[k]] for k in D])
models=sorted({c['model'] for c in cells}); rows=[]
for m in models:
    tr=[c for c in cells if c['model']!=m]
    rule={k:min(M4,key=lambda a:mean([c['rel_rms'][k][a] for c in tr])) for k in D}
    fixed=min(M4,key=lambda a:mean([err(c,{k:a for k in D}) for c in tr]))
    for c in [c for c in cells if c['model']==m]:
        best_post=min(M4,key=lambda a:err(c,{k:a for k in D}))
        r=dict(cell=f"{c['model']} L{c['L']} {c['readout']}",transfer_rule=rule,transfer_fixed=fixed,
          e_transfer_rule=err(c,rule),e_transfer_fixed=err(c,{k:fixed for k in D}),
          e_best_fixed_posthoc=err(c,{k:best_post for k in D}),best_fixed_posthoc=best_post,
          e_local_fit=err(c,c['fit_choice']),e_local_fit_logged=c['test_mean_rel_rms']['rule'])
        rows.append(r)
n=len(rows); out={'n_cells':n,'label':'EKSPLORACJA post hoc (po TEST), CPU, bez forwardow','rows':rows,'summary':{}}
for a,b in [('e_transfer_rule','e_best_fixed_posthoc'),('e_transfer_rule','e_transfer_fixed'),('e_local_fit','e_best_fixed_posthoc'),('e_local_fit','e_transfer_rule')]:
    diffs=[r[b]-r[a] for r in rows]; k=sum(x>1e-12 for x in diffs); t=sum(abs(x)<=1e-12 for x in diffs)
    out['summary'][f'{a} < {b}']=dict(wins=k,ties=t,n=n,pct=round(100*k/n,1),wilson95=wilson(k,n),median_gain=round(sorted(diffs)[n//2],4) if n%2 else round(mean(sorted(diffs)[n//2-1:n//2+1]),4),mean_gain=round(mean(diffs),4))
for k in ['e_transfer_rule','e_transfer_fixed','e_best_fixed_posthoc','e_local_fit']: out['summary']['mean_'+k]=round(mean([r[k] for r in rows]),4)
json.dump(out,open(os.path.join(H,'lomo_result.json'),'w'),indent=1)
for r in rows: print(r['cell'],r['transfer_fixed'],''.join(v[0] for v in r['transfer_rule'].values()),*(round(r[x],3) for x in ['e_transfer_rule','e_transfer_fixed','e_best_fixed_posthoc','e_local_fit']),r['best_fixed_posthoc'])
print(json.dumps(out['summary'],indent=1))
