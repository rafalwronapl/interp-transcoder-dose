"""Niezalezne przeliczenie B-WIDE2 i B-NATCMP z surowych jednostek (bez importu kodu labu). Claude, 26.11.2026."""
import json,glob,math,os,collections
import numpy as np
R='C:/Users/rafal/interpretability-lab/analysis/'
def rr(p,t):p=np.asarray(p,float);t=np.asarray(t,float);return float(np.sqrt(np.mean((p-t)**2))/np.sqrt(np.mean(t**2)))
def wil(k,n,z=1.96):
    p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return round(100*(c-h),1),round(100*(c+h),1)
def bci(fn,bl,B=2000,seed=7):
    rng=np.random.default_rng(seed);ub=sorted(set(bl));bi={b:np.where(np.asarray(bl)==b)[0] for b in ub}
    v=[fn(np.concatenate([bi[ub[j]] for j in rng.choice(len(ub),len(ub))])) for _ in range(B)];return np.percentile(v,[2.5,97.5])
def load(d):
    U=collections.defaultdict(dict)
    for f in glob.glob(d+'/*.json'):
        r=json.load(open(f,encoding='utf-8'))
        if 'dose' in r:U[(r['model'],r['L'],r['readout'])][float(r['dose'])]=r
    return U
out={}
# ---------------- B-WIDE2
def cellstats(u,meths=('taylor','tc','ridge','zero')):
    u1=u[1.0]
    if 'blocks' not in u1:return dict(testable=False,why=u1.get('why'))
    nat=lambda c:np.array(u[c]['y']['native']);y=lambda c,k:np.array(u[c]['y'][k]);bl=u1['blocks']
    med=float(np.median(np.abs(nat(1.0))));test=u1['native_acc']>=0.8 and med>=0.5
    q={c:{k:rr(y(c,k),nat(c)) for k in meths} for c in u}
    s=dict(med=med,acc=u1['native_acc'],testable=test,q=q)
    if not test:return s
    d=lambda c,a,b:bci(lambda i:rr(y(c,a)[i],nat(c)[i])-rr(y(c,b)[i],nat(c)[i]),bl)
    L1,L2,L3,S1=d(1.0,'tc','taylor'),d(1.0,'tc','zero'),d(1.0,'tc','ridge'),d(0.05,'taylor','tc')
    s['R']=bool(L1[1]<0 and L2[1]<0 and S1[1]<0);s['P']=bool(L1[1]<0 and L2[1]<0 and L3[1]<0)
    s['ridge_sig_better']=bool(L3[0]>0)
    s['small']=q[0.05]['taylor']<q[0.05]['tc'];s['full']=q[1.0]['tc']<q[1.0]['taylor'];s['ridge_full']=q[1.0]['ridge']<q[1.0]['tc']
    TR={0.05:'taylor',0.1:'taylor',0.25:'taylor',0.5:'tc',1.0:'tc',2.0:'tc'}
    m6=lambda ch:np.mean([q[c][ch[c]] for c in TR]);best=min(meths,key=lambda a:m6({c:a for c in TR}))
    s['UT']=bool(m6(TR)<m6({c:best for c in TR}));s['best_fixed']=best
    sel={c:min(meths,key=lambda k:u[c]['fit_rel_rms'][k]) for c in u}
    s['fit_choice']={str(c):sel[c] for c in sorted(u)}
    s['U_point']=bool(len(set(sel.values()))>1 and all(np.mean([q[c][sel[c]] for c in u])<np.mean([q[c][k] for c in u]) for k in ('tc','taylor','ridge')))
    s['FIT_TEST_same_choice_c1']=sel[1.0]==min(meths,key=lambda k:q[1.0][k])
    return s
W=R+'B_wide2_20261125/';U=load(W+'units');res=json.load(open(W+'result.json',encoding='utf-8'))
cells={f'{m}|L{L}|{rd}':cellstats(u) for (m,L,rd),u in sorted(U.items()) if len(u)==6}
T={k:v for k,v in cells.items() if v['testable']}
plan=json.load(open(W+'PLAN.json',encoding='utf-8'));N=len(plan['cells'])+len(plan['untestable'])
def summ(T,N):
    n=len(T);o=dict(n=n,N=N)
    for key in('R','P','UT','U_point','small','full','ridge_full','ridge_sig_better'):
        k=sum(v[key] for v in T.values());o[key]=dict(k=k,pct=round(100*k/n,1),wilson=wil(k,n))
    return o
out['bwide2']=dict(wszystkie=summ(T,N),bez_llama=summ({k:v for k,v in T.items() if not k.startswith('Llama')},None),
                   tylko_llama=summ({k:v for k,v in T.items() if k.startswith('Llama')},None),
                   komorki={k:{x:v.get(x) for x in('testable','med','R','P','UT','U_point','small','full','ridge_full','best_fixed')} for k,v in cells.items()},
                   reported_U=[ (c['model'],c['L'],c['readout'],c.get('U')) for c in res['cells'] if c['testable']])
# porownanie z raportem (flagi komorek)
mis=[]
for c in res['cells']:
    k=f"{c['model']}|L{c['L']}|{c['readout']}"
    if k not in cells:mis.append((k,'brak_jednostek_6dawek',c['testable']));continue
    if c['testable']!=cells[k]['testable']:mis.append((k,'testable'))
    elif c['testable']:
        for x in('R','P','UT','small','full','ridge_full'):
            if c[x]!=cells[k][x]:mis.append((k,x,c[x],cells[k][x]))
out['bwide2']['rozbieznosci_z_result']=mis
# per-model
pm=collections.defaultdict(lambda:collections.Counter())
for k,v in T.items():
    m=k.split('|')[0];pm[m]['n']+=1
    for x in('R','full','ridge_full','UT'):pm[m][x]+=v[x]
out['bwide2']['per_model']={m:dict(c) for m,c in pm.items()}
# zamkniecie Llamy
UC=load(W+'units_close');out['bwide2']['close']={f'{m}|L{L}|{rd}':{x:cellstats(u).get(x) for x in('testable','R','small','full')}|{'tc_005':cellstats(u)['q'][0.05]['tc'],'tc_1':cellstats(u)['q'][1.0]['tc']} for (m,L,rd),u in sorted(UC.items()) if len(u)==6}
# ---------------- B-NATCMP
Nd=R+'B_native_cmp_20261125/';UN=load(Nd+'units');M=('taylor','ig4','ig8','hvp2','tc','ridge','zero');nc={}
for (m,L,rd),u in sorted(UN.items()):
    nat=lambda c:np.array(u[c]['y']['native']);y=lambda c,k:np.array(u[c]['y'][k]);bl=u[1.0]['blocks']
    q={str(c):{k:round(rr(y(c,k),nat(c)),4) for k in M} for c in sorted(u)}
    ci={a:[round(x,4) for x in bci(lambda i,a=a:rr(y(1.0,a)[i],nat(1.0)[i])-rr(y(1.0,'tc')[i],nat(1.0)[i]),bl)] for a in('ig4','ig8','hvp2')}
    sec={k:float(np.median([u[c]['sec'][k] for c in u])) for k in u[1.0]['sec']}
    nc[f'{m}|L{L}|{rd}']=dict(q_c1=q['1.0'],q_c2=q['2.0'],ci_minus_tc_c1=ci,H={a:bool(ci[a][1]<0) for a in ci},sec_med=sec,cost=u[1.0]['cost'],mean6={k:round(float(np.mean([q[c][k] for c in q])),4) for k in M})
out['bnatcmp']=dict(komorki=nc,H={a:dict(k=sum(v['H'][a] for v in nc.values()),n=len(nc),wilson=wil(sum(v['H'][a] for v in nc.values()),len(nc))) for a in('ig4','ig8','hvp2')})
json.dump(out,open(os.path.join(os.path.dirname(__file__),'recenzja_bwide2_bnatcmp_out.json'),'w',encoding='utf-8'),ensure_ascii=False,indent=1,default=str)
print(json.dumps({k:out['bwide2'][k] for k in('wszystkie','bez_llama','tylko_llama','rozbieznosci_z_result','per_model','close')},default=str,ensure_ascii=False));print(json.dumps(out['bnatcmp']['H']))
for k,v in nc.items():print(k,v['q_c1'],v['ci_minus_tc_c1'],{a:round(b,2) for a,b in v['sec_med'].items()})
