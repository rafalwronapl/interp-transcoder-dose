"""B-NULL-K512 (PREREG.md). Ta sama kohorta B0 (64 bloki, gemma-3-270m L15, TC bez skipu), dawka 1.0; NOWE losowania nulli
z wieksza K, zeby rozdzielczosc p-rangi nie byla podloga 1/33. Uzywa zamrozonego kodu ext_B_20261119 (import) i zapisanego fit npz.
Tryby: --selftest | --pilot | --run. Zapis po kazdym kawalku 32 losowan (atomowo), log i/N, %, ETA."""
import sys,json,time
from pathlib import Path
import numpy as np
H=Path(__file__).parent;ROOT=H.parents[1];EB=ROOT/'analysis/ext_B_20261119';sys.path.insert(0,str(EB))
import run as R0
from extlib import *
MODEL='gemma-3-270m';C1=1.0;SEED=20261120;CHUNK=32
K={'perm':512,'n4':512,'cov':128,'iso':128}
OUT=H/'result.json';LOG=H/'log.txt'
def lg(s):
    with open(LOG,'a',encoding='utf-8') as f:f.write(time.strftime('%F %T ')+s+'\n')
def setup():
    S=Stream(MODEL);P=Patcher(S);site=R0.Site(S,R0.CFG[MODEL]['L'],R0.CFG[MODEL]['tc'])
    site.conv=json.load(open(EB/f'result_{MODEL}.json',encoding='utf-8'))['FIT']['conv']
    Rr=R0.records(R0.name_blocks()[1]);C=R0.collect(P,site,Rr);pr=R0.predictions(site,C,C1)
    grp=[r['tpl']+'|'+r['dir'] for r in Rr];return S,P,site,Rr,C,pr,grp
def draws(kind,e,G,rng,n,grp,covL):
    if kind=='n4':return R0.n4_draws(e,G,rng,K=n)
    return R0.null_draws(e,kind,rng,K=n,cov_L=covL,groups=grp)
def main(pilot=False):
    R0.lowprio();t0=time.time();S,P,site,Rr,C,pr,grp=setup();ts=time.time()-t0
    Fz=np.load(EB/f'fit_{MODEL}.npz');covL=Fz['covL_act_1.0']
    out=json.load(open(OUT,encoding='utf-8')) if OUT.exists() and not pilot else dict(started=time.strftime('%F %T'),K=K,seed=SEED)
    yN,yT=R0.ys(P,site,C,[pr['native'],pr['tc']]);e=pr['tc']-pr['native']
    # parytet z zapieczetowanym B0
    ref=json.load(open(EB/f'result_{MODEL}.json',encoding='utf-8'))['TEST']['1.0']['y']
    par=float(max(np.abs(yN-np.array(ref['native'])).max(),np.abs(yT-np.array(ref['tc'])).max()));out['parity_maxabs']=par
    if par>2e-3:raise SystemExit(f'parytet {par}')
    out['tc_mse']=float(np.mean((yT-yN)**2));G=R0.readout_grad(P,site,C,at=pr['native'])
    tot=sum(K.values());done=sum(len(out.get('null_mse',{}).get(k,[])) for k in K)
    for kind,n in K.items():
        L=out.setdefault('null_mse',{}).setdefault(kind,[]);RW=out.setdefault('null_row_sum',{}).setdefault(kind,[0.0]*len(yN))
        while len(L)<n:
            m=min(CHUNK if not pilot else 8,n-len(L));rng=np.random.default_rng([SEED,list(K).index(kind),len(L)])  # ziarno = (rodzaj, offset) -> wznowienie deterministyczne
            tc=time.time();yy=R0.ys(P,site,C,[pr['native']+g for g in draws(kind,e,G,rng,m,grp,covL)])
            L+=[float(np.mean((y-yN)**2)) for y in yy];RW[:]=list(np.array(RW)+sum((y-yN)**2 for y in yy));done+=m
            if pilot:
                per=(time.time()-tc)/m;r=dict(setup_s=ts,per_variant_s=per,eta_h=(ts+per*tot)/3600,parity=par);save_json(H/'pilot.json',r);print(r);return
            save_json(OUT,out);el=time.time()-t0;lg(f'{kind} {len(L)}/{n}; razem {done}/{tot} ({100*done/tot:.0f}%), ETA {el/max(done,1)*(tot-done)/60:.0f} min')
    A={}
    for kind in K:
        v=np.array(out['null_mse'][kind]);A[kind]=dict(n=len(v),p_rank=R0.prank(out['tc_mse'],v),p05=float(np.percentile(v,5)),median=float(np.median(v)),ratio_median=out['tc_mse']/float(np.median(v)))
    e2=(yT-yN)**2;bl=[r['block'] for r in Rr]
    for kind in('perm','n4'):
        nr=np.array(out['null_row_sum'][kind])/K[kind];A[kind]['boot_tc_minus_null']=block_ci(lambda i:float(e2[i].mean()-nr[i].mean()),bl,B=4999)
    A['HN1']=bool(A['perm']['p_rank']<=0.01);A['HN2']=bool(A['n4']['p_rank']<=0.01);A['HN3']=bool(A['iso']['p_rank']<=0.01 and A['cov']['p_rank']<=0.01)
    out['analysis']=A;out['finished']=time.strftime('%F %T');save_json(OUT,out);(H/'B_NULL_DONE').write_text(json.dumps(A,indent=1),encoding='utf-8');print(json.dumps(A,indent=1))
def selftest():
    rng=np.random.default_rng(0);e=rng.standard_normal((40,6));g=rng.standard_normal((40,6));grp=['a']*20+['b']*20
    ok={k:all(np.allclose(np.linalg.norm(x,axis=1),np.linalg.norm(e,axis=1)) for x in draws(k,e,g,rng,3,grp,np.eye(6))) for k in K}
    a=draws('perm',e,g,np.random.default_rng([1,0,0]),2,grp,None);b=draws('perm',e,g,np.random.default_rng([1,0,0]),2,grp,None);ok['resume_det']=all(np.allclose(x,y) for x,y in zip(a,b))
    print(ok);assert all(ok.values())
if __name__=='__main__':
    a=sys.argv[1:]
    if '--selftest' in a:selftest()
    elif '--pilot' in a:main(pilot=True)
    elif '--run' in a:
        if not (H/'FROZEN.json').exists():raise SystemExit('brak FROZEN.json')
        try:main()
        except SystemExit:raise
        except Exception as ex:(H/'B_NULL_FAIL').write_text(repr(ex),encoding='utf-8');raise
