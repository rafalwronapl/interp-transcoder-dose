"""B-NATCMP (PREREG.md w tym katalogu): silniejsze NATYWNE komparatory przy duzych dawkach — IG k-punktowy (calka sciezkowa
jakobianu natywnego f wzdluz z + t*c*d, regula srodkowa) i Taylor 2. rzedu (HVP, forward-over-forward) obok Taylora 1. rzedu, TC, ridge, zero;
plus koszt obliczeniowy kazdej metody. NIE uruchamiac --run przed FROZEN.json.
Reuzywa ZAMROZONY kod bez zmian (import): B-WIDE run.py (task_records, set_readout, fit_stage -> ridge, equiv_check, G2/G3), tier3.py
(Site3, collect3, download — import podmienia XB.collect jak w T3), EXT-B run.py (Site, collect, predictions, ys) + extlib.
Operator ingerencji = B-WIDE (z_c = z + c(z_d - z) na wejsciu MLP, ost. token; dla Llamy TC jak w T3, z zastrzezeniem ANEKS_TIER3 §3).
Tryby: --selftest (bez modelu; zabawkowe MLP) | --run | --analyze"""
import sys,os,json,time,argparse,math,importlib.util,tempfile,hashlib
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parents[1];BWD=ROOT/'analysis/B_wide_20261121'
sys.path.insert(0,str(ROOT/'analysis/ext_B_20261119'));sys.path.insert(0,str(ROOT))
def _load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
T3=_load('bwide_t3',BWD/'tier3.py');BW=T3.BW;XB=T3.XB   # tier3 laduje run.py B-WIDE i EXT-B; podmienia XB.collect=collect3, BW.equiv_check=equiv3
from extlib import Stream,Patcher,lowprio,save_json,block_ci,rel_rms
DOSES=BW.DOSES;SEED=20261125;B_BOOT=4999
# komorki: po jednej testowalnej z B-WIDE na model (najsilniejsza R w T123) + Qwen L22 ioi (jedyna PRZEGRANA R) jako kontrola negatywna
CELLS=[('gemma-2-2b',22,'sva'),('gemma-3-1b-pt',22,'capital'),('gemma-3-270m',15,'pronoun'),   # rec. Opus M1: najwolniejszy najpierw (pilot)
      
       ('Qwen3-0.6B-Instruct',22,'capital'),('Qwen3-0.6B-Instruct',22,'ioi'),('Llama-3.2-1B',14,'ioi')]
GEMMA_TC={(m,L):p for t in BW.SITES.values() for m,L,p in t}
KS=(4,8)
METHODS=('taylor','ig4','ig8','hvp2','tc','ridge','zero')
# koszt teoretyczny na rekord i dawke (jednostka: przejscie f = podwarstwa MLP warstwy L; JVP/HVP w trybie forward):
COST=dict(native=dict(f=1,note='f(z+cd); f(z) wspolne'),taylor=dict(jvp=1),ig4=dict(jvp=4),ig8=dict(jvp=8),hvp2=dict(jvp=1,jvp2=1),
          tc=dict(tc=2,f=0,note='bez dostepu do f'),ridge=dict(matmul=1,fit_native=128,note='128 natywnych Δ FIT na dawke i szablon'),zero=dict())

def fn_of(site):
    """surowa funkcja podwarstwy (z gradientem): Gemma: post(mlp(u)); Llama/Qwen (Site3): mlp(u)"""
    return (lambda u:site.post(site.mlp(u))) if hasattr(site,'post') else (lambda u:site.mlp(u))
def ig(fn,z,v,k):
    """IG k-punktowy, regula srodkowa: sum_j (1/k) J(z + t_j v) v, t_j=(j-0.5)/k. k->inf: dokladnie f(z+v)-f(z) (tw. podstawowe)."""
    import torch
    out=torch.zeros_like(fn(z).detach())
    for j in range(k):out+=torch.func.jvp(fn,(z+((j+0.5)/k)*v,),(v,))[1].detach()/k
    return out
def hvp2(fn,z,v):
    """Taylor 2. rzedu: J v + 0.5 v^T H v (druga pochodna kierunkowa przez jvp(jvp))."""
    import torch
    g=lambda u:torch.func.jvp(fn,(u,),(v,))[1]
    jv,hv=torch.func.jvp(g,(z,),(v,));return (jv+0.5*hv).detach()
def timed(f,reps=3):
    ts=[];r=None
    for _ in range(reps):t=time.perf_counter();r=f();ts.append(time.perf_counter()-t)
    return r,float(np.median(ts))

def write_atomic(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=p.parent,suffix='.tmp')
    with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(obj,f)
    os.replace(tmp,p)
def ok(p):
    try:json.load(open(p,encoding='utf-8'));return True
    except Exception:return False
def ukey(m,L,rd,c):return f'{m}__L{L}__{rd}__{c}'

def make_site(S,m,L):
    if m in T3.FAM3:return T3.Site3(S,L,T3.download(m,L),T3.FAM3[m]['mode'])
    return XB.Site(S,L,GEMMA_TC[(m,L)])

def run_cell(P,site,rd,D,lg):
    """jak zamrozony BW.run_cell (te same rekordy, G1, ridge z FIT, G4), ale BEZ wyboru metody na FIT i nulla perm; predyktory + koszty."""
    import torch
    m,L=site.S.name,site.L;keys=[ukey(m,L,rd,c) for c in DOSES]
    if all(ok(D/f'{k}.json') for k in keys):return
    single=lambda t:site.S.tid(t)[1]==1
    Rf,Rt=BW.task_records(rd,'FIT',single),BW.task_records(rd,'TEST',single);assert len(Rf)==128 and len(Rt)==256
    lg(f'{m} L{L} {rd}: FIT collect');BW.set_readout(Rf);C=XB.collect(P,site,Rf);gate=site.choose_conv(C['z'])   # G1 (SystemExit = blad kroku: komorki byly testowalne w B-WIDE)
    FIT,_=BW.fit_stage(P,site,C,Rf,DOSES,lg,select=False);del C
    lg(f'{m} L{L} {rd}: TEST collect');BW.set_readout(Rt);C=XB.collect(P,site,Rt);eq=BW.equiv_check(P,site,C,Rt)
    if eq>2e-3:raise SystemExit(f'G4 equiv {eq}')
    tplt=np.array([r['tpl'] for r in Rt]);fn=fn_of(site);z=C['z'].float();exp=np.array([r['exp'] for r in Rt])
    for c,k in zip(DOSES,keys):
        if ok(D/f'{k}.json'):continue
        pr=XB.predictions(site,C,c)   # zamrozone: native, taylor, tc, x
        v=c*C['d'].float();T={}
        _,T['native']=timed(lambda:site.f(z+v))
        _,T['taylor']=timed(lambda:site.taylor(z,v))
        _,T['tc']=timed(lambda:site.tc(z+v)-site.tc(z))
        P4,T['ig4']=timed(lambda:ig(fn,z,v,4));P8,T['ig8']=timed(lambda:ig(fn,z,v,8));P2,T['hvp2']=timed(lambda:hvp2(fn,z,v))   # rec. Opus L2: mediana z 3
        rid=np.zeros_like(pr['native'])
        for t in set(tplt):
            i=tplt==t;mdl,rms=FIT[(t,c)];rid[i]=BW.ridge_pred(mdl,pr['x'][i]/rms)
        nm=['native','taylor','ig4','ig8','hvp2','tc','ridge'];dl=[pr['native'],pr['taylor'],P4.numpy(),P8.numpy(),P2.numpy(),pr['tc'],rid]
        Y=dict(zip(nm,XB.ys(P,site,C,dl)));Y['zero']=np.zeros_like(Y['native'])   # zero: Δ=0 -> zmiana odczytu 0 z definicji (B-WIDE liczyl ja forwardem)
        rec=dict(key=k,model=m,L=L,readout=rd,dose=c,gate=gate,equiv=eq,native_acc=float(np.mean(np.sign(C['base'])==exp)),n=len(Rt),
                 y={a:np.asarray(b).tolist() for a,b in Y.items()},blocks=[r['block'] for r in Rt],sec=T,cost=COST,
                 vec_rel={a:float(np.linalg.norm(b-pr['native'])/np.linalg.norm(pr['native'])) for a,b in zip(nm[1:],dl[1:])})
        write_atomic(D/f'{k}.json',rec);lg(f'{k} zapisany (sec {json.dumps({a:round(b,3) for a,b in T.items()})})')

# ------------------------------------------------------------------ analiza (PREREG §4)
def wilson(k,n,z=1.96):
    if n==0:return (0.0,1.0)
    p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return (max(0.0,c-h),min(1.0,c+h))
def klasa(k,n):
    lo,hi=wilson(k,n);return 'WSPARTE (małe n)' if lo>=0.5 else 'OBALONE' if hi<0.5 else 'NIEROZSTRZYGNIĘTE'
def cell_stats(U,B=B_BOOT):
    u1=U[1.0];bl=u1['blocks'];y=lambda c,k:np.array(U[c]['y'][k]);rr=lambda c,k,i=slice(None):rel_rms(y(c,k)[i],y(c,'native')[i])
    med=float(np.median(np.abs(y(1.0,'native'))));out=dict(model=u1['model'],L=u1['L'],readout=u1['readout'],median_abs_dy=med,native_acc=u1['native_acc'],
        testable=bool(u1['native_acc']>=BW.G2_ACC and med>=BW.G3_MED),rel_rms={str(c):{k:rr(c,k) for k in METHODS} for c in sorted(U)},
        sec={str(c):U[c]['sec'] for c in sorted(U)})
    d=lambda c,a,b:block_ci(lambda i:rr(c,a,i)-rr(c,b,i),bl,B=B)
    out['ci']={f'{a}-{b}@{c}':d(c,a,b) for c,a,b in [(1.0,'ig4','tc'),(1.0,'ig8','tc'),(1.0,'hvp2','tc'),(1.0,'taylor','tc'),(1.0,'ig4','ridge'),
                                                        (0.05,'ig4','taylor'),(0.05,'tc','taylor'),(2.0,'ig4','tc'),(2.0,'ig8','tc')]}
    out['mean6']={k:float(np.mean([rr(c,k) for c in sorted(U)])) for k in METHODS}
    return out
def analyze(D=None,out=None,B=B_BOOT):
    D=D or H/'units';U={}
    for p in sorted(Path(D).glob('*.json')):
        r=json.load(open(p,encoding='utf-8'));U.setdefault((r['model'],r['L'],r['readout']),{})[float(r['dose'])]=r
    cells=[cell_stats(u,B) for u in U.values() if set(u)==set(DOSES)];T=[c for c in cells if c['testable']];n=len(T)
    def H_(name,key,ok_=lambda ci:ci['hi']<0):
        k=sum(ok_(c['ci'][key]) for c in T);lo,hi=wilson(k,n);return dict(hipoteza=name,kontrast=key,k=k,n=n,N=len(CELLS),proc=(100*k/n if n else None),
            wilson95=[100*lo,100*hi],klasa=klasa(k,n),przegrane=sum(c['ci'][key]['lo']>0 for c in T))
    A=dict(cells=cells,niekompletne=len(U)-len(cells),nietestowalne=[(c['model'],c['L'],c['readout']) for c in cells if not c['testable']],
           glowne=[H_('H1 IG4 < TC przy c=1','ig4-tc@1.0'),H_('H2 IG8 < TC przy c=1','ig8-tc@1.0'),H_('H3 HVP2 < TC przy c=1','hvp2-tc@1.0')],
           opisowe=[H_('IG4 < Taylor przy c=0,05','ig4-taylor@0.05'),H_('IG4 < TC przy c=2','ig4-tc@2.0'),H_('IG8 < TC przy c=2','ig8-tc@2.0'),
                    H_('IG4 < ridge przy c=1','ig4-ridge@1.0'),H_('Taylor < TC przy c=1 (odwrotnosc R)','taylor-tc@1.0')],
           koszt_teoretyczny=COST,
           koszt_zmierzony_s_mediana={k:float(np.median([c['sec'][s][k] for c in T for s in c['sec'] if k in c['sec'][s]])) for k in('native','taylor','ig4','ig8','hvp2','tc')} if T else None)
    nq=[c for c in T if not(c['model'].startswith('Qwen') and c['readout']=='ioi')];kk=lambda key:sum(c['ci'][key]['hi']<0 for c in nq)
    A['czulosc_bez_qwen_ioi']={key:dict(k=kk(key),n=len(nq),klasa=klasa(kk(key),len(nq))) for key in('ig4-tc@1.0','ig8-tc@1.0','hvp2-tc@1.0')}
    nl=[c for c in T if not c['model'].startswith('Llama')];kl=lambda key:sum(c['ci'][key]['hi']<0 for c in nl)
    A['czulosc_bez_llama']={key:dict(k=kl(key),n=len(nl),klasa=klasa(kl(key),len(nl))) for key in('ig4-tc@1.0','ig8-tc@1.0','hvp2-tc@1.0')}
    pf=H/'PROGNOZY.json'
    if pf.exists():
        PG=json.load(open(pf,encoding='utf-8'));A['prognozy']=PG
        A['brier']={h:float(np.mean([(PG['p_cell'][h]-float(c['ci'][h]['hi']<0))**2 for c in T])) for h in PG['p_cell']} if T else None
    if out is not False:save_json(out or H/'result.json',A)
    return A

# ------------------------------------------------------------------ selftest (bez modelu)
def selftest():
    import torch
    torch.manual_seed(0)
    # zabawkowa podwarstwa jak Llama/Gemma: gated SiLU MLP + (opcjonalnie) RMSNorm na wyjsciu
    d,hdim=6,10;Wg,Wu,Wd=torch.randn(d,hdim),torch.randn(d,hdim),torch.randn(hdim,d)
    fn=lambda u:(torch.nn.functional.silu(u@Wg)*(u@Wu))@Wd
    z=torch.randn(5,d);v=torch.randn(5,d)*0.7;nat=fn(z+v)-fn(z)
    e=[float((ig(fn,z,v,k)-nat).norm()/nat.norm()) for k in(1,4,8,64)]
    assert e[1]<e[0] and e[2]<e[1] and e[3]<1e-3,e                       # IG -> natywne; IG1 = Taylor w punkcie srodkowym
    tay=torch.func.jvp(fn,(z,),(v,))[1];h2=hvp2(fn,z,v);e_t=float((tay-nat).norm()/nat.norm());e_h=float((h2-nat).norm()/nat.norm())
    assert e_h<e_t,(e_h,e_t)
    q=lambda u:u*u   # kwadratowa: HVP2 dokladny
    nq=q(z+v)-q(z);assert torch.allclose(hvp2(q,z,v),nq,atol=1e-4),'HVP2 nie dokladny dla f kwadratowej'
    assert torch.allclose(ig(lambda u:u@Wd[:d,:d],z,v,4),v@Wd[:d,:d],atol=1e-5)   # liniowa: IG == Taylor == natywne
    class FS:   # fn_of
        def __init__(s,post):s.mlp=lambda u:u*2;(setattr(s,'post',lambda u:u+1) if post else None)
    assert torch.allclose(fn_of(FS(True))(z),z*2+1) and torch.allclose(fn_of(FS(False))(z),z*2)
    assert abs(wilson(6,6)[0]-0.610)<0.01 and klasa(6,6).startswith('WSPARTE') and klasa(5,6)=='NIEROZSTRZYGNIĘTE' and klasa(0,6)=='OBALONE'
    # analiza na syntetycznych jednostkach: IG blisko natywnego, TC szum, Taylor zly przy c=1
    rng=np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as td:
        D=Path(td)
        for (m,L,rd) in CELLS[:3]:
            for c in DOSES:
                nat_=rng.standard_normal(64)*2;s=lambda a:(nat_+a*rng.standard_normal(64)).tolist()
                y=dict(native=nat_.tolist(),taylor=s(0.05 if c<0.2 else 1.0),ig4=s(0.05),ig8=s(0.03),hvp2=s(0.2),tc=s(0.5),ridge=s(0.7),zero=[0.0]*64)
                write_atomic(D/f'{ukey(m,L,rd,c)}.json',dict(model=m,L=L,readout=rd,dose=c,native_acc=0.95,y=y,blocks=[str(i//4) for i in range(64)],sec=dict(native=.1,taylor=.2,ig4=.8,ig8=1.6,hvp2=.5,tc=.05)))
        A=analyze(D,out=False,B=199);g=A['glowne'][0]
        assert g['k']==3 and g['n']==3 and g['klasa']=='NIEROZSTRZYGNIĘTE',g   # Wilson 3/3: dolna 44% < 50%
        assert A['opisowe'][4]['k']==0 and A['koszt_zmierzony_s_mediana']['ig8']==1.6
        write_atomic(D/'x.json',dict(model='M',L=1,readout='sva',dose=1.0,native_acc=1,y={},blocks=[],sec={}));assert analyze(D,out=False,B=99)['niekompletne']==1
    for m,L,rd in CELLS:assert m in T3.FAM3 or (m,L) in GEMMA_TC,(m,L)
    print('SELFTEST NATCMP PASS',dict(ig_err_k1_4_8_64=[round(x,4) for x in e],taylor=round(e_t,4),hvp2=round(e_h,4)))

def main():
    a=argparse.ArgumentParser();a.add_argument('--selftest',action='store_true');a.add_argument('--run',action='store_true');a.add_argument('--analyze',action='store_true');A=a.parse_args()
    if A.selftest:return selftest()
    if A.analyze:r=analyze();print(json.dumps(dict(glowne=r['glowne'],koszt=r['koszt_zmierzony_s_mediana']),ensure_ascii=False,indent=1));return
    if A.run:
        if not (H/'FROZEN.json').exists():raise SystemExit('brak FROZEN.json')
        import torch;torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','4')));lowprio();T3.check_identity()
        D=H/'units';lg=T3.log_to(H/'log.txt');done=lambda:len([p for p in D.glob('*.json') if ok(p)]);t0=time.time();d0=done() if D.exists() else 0
        for m in dict.fromkeys(x[0] for x in CELLS):
            todo=[(L,rd) for mm,L,rd in CELLS if mm==m and not all(ok(D/f'{ukey(m,L,rd,c)}.json') for c in DOSES)]
            if not todo:continue
            S=Stream(m);P=Patcher(S)
            for L in sorted({L for L,_ in todo}):
                site=make_site(S,m,L)
                for LL,rd in todo:
                    if LL==L:
                        run_cell(P,site,rd,D,lg);nd=done()-d0;tot=len(CELLS)*len(DOSES);lg(f'postep {done()}/{tot} ({100*done()/tot:.0f}%), ETA {(time.time()-t0)/max(nd,1)*(tot-done())/60:.0f} min')
                if hasattr(site,'close'):site.close()
                del site;import gc;gc.collect()
            del S,P;import gc;gc.collect()
        r=analyze();print(json.dumps(r['glowne'],ensure_ascii=False))
if __name__=='__main__':main()
