"""B-WIDE2 (PREREG.md w tym katalogu; decyzja C 25.11 „a, b i c”). Prospektywny test reguly dawki na SWIEZYCH komorkach (model, warstwa, odczyt):
warstwy wybierane na FIT TYLKO sposrod reagujacych (G2/G3 na FIT), cel 15-20 komorek testowalnych, kryteria procentowe z CI (Wilson).
Reuzywa ZAMROZONE: analysis/B_wide_20261121/run.py (task_records, run_cell, fit_stage, cell_verdict, analyze) i tier3.py (Site3, collect3,
equiv3, select-owe pomiary, check_identity) oraz EXT-B (Site, collect, predictions, ys). Nowe tu:
 (1) kandydaci = warstwy z publicznym TC, NIEUZYTE w B-WIDE; regula planu (plan_rule) z selekcji FIT, zapis SELEKCJA.json + PLAN.json przed TEST;
 (2) (c) naprawa wejscia TC Llamy: Site3R — ingerencja w residualu PRZED norma na wejsciu MLP: r_c = r + c(r_dawcy - r), wejscie MLP = norm(r_c),
     skip residualny nietkniety; f(r) = mlp(norm(r)), Taylor = JVP mlp∘norm, TC dostaje DOKLADNIE r_c (tego TC oczekuje). Dla c=0 i c=1
     operator identyczny z B-WIDE (norm(r_dawcy) = z_dawcy). Uzyty dla swiezych komorek Llamy i dla testu domykajacego (4 komorki T3 Llamy).
 (3) analiza: Wilson 95% dla proporcji komorek, regula przeniesiona (zamrozona z LOMO B-WIDE: Taylor c<=0,25, TC c>=0,5) vs najlepsza stala
     metoda wybrana post hoc na TEST, bootstrap klastrowy po modelach (czulosc).
Tryby: --selftest (bez modelu) | --adapter-test (Llama L13 rinterp, 8 rek. FIT) | --select | --run | --analyze.
NIE uruchamiac --select/--run przed FROZEN.json."""
import sys,os,json,time,argparse,math,copy,importlib.util
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parents[1];BWD=ROOT/'analysis/B_wide_20261121'
_sp=importlib.util.spec_from_file_location('bwide_t3',BWD/'tier3.py');T3=importlib.util.module_from_spec(_sp);_sp.loader.exec_module(T3)   # zamrozony (laduje tez run.py B-WIDE)
BW=T3.BW;XB=T3.XB;MODELS=T3.MODELS
from extlib import Stream,Patcher,lowprio,layer_inputs,run_from_patch,save_json
GS=MODELS/'gemma_scope'
# kandydaci: warstwy z publicznym TC, NIEUZYTE w B-WIDE (T1/T2: g3-1b 13,22; 270m 15; g2 13,22; T3 wybrane: Llama 10,13,14; Qwen 22)
FAM={'Llama-3.2-1B':dict(kind='rinterp',cands=(9,11,12,15)),
     'gemma-3-1b-pt':dict(kind='gemma',cands=(7,17),repo='google/gemma-scope-2-1b-pt',rev='b738dc06961818c011fb2e44a316352ca0f4e873'),
     'gemma-2-2b':dict(kind='gemma',cands=(17,20,24),repo='google/gemma-scope-2b-pt-transcoders',rev='50eec2f25c60545a9a74c1c3a26a0afdd0b4b872'),
     'Qwen3-0.6B-Instruct':dict(kind='in',cands=(20,23,24,26)),
     'gemma-3-270m':dict(kind='gemma',cands=(9,12),repo='google/gemma-scope-2-270m-pt',rev='b218cd5d69dc2fa71cff448b68d625e6c9702d49')}
ORDER=list(FAM)            # kolejnosc biegu: najwolniejsze najpierw (pilot czasu zachowawczy)
FILL_ORDER=['Qwen3-0.6B-Instruct','gemma-3-270m','gemma-2-2b','gemma-3-1b-pt','Llama-3.2-1B']   # dobieranie 2. warstw: najtansze najpierw
TARGET=18;CAP_EXTRA=8      # plan: 1 warstwa na (model, odczyt); jesli komorek z reagujaca warstwa < TARGET -> dobieraj 2. warstwy do TARGET (max CAP_EXTRA)
G2_L0=dict(L13=48,L22=68)  # konwencja T2 (do selftestu reguly L0)
CLOSE=[('Llama-3.2-1B',10,'capital'),('Llama-3.2-1B',13,'sva'),('Llama-3.2-1B',14,'ioi'),('Llama-3.2-1B',14,'pronoun')]   # (c) test domykajacy
TRANSFER_RULE={'0.05':'taylor','0.1':'taylor','0.25':'taylor','0.5':'tc','1.0':'tc','2.0':'tc'}   # zamrozona z analysis/B_lomo_20261125 (5/5 foldow)
DU=H/'units';DC=H/'units_close';SEL=H/'SELEKCJA.json';PLAN=H/'PLAN.json'

# ------------------------------------------------------------------ pliki TC
def g2_l0(names,target=60.0):
    """regula z gory dla gemma-2-2b (wiele wariantow L0): average_l0 najblizsze 60 w skali log (odtwarza wybory T2: L13->48, L22->68)"""
    return min(names,key=lambda x:(abs(math.log(x/target)),x))
def tc_path(m,L,download=False):
    from huggingface_hub import hf_hub_download,list_repo_files
    c=FAM[m]
    if c['kind'] in('rinterp','in'):return T3.download(m,L) if download else T3.CT/T3.FAM3[m]['repo'].replace('/','__')/f'layer_{L}.safetensors'
    if m=='gemma-2-2b':
        loc=GS/'gemma-2-2b'/f'layer_{L}'/'width_16k'
        if download and not loc.exists():
            fs=[f for f in list_repo_files(c['repo'],revision=c['rev']) if f.startswith(f'layer_{L}/width_16k/average_l0_') and f.endswith('params.npz')]
            x=g2_l0([int(f.split('average_l0_')[1].split('/')[0]) for f in fs])
            hf_hub_download(c['repo'],f'layer_{L}/width_16k/average_l0_{x}/params.npz',local_dir=str(GS/'gemma-2-2b'),revision=c['rev'])
        ds=sorted(loc.glob('average_l0_*/params.npz')) if loc.exists() else []
        if len(ds)!=1:raise RuntimeError(f'gemma-2-2b L{L}: oczekiwany 1 wariant L0, jest {ds}')
        return ds[0]
    sub=f'transcoder/layer_{L}_width_16k_l0_medium/params.safetensors';p=GS/m/sub
    if download and not p.exists():hf_hub_download(c['repo'],sub,local_dir=str(GS/m),revision=c['rev'])
    return p

# ------------------------------------------------------------------ (c) Site3R: ingerencja w residualu przed norma (Llama)
class Site3R(T3.Site3):
    """wspolrzedna komorki = r (residual przed post_attention_layernorm, ost. token). f(r)=mlp(norm(r)); Taylor=JVP(mlp∘norm);
    TC(r) = transkoder na DOKLADNYM wejsciu r_c (konwencja W_skip z reguly min-FVU, jak T3). C['z']=r, C['d']=r_dawcy-r (collectR)."""
    def __init__(s,S,L,tcpath):super().__init__(S,L,tcpath,'resid')
    def f(s,r):
        import torch
        with torch.no_grad():return s.mlp(s.norm(r))
    def taylor(s,r,d):
        import torch
        return torch.func.jvp(lambda u:s.mlp(s.norm(u)),(r,),(d,))[1].detach()
    def tc(s,r):
        if s.T is None:return 0*r
        return s.tc_raw(r)
def _match(cap,t,what):
    import torch
    hit=[i for i,o in cap if o.shape==t.shape and torch.allclose(o,t,atol=1e-5,rtol=1e-5)]
    if not hit:raise RuntimeError(f'collectR: nie znaleziono wejscia normy ({what})')
    return hit[0]
_collect3=T3.collect3
def collectR(P,site,R):
    """zamrozony XB.collect (przez T3._collect0) + przechwycenie (wejscie, wyjscie) normy warstwy L; r odbiorcy i dawcy = wejscia, ktorych
    wyjscie == z odbiorcy / z dawcy (dopasowanie, nie kolejnosc wywolan)."""
    if not isinstance(site,Site3R):return _collect3(P,site,R)
    site.cap=[]
    try:C=T3._collect0(P,site,R)
    finally:cap,site.cap=site.cap,None
    z=C['z'].float();zd=(C['z']+C['d']).float();r0=_match(cap,z,'odbiorca');rd=_match(cap,zd,'dawca')
    C['z_norm']=C['z'];C['d_norm']=C['d'];C['z']=r0;C['d']=rd-r0;site.rows_s=r0.pow(2).mean(-1).sqrt();return C
_equiv3=BW.equiv_check
def equivR(P,site,C,R):
    """G4 dla Site3R: natywne Δ = f(r+d)-f(r) wstawione na wyjsciu MLP == pelny forward z wejsciem MLP podmienionym na norm(r+d) (= z dawcy)."""
    import torch
    if not isinstance(site,Site3R):return _equiv3(P,site,C,R)
    n=min(32,len(R));Cs=dict(cache=C['cache'][:n],ampid=(C['ampid'][0][:n],C['ampid'][1][:n]),z=C['z'][:n],d=C['d'][:n],base=C['base'][:n])
    BW.set_readout(R[:n]);nat=(site.f(Cs['z']+Cs['d'])-site.f(Cs['z'])).numpy();y=XB.ys(P,site,Cs,[nat])[0]
    zs=C['z_norm'][:n]+C['d_norm'][:n]   # rec. Fable M1: prawdziwe z dawcy z collect, nie kopia normy
    P.clear();P.ZSET={site.L:zs};hz=site.S.forward([r['text'] for r in R[:n]]);P.clear()
    eq=float(np.abs((XB.readout(site.S,hz)-Cs['base'])-y).max());BW.set_readout(R);return eq
XB.collect=collectR;BW.equiv_check=equivR   # run_cell (zamrozony) wola XB.collect i equiv_check z modulu -> podmiana jak w tier3

# ------------------------------------------------------------------ strony
class GNative(XB.Site):
    """Gemma bez pliku TC (tylko selekcja: f natywne)."""
    def __init__(s,S,L):
        import torch
        s.S=S;s.L=L;lay=S.base.layers[L];p=f'{S.pre}layers.{L}.'
        s.mlp=copy.deepcopy(lay.mlp).to_empty(device='cpu');s.mlp.load_state_dict({k:S.W.get(p+'mlp.'+k) for k in s.mlp.state_dict()})
        s.post=copy.deepcopy(lay.post_feedforward_layernorm).to_empty(device='cpu');s.post.load_state_dict({k:S.W.get(p+'post_feedforward_layernorm.'+k) for k in s.post.state_dict()})
        for mod in list(s.mlp.modules())+list(s.post.modules()):mod._forward_hooks.clear();mod._forward_pre_hooks.clear()
        s.T=None
    def close(s):pass
def make_site(S,m,L,tc=True):
    k=FAM[m]['kind'] if m in FAM else 'rinterp'
    if k=='gemma':return XB.Site(S,L,tc_path(m,L,True)) if tc else GNative(S,L)
    if k=='rinterp':return Site3R(S,L,tc_path(m,L,True) if tc else None)
    return T3.Site3(S,L,tc_path(m,L,True) if tc else None,'in')
def close_site(s):
    if hasattr(s,'close'):s.close()

# ------------------------------------------------------------------ selekcja (FIT) i plan
def select_model(m,PR):
    """jak T3.select_model: dla kazdego kandydata mediana |Δy natywne| przy c=1 i trafnosc natywna na FIT; tylko sygnal natywny."""
    S=Stream(m);P=Patcher(S);cands=list(FAM[m]['cands']);sites={L:make_site(S,m,L,tc=False) for L in cands};out={}
    single=lambda t:S.tid(t)[1]==1
    for rd in BW.READOUTS:
        Rf=BW.task_records(rd,'FIT',single);bad=[t for r in Rf for t in(r['pos'],r['neg']) if not single(t)]
        if bad:out[rd]=dict(stats={},why=f'tokeny wielotokenowe: {sorted(set(bad))[:5]}');PR(f'{m} {rd}: {out[rd]}');continue
        BW.set_readout(Rf);t0=time.time()
        _,cache,ampid=layer_inputs(S,[r['text'] for r in Rf],cands);_,dc,dam=layer_inputs(S,[r['donor'] for r in Rf],cands)
        exp=np.array([r['exp'] for r in Rf]);st={}
        for L in cands:
            h0,_,mr=run_from_patch(P,L,cache[L],ampid,[{}],mrec=[L]);_,_,md=run_from_patch(P,L,dc[L],dam,[{}],mrec=[L])
            z=mr[L][1,0];d=md[L][1,0]-z;base=XB.readout(S,h0[0]);C=dict(cache=cache[L],ampid=ampid,base=base)
            # sygnal przy c=1: wejscie MLP = z dawcy (identyczne dla operatora z i r) -> f natywne na z (Site3/GNative)
            nat=(T3.Site3.f(sites[L],z+d)-T3.Site3.f(sites[L],z)).numpy() if isinstance(sites[L],T3.Site3) else (sites[L].f(z+d)-sites[L].f(z)).numpy()
            y=XB.ys(P,sites[L],C,[nat])[0];st[L]=dict(med=float(np.median(np.abs(y))),acc=float(np.mean(np.sign(base)==exp)))
        out[rd]=dict(stats={str(k):v for k,v in st.items()},sec=round(time.time()-t0,1));PR(f'{m} {rd}: {out[rd]}')
    for x in sites.values():close_site(x)
    del S,P,sites;import gc;gc.collect();return out

def responders(stats,g2=BW.G2_ACC,g3=BW.G3_MED):
    """warstwy reagujace na FIT (G2 i G3), malejaco wg mediany (remis -> mniejsze L)"""
    ok=[(int(L),v) for L,v in stats.items() if v['acc']>=g2 and v['med']>=g3]
    return [L for L,v in sorted(ok,key=lambda t:(-t[1]['med'],t[0]))]
def plan_rule(sel,target=TARGET,cap_extra=CAP_EXTRA):
    """1) dla kazdego (model, odczyt): L* = najsilniejsza REAGUJACA warstwa; brak reagujacej -> komorka NIETESTOWALNA (powod z selekcji);
    2) jesli komorek z L* < target: dobierz 2. reagujaca warstwe w kolejnosci FILL_ORDER x READOUTS az do target (max cap_extra).
    Zwraca liste komorek (model, L, readout, role) i liste nietestowalnych (model, readout, why)."""
    cells=[];unt=[];second=[]
    for m in ORDER:
        for rd in BW.READOUTS:
            s=sel[m][rd];r=responders(s['stats']) if s['stats'] else []
            if not r:unt.append(dict(model=m,readout=rd,why=s.get('why') or 'G2/G3-FIT: brak reagujacej warstwy wsrod kandydatow '+str(FAM[m]['cands'])));continue
            cells.append(dict(model=m,L=r[0],readout=rd,role='primary'))
            if len(r)>1:second.append(dict(model=m,L=r[1],readout=rd,role='extra'))
    need=max(0,min(target-len(cells),cap_extra))
    second.sort(key=lambda c:(FILL_ORDER.index(c['model']),BW.READOUTS.index(c['readout'])))
    cells+=second[:need]
    return dict(cells=cells,untestable=unt,n_primary=len(cells)-min(need,len(second)),n_extra=min(need,len(second)),target=target)

# ------------------------------------------------------------------ biegi
def log_to(p):return T3.log_to(p)
def need_frozen():
    if not (H/'FROZEN.json').exists():raise SystemExit('brak FROZEN.json')
def do_select():
    need_frozen();T3.check_identity();lowprio();lg=log_to(H/'log.txt')
    sel=json.load(open(SEL,encoding='utf-8')) if SEL.exists() else {}
    for m in ORDER:
        if m in sel:continue
        lg(f'SELEKCJA start {m}');sel[m]=select_model(m,lg);save_json(SEL,sel)   # atomowo, przed TEST
    import shutil
    if shutil.disk_usage(str(ROOT)).free<10e9:raise SystemExit('za malo miejsca na dysku (<10 GB) na pobranie TC')   # rec. Fable M6
    plan=plan_rule(sel);save_json(PLAN,plan);lg('PLAN '+json.dumps(plan,ensure_ascii=False))
    for c in plan['cells']:lg(f"pobieranie {c['model']} L{c['L']}");tc_path(c['model'],c['L'],True)
    for m,L,rd in CLOSE:tc_path(m,L,True)
    write_untestable(plan)
def write_untestable(plan,step=lambda k:None):
    DU.mkdir(exist_ok=True)
    for u in plan['untestable']:
        for c in BW.DOSES:
            k=BW.ukey(u['model'],-1,u['readout'],c)
            if not BW.unit_ok(DU,k):BW.write_unit(DU,k,dict(key=k,model=u['model'],L=-1,readout=u['readout'],dose=c,testable=False,why=u['why']));step(k+' NIETESTOWALNA')
def units_total(plan):return (len(plan['cells'])+len(plan['untestable'])+len(CLOSE))*len(BW.DOSES)
def do_run():
    need_frozen();T3.check_identity();lowprio()
    if not PLAN.exists():raise SystemExit('brak PLAN.json (najpierw --select)')
    plan=json.load(open(PLAN,encoding='utf-8'));lg=log_to(H/'log.txt');total=units_total(plan)
    done0=sum(1 for D in(DU,DC) if D.exists() for p in D.glob('*.json') if BW.unit_ok(D,p.stem));t0=time.time()
    class PR:
        done=done0
        def note(s,x):lg(x)
        def step(s,x):
            PR.done+=1;nd=PR.done-done0;eta=(time.time()-t0)/max(nd,1)*(total-PR.done);lg(f'{x}: {PR.done}/{total} ({100*PR.done/total:.0f}%), ETA {eta/60:.0f} min')
    pr=PR();write_untestable(plan,pr.step)
    jobs=[(c['model'],c['L'],c['readout'],DU) for m in ORDER for c in plan['cells'] if c['model']==m]+[(m,L,rd,DC) for m,L,rd in CLOSE]
    import gc
    for m in dict.fromkeys(j[0] for j in jobs):
        todo=[j for j in jobs if j[0]==m and not all(BW.unit_ok(j[3],BW.ukey(m,j[1],j[2],c)) for c in BW.DOSES)]
        if not todo:continue
        S=Stream(m);P=Patcher(S)
        for L in sorted({j[1] for j in todo}):
            site=make_site(S,m,L)
            for _,LL,rd,D in todo:
                if LL==L:BW.run_cell(P,site,rd,D,pr)
            close_site(site);del site;gc.collect()
        del S,P;gc.collect()
    A=analyze_all();print(json.dumps(A['kryteria'],ensure_ascii=False))

# ------------------------------------------------------------------ analiza (PREREG §5)
def wilson(k,n,z=1.96):
    if n==0:return [None,None]
    p=k/n;den=1+z*z/n;c=(p+z*z/(2*n))/den;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den;return [c-h,c+h]
def classify(k,n,thr=0.5):
    """WSPARTE: dolna granica Wilsona >= thr; OBALONE: gorna < thr; inaczej NIEROZSTRZYGNIETE. Brak minimum n (n=0 -> BRAK DANYCH)."""
    if n==0:return 'BRAK_DANYCH'
    lo,hi=wilson(k,n);return 'WSPARTE (małe n)' if lo>=thr else 'OBALONE' if hi<thr else 'NIEROZSTRZYGNIĘTE'
def mean6(c,choice):return float(np.mean([c['rel_rms'][d][choice[d]] for d in TRANSFER_RULE]))
def cell_flags(c):
    q=c['rel_rms'];best=min(('taylor','tc','ridge','zero'),key=lambda a:mean6(c,{d:a for d in TRANSFER_RULE}))
    return dict(R=c['R_cls']=='TAK',P=c['P_cls']=='TAK',U=c['U_cls']=='TAK',
        UT=mean6(c,TRANSFER_RULE)<mean6(c,{d:best for d in TRANSFER_RULE}),
        small=q['0.05']['taylor']<q['0.05']['tc'],full=q['1.0']['tc']<q['1.0']['taylor'],ridge_full=q['1.0']['ridge']<q['1.0']['tc'],best_fixed=best)
def cluster_ci(T,key,B=9999,seed=20261125):
    """czulosc: bootstrap klastrowy po modelach (losowanie modeli ze zwracaniem), percentyl 95%"""
    rng=np.random.default_rng(seed);ms=sorted({c['model'] for c in T});byM={m:[cell_flags(c)[key] for c in T if c['model']==m] for m in ms};v=[]
    for _ in range(B):
        pick=rng.choice(len(ms),len(ms));xs=[x for i in pick for x in byM[ms[i]]]
        if xs:v.append(np.mean(xs))
    return [float(np.percentile(v,2.5)),float(np.percentile(v,97.5))] if v else [None,None]
def criteria(cells,N_planned):
    T=[c for c in cells if c['testable']];n=len(T);out=dict(N_planned=N_planned,n_testable=n,untestable=N_planned-n)
    for key,name in(('R','R (zmiana rankingu)'),('U','U (regula FIT bije stale)'),('UT','U-T (regula przeniesiona bije najlepsza stala post hoc)'),('P','P (TC najlepszy przy c=1)'),
                    ('small','Taylor<TC c=0,05'),('full','TC<Taylor c=1'),('ridge_full','ridge<TC c=1')):
        k=sum(cell_flags(c)[key] for c in T);lo,hi=wilson(k,n)
        out[key]=dict(opis=name,k=k,n=n,N=N_planned,pct=None if not n else 100*k/n,ci95=[None if lo is None else 100*lo,None if hi is None else 100*hi],
                      werdykt=classify(k,n) if key in('R','U','UT','P') else 'OPISOWE',ci95_klaster_modele=None if not n else [100*x for x in cluster_ci(T,key)])
    return out
def analyze_all():
    plan=json.load(open(PLAN,encoding='utf-8'));N=len(plan['cells'])+len(plan['untestable'])
    A=BW.analyze([DU],H/'result_cells.json',N_planned=N);cells=A['cells']
    K=dict(glowne=criteria(cells,N),bez_llama=criteria([c for c in cells if c['model']!='Llama-3.2-1B'],N-sum(1 for c in plan['cells']+plan['untestable'] if c['model']=='Llama-3.2-1B')),
           tylko_primary=criteria([c for c in cells if not any(p['role']=='extra' and (p['model'],p['L'],p['readout'])==(c['model'],c['L'],c['readout']) for p in plan['cells'])],N-plan['n_extra']))
    out=dict(label='TEST (PREREG B-WIDE2)',kryteria=K,cells=[dict(model=c['model'],L=c['L'],readout=c['readout'],testable=c['testable'],why=c.get('why'),
             **(cell_flags(c) if c['testable'] else {}),rel_rms=c.get('rel_rms'),test_mean_rel_rms=c.get('test_mean_rel_rms')) for c in cells])
    if DC.exists() and any(DC.glob('*.json')):   # (c) test domykajacy Llamy
        AC=BW.analyze([DC],H/'result_close_cells.json',N_planned=len(CLOSE));old={(c['model'],c['L'],c['readout']):c for c in json.load(open(BWD/'result_T123.json',encoding='utf-8'))['cells']}
        rows=[]
        for c in AC['cells']:
            o=old.get((c['model'],c['L'],c['readout']));f=cell_flags(c) if c['testable'] else {}
            rows.append(dict(cell=f"{c['model']} L{c['L']} {c['readout']}",testable=c['testable'],why=c.get('why'),R_cls=c.get('R_cls'),R_old=o and o.get('R_cls'),
                tc_c005_new=c['testable'] and c['rel_rms']['0.05']['tc'],tc_c005_old=o and o['rel_rms']['0.05']['tc'],tc_c1_new=c['testable'] and c['rel_rms']['1.0']['tc'],tc_c1_old=o and o['rel_rms']['1.0']['tc'],**f))
        k=sum(r.get('R',False) for r in rows);n=sum(r['testable'] for r in rows)
        out['domykajacy_llama']=dict(rows=rows,R_k=k,n=n,ci95=[100*x for x in wilson(k,n)] if n else None,werdykt=('ZASTRZEŻENIE USUNIĘTE' if classify(k,n).startswith('WSPARTE') else 'ZASTRZEŻENIE ZOSTAJE'))
    pf=H/'PROGNOZY.json'
    if pf.exists():out['prognozy']=json.load(open(pf,encoding='utf-8'))
    save_json(H/'result.json',out);return out

# ------------------------------------------------------------------ testy
def adapter_test(L=13,n=8,rd='sva'):
    """Llama Site3R na n rekordach FIT: (a) G4 equivR, (b) Taylor c=1e-3 ~ natywne, (c) norm(r_dawcy) == z_dawcy, (d) f(r) == natywne m0,
    (e) G1/konwencja W_skip, (f) TC na r_c vs stary to_resid(z_c) przy c=0,05 (opis)."""
    import torch;torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','2')));lowprio()
    m='Llama-3.2-1B';S=Stream(m);P=Patcher(S);site=Site3R(S,L,tc_path(m,L));single=lambda x:S.tid(x)[1]==1
    R=BW.task_records(rd,'FIT',single)[:n];BW.set_readout(R);t=time.time();C=XB.collect(P,site,R);out=dict(L=L,n=n,collect_s=round(time.time()-t,1))
    with torch.no_grad():
        out['f_vs_m0']=float((site.f(C['z'])-C['m0']).abs().max()/C['m0'].abs().max())
        out['norm_rd_vs_zd']=float((site.norm(C['z']+C['d'])-(C['z_norm']+C['d_norm'])).abs().max())
    out['G4_equivR']=BW.equiv_check(P,site,C,R)
    eps=1e-3;nat=site.f(C['z']+eps*C['d'])-site.f(C['z']);tay=site.taylor(C['z'],eps*C['d']);out['taylor_rel_small']=float((nat-tay).norm()/nat.norm())
    out['G1']=site.choose_conv(C['z'])
    with torch.no_grad():
        rc=C['z']+0.05*C['d'];zc_old=C['z_norm']+0.05*C['d_norm']
        out['radial_gap_c005']=float((site.norm(rc)-zc_old).norm()/(0.05*C['d_norm']).norm())
    out['ok']=bool(out['f_vs_m0']<1e-4 and out['norm_rd_vs_zd']<1e-3 and out['G4_equivR']<=2e-3 and out['taylor_rel_small']<1e-2)
    site.close();return out

def selftest():
    import torch
    # regula L0 gemma-2 odtwarza wybory T2
    assert g2_l0([1265,14,166,26,299,48,511,8,816,89])==48 and g2_l0([1000,117,1413,15,24,245,40,408,644,68])==68
    assert g2_l0([112,12,1246,1665,20,272,34,481,60,797])==60 and g2_l0([11,1275,188,19,31,325,52,556,88,894])==52
    # responders + plan_rule
    st={'9':dict(med=0.9,acc=0.9),'11':dict(med=1.2,acc=0.7),'12':dict(med=0.9,acc=0.95),'15':dict(med=0.4,acc=1.0)}
    assert responders(st)==[9,12]                                  # 11 odpada na G2, 15 na G3; remis -> mniejsze L
    mk=lambda ok2:{rd:dict(stats={'1':dict(med=1.0,acc=0.9),'2':dict(med=0.8 if ok2 else 0.1,acc=0.9)}) for rd in BW.READOUTS}
    sel={m:mk(True) for m in ORDER};p=plan_rule(sel);assert len(p['cells'])==20 and p['n_extra']==0 and not p['untestable']
    sel={m:(mk(True) if i<2 else {rd:dict(stats={'1':dict(med=0.1,acc=0.9)}) for rd in BW.READOUTS}) for i,m in enumerate(ORDER)}
    p=plan_rule(sel);assert len(p['untestable'])==12 and p['n_primary']==8 and p['n_extra']==8 and len(p['cells'])==16,p   # cap_extra
    assert [c['model'] for c in p['cells'] if c['role']=='extra'][:4]==['gemma-3-1b-pt']*4   # FILL_ORDER: tansze najpierw (z dostepnych)
    sel={m:mk(True) for m in ORDER};sel['gemma-2-2b']={rd:dict(stats={},why='tokeny') for rd in BW.READOUTS}
    p=plan_rule(sel);assert len(p['cells'])==18 and p['n_extra']==2 and [c['model'] for c in p['cells'] if c['role']=='extra']==['Qwen3-0.6B-Instruct']*2
    # Wilson + klasyfikacja bez minimum n
    lo,hi=wilson(11,12);assert abs(lo-0.6461)<1e-3 and abs(hi-0.9851)<1e-3
    assert classify(4,4)=='WSPARTE (małe n)' and classify(3,4)=='NIEROZSTRZYGNIĘTE' and classify(0,6)=='OBALONE' and classify(0,0)=='BRAK_DANYCH'
    # regula przeniesiona na wynikach B-WIDE: odtwarza LOMO 10/12 (ta sama regula we wszystkich foldach)
    old=[c for c in json.load(open(BWD/'result_T123.json',encoding='utf-8'))['cells'] if c['testable']]
    k=sum(cell_flags(c)['UT'] for c in old);assert k==10,k
    assert sum(cell_flags(c)['R'] for c in old)==11 and sum(cell_flags(c)['small'] for c in old)==12 and sum(cell_flags(c)['ridge_full'] for c in old)==4
    # Site3R: matematyka na syntetyku (RMSNorm z gain, MLP), bez modelu
    g=torch.Generator().manual_seed(1);h=6
    class Norm(torch.nn.Module):
        def __init__(s):super().__init__();s.w=torch.rand(h,generator=g)+0.5
        def forward(s,x):return s.w*x/x.pow(2).mean(-1,keepdim=True).add(1e-6).sqrt()
    W1=torch.randn(h,12,generator=g);W2=torch.randn(12,h,generator=g)
    class Fake(Site3R):
        def __init__(s):s.norm=Norm();s.mlp=lambda x:torch.nn.functional.silu(x@W1)@W2;s.T=dict(We=torch.randn(h,9,generator=g),be=torch.zeros(9),Wd=torch.randn(9,h,generator=g),bd=torch.zeros(h),Ws=torch.randn(h,h,generator=g));s.conv='skipT';s.mode='resid'
    f=Fake();r=torch.randn(4,h,generator=g)*5;rd=torch.randn(4,h,generator=g)*5;d=rd-r
    assert torch.allclose(f.f(r+d),f.mlp(f.norm(rd)),atol=1e-5)                                     # c=1: wejscie MLP = norm(r_dawcy) = z_dawcy
    e=1e-3;assert ((f.f(r+e*d)-f.f(r))-f.taylor(r,e*d)).norm()/(f.f(r+e*d)-f.f(r)).norm()<1e-2        # JVP mlp∘norm
    assert torch.allclose(f.tc(r+0.05*d),T3.ct_apply(f.T,r+0.05*d,'T'))                               # TC dostaje dokladnie r_c
    # _match: dopasowanie po wyjsciu normy, nie kolejnosci
    z=f.norm(r);zd=f.norm(rd);cap=[(rd,zd),(r,z)];assert torch.equal(_match(cap,z,'o'),r) and torch.equal(_match(cap,zd,'d'),rd)
    try:_match(cap,z+1,'x');raise AssertionError('brak bledu')
    except RuntimeError:pass
    # podmiany zamrozonych funkcji aktywne
    assert XB.collect is collectR and BW.equiv_check is equivR
    print('SELFTEST B-WIDE2 PASS')

def main():
    a=argparse.ArgumentParser();[a.add_argument(x,action='store_true') for x in('--selftest','--adapter-test','--select','--run','--analyze')];A=a.parse_args()
    if A.selftest:selftest()
    if A.adapter_test:r=adapter_test();save_json(H/'adapter_test.json',r);print(json.dumps(r,ensure_ascii=False,default=str));sys.exit(0 if r['ok'] else 4)   # rec. Fable L4
    if A.select:do_select()
    if A.run:do_run()
    if A.analyze:print(json.dumps(analyze_all()['kryteria'],ensure_ascii=False,indent=1))
if __name__=='__main__':main()
