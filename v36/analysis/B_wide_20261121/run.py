"""B-WIDE (PREREG.md w tym katalogu). Regula wyboru predyktora zmiany wyjscia MLP wg dawki, testowana komorka po komorce
(model x warstwa x odczyt). NIE uruchamiac --run przed FROZEN.json (commit + tag freeze/B_wide/20261121).
Reuzywa ZAMROZONY kod EXT-B bez zmian (import): Site/collect/predictions/ys/null_draws z analysis/ext_B_20261119/run.py + extlib
(Stream, Patcher, ridge, rel_rms, block_ci, Progress). Nowe tu: odczyty sva/capital/ioi (atlas.tasks v3), odczyt per rekord (para tokenow),
macierz komorek, zapis ATOMOWY po kazdej jednostce (komorka x dawka) w units_T<tier>/<klucz>.json z wznowieniem, log i/N %, ETA, werdykt k/n.
Odczyt per rekord: XB.collect/XB.ys wolaja globalna nazwe `readout` modulu XB -> podmieniana na czas komorki (set_readout).
Tryby: --selftest (bez modelu; tokenizer gemma-3-270m) | --smoke (gemma-3-270m, 16 rekordow, 2 dawki, katalog tymczasowy)
       | --run --tier {1,2} | --analyze"""
import sys,os,json,time,argparse,math,hashlib,itertools,tempfile
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parents[1];EXT=ROOT/'analysis/ext_B_20261119'
sys.path.insert(0,str(EXT));sys.path.insert(0,str(ROOT))
import run as XB                      # zamrozony EXT-B (FROZEN.json w ext_B_20261119)
from extlib import Stream,Patcher,lowprio,save_json,block_ci,rel_rms,ridge_fit,ridge_pred,Progress,MODELS,run_from_patch
DOSES=XB.DOSES;NULL_DOSES=(0.05,1.0);K_PERM=32;SEED=20261121
GS=MODELS/'gemma_scope'
SITES={1:[('gemma-3-1b-pt',13,GS/'gemma-3-1b-pt/transcoder/layer_13_width_16k_l0_medium/params.safetensors'),   # 1b najpierw: pilot mierzy najwolniejszy
          ('gemma-3-1b-pt',22,GS/'gemma-3-1b-pt/transcoder/layer_22_width_16k_l0_medium/params.safetensors'),
          ('gemma-3-270m',15,MODELS/'ab_gs2_270m_l15/params.safetensors')],
       2:[('gemma-2-2b',13,GS/'gemma-2-2b/layer_13/width_16k/average_l0_48/params.npz'),
          ('gemma-2-2b',22,GS/'gemma-2-2b/layer_22/width_16k/average_l0_68/params.npz')]}
READOUTS=['pronoun','sva','capital','ioi']
NBLK={'pronoun':(32,64),'sva':(16,32),'capital':(32,64),'ioi':(16,32)}   # (FIT, TEST) bloki; rekordow/blok: 4,8,4,8 -> 128/256 kazdy
G2_ACC=0.80;G3_MED=0.5
def h(s):return int(hashlib.sha256(s.encode()).hexdigest(),16)
def ordered(xs,tag):return sorted(xs,key=lambda x:h(f'{SEED}|{tag}|{x}'))

# ------------------------------------------------------------------ odczyty
def task_records(name,split,single=lambda t:True):
    """rekord: text, donor, pos, neg, exp (+1: dla odbiorcy poprawny jest pos), block, tpl, dir. Odczyt y = logit(pos)-logit(neg).
    Dawca = ten sam szablon, klasa przeciwna (kierunek odwrotny = zamiana ról). FIT/TEST rozlaczne po jednostkach leksykalnych.
    single(t): czy token jest jednym tokenem w tokenizerze modelu (filtr przed losowaniem blokow)."""
    import atlas.tasks as T
    nf,nt=NBLK[name];R=[]
    if name=='pronoun':
        XB.SEED=SEED;fit,test=XB.name_blocks()
        for r in XB.records(fit if split=='FIT' else test):
            r.update(pos=' she',neg=' he',exp=1 if r['dir']=='F2M' else -1,lex=[r['block']]);R.append(r)
        return R
    if name=='sva':   # podmiot sg<->pl, atraktor o liczbie przeciwnej do odbiorcy; blok = rzeczownik podmiotu; 2 atraktory x 2 szablony x 2 kier.
        N=list(T.NOUNS+T.NOUNS_V3);NS=ordered([s for s,_ in N],'sva');nn=dict(N)
        units=NS[:nf] if split=='FIT' else NS[nf:nf+nt]   # rec. Fable H1/H2: atraktory TYLKO z tej samej czesci, bez powtorzen
        FR={'that':'The {s} that the {a} can see','near':'The {s} near the {a}'}
        for s in units:
            att=[a for a in ordered(units,'att|'+s) if a!=s][:2];assert len(set(att))==2
            for a,(t,fr) in itertools.product(att,FR.items()):
                sg=fr.format(s=s,a=nn[a]);pl=fr.format(s=nn[s],a=a)
                R.append(dict(block=s,lex=[s,a],tpl=t,dir='S2P',text=sg,donor=pl,pos=' is',neg=' are',exp=1))
                R.append(dict(block=s,lex=[s,a],tpl=t,dir='P2S',text=pl,donor=sg,pos=' is',neg=' are',exp=-1))
        return R
    if name=='capital':   # kraje rozdzielone FIT/TEST (1/3 : 2/3); blok = nieuporzadkowana para krajow z tej samej czesci
        C=[(c,k) for c,k in T.CAPITALS+T.CAPITALS_V3 if single(' '+k)];C=ordered(C,'cap');cut=len(C)//3
        part=C[:cut] if split=='FIT' else C[cut:];need=nf if split=='FIT' else nt;cap=math.ceil(2*need/len(part));cnt={};pairs=[]
        for a,b in ordered(list(itertools.combinations(part,2)),'cap_pairs'):   # rec. Fable M5: kazdy kraj w <= ceil(2N/K) parach
            if len(pairs)<need and cnt.get(a,0)<cap and cnt.get(b,0)<cap:pairs.append((a,b));cnt[a]=cnt.get(a,0)+1;cnt[b]=cnt.get(b,0)+1
        assert len(pairs)==need,(split,len(pairs),need)
        FR={'cap':'The capital of {c} is','city':'The capital city of {c} is'}
        for (c1,k1),(c2,k2) in pairs:
            for t,fr in FR.items():
                R.append(dict(block=f'{c1}|{c2}',lex=[c1,c2],tpl=t,dir='A2B',text=fr.format(c=c1),donor=fr.format(c=c2),pos=' '+k1,neg=' '+k2,exp=1))
                R.append(dict(block=f'{c1}|{c2}',lex=[c1,c2],tpl=t,dir='B2A',text=fr.format(c=c2),donor=fr.format(c=c1),pos=' '+k1,neg=' '+k2,exp=-1))
        return R
    if name=='ioi':   # blok = rozlaczna para imion; dawca = powtorzone drugie imie zamienione (odpowiedz IO <-> S); 4 szablony x 2 kier.
        NM=ordered([n for n in dict.fromkeys(T.MALE+T.MALE_V3+T.FEMALE+T.FEMALE_V3) if single(' '+n)],'ioi');P=list(zip(NM[0::2],NM[1::2]))
        pairs=P[:nf] if split=='FIT' else P[nf:nf+nt]
        FR={'store':'When {a} and {b} went to the store, {r} gave a drink to','park':'After {a} and {b} walked to the park, {r} gave a ball to',
            'office':'When {a} and {b} arrived at the office, {r} handed a letter to','beach':'While {a} and {b} were at the beach, {r} gave a towel to'}
        for a,b in pairs:
            for t,fr in FR.items():
                ta=fr.format(a=a,b=b,r=b);tb=fr.format(a=a,b=b,r=a)   # ta: odpowiedz a; tb: odpowiedz b
                R.append(dict(block=f'{a}|{b}',lex=[f'{a}|{b}'],tpl=t,dir='A2B',text=ta,donor=tb,pos=' '+a,neg=' '+b,exp=1))
                R.append(dict(block=f'{a}|{b}',lex=[f'{a}|{b}'],tpl=t,dir='B2A',text=tb,donor=ta,pos=' '+a,neg=' '+b,exp=-1))
        return R
    raise ValueError(name)

def make_readout(R):
    """odczyt per rekord: y_i = logit(pos_i) - logit(neg_i) przez natywna glowice (Stream.logits, z softcap). Wiersze h = rekordy R w kolejnosci."""
    def ro(S,hh):
        toks=sorted({S.tid(r[k])[0] for r in R for k in('pos','neg')});ix={t:j for j,t in enumerate(toks)}
        z=S.logits(hh,toks).numpy();n=z.shape[0];assert n==len(R),(n,len(R))
        i=np.array([ix[S.tid(r['pos'])[0]] for r in R]);j=np.array([ix[S.tid(r['neg'])[0]] for r in R])
        return z[np.arange(n),i]-z[np.arange(n),j]
    return ro
def set_readout(R):XB.readout=make_readout(R)

# ------------------------------------------------------------------ jednostki (atomowo, wznowienie)
def ukey(m,L,rd,c):return f'{m}__L{L}__{rd}__{c}'
def upath(D,k):return D/f'{k}.json'
def write_unit(D,k,rec):
    D.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=D,suffix='.tmp')
    with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(rec,f)
    os.replace(tmp,upath(D,k))
def unit_ok(D,k):
    p=upath(D,k)
    try:json.load(open(p,encoding='utf-8'));return True
    except Exception:return False

def equiv_check(P,site,C,R):
    """G4 (jak pilot EXT-B): wstawienie natywnego Δ na wyjsciu MLP == pelny forward z podmiana z na z+d; 32 pierwsze rekordy."""
    import torch
    n=min(32,len(R));Cs=dict(C);Cs['cache']=C['cache'][:n];Cs['ampid']=(C['ampid'][0][:n],C['ampid'][1][:n]);Cs['z']=C['z'][:n];Cs['d']=C['d'][:n];Cs['base']=C['base'][:n]
    set_readout(R[:n]);pr=XB.predictions(site,Cs,1.0);y=XB.ys(P,site,Cs,[pr['native']])[0]
    P.clear();P.ZSET={site.L:Cs['z']+Cs['d']};hz=site.S.forward([r['text'] for r in R[:n]]);P.clear()
    eq=float(np.abs((XB.readout(site.S,hz)-Cs['base'])-y).max());set_readout(R);return eq

def run_cell(P,site,rd,D,PR,limit=None,doses=DOSES):
    m,L=site.S.name,site.L;keys=[ukey(m,L,rd,c) for c in doses]
    if all(unit_ok(D,k) for k in keys):return
    single=lambda t:site.S.tid(t)[1]==1
    Rf,Rt=task_records(rd,'FIT',single),task_records(rd,'TEST',single)
    if limit:Rf,Rt=Rf[:limit],Rt[:limit]
    else:assert len(Rf)==128 and len(Rt)==256,(rd,len(Rf),len(Rt))   # rec. Fable L3
    bad=[t for r in Rf+Rt for t in(r['pos'],r['neg']) if not single(t)]
    def untestable(why):
        for c,k in zip(doses,keys):
            if not unit_ok(D,k):write_unit(D,k,dict(key=k,model=m,L=L,readout=rd,dose=c,testable=False,why=why));PR.step(k+' NIETESTOWALNA')
    if bad:return untestable(f'tokeny wielotokenowe: {sorted(set(bad))[:5]}')
    lg=lambda x:PR.note(f'{m} L{L} {rd}: {x}')
    fp=D/'fit'/f'{ukey(m,L,rd,"fit")}.json'   # rec. Fable M3: wybor metody na FIT + bramka G1 zapisane atomowo PRZED TEST (maly JSON; macierze ridge
    # d x d nie sa zapisywane - 2b: ~1 GB/komorke; po wznowieniu ridge jest przeliczany z FIT collect, ale bez kosztownych odczytow FIT)
    meta=json.load(open(fp,encoding='utf-8')) if fp.exists() else None
    lg(f'FIT start ({len(Rf)} rek.)'+(' [wybor wczytany z dysku]' if meta else ''));set_readout(Rf);C=XB.collect(P,site,Rf)
    try:gate=site.choose_conv(C['z'])          # G1: FVU zwykly tekst <= 0,50 (zamrozony prog EXT-B), inaczej SystemExit
    except SystemExit as e:return untestable('G1 '+str(e)[:300])
    FIT,FITSEL=fit_stage(P,site,C,Rf,doses,lg,select=meta is None);del C
    if meta:FITSEL={float(c):v for c,v in meta['fitsel'].items()}
    else:
        fp.parent.mkdir(parents=True,exist_ok=True);tmp=fp.with_suffix('.tmp')
        with open(tmp,'w',encoding='utf-8') as f:json.dump(dict(gate=gate,conv=site.conv,fitsel={str(c):v for c,v in FITSEL.items()}),f)
        os.replace(tmp,fp);lg('FIT zapisany: wybor na FIT '+json.dumps({str(c):min(v,key=v.get) for c,v in FITSEL.items()}))
    lg(f'TEST collect ({len(Rt)} rek.)');set_readout(Rt);C=XB.collect(P,site,Rt);eq=equiv_check(P,site,C,Rt);lg(f'G4 equiv {eq:.2e}')
    if eq>2e-3:return untestable(f'G4 equiv {eq}')
    base=C['base'];exp=np.array([r['exp'] for r in Rt]);acc=float(np.mean(np.sign(base)==exp))
    grp=[r['tpl']+'|'+r['dir'] for r in Rt];tplt=np.array([r['tpl'] for r in Rt])
    for c,k in zip(doses,keys):
        if unit_ok(D,k):continue
        rng=np.random.default_rng(SEED+h('perm|'+k)%10**6)   # rec. Fable M4: losowania nulla per jednostka (wznowienie = te same)
        pr=XB.predictions(site,C,c);rid=np.zeros_like(pr['native'])
        for t in set(tplt):
            i=tplt==t;mdl,rms=FIT[(t,c)];rid[i]=ridge_pred(mdl,pr['x'][i]/rms)
        names=['native','taylor','tc','ridge','zero'];Y=dict(zip(names,XB.ys(P,site,C,[pr['native'],pr['taylor'],pr['tc'],rid,np.zeros_like(rid)])))
        rec=dict(key=k,model=m,L=L,readout=rd,dose=c,testable=True,gate=gate,equiv=eq,native_acc=acc,n=len(Rt),fit_rel_rms=FITSEL[c],
                 y={a:v.tolist() for a,v in Y.items()},blocks=[r['block'] for r in Rt],base=base.tolist(),
                 vec_mse={a:float(((d-pr['native'])**2).sum(1).mean()) for a,d in zip(names,[pr['native'],pr['taylor'],pr['tc'],rid,0*rid])})
        if c in NULL_DOSES:
            e=pr['tc']-pr['native'];yy=XB.ys(P,site,C,[pr['native']+g for g in XB.null_draws(e,'perm',rng,K=K_PERM,groups=grp)])
            rec['perm_mse']=[float(np.mean((y-Y['native'])**2)) for y in yy]
        write_unit(D,k,rec);PR.step(k)

def fit_stage(P,site,C,Rf,doses,lg,select=True):
    """ridge per szablon x dawka na calym FIT (do TEST) + wybor metody na FIT: ridge cross-fit 2 foldy po JEDNOSTKACH LEKSYKALNYCH
    (rekord w foldzie f, gdy wszystkie jego jednostki lex sa w f; trening bez rekordow zawierajacych jednostki z f; rekordy mieszane
    nie wchodza do oceny wyboru — rec. Fable M5). Wszystkie metody oceniane na tym samym podzbiorze wierszy."""
    tplf=np.array([r['tpl'] for r in Rf]);FIT={};FITSEL={}
    fu=lambda u:h('fold|'+u)%2;lexf=[{fu(u) for u in r['lex']} for r in Rf]
    inf=[np.array([lf=={f} for lf in lexf]) for f in(0,1)];notf=[np.array([f not in lf for lf in lexf]) for f in(0,1)];ev=inf[0]|inf[1]
    for c in doses:
        pr=XB.predictions(site,C,c);rms=float(np.sqrt((pr['x']**2).mean()));cf=np.zeros_like(pr['native'])
        for t in set(tplf):
            i=tplf==t;FIT[(t,c)]=(ridge_fit(pr['x'][i]/rms,pr['native'][i],0.01),rms)
            for f in(0,1):
                tr=i&notf[f];te=i&inf[f]
                if tr.sum()>=4 and te.any():cf[te]=ridge_pred(ridge_fit(pr['x'][tr]/rms,pr['native'][tr],0.01),pr['x'][te]/rms)
        if not select:continue
        nm=['native','taylor','tc','ridge','zero'];Yf=dict(zip(nm,XB.ys(P,site,C,[pr['native'],pr['taylor'],pr['tc'],cf,np.zeros_like(cf)])))
        FITSEL[c]={k:rel_rms(Yf[k][ev],Yf['native'][ev]) for k in nm[1:]};lg(f'FIT dawka {c}: n_ocena {int(ev.sum())}')
    return FIT,FITSEL

# ------------------------------------------------------------------ analiza
METHODS=('taylor','tc','ridge','zero')
def cell_verdict(U,B=4999):
    """U: {dawka(float): rekord}. Bramki G2/G3 (twarde). Na komorce (PREREG §5, po uwagach Astry 21.11):
    R (zmiana rankingu) = [c=1: TC<Taylor, TC<zero] i [c=0,05: Taylor<TC];
    P (TC najlepszy przy pelnej dawce) = c=1: TC < Taylor, zero, ridge;
    U (uzytecznosc reguly wg dawki) = metoda wybrana na FIT per dawka vs stale reguly (zawsze TC / Taylor / ridge) na TEST, srednio po dawkach.
    Klasa: TAK (wszystkie CI hi<0) / PRZEGRANA (ktorys kontrast CI lo>0) / BRAK_MOCY (pozostale)."""
    u1=U[1.0];bl=u1['blocks'];y=lambda c,k:np.array(U[c]['y'][k]);rr=lambda c,k,i=slice(None):rel_rms(y(c,k)[i],y(c,'native')[i])
    med=float(np.median(np.abs(y(1.0,'native'))));g2=u1['native_acc']>=G2_ACC;g3=med>=G3_MED
    out=dict(model=u1['model'],L=u1['L'],readout=u1['readout'],native_acc=u1['native_acc'],median_abs_dy=med,G2=bool(g2),G3=bool(g3),testable=bool(g2 and g3),
             why=None if (g2 and g3) else ('G2 trafnosc natywna' if not g2 else 'G3 brak sygnalu (brak mocy, nie przegrana)'),
             rel_rms={str(c):{k:rr(c,k) for k in METHODS} for c in U})
    if not out['testable']:return out
    d=lambda c,a,b:block_ci(lambda i:rr(c,a,i)-rr(c,b,i),bl,B=B)
    def cls(cis):return 'TAK' if all(x['hi']<0 for x in cis) else 'PRZEGRANA' if any(x['lo']>0 for x in cis) else 'BRAK_MOCY'
    L1,L2,L3,S1=d(1.0,'tc','taylor'),d(1.0,'tc','zero'),d(1.0,'tc','ridge'),d(0.05,'taylor','tc')
    out.update(ci_large_tc_taylor=L1,ci_large_tc_zero=L2,ci_large_tc_ridge=L3,ci_small_taylor_tc=S1,ci_small_tc_zero=d(0.05,'tc','zero'))
    out['R_cls']=cls([L1,L2,S1]);out['P_cls']=cls([L1,L2,L3]);out['R']=out['R_cls']=='TAK';out['P']=out['P_cls']=='TAK'
    ds=sorted(U);sel={c:min(METHODS,key=lambda k:U[c]['fit_rel_rms'][k]) for c in ds}   # wybor metody na FIT, ocena na TEST
    out['fit_choice']={str(c):sel[c] for c in ds}
    rule=lambda i:float(np.mean([rr(c,sel[c],i) for c in ds]));fixed=lambda k,i:float(np.mean([rr(c,k,i) for c in ds]))
    const=len(set(sel.values()))==1   # rec. Fable M7: regula stala = brak zmiany wyboru z dawka -> U nie moze byc TAK (osobna klasa)
    UC={k:block_ci(lambda i,k=k:rule(i)-fixed(k,i),bl,B=B) for k in('tc','taylor','ridge') if not(const and sel[ds[0]]==k)}
    out['ci_rule_minus_fixed']=UC;out['U_cls']='REGULA_STALA' if const else cls(list(UC.values()));out['U']=out['U_cls']=='TAK'
    out['test_mean_rel_rms']=dict(rule=rule(slice(None)),**{k:fixed(k,slice(None)) for k in METHODS})
    if 'perm_mse' in u1:mt=float(np.mean((y(1.0,'tc')-y(1.0,'native'))**2));out['perm_p_rank']=float((1+sum(v<=mt for v in u1['perm_mse']))/(len(u1['perm_mse'])+1))
    return out

def fam(m):return 'gemma-3' if m.startswith('gemma-3') else 'gemma-2' if m.startswith('gemma-2') else m
def verdict(cells,N_planned=None,crit='R'):
    """werdykt dla kryterium crit in {R,P,U}: k/N zaplanowanych i k/n testowalnych; przegrane osobno od braku mocy i od nietestowalnych."""
    T=[c for c in cells if c['testable']];n=len(T);k=sum(c[crit] for c in T);lose=sum(c[crit+'_cls']=='PRZEGRANA' for c in T);stala=sum(c.get(crit+'_cls')=='REGULA_STALA' for c in T)
    nomoc=sum(c[crit+'_cls']=='BRAK_MOCY' for c in T);N=N_planned or len(cells)
    fams={fam(c['model']) for c in T if c[crit]};rds={c['readout'] for c in T if c[crit] and c['readout']!='pronoun'}
    if n<12:v='NIEROZSTRZYGNIĘTE'
    elif k>=math.ceil(0.6*n) and len(fams)>=2 and len(rds)>=2:v='WSPARTE'
    elif k<=math.floor(0.25*n) and lose>=math.ceil(0.5*n):v='OBALONE (jako reguła ogólna)'
    else:v='NIEROZSTRZYGNIĘTE'
    return dict(kryterium=crit,k=k,n_testowalne=n,N_zaplanowane=N,przegrane=lose,brak_mocy=nomoc,regula_stala=stala,
                nietestowalne=len(cells)-n,niepoliczone=N-len(cells),werdykt=v,
                rodziny_z_TAK=sorted(fams),odczyty_z_TAK=sorted(rds),
                nietestowalne_powody=[(c['model'],c['L'],c['readout'],c.get('why')) for c in cells if not c['testable']])

def analyze(dirs,out_path,B=4999,N_planned=None):
    U={}
    for D in dirs:
        for p in sorted(Path(D).glob('*.json')):
            r=json.load(open(p,encoding='utf-8'));U.setdefault((r['model'],r['L'],r['readout']),{})[float(r['dose'])]=r
    cells=[]
    for key,u in sorted(U.items()):
        if any(not r['testable'] for r in u.values()):cells.append(dict(model=key[0],L=key[1],readout=key[2],testable=False,why=next(r.get('why') for r in u.values() if not r['testable'])));continue
        if set(u)!=set(DOSES):cells.append(dict(model=key[0],L=key[1],readout=key[2],testable=False,why='niekompletna komorka (brak dawek)'));continue   # rec. Fable M7
        cells.append(cell_verdict(u,B))
    N=N_planned or len(cells);nr=[c for c in cells if not(c['model']=='gemma-3-270m' and c['readout']=='pronoun')]
    A=dict(cells=cells,verdict={k:verdict(cells,N,k) for k in('R','P','U')},verdict_bez_replikacji={k:verdict(nr,N-1,k) for k in('R','P','U')})
    pf=H/'PROGNOZY.json'
    if pf.exists():   # odczyt prospektywny: prognozy zamrozone przed pomiarem (PREREG §5a)
        PG=json.load(open(pf,encoding='utf-8'))['cells'];idx={f"{c['model']}|L{c['L']}|{c['readout']}":c for c in cells}
        A['prognozy']=[dict(cell=k,prognoza=v,wynik={x:idx[k].get(x) for x in('testable','R','P','U','fit_choice')} if k in idx else None) for k,v in PG.items()]
        ok=[(PG[k],idx[k]) for k in PG if k in idx and idx[k]['testable']]   # rec. Fable M6: Brier tylko na komorkach testowalnych; reszta liczona osobno
        A['prognozy_ocena']=dict(n=len(ok),nietestowalne=len([k for k in PG if k in idx and not idx[k]['testable']]),niepoliczone=len([k for k in PG if k not in idx]),
            brier={x:(float(np.mean([(p['p_'+x]-float(c[x]))**2 for p,c in ok])) if ok else None) for x in('R','P','U')},
            brier_capital={x:(float(np.mean([(p['p_'+x]-float(c[x]))**2 for p,c in ok if c['readout']=='capital'])) if any(c['readout']=='capital' for p,c in ok) else None) for x in('R','P','U')},
            zgodnosc_wyboru=float(np.mean([p['fit_choice_pred'][d]==c['fit_choice'][d] for p,c in ok for d in('0.05','1.0')])) if ok else None)
    save_json(out_path,A);return A

# ------------------------------------------------------------------ testy
def selftest():
    """bez modelu: rekordy (struktura, rozlacznosc FIT/TEST, liczby), odczyt per rekord (sztuczny S), atomowy zapis/wznowienie, werdykty."""
    import torch
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODELS/'gemma-3-270m');single=lambda t:len(tok.encode(t,add_special_tokens=False))==1
    for rd in READOUTS:
        F,T=task_records(rd,'FIT',single),task_records(rd,'TEST',single)
        assert len(F)==128 and len(T)==256,(rd,len(F),len(T))
        assert not {r['block'] for r in F}&{r['block'] for r in T},rd
        lex=lambda R:{w for r in R for u in r['lex'] for w in u.split('|')};assert not lex(F)&lex(T),rd   # rec. Fable H2: takze atraktory
        for X in(F,T):assert len({(r['text'],r['donor']) for r in X})==len(X),('duplikaty',rd)   # rec. Fable H1
        if rd=='capital':
            from collections import Counter;cc=Counter(w for r in T for w in r['lex']);assert max(cc.values())<=4*math.ceil(2*64/26),cc
        for r in F+T:assert r['text']!=r['donor'] and r['exp'] in(1,-1) and single(r['pos']) and single(r['neg']),(rd,r)
        g={};[g.setdefault(r['tpl']+'|'+r['dir'],0) for r in T];assert len(g)>=2,rd
        print('rekordy',rd,len(F),len(T),T[0]['text'],'->',T[0]['donor'],T[0]['pos'],T[0]['neg'])
    class FS:
        def tid(s,t):return (dict(a=0,b=1,c=2)[t],1)
        def logits(s,hh,toks):return hh[:,toks]
    R=[dict(pos='a',neg='b'),dict(pos='c',neg='a')];hh=torch.tensor([[1.,5,9],[2,3,7]])
    assert np.allclose(make_readout(R)(FS(),hh),[1-5,7-2])
    with tempfile.TemporaryDirectory() as td:
        D=Path(td);write_unit(D,'k1',dict(a=1));assert unit_ok(D,'k1') and not unit_ok(D,'k2');(D/'k2.json').write_text('{"a":',encoding='utf-8');assert not unit_ok(D,'k2')
        assert not list(D.glob('*.tmp'));D=D/'cells'
        rng=np.random.default_rng(0)
        for m,L,rd,good in(('gemma-3-270m',15,'pronoun',True),('gemma-2-2b',22,'sva',True),('gemma-3-1b-pt',13,'ioi',False)):
            nat={c:rng.standard_normal(64)*2 for c in DOSES}
            for c in DOSES:
                eT=(0.05 if c<0.2 else 0.5) if good else 0.5;eC=(0.5 if c<0.2 else 0.05) if good else 0.5
                y=dict(native=nat[c],taylor=nat[c]+eT*rng.standard_normal(64)*(1 if good else 0.1),tc=nat[c]+eC*rng.standard_normal(64),ridge=nat[c]*0.5,zero=0*nat[c])
                write_unit(D,ukey(m,L,rd,c),dict(key='x',model=m,L=L,readout=rd,dose=c,testable=True,native_acc=0.9,y={k:v.tolist() for k,v in y.items()},blocks=[str(i//4) for i in range(64)],perm_mse=list(rng.random(32)),fit_rel_rms={k:rel_rms(y[k],y['native']) for k in METHODS}))
        A=analyze([D],D/'a.json',B=199);cs={(c['model'],c['readout']):c for c in A['cells']}
        assert cs[('gemma-3-270m','pronoun')]['R'] and cs[('gemma-2-2b','sva')]['R'] and not cs[('gemma-3-1b-pt','ioi')]['R'],A['cells']
        assert A['verdict']['R']['werdykt']=='NIEROZSTRZYGNIĘTE' and A['verdict']['R']['n_testowalne']==3
        g=cs[('gemma-3-270m','pronoun')];assert g['fit_choice']['0.05']=='taylor' and g['fit_choice']['1.0']=='tc',g['fit_choice']
        assert cs[('gemma-3-1b-pt','ioi')]['R_cls'] in('PRZEGRANA','BRAK_MOCY')
    mk=lambda m,rd,R,cl=None:dict(model=m,L=0,readout=rd,testable=True,R=R,R_cls=cl or('TAK' if R else 'PRZEGRANA'))
    c12=[mk('gemma-3-x',rd,True) for rd in('sva','ioi')]*4+[mk('gemma-3-x','pronoun',False)]*4
    assert verdict(c12)['werdykt']=='NIEROZSTRZYGNIĘTE'   # 8/12 >= 0,6 ale tylko 1 rodzina
    c12b=c12[:7]+[mk('gemma-2-x','capital',True)]+c12[8:];assert verdict(c12b)['werdykt']=='WSPARTE',verdict(c12b)
    assert verdict([mk('gemma-3-x','sva',False)]*10+[mk('gemma-3-x','sva',True)]*3)['werdykt']=='OBALONE (jako reguła ogólna)'
    assert verdict([mk('gemma-3-x','sva',True)]*11)['werdykt']=='NIEROZSTRZYGNIĘTE'
    assert verdict([mk('gemma-3-x','sva',False,'BRAK_MOCY')]*10+[mk('gemma-3-x','sva',True)]*3)['werdykt']=='NIEROZSTRZYGNIĘTE'   # brak mocy != obalenie
    v=verdict([mk('gemma-3-x','sva',True)]*12+[dict(model='m',L=0,readout='ioi',testable=False,why='G3')],13);assert v['N_zaplanowane']==13 and v['nietestowalne']==1
    print('SELFTEST PASS')

def smoke(D):
    """realny maly bieg: gemma-3-270m L15, 16 rekordow, odczyty sva+ioi, dawki 0.05/1.0 -> D (nie katalog wynikow)."""
    import torch;torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','2')));lowprio()
    m,L,tc=SITES[1][2];S=Stream(m);P=Patcher(S);site=XB.Site(S,L,tc);PR=Progress(D/'log.txt',4);PR.note=lambda x:print(x,flush=True);t=time.time()
    for rd in('sva','ioi'):run_cell(P,site,rd,D,PR,limit=16,doses=(0.05,1.0))
    for p in D.glob('*.json'):
        r=json.load(open(p));print(p.name,r['testable'],r.get('why'),'acc',r.get('native_acc'),'equiv',r.get('equiv'),'n',r.get('n'),
              'FIT:',{k:round(v,3) for k,v in r.get('fit_rel_rms',{}).items()},'TEST y len',len(r.get('y',{}).get('native',[])))   # TEST liczb nie drukujemy (PREREG §10)
    print('SMOKE OK',round(time.time()-t,1),'s')

def main():
    a=argparse.ArgumentParser();a.add_argument('--run',action='store_true');a.add_argument('--tier',type=int,default=1)
    a.add_argument('--selftest',action='store_true');a.add_argument('--smoke');a.add_argument('--analyze',action='store_true');A=a.parse_args()
    if A.selftest:return selftest()
    if A.smoke:D=Path(A.smoke);D.mkdir(parents=True,exist_ok=True);return smoke(D)
    if A.analyze:
        r=analyze([H/f'units_T{t}' for t in(1,2) if (H/f'units_T{t}').exists()],H/'result.json',N_planned=sum(len(v) for v in SITES.values())*len(READOUTS));print(json.dumps(r['verdict'],ensure_ascii=False,indent=1));return
    if A.run:
        if not (H/'FROZEN.json').exists():raise SystemExit('brak FROZEN.json')
        lowprio();D=H/f'units_T{A.tier}';D.mkdir(exist_ok=True);total=len(SITES[A.tier])*len(READOUTS)*len(DOSES)
        PR=Progress(H/f'log_T{A.tier}.txt',total);PR.done=len([p for p in D.glob('*.json') if unit_ok(D,p.stem)]);PR.t0=time.time()
        done0=PR.done
        class PR2:   # ETA liczone od jednostek zrobionych w TYM biegu (wznowienie nie zaniza ETA)
            def note(s,what):line=f"{time.strftime('%F %T')} {what}";print(line,flush=True);open(PR.log,'a',encoding='utf-8').write(line+'\n')
            def step(s,what):PR.done+=1;el=time.time()-PR.t0;nd=PR.done-done0;eta=el/nd*(total-PR.done);line=f"{time.strftime('%F %T')} {what}: {PR.done}/{total} ({100*PR.done/total:.0f}%), ETA {eta/60:.0f} min";print(line,flush=True);open(PR.log,'a',encoding='utf-8').write(line+'\n')
        for m,L,tc in SITES[A.tier]:
            if all(unit_ok(D,ukey(m,L,rd,c)) for rd in READOUTS for c in DOSES):continue
            S=Stream(m);P=Patcher(S);site=XB.Site(S,L,tc)
            for rd in READOUTS:run_cell(P,site,rd,D,PR2())
            del S,P,site;import gc;gc.collect()   # rec. Fable L11
        r=analyze([D],H/f'result_T{A.tier}.json',N_planned=len(SITES[A.tier])*len(READOUTS));print(json.dumps(r['verdict'],ensure_ascii=False))
if __name__=='__main__':main()
