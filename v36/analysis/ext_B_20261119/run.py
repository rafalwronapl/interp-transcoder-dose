"""EXT-B (PREREG.md w tym katalogu). Zaleznosc wiernosci transkoder vs Taylor od dawki w drugiej generacji Gemmy (gemma-2-2b, Gemma Scope v1,
L22, 16k, l0=68; plik na dysku) + MOCNIEJSZY NULL dla tezy "blad transkodera jest korzystnie zorientowany" (zarzut z maila 77: izotropowy
losowy kierunek tej samej normy to slaby null; Lee i Heimersheim 2024). Null stosowany tez do artefaktu z artykulu (B0: gemma-3-270m L15,
models/ab_gs2_270m_l15), na NOWYCH blokach (nie zapieczetowana kohorta). NIE uruchamiac przed FROZEN.json.
Interwencja (operator pelny): z_c = z + c*(z_dawcy - z) na wejsciu MLP warstwy L (wyjscie pre-MLP norm), ostatni token; dawki 0.05..2.
Predyktory zmiany wyjscia podwarstwy MLP (po post-FFN norm): natywny Δ, Taylor (JVP natywnego f w z), transkoder T(z_c)-T(z),
ridge (FIT, per szablon x dawka, lambda .01, wejscie skalowane globalnym RMS), zero. Odczyt: logit(' she')-logit(' he') przez natywna reszte.
Tryby: --selftest | --pilot MODEL | --run MODEL"""
import sys,json,time,argparse,re
from pathlib import Path
import numpy as np,torch
H=Path(__file__).parent;sys.path.insert(0,str(H))
from extlib import *
CFG={'gemma-2-2b':dict(L=22,tc=MODELS/'gemma_scope/gemma-2-2b/layer_22/width_16k/average_l0_68/params.npz'),
     'gemma-3-270m':dict(L=15,tc=MODELS/'ab_gs2_270m_l15/params.safetensors')}
DOSES=(0.05,0.1,0.25,0.5,1.0,2.0);NULL_DOSES=(0.05,1.0);KDRAW=32;NFIT=32;NTEST=64;SEED=20261119
GATE_TXT=["The history of the city goes back to the Roman period, when a small fort was built on the river bank to guard the crossing.",
     "In mathematics, a prime number is a natural number greater than one that has no positive divisors other than one and itself.",
     "She opened the door slowly and looked around the empty room, wondering where everyone had gone after the party ended.",
     "def add(a, b):\n    return a + b\n\nprint(add(2, 3))  # prints 5"]   # ANEKS_FVU_TEKST: te same teksty co fvu_check/fvu_gemma2_variants.py
FRAMES_B=dict(so='{n} was tired after the long trip, so',when='When {n} opened the old letter,')   # szablony z B (so/when)

def name_blocks():
    """pary (kobieta, mezczyzna) z puli kwalifikowanej labu, bez imion wystepujacych w korpusie B (corpus_v1.json); FIT i TEST rozlaczne"""
    pool=json.load(open(ROOT/'analysis/AB_confirmatory_execution_20261101/corpus/qualified_pools_v1.json',encoding='utf-8'))
    used=set(re.findall(r'[A-Z][a-z]+',(ROOT/'analysis/AB_confirmatory_execution_20261101/corpus/corpus_v1.json').read_text(encoding='utf-8')))
    rng=np.random.default_rng(SEED);f=[x for x in pool['female'] if x not in used];m=[x for x in pool['male'] if x not in used]
    f=list(rng.permutation(f)[:NFIT+NTEST]);m=list(rng.permutation(m)[:NFIT+NTEST]);B=[dict(block=f'{a}|{b}',F=a,M=b) for a,b in zip(f,m)]
    return B[:NFIT],B[NFIT:]
def records(blocks):
    """rekord = (blok, szablon, kierunek): odbiorca F -> dawca M (y oczekiwane maleje) i odwrotnie"""
    R=[]
    for b in blocks:
        for t,fr in FRAMES_B.items():
            R.append(dict(block=b['block'],tpl=t,dir='F2M',text=fr.format(n=b['F']),donor=fr.format(n=b['M'])))
            R.append(dict(block=b['block'],tpl=t,dir='M2F',text=fr.format(n=b['M']),donor=fr.format(n=b['F'])))
    return R

def load_tc(path):
    if str(path).endswith('.npz'):z=np.load(path);g=lambda k:torch.tensor(z[k],dtype=torch.float32);return dict(We=g('W_enc'),be=g('b_enc'),th=g('threshold'),Wd=g('W_dec'),bd=g('b_dec'))
    from safetensors import safe_open;h=safe_open(str(path),'pt');g=lambda k:h.get_tensor(k).float();return dict(We=g('w_enc'),be=g('b_enc'),th=g('threshold'),Wd=g('w_dec'),bd=g('b_dec'))
def tc_apply(T,x):
    pre=x@T['We']+T['be'];a=pre*(pre>T['th']);return a@T['Wd']+T['bd']

class Site:
    """warstwa L zaladowana na stale (kopia modulow mlp + post-FFN norm); f(z) natywne, JVP, transkoder z wybrana konwencja wejscia"""
    def __init__(s,S,L,tcpath):
        import copy
        s.S=S;s.L=L;lay=S.base.layers[L];p=f'{S.pre}layers.{L}.'
        s.mlp=copy.deepcopy(lay.mlp).to_empty(device='cpu');s.mlp.load_state_dict({k:S.W.get(p+'mlp.'+k) for k in s.mlp.state_dict()})
        s.post=copy.deepcopy(lay.post_feedforward_layernorm).to_empty(device='cpu');s.post.load_state_dict({k:S.W.get(p+'post_feedforward_layernorm.'+k) for k in s.post.state_dict()})
        for mod in list(s.mlp.modules())+list(s.post.modules()):mod._forward_hooks.clear();mod._forward_pre_hooks.clear()   # rec. Opus: deepcopy kopiuje haki
        s.gain=1+S.W.get(p+'pre_feedforward_layernorm.weight');s.gain_inv=torch.where(s.gain.abs()>1e-3,1/s.gain,torch.zeros_like(s.gain));s.n_dead=int((s.gain.abs()<=1e-3).sum());   # ANEKS_B0: kanaly z gain=0 (z w nich ==0) -> 0, zamiast asercji
        s.T=load_tc(tcpath);s.conv='with_gain'
    @torch.no_grad()
    def f(s,z):return s.post(s.mlp(z))
    def taylor(s,z,d):
        return torch.func.jvp(lambda u:s.post(s.mlp(u)),(z,),(d,))[1].detach()
    def tc(s,z):return tc_apply(s.T,z if s.conv=='with_gain' else z*s.gain_inv)
    @torch.no_grad()
    def fvu_text(s):
        """ANEKS_FVU_TEKST: (x,y) na wszystkich tokenach (bez BOS) zwyklego tekstu; x = wyjscie pre-FFN norm, y = wyjscie post-FFN norm warstwy L"""
        lay=s.S.base.layers[s.L];X,Y=[],[]
        h1=lay.pre_feedforward_layernorm.register_forward_hook(lambda m,i,o:X.append(o.detach().float()[0,1:]))
        h2=lay.post_feedforward_layernorm.register_forward_hook(lambda m,i,o:Y.append(o.detach().float()[0,1:]))
        try:
            for t in GATE_TXT:s.S.forward([t])
        finally:h1.remove();h2.remove()
        return torch.cat(X),torch.cat(Y)
    @torch.no_grad()
    def choose_conv(s,z):
        """regula zamrozona: konwencja wejscia = mniejsze FVU; ANEKS_FVU_TEKST (C 20.11): bramka i wybor na ZWYKLYM TEKSCIE (wszystkie tokeny,
        centrowane globalnie, jak fvu_check/fvu_gemma2_variants.py), prog 0.50 (ANEKS_FVU_TEKST_v2); FVU na ost. tokenie FIT B tylko opisowo"""
        X,Y=s.fvu_text();y=s.f(z);r={};rb={}
        for c in('with_gain','no_gain'):
            s.conv=c;r[c]=float(((s.tc(X)-Y)**2).sum()/((Y-Y.mean(0))**2).sum())
            e=s.tc(z)-y;rb[c]=dict(centered=float((e**2).sum()/((y-y.mean(0))**2).sum()),uncentered=float((e**2).sum()/(y**2).sum()))
        s.conv=min(r,key=r.get)
        if r[s.conv]>0.50:raise SystemExit(f'STOP: FVU transkodera (zwykly tekst) {r} > 0.50 - zla konwencja/plik')
        return dict(gate_text=r,n_text_tokens=int(len(X)),conv=s.conv,B_last_token_descr=rb)

def readout(S,h):
    i,j=S.tid(' she')[0],S.tid(' he')[0];z=S.logits(h,[i,j]);return (z[...,0]-z[...,1]).numpy()
@torch.no_grad()
def collect(P,site,R):
    S=P.S;L=site.L;_,cache,ampid=layer_inputs(S,[r['text'] for r in R],[L]);_,dc,dam=layer_inputs(S,[r['donor'] for r in R],[L])
    h0,_,mr=run_from_patch(P,L,cache[L],ampid,[{}],mrec=[L]);_,_,md=run_from_patch(P,L,dc[L],dam,[{}],mrec=[L])
    z=mr[L][1,0];zd=md[L][1,0];return dict(cache=cache[L],ampid=ampid,z=z,d=zd-z,base=readout(S,h0[0]),m0=mr[L][0,0])
def predictions(site,C,c):
    z,d=C['z'],C['d'];f0=site.f(z);N=site.f(z+c*d)-f0;Tay=site.taylor(z,c*d);TC=site.tc(z+c*d)-site.tc(z)
    return dict(native=N.numpy(),taylor=Tay.numpy(),tc=TC.numpy(),x=(c*d).numpy())
def ys(P,site,C,deltas,max_rows=256):
    Hh,_,_=run_from_patch(P,site.L,C['cache'],C['ampid'],[{'m':{site.L:torch.tensor(D,dtype=torch.float32)}} for D in deltas],max_rows=max_rows)
    return [readout(P.S,Hh[i])-C['base'] for i in range(len(deltas))]

def null_draws(e,kind,rng,K=KDRAW,cov_L=None,groups=None):
    """K zestawow zastepczych bledow, kazdy wiersz przeskalowany do ||e_i||.
    iso: izotropowy; cov: N(0,Σ) z Σ = kowariancja natywnych Δ (FIT, ta dawka) - 'cov-random' Lee i Heimersheim; perm: bledy transkodera
    innych rekordow tego samego szablonu i dawki (permutacja bez punktow stalych)"""
    n,h=e.shape;nr=np.linalg.norm(e,axis=1,keepdims=True);out=[]
    for k in range(K):
        if kind=='iso':g=rng.standard_normal((n,h))
        elif kind=='cov':g=rng.standard_normal((n,cov_L.shape[1]))@cov_L.T
        elif kind=='perm':
            g=np.empty_like(e)
            for gr in set(groups):
                idx=np.where(np.asarray(groups)==gr)[0];pi=idx.copy()
                while len(idx)>1 and np.any(pi==idx):pi=rng.permutation(idx)
                g[idx]=e[pi]
        out.append(g/np.linalg.norm(g,axis=1,keepdims=True)*nr)
    return out

def readout_grad(P,site,C,max_rows=64,at=None):
    """g_i = d odczyt / d (wyjscie podwarstwy MLP warstwy L, ost. token): autograd przez strumieniowany ogon (graf trzyma referencje wag
    po przeniesieniu modulu na meta). Wagi bez gradientu (hak ustawia requires_grad=False po zaladowaniu)."""
    S=P.S;L=site.L;am,pid=C['ampid'];B=C['cache'].shape[0];G=[];orig=S.base.layers;lt=getattr(S.base.config,'layer_types',None)
    def nograd(m,a):
        for q in m.parameters():q.requires_grad_(False)
    hk=[l.register_forward_pre_hook(nograd) for l in orig]
    try:
        S.base.layers=torch.nn.ModuleList(list(orig)[L:])
        if lt is not None:S.base.config.layer_types=list(lt)[L:]
        for b in range(0,B,max_rows):
            sl=slice(b,b+max_rows);n=C['cache'][sl].shape[0];dlt=(torch.zeros(n,C['cache'].shape[-1]) if at is None else torch.tensor(at[sl],dtype=torch.float32)).clone().requires_grad_(True)   # R2: at=natywny Δ -> g w punkcie spatchowanym
            P.clear();P.MADD[L]=dlt
            with torch.enable_grad():
                h=S.base(inputs_embeds=C['cache'][sl],attention_mask=am[sl],position_ids=pid[sl],use_cache=False).last_hidden_state[:,-1]
                i,j=S.tid(' she')[0],S.tid(' he')[0];z=S.logits(h,[i,j]);(z[:,0]-z[:,1]).sum().backward()
            G.append(dlt.grad.detach().numpy())
    finally:
        S.base.layers=orig;P.clear()
        if lt is not None:S.base.config.layer_types=lt
        for k in hk:k.remove()
    return np.concatenate(G)
def n4_draws(e,g,rng,K=KDRAW):
    """N4: zachowaj skladowa e wzdluz g_i, reszte zastap losowym kierunkiem ortogonalnym do g_i o tej samej normie"""
    gh=g/np.linalg.norm(g,axis=1,keepdims=True);a=(e*gh).sum(1,keepdims=True);r=e-a*gh;nr=np.linalg.norm(r,axis=1,keepdims=True);out=[]
    for _ in range(K):
        q=rng.standard_normal(e.shape);q-=(q*gh).sum(1,keepdims=True)*gh;out.append(a*gh+q/np.linalg.norm(q,axis=1,keepdims=True)*nr)
    return out
def lw_cov(X):
    """kowariancja Ledoit-Wolf (shrinkage do mu*I): pelny rzad przy n<<H (rec. Opus R1 A2 / R2)"""
    X=X-X.mean(0);n,p=X.shape;S=X.T@X/n;mu=np.trace(S)/p;G=X@X.T/n;s2=float((G**2).sum())
    d2=s2-2*mu*np.trace(S)+mu*mu*p;b2=min(d2,(float(((X**2).sum(1)**2).sum())/n-s2)/n);a=b2/d2 if d2>0 else 1.0
    return (1-a)*S+a*mu*np.eye(p)
def cos2(e,g):return ((e*g).sum(1)**2/((e**2).sum(1)*(g**2).sum(1)))
def prank(x,null):null=np.asarray(null);return float((1+(null<=x).sum())/(len(null)+1))

def fit_stage(P,site,out,path):
    if 'FIT' in out:return
    _,R=None,records(name_blocks()[0]);C=collect(P,site,R);conv=site.choose_conv(C['z'])
    F={};cov={}
    for c in DOSES:
        pr=predictions(site,C,c);rms=float(np.sqrt((pr['x']**2).mean()))
        for t in FRAMES_B:
            i=np.array([r['tpl']==t for r in R]);m=ridge_fit(pr['x'][i]/rms,pr['native'][i],0.01);F[f'{t}|{c}']=dict(W=m[0],mx=m[1],my=m[2],rms=rms)
        if c in NULL_DOSES:
            wa,Va=np.linalg.eigh(lw_cov(C['m0'].numpy()));cov[f'act_{c}']=Va*np.sqrt(np.clip(wa,0,None))   # N2: cov aktywacji MLP (cov-random), Ledoit-Wolf (R2: 128 wierszy -> rzad<=127 bez shrinkage)
            N=pr['native']-pr['native'].mean(0);w,V=np.linalg.eigh(N.T@N/(len(N)-1));w=np.clip(w,0,None);cov[c]=V*np.sqrt(w)
    np.savez(H/f'fit_{P.S.name}.npz',**{f'ridge_{k}_{q}':v[q] for k,v in F.items() for q in('W','mx','my')},**{f'rms_{k}':np.array(v['rms']) for k,v in F.items()},**{f'covL_{c}':v for c,v in cov.items()})
    out['FIT']=dict(conv=site.conv,fvu=conv,n=len(R));save_json(path,out)

def test_stage(P,site,out,path):
    Fz=np.load(H/f'fit_{P.S.name}.npz');site.conv=out['FIT']['conv'];R=records(name_blocks()[1]);C=collect(P,site,R);T=out.setdefault('TEST',{})
    PR=Progress(H/f'log_{P.S.name}.txt',len(DOSES)+7*len(NULL_DOSES));PR.done=sum(8 if float(k) in NULL_DOSES else 1 for k in T if not k.startswith('_'))
    grp=[r['tpl']+'|'+r['dir'] for r in R];tpl=np.array([r['tpl'] for r in R]);rng=np.random.default_rng(SEED+1)
    for c in DOSES:
        if str(c) in T:continue
        pr=predictions(site,C,c);rid=np.zeros_like(pr['native'])
        for t in FRAMES_B:
            i=tpl==t;k=f'{t}|{c}';rid[i]=ridge_pred((Fz[f'ridge_{k}_W'],Fz[f'ridge_{k}_mx'],Fz[f'ridge_{k}_my']),pr['x'][i]/float(Fz[f'rms_{k}']))
        names=['native','taylor','tc','ridge','zero'];D=[pr['native'],pr['taylor'],pr['tc'],rid,np.zeros_like(rid)]
        Y=dict(zip(names,ys(P,site,C,D)))
        rec=dict(y={k:v.tolist() for k,v in Y.items()},vec_mse={k:float(((d-pr['native'])**2).sum(1).mean()) for k,d in zip(names,D)})
        if c in NULL_DOSES:
            e=pr['tc']-pr['native'];NL={};NROW={};NC2={};G=readout_grad(P,site,C,at=pr['native']);rec['cos2_tc']=cos2(e,G).tolist();er=rid-pr['native'];rec['cos2_ridge']=cos2(er,G).tolist()
            for kind,cl in(('iso',None),('cov',Fz[f'covL_act_{c}']),('cov_delta',Fz[f'covL_{c}']),('perm',None)):
                dr=null_draws(e,'cov' if kind.startswith('cov') else kind,rng,cov_L=cl,groups=grp);yy=ys(P,site,C,[pr['native']+g for g in dr])
                NL[kind]=[float(np.mean((y-Y['native'])**2)) for y in yy];NROW[kind]=np.mean([(y-Y['native'])**2 for y in yy],0).tolist();NC2[kind]=[float(cos2(g,G).mean()) for g in dr]
            yy=ys(P,site,C,[pr['native']+g for g in n4_draws(e,G,rng)]);NL['n4']=[float(np.mean((y-Y['native'])**2)) for y in yy];NROW['n4']=np.mean([(y-Y['native'])**2 for y in yy],0).tolist()
            RN={}
            for kind in('iso','perm'):
                yy=ys(P,site,C,[pr['native']+g for g in null_draws(er,kind,rng,groups=grp)]);RN[kind]=[float(np.mean((y-Y['native'])**2)) for y in yy]
            rec['null_mse']=NL;rec['null_row_mse']=NROW;rec['null_cos2']=NC2;rec['ridge_null_mse']=RN
        T[str(c)]=rec;T['_blocks']=[r['block'] for r in R];save_json(path,out);PR.step(f'{P.S.name} dawka {c}',8 if c in NULL_DOSES else 1)

def analyze(out,path):
    T=out['TEST'];bl=T['_blocks'];yn=lambda c,k:np.array(T[str(c)]['y'][k])
    rr=lambda c,k,i=slice(None):rel_rms(yn(c,k)[i],yn(c,'native')[i])
    A={'rel_rms':{str(c):{k:rr(c,k) for k in('taylor','tc','ridge','zero')} for c in DOSES}}
    d=lambda c,a,b:block_ci(lambda i:rr(c,a,i)-rr(c,b,i),bl,B=4999)
    A['HB1_crossover']=dict(small=d(0.05,'taylor','tc'),large=d(1.0,'tc','taylor'));A['HB1']=bool(A['HB1_crossover']['small']['hi']<0 and A['HB1_crossover']['large']['hi']<0)
    A['HB2_vs_zero']=d(1.0,'tc','zero');A['HB2_vs_ridge']=d(1.0,'tc','ridge');A['HB2']=bool(A['HB2_vs_zero']['hi']<0 and A['HB2_vs_ridge']['hi']<0)
    H3={}
    for c in NULL_DOSES:
        mt=float(np.mean((yn(c,'tc')-yn(c,'native'))**2));NL=T[str(c)]['null_mse']
        H3[str(c)]=dict(tc_mse=mt,**{f'{k}_p05':float(np.percentile(v,5)) for k,v in NL.items()},**{f'{k}_median':float(np.median(v)) for k,v in NL.items()},
                        **{f'favorable_vs_{k}':bool(mt<np.percentile(v,5)) for k,v in NL.items()})
        R_=T[str(c)];e2=(yn(c,'tc')-yn(c,'native'))**2
        if 'null_row_mse' in R_:
            H3[str(c)]['p_rank']={k:prank(mt,v) for k,v in R_['null_mse'].items()}
            H3[str(c)]['boot_tc_minus_null']={k:block_ci(lambda i,k=k:float(e2[i].mean()-np.array(R_['null_row_mse'][k])[i].mean()),bl,B=4999) for k in R_['null_row_mse']}
            c2=float(np.mean(R_['cos2_tc']));H3[str(c)]['cos2_tc']=c2;H3[str(c)]['cos2_p_rank']={k:prank(c2,v) for k,v in R_['null_cos2'].items()}
            H3[str(c)]['tc_vs_n4_p_rank']=prank(mt,R_['null_mse']['n4'])
            mr=float(np.mean((yn(c,'ridge')-yn(c,'native'))**2));H3[str(c)]['ridge']=dict(mse=mr,cos2=float(np.mean(R_['cos2_ridge'])),p_rank={k:prank(mr,v) for k,v in R_['ridge_null_mse'].items()})
    A['HB3_null']=H3;f=H3['1.0']
    A['HB3_cos2']=('BLAD Z DALA OD KIERUNKU CZULEGO (cos2 p-ranga <=0.05 wobec iso,cov,perm)' if f.get('cos2_p_rank') and all(v<=0.05 for k,v in f['cos2_p_rank'].items() if k!='cov_delta') else 'cos2 nie odstaje od wszystkich nulli (albo brak danych)')
    # rec. Opus: iso jest najmniej szkodliwy -> 'TC<iso' to wymog minimalny; odpornosc = TC<p05 takze dla cov (aktywacje) i perm (szablon x kierunek); cov_delta opisowo
    A['HB3']=('BRAK KORZYSTNEJ ORIENTACJI wobec izotropowego -> usunac teze' if not f['favorable_vs_iso'] else
              ('ODPORNA (iso, cov, perm)' if f['favorable_vs_cov'] and f['favorable_vs_perm'] else
               'TYLKO CZESCIOWO: '+','.join(k for k in('cov','perm') if not f[f'favorable_vs_{k}'])+' nie przechodzi -> zawezic teze B v18'))
    out['analysis']=A;save_json(path,out);print(json.dumps(A,indent=1));return A

def pilot(model):
    lowprio();S=Stream(model);P=Patcher(S);site=Site(S,CFG[model]['L'],CFG[model]['tc']);R=records(name_blocks()[0])[:32];t0=time.time()
    C=collect(P,site,R);t1=time.time();pr=predictions(site,C,1.0);t2=time.time();yy=ys(P,site,C,[pr['native']]*8);t3=time.time()
    # rownowaznosc: wstawienie natywnego Δ == pelny forward z podmiana z na z+d (ZSET) na warstwie L
    P.clear();P.ZSET={site.L:C['z']+C['d']};hz=S.forward([r['text'] for r in R]);P.clear();eq=float(np.abs((readout(S,hz)-C['base'])-yy[0]).max())
    G=readout_grad(P,site,C);u=np.random.default_rng(0).standard_normal(G.shape);u*=0.01/np.linalg.norm(u,axis=1,keepdims=True)*np.linalg.norm(pr['native'],axis=1,keepdims=True)
    yp,ym=ys(P,site,C,[u,-u]);fd=(yp-ym)/2;lin=(G*u).sum(1);geq=float(np.abs(fd-lin).max()/(np.abs(lin).max()+1e-12))
    fvu=site.choose_conv(C['z']);per=(t3-t2)/8;nrec=len(records(name_blocks()[1]));nfit=len(records(name_blocks()[0]))
    eta=((nfit+nrec)/32*(t1-t0)+len(DOSES)*(nfit+nrec)/32*(t2-t1)+nrec/32*per*(5*len(DOSES)+(4+1+2)*KDRAW*len(NULL_DOSES)+3*len(NULL_DOSES)))/3600
    r=dict(model=model,collect_s=t1-t0,predict_s=t2-t1,readout_s_per_variant_32=per,equiv_insert_vs_zpatch=eq,grad_rel_err=geq,equiv_ok=bool(eq<2e-3 and geq<0.05),fvu=fvu,eta_h=eta)
    save_json(H/f'pilot_{model}.json',r);print(r)
def run(model):
    if not (H/'FROZEN.json').exists():raise SystemExit('brak FROZEN.json')
    if not (H/f'pilot_{model}.json').exists():pilot(model)   # pilot czasu = pierwszy krok
    pj=json.load(open(H/f'pilot_{model}.json'))
    if not pj['equiv_ok'] or pj['eta_h']>4.5:raise SystemExit(f'bramka pilota: {pj}')
    lowprio();path=H/f'result_{model}.json';out=json.load(open(path,encoding='utf-8')) if path.exists() else dict(model=model,started=time.strftime('%F %T'))
    S=Stream(model);P=Patcher(S);site=Site(S,CFG[model]['L'],CFG[model]['tc']);fit_stage(P,site,out,path);test_stage(P,site,out,path);analyze(out,path)
def selftest():
    import extlib;extlib.selftest();ok={};rng=np.random.default_rng(0)
    f,t=name_blocks();ok['blocks']=len(f)==NFIT and len(t)==NTEST and not {b['F'] for b in f}&{b['F'] for b in t}
    ok['records']=len(records(t))==NTEST*4
    e=rng.standard_normal((40,6));L_=np.linalg.cholesky(np.cov(rng.standard_normal((100,6)),rowvar=False)+1e-6*np.eye(6))
    for k in('iso','cov','perm'):
        dr=null_draws(e,k,rng,K=3,cov_L=L_,groups=['a']*20+['b']*20);ok['norm_'+k]=all(np.allclose(np.linalg.norm(g,axis=1),np.linalg.norm(e,axis=1)) for g in dr)
    dr=null_draws(e,'perm',rng,K=2,groups=['a']*20+['b']*20);ok['perm_derange']=all(not np.any(np.all(np.isclose(g,e),1)) for g in dr)
    g=rng.standard_normal((40,6));d4=n4_draws(e,g,rng,K=2);ok['n4']=all(np.allclose(cos2(x,g),cos2(e,g)) and np.allclose(np.linalg.norm(x,axis=1),np.linalg.norm(e,axis=1)) for x in d4)
    ok['prank']=prank(0.,[1,2,3])==0.25 and prank(5.,[1,2,3])==1.0
    # transkoder JumpReLU: prog
    T=dict(We=torch.eye(3),be=torch.zeros(3),th=torch.tensor([0.5,0.5,0.5]),Wd=torch.eye(3),bd=torch.zeros(3));ok['jumprelu']=torch.allclose(tc_apply(T,torch.tensor([[0.4,0.6,-1.]])),torch.tensor([[0.,0.6,0.]]))
    # analyze na syntetyku: tc trafny przy duzej dawce, Taylor przy malej; null wiekszy od tc
    Tt={'_blocks':[f'b{i//4}' for i in range(64)]}
    for c in DOSES:
        y=rng.standard_normal(64);big=c>=0.5
        Tt[str(c)]=dict(y=dict(native=y.tolist(),taylor=(y+(1.0 if big else 0.01)*rng.standard_normal(64)).tolist(),tc=(y+(0.05 if big else 1.0)*rng.standard_normal(64)).tolist(),
                         ridge=(y+0.5*rng.standard_normal(64)).tolist(),zero=np.zeros(64).tolist()))
        if c in NULL_DOSES:Tt[str(c)]['null_mse']={k:list(1+rng.random(32)) for k in('iso','cov','cov_delta','perm')}
    for c in NULL_DOSES:
        Tt[str(c)].update(null_row_mse={k:list(1+rng.random(64)) for k in Tt[str(c)]['null_mse']},cos2_tc=list(rng.random(64)*1e-4),cos2_ridge=list(rng.random(64)),
                          null_cos2={k:list(0.01+rng.random(32)*1e-3) for k in('iso','cov','cov_delta','perm')},ridge_null_mse={k:list(1+rng.random(32)) for k in('iso','perm')})
        Tt[str(c)]['null_mse']['n4']=list(1+rng.random(32))
    o=dict(TEST=Tt);tmp=H/'_st.json';A=analyze(o,tmp);ok['decide']=A['HB1'] and A['HB2'] and A['HB3'].startswith('ODPORNA') and A['HB3_cos2'].startswith('BLAD Z DALA')
    Tt['1.0']['null_mse']['perm']=list(rng.random(32)*1e-6);A=analyze(o,tmp);ok['decide_partial']=A['HB3'].startswith('TYLKO CZESCIOWO: perm')
    Tt['1.0']['null_mse']['iso']=list(rng.random(32)*1e-6);A=analyze(o,tmp);tmp.unlink();ok['decide_none']=A['HB3'].startswith('BRAK')
    X=rng.standard_normal((20,50));Sg=lw_cov(X);ok['lw_fullrank']=np.linalg.matrix_rank(Sg)==50 and np.allclose(Sg,Sg.T)
    # ANEKS_FVU_TEKST: bramka liczona na zwyklym tekscie (makieta warstwy; T = tozsamosc na no_gain -> FVU~0, wybor no_gain, PASS)
    class _L(torch.nn.Module):
        def __init__(m):super().__init__();m.pre_feedforward_layernorm=torch.nn.Identity();m.post_feedforward_layernorm=torch.nn.Identity()
    class _S:
        def __init__(m):m.base=type('b',(),{})();m.base.layers=[_L()]
        def forward(m,t):g=torch.randn(1,9,3,generator=torch.Generator().manual_seed(len(t[0])));m.base.layers[0].pre_feedforward_layernorm(g*2);m.base.layers[0].post_feedforward_layernorm(g)
    st=Site.__new__(Site);st.S=_S();st.L=0;st.gain=torch.full((3,),2.);st.gain_inv=1/st.gain;st.f=lambda z:z/2
    st.T=dict(We=torch.eye(3),be=torch.zeros(3),th=torch.full((3,),-1e9),Wd=torch.eye(3),bd=torch.zeros(3))
    rr=st.choose_conv(torch.randn(5,3));ok['fvu_gate_text']=rr['conv']=='no_gain' and rr['gate_text']['no_gain']<1e-9 and rr['n_text_tokens']==32
    st.T['Wd']=torch.zeros(3,3)
    try:st.choose_conv(torch.randn(5,3));ok['fvu_gate_stop']=False
    except SystemExit:ok['fvu_gate_stop']=True
    ok={k:bool(v) for k,v in ok.items()};print(json.dumps(ok));assert all(ok.values())
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--selftest',action='store_true');a.add_argument('--pilot');a.add_argument('--run');x=a.parse_args()
    if x.selftest:selftest()
    elif x.pilot:pilot(x.pilot)
    elif x.run:run(x.run)
