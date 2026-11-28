"""Wspolna biblioteka testow rozszerzajacych 19.11 (ext_numchain / ext_A / ext_B). Kopia identyczna w trzech katalogach (sha w STAN.md).
Opiera sie na analysis/cheap_tests_20261118/common.py (Stream: strumieniowanie warstw fp32, meta-model).
Dodaje: (1) haki patch/record na wejsciu down_proj (neuron SwiGLU, ostatni token), (2) haki na wyjsciu MLP (dodanie wektora do wyjscia
podwarstwy MLP na ostatnim tokenie; Gemma2/3: po post_feedforward_layernorm), (3) haki na wejsciu MLP (z = wyjscie pre-MLP norm; podmiana),
(4) run_from_patch (klucze haków = BEZWZGLĘDNY numer warstwy; poprawka K1 recenzji Opus 19.11): warianty zbatchowane liczone od warstwy l, (5) baterie zdan, (6) metryki + bootstrap blokowy + test znakow.
Nic tu nie uruchamia modelu przy imporcie. selftest(): czysta logika (numpy/torch, bez modelu)."""
import sys,json,math,time,hashlib,itertools
from pathlib import Path
import numpy as np,torch
CT=Path(__file__).resolve().parents[1]/'cheap_tests_20261118';sys.path.insert(0,str(CT))
from common import Stream,save_json,lowprio,prep,ROOT,MODELS   # noqa

# ------------------------------------------------------------------ haki
class Patcher:
    """Instaluje haki na wszystkich warstwach S. Stan ustawiany przed kazdym przejsciem:
    NPATCH[l]=(rows,neurons,values|None)  -> wejscie down_proj, ostatni token (None = zero)
    NREC[l]=LongTensor neuronow           -> NOUT[l]=[B,k] wartosci wejscia down_proj (po patchu) na ostatnim tokenie
    MADD[l]=Tensor[B,H]                   -> dodaj do wyjscia podwarstwy MLP na ostatnim tokenie
    MREC=set(l)                           -> MOUT[l]=[B,H] wyjscie podwarstwy MLP (ost. token); ZOUT[l]=wejscie MLP (z)
    ZSET[l]=Tensor[B,H]                   -> zastap wejscie MLP (z) na ostatnim tokenie"""
    def __init__(s,S):
        s.S=S;s.clear()
        for i,l in enumerate(S.base.layers):
            l.mlp.down_proj.register_forward_pre_hook(s._down(i))
            post=getattr(l,'post_feedforward_layernorm',None)
            (post if post is not None else l.mlp).register_forward_hook(s._mout(i))
            pre=getattr(l,'pre_feedforward_layernorm',None) or getattr(l,'post_attention_layernorm')
            pre.register_forward_hook(s._zin(i))
    def clear(s):
        s.NPATCH={};s.NREC={};s.NOUT={};s.MADD={};s.MREC=set();s.MOUT={};s.ZOUT={};s.ZSET={}
    def _down(s,i):
        def f(mod,args):
            x=args[0]
            if i in s.NPATCH:
                x=x.clone();r,n,v=s.NPATCH[i];x[r,-1,n]=0 if v is None else v.to(x.dtype)
            if i in s.NREC:s.NOUT[i]=x[:,-1][:,s.NREC[i]].clone()
            return (x,) if i in s.NPATCH else None
        return f
    def _mout(s,i):
        def f(mod,args,out):
            if i in s.MADD:out=out.clone();out[:,-1]+=s.MADD[i].to(out.dtype)
            if i in s.MREC:s.MOUT[i]=out[:,-1].clone()
            return out
        return f
    def _zin(s,i):
        def f(mod,args,out):
            if i in s.ZSET:out=out.clone();out[:,-1]=s.ZSET[i].to(out.dtype)
            if i in s.MREC:s.ZOUT[i]=out[:,-1].clone()
            return out
        return f

@torch.no_grad()
def layer_inputs(S,texts,layers):
    """jedno przejscie bazowe: final hidden (ost. token), wejscie warstw `layers` (pelne sekwencje), (am,pid)"""
    x,am,pid=prep(S,texts);cache={}
    hs=[S.base.layers[l].register_forward_pre_hook(lambda m,a,l=l:cache.__setitem__(l,a[0].clone())) for l in layers]
    try:h=S.base(inputs_embeds=x,attention_mask=am,position_ids=pid,use_cache=False).last_hidden_state[:,-1]
    finally:
        for k in hs:k.remove()
    return h,cache,(am,pid)

@torch.no_grad()
def run_from_patch(P,l,h_in,ampid,variants,max_rows=256,rec=None,mrec=None):
    """variants: lista slownikow {'n':{layer:(neuron,values[B]|None)}, 'm':{layer:Tensor[B,H]}, 'z':{layer:Tensor[B,H]}}.
    Liczone od warstwy l (h_in = wejscie warstwy l, pelne sekwencje). Zwraca final hidden [V,B,H] (+ NOUT/MOUT per wariant, jesli rec/mrec)."""
    S=P.S;am,pid=ampid;B=h_in.shape[0];orig=S.base.layers;lt=getattr(S.base.config,'layer_types',None)
    per=max(1,max_rows//B);outs=[];recs=[];mrecs=[]
    try:
        S.base.layers=torch.nn.ModuleList(list(orig)[l:])
        if lt is not None:S.base.config.layer_types=list(lt)[l:]
        for c in range(0,len(variants),per):
            ch=variants[c:c+per];V=len(ch);P.clear();rows=torch.arange(B)
            npl={};mpl={};zpl={}
            for vi,v in enumerate(ch):
                for L,(n,val) in v.get('n',{}).items():npl.setdefault(L,[]).append((rows+vi*B,torch.full((B,),int(n)),val))
                for L,t in v.get('m',{}).items():mpl.setdefault(L,{})[vi]=t
                for L,t in v.get('z',{}).items():zpl.setdefault(L,{})[vi]=t
            for L,lst in npl.items():
                r=torch.cat([a for a,_,_ in lst]);n=torch.cat([b for _,b,_ in lst])
                vals=None if all(v is None for *_,v in lst) else torch.cat([torch.zeros(B) if v is None else v for *_,v in lst])
                if vals is not None and any(v is None for *_,v in lst):raise ValueError('mieszane zero/wartosc w jednej warstwie: rozdziel warianty')
                P.NPATCH[L]=(r,n,vals)
            H=h_in.shape[-1]
            for L,d in mpl.items():
                T=torch.zeros(V*B,H)
                for vi,t in d.items():T[vi*B:(vi+1)*B]=t
                P.MADD[L]=T
            if zpl:
                for L,d in zpl.items():
                    raise NotImplementedError('ZSET w run_from_patch: uzyj z_patch_forward')
            if rec:P.NREC={L:torch.tensor(ns) for L,ns in rec.items()}
            if mrec:P.MREC=set(mrec)
            h=S.base(inputs_embeds=h_in.repeat(V,1,1),attention_mask=am.repeat(V,1),position_ids=pid.repeat(V,1),use_cache=False).last_hidden_state[:,-1]
            outs.append(h.view(V,B,-1))
            if rec:recs.append({L:P.NOUT[L].view(V,B,-1) for L in rec})
            if mrec:mrecs.append({L:torch.stack([P.MOUT[L].view(V,B,-1),P.ZOUT[L].view(V,B,-1)]) for L in mrec})
    finally:
        S.base.layers=orig;P.clear()
        if lt is not None:S.base.config.layer_types=lt
    H=torch.cat(outs)
    cat=lambda rs,d=0:{L:torch.cat([r[L] for r in rs],d) for L in rs[0]} if rs else None
    return H,cat(recs),cat(mrecs,1)   # mrecs[L] = [2(m,z),V,B,H]

class Progress:
    """postep %/ETA do pliku log (dopisywanie utf-8) i na stdout; wolac .step(opis) po kazdej zapisanej jednostce"""
    def __init__(s,log,total):s.log=Path(log);s.total=max(1,total);s.done=0;s.t0=time.time()
    def step(s,what,n=1):
        s.done+=n;el=time.time()-s.t0;eta=el/s.done*(s.total-s.done) if s.done else 0.0
        line=f"{time.strftime('%F %T')} {what}: {s.done}/{s.total} ({100*s.done/s.total:.0f}%), ETA {eta/60:.0f} min"
        print(line,flush=True)
        with open(s.log,'a',encoding='utf-8') as f:f.write(line+chr(10))

# ------------------------------------------------------------------ baterie
SUBJ=['teacher','farmer','driver','painter','singer','doctor','writer','pilot','baker','dancer','lawyer','player',
      'student','worker','builder','officer','visitor','neighbor','manager','soldier','climber','reporter','gardener','swimmer']
ATTR=['cabinet','window','tower','garden','ticket','bridge','engine','basket']
FRAMES=dict(PP='The {s} near the {a}',RC='The {s} that the {a} can see')
def plural(w):return w+'s'
def agreement_rows(lemmas,frames=('PP','RC'),attrs=ATTR):
    """blok = lemat podmiotu; 4 formy (liczba podmiotu x liczba atraktora); correct=' is' dla podmiotu sg.
    cong = liczba atraktora == liczba podmiotu."""
    R=[]
    for s in lemmas:
        for fr in frames:
            for a in attrs:
                for sn in('sg','pl'):
                    for an in('sg','pl'):
                        S_=s if sn=='sg' else plural(s);A_=a if an=='sg' else plural(a)
                        R.append(dict(block=s,frame=fr,attr=a,sn=sn,an=an,cong=int(sn==an),text=FRAMES[fr].format(s=S_,a=A_),
                                      correct=' is' if sn=='sg' else ' are',wrong=' are' if sn=='sg' else ' is'))
    return R
def donor_text(r):
    """ta sama rama i atraktor, odwrocona liczba podmiotu (jak E041/F1)"""
    sn='pl' if r['sn']=='sg' else 'sg';S_=r['block'] if sn=='sg' else plural(r['block']);A_=r['attr'] if r['an']=='sg' else plural(r['attr'])
    return FRAMES[r['frame']].format(s=S_,a=A_)

# ------------------------------------------------------------------ metryki
def rel_rms(pred,true):
    pred=np.asarray(pred,float);true=np.asarray(true,float);return float(np.sqrt(np.mean((pred-true)**2))/np.sqrt(np.mean(true**2)))
def block_ci(fn,blocks,B=9999,seed=0):
    rng=np.random.default_rng(seed);ub=sorted(set(blocks));bi={b:np.where(np.asarray(blocks)==b)[0] for b in ub};v=[]
    for _ in range(B):
        r=fn(np.concatenate([bi[ub[j]] for j in rng.choice(len(ub),len(ub))]))
        if r is not None and np.isfinite(r):v.append(r)
    v=np.asarray(v);return dict(lo=float(np.percentile(v,2.5)),hi=float(np.percentile(v,97.5)),n=int(len(v)))
def sign_perm_p(x,alt='less'):
    """dokladny test permutacji znakow sredniej (|x|<=20 wartosci); alt: 'less' -> H1 srednia<0"""
    x=np.asarray(x,float);obs=x.mean();cnt=0;tot=0
    for sg in itertools.product((1,-1),repeat=len(x)):
        m=(x*np.array(sg)).mean();tot+=1;cnt+=(m<=obs+1e-15) if alt=='less' else (abs(m)>=abs(obs)-1e-15)
    return cnt/tot
def bh(ps):
    ps=np.asarray(ps,float);n=len(ps);o=np.argsort(ps);q=np.empty(n);m=1.0
    for k,i in enumerate(o[::-1]):m=min(m,ps[i]*n/(n-k));q[i]=m
    return q
def ridge_fit(X,Y,lam):
    """centrowana ridge: zwraca (W,mx,my); pred = (x-mx)W+my"""
    mx=X.mean(0);my=Y.mean(0);Xc=X-mx;Yc=Y-my
    W=np.linalg.solve(Xc.T@Xc+lam*np.eye(X.shape[1]),Xc.T@Yc);return W,mx,my
def ridge_pred(m,X):W,mx,my=m;return (X-mx)@W+my
def topk_space(D,k=8):
    """U: top-k prawe wektory singularne D (wiersze = odpowiedzi), bez centrowania (jak E036/E041)"""
    _,_,Vt=np.linalg.svd(np.asarray(D,float),full_matrices=False);return Vt[:k].T
def random_space(H,k,seed):
    q,_=np.linalg.qr(np.random.default_rng(seed).standard_normal((H,k)));return q

def selftest():
    rng=np.random.default_rng(0);ok={}
    # bateria
    R=agreement_rows(SUBJ[:2]);ok['battery']=len(R)==2*2*8*4 and sum(r['cong'] for r in R)==len(R)//2
    ok['donor']=donor_text(R[0])=='The teachers near the cabinet' and R[0]['correct']==' is'
    # rel_rms
    t=rng.standard_normal(100);ok['relrms0']=rel_rms(t,t)==0 and abs(rel_rms(np.zeros(100),t)-1)<1e-12
    # oracle: wewnatrz U naprawia blad w U, poza U - reszte
    H=16;U=random_space(H,3,1);D=rng.standard_normal((50,H));Pm=rng.standard_normal((50,H))
    ins=Pm+(D-Pm)@U@U.T;out=Pm+(D-Pm)@(np.eye(H)-U@U.T)
    ok['oracle_split']=np.allclose(ins+out-Pm,D) and np.allclose((ins-D)@U,0) and np.allclose((out-D)@(np.eye(H)-U@U.T),0)
    # ridge odzyskuje mape liniowa
    X=rng.standard_normal((200,5));Wt=rng.standard_normal((5,4));Y=X@Wt+3;m=ridge_fit(X,Y,1e-6);ok['ridge']=np.allclose(ridge_pred(m,X),Y,atol=1e-6)
    # topk_space
    Dl=rng.standard_normal((40,2))@rng.standard_normal((2,H));Uk=topk_space(Dl,2);ok['svd_span']=np.allclose(Dl@Uk@Uk.T,Dl,atol=1e-8)
    # bootstrap / test znakow / BH
    ci=block_ci(lambda i:float(np.mean(t[i])),[i//10 for i in range(100)],B=500);ok['boot']=ci['lo']<t.mean()<ci['hi']
    ok['signperm']=abs(sign_perm_p(-np.ones(12))-1/4096)<1e-12 and sign_perm_p(np.ones(6))==1.0
    q=bh([0.01,0.04,0.03,0.5]);ok['bh']=bool(np.allclose(q,[0.04,0.04*4/3,0.04*4/3,0.5]))
    ok={k:bool(v) for k,v in ok.items()};print(json.dumps(ok));assert all(ok.values()),ok;return ok
if __name__=='__main__':selftest()
