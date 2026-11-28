"""Wspolne narzedzia tanich testow 18.11: strumieniowanie warstw (jedna warstwa dekodera w RAM, fp32),
haki na wejsciu down_proj (zapis / zerowanie neuronow), metryki (AUC, bootstrap po blokach), zapis atomowy.
Model budowany na 'meta' (from_config), embedding i lm_head NIE sa materializowane: embedujemy tylko potrzebne wiersze,
logity liczymy tylko dla wybranych tokenow (z final_logit_softcapping, jesli jest).
Wagi: *.safetensors (mmap) albo pytorch_model.bin (torch.load mmap=True)."""
import json,os,sys,math,hashlib,time
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2]
MODELS=ROOT/'models'

def lowprio(threads=2):
    torch.set_num_threads(threads)
    try:
        import psutil;psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception as e:print('nice failed',e,flush=True)

def save_json(p,obj):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=1,ensure_ascii=False),encoding='utf-8');os.replace(tmp,p)

class Weights:
    def __init__(s,d,prefer_bin=False):
        d=Path(d);s.st={};s.bin=None
        sts=sorted(d.glob('*.safetensors'))
        if sts and not (prefer_bin and (d/'pytorch_model.bin').exists()):
            from safetensors import safe_open
            for f in sts:
                h=safe_open(str(f),'pt')
                for k in h.keys():s.st[k]=h
        else:
            s.bin=torch.load(str(d/'pytorch_model.bin'),map_location='cpu',mmap=True,weights_only=True)
    def keys(s):return list(s.st) if s.st else list(s.bin)
    def get(s,k):return (s.st[k].get_tensor(k) if s.st else s.bin[k]).float()
    def rows(s,k,idx):
        if s.st:return torch.stack([s.st[k].get_slice(k)[i:i+1][0] for i in idx]).float()
        return s.bin[k][list(idx)].float()
    def has(s,k):return k in (s.st if s.st else s.bin)

class Stream:
    """Model strumieniowany. forward(texts) -> final hidden (po final norm) na ostatnim tokenie (+opcjonalnie wszystkie)."""
    def __init__(s,name,prefer_bin=False,n_layers=None):
        from transformers import AutoConfig,AutoTokenizer,AutoModelForCausalLM
        s.name=name;s.dir=MODELS/name
        s.cfg=AutoConfig.from_pretrained(s.dir);s.cfg._attn_implementation='eager'
        if n_layers:s.cfg.num_hidden_layers=n_layers
        s.tok=AutoTokenizer.from_pretrained(s.dir)
        if s.tok.pad_token_id is None:s.tok.pad_token=s.tok.eos_token
        s.tok.padding_side='left'
        with torch.device('meta'):s.M=AutoModelForCausalLM.from_config(s.cfg,attn_implementation='eager',torch_dtype=torch.float32)
        s.base=s.M.model;s.W=Weights(s.dir,prefer_bin)
        ks=s.W.keys();s.pre='model.' if any(k.startswith('model.layers.') for k in ks) else ''
        emb=s.base.embed_tokens;s.embed_scale=float(getattr(emb,'scalar_embed_scale',1.0))
        s.base.norm.to_empty(device='cpu');s.base.norm.load_state_dict({k:s.W.get(s.pre+'norm.'+k) for k,_ in s.base.norm.state_dict().items()})
        for n,m in list(s.base.named_children()):
            if 'rotary' in n:setattr(s.base,n,type(m)(config=s.cfg))
        s.tied=not s.W.has('lm_head.weight')
        s.L=len(s.base.layers);s.I=s.cfg.intermediate_size;s.softcap=getattr(s.cfg,'final_logit_softcapping',None)
        s.hooks=[]
        for i,l in enumerate(s.base.layers):
            l.register_forward_pre_hook(s._mk_load(i));l.register_forward_hook(s._mk_free(i))
            l.mlp.down_proj.register_forward_pre_hook(s._mk_down(i))
        s.capture=None;s.zero={};s.zero_all_pos=False;s.cap_pos=None
    def _mk_load(s,i):
        def f(mod,args):
            mod.to_empty(device='cpu');p=f'{s.pre}layers.{i}.'
            mod.load_state_dict({k:s.W.get(p+k) for k in mod.state_dict()},strict=True)
        return f
    def _mk_free(s,i):
        def f(mod,args,out):mod.to('meta')
        return f
    def _mk_down(s,i):
        def f(mod,args):
            x=args[0]
            if s.capture is not None:s.capture(i,x)
            zr=getattr(s,'zero_rows',{})
            if i in zr:
                x=x.clone();r,n=zr[i];x[r,-1,n]=0;return (x,)
            if i in s.zero:
                x=x.clone()
                if s.zero_all_pos:x[:,:,s.zero[i]]=0
                else:x[:,-1,s.zero[i]]=0
                return (x,)
        return f
    def head(s,tok_ids):
        return s.W.rows('model.embed_tokens.weight' if s.tied else 'lm_head.weight',tok_ids)
    def encode(s,texts):
        enc=s.tok(texts,return_tensors='pt',padding=True,add_special_tokens=True)
        return enc['input_ids'],enc['attention_mask']
    @torch.no_grad()
    def forward(s,texts,bs=64,all_tokens=False):
        outs=[]
        for b in range(0,len(texts),bs):
            ids,am=s.encode(texts[b:b+bs])
            uniq=sorted(set(ids.flatten().tolist()));E=s.W.rows(s.pre+'embed_tokens.weight',uniq);pos={t:j for j,t in enumerate(uniq)}
            x=E[torch.tensor([[pos[t] for t in r] for r in ids.tolist()])]*s.embed_scale
            pid=(am.cumsum(-1)-1).clamp(min=0)
            h=s.base(inputs_embeds=x,attention_mask=am,position_ids=pid,use_cache=False).last_hidden_state
            outs.append(h if all_tokens else h[:,-1])
        return outs if all_tokens else torch.cat(outs)
    def logits(s,h,tok_ids):
        z=h@s.head(tok_ids).T
        if s.softcap:z=torch.tanh(z/s.softcap)*s.softcap
        return z
    def tid(s,t):
        i=s.tok.encode(t,add_special_tokens=False);return i[0],len(i)

def auc(sc,y):
    sc=np.asarray(sc,float);y=np.asarray(y,int);p,n=sc[y==1],sc[y==0]
    if not len(p) or not len(n):return None
    from scipy.stats import rankdata
    r=rankdata(np.concatenate([p,n]));return float((r[:len(p)].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(n)))
def offset(d,y):
    """srodek miedzy srednimi klas (Yes-No): >0 = model skrzywiony ku Yes."""
    d=np.asarray(d,float);y=np.asarray(y,int);return float((d[y==1].mean()+d[y==0].mean())/2)
def block_boot(fn,blocks,B=2000,seed=0):
    """fn(idx)->float; resampling blokow z powtorzeniami."""
    rng=np.random.default_rng(seed);ub=sorted(set(blocks));bi={b:np.where(np.array(blocks)==b)[0] for b in ub};v=[]
    for _ in range(B):
        idx=np.concatenate([bi[b] for b in rng.choice(ub,len(ub))]);r=fn(idx)
        if r is not None and np.isfinite(r):v.append(r)
    v=np.array(v);return dict(lo=float(np.percentile(v,2.5)),hi=float(np.percentile(v,97.5)),n=len(v))
def hsplit(b):return 'FIT' if int(hashlib.md5(b.encode()).hexdigest(),16)%2==0 else 'TEST'

def yesno_rows():
    """Bateria tak/nie labu (atlas.tasks OBJ x PAIRS + FRESH_OBJ z atlas.yesno_massive), 3 szablony: T0 yes, T1neg no, T2other no."""
    sys.path.insert(0,str(ROOT))
    from atlas.tasks import PAIRS,OBJ
    FRESH=['kettle','drawer','ladder','basket'];R=[]
    for o in OBJ+FRESH:
        for x,y in PAIRS:
            R+=[dict(block=o,q=f'Statement: The {o} is {x}.\nQuestion: Is the {o} {x}?',y=1,tpl='T0'),
                dict(block=o,q=f'Statement: The {o} is not {x}.\nQuestion: Is the {o} {x}?',y=0,tpl='T1neg'),
                dict(block=o,q=f'Statement: The {o} is {x}.\nQuestion: Is the {o} {y}?',y=0,tpl='T2other')]
    return R

# ---------------------------------------------------------------- 18.11 wieczor: wznowienie od warstwy (cache wejscia warstwy) + batch wariantow
@torch.no_grad()
def prep(S,texts):
    ids,am=S.encode(texts);uniq=sorted(set(ids.flatten().tolist()));E=S.W.rows(S.pre+'embed_tokens.weight',uniq);pos={t:j for j,t in enumerate(uniq)}
    x=E[torch.tensor([[pos[t] for t in r] for r in ids.tolist()])]*S.embed_scale;pid=(am.cumsum(-1)-1).clamp(min=0);return x,am,pid
@torch.no_grad()
def base_with_cache(S,texts,layers):
    """jedno przejscie bazowe; zwraca final hidden ostatniego tokenu, cache wejscia warstw `layers`, aktywacje down_proj (ost. token) w tych warstwach"""
    x,am,pid=prep(S,texts);cache={};acts={}
    hs=[S.base.layers[l].register_forward_pre_hook(lambda m,a,l=l:cache.__setitem__(l,a[0].clone())) for l in layers]
    S.capture=lambda i,a:acts.__setitem__(i,a[:,-1].clone()) if i in layers else None
    h=S.base(inputs_embeds=x,attention_mask=am,position_ids=pid,use_cache=False).last_hidden_state[:,-1]
    S.capture=None
    for k in hs:k.remove()
    return h,cache,acts,(am,pid)
@torch.no_grad()
def run_from(S,l,h_in,ampid,neurons,max_rows=432):
    """warianty: dla kazdego neuronu n (warstwa l) zero na ostatnim tokenie; liczone od warstwy l w gore, warianty zbatchowane.
    zwraca [len(neurons), B, hidden] final hidden ostatniego tokenu"""
    am,pid=ampid;B=h_in.shape[0];orig=S.base.layers;outs=[];lt=None
    per=max(1,max_rows//B)
    try:
        S.base.layers=torch.nn.ModuleList(list(orig)[l:])
        lt=getattr(S.base.config,'layer_types',None)
        if lt is not None:S.base.config.layer_types=list(lt)[l:]   # petla HF indeksuje layer_types[i] wzgledem poczatku listy
        for c in range(0,len(neurons),per):
            ch=neurons[c:c+per];V=len(ch)
            X=h_in.repeat(V,1,1);rows=torch.arange(V*B);nn_=torch.tensor(ch).repeat_interleave(B)
            S.zero_rows={l:(rows,nn_)}
            h=S.base(inputs_embeds=X,attention_mask=am.repeat(V,1),position_ids=pid.repeat(V,1),use_cache=False).last_hidden_state[:,-1]
            outs.append(h.view(V,B,-1))
    finally:
        S.base.layers=orig;S.zero_rows={}
        if lt is not None:S.base.config.layer_types=lt
    return torch.cat(outs)
