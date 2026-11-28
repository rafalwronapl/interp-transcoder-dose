"""B-WIDE Tier 3 (ANEKS_TIER3_20261123.md): 3. i 4. rodzina — Llama-3.2-1B i Qwen3-0.6B, publiczne transkodery circuit-tracer.
Reuzywa ZAMROZONY run.py B-WIDE (run_cell, task_records, analyze, verdict) i EXT-B (collect/predictions/ys) bez zmian.
Nowe tu: (1) adapter Site3 dla warstw bez post-FFN norm (Llama/Qwen: wyjscie podwarstwy MLP = mlp(z), z = post_attention_layernorm(r));
(2) transkoder circuit-tracer (ReLU, W_enc/W_dec [d_tc,d_model], Llama: wejscie hook_resid_mid = r PRZED norma + W_skip; Qwen: wejscie mlp.hook_in = z);
(3) selekcja warstwy per (model, odczyt) na FIT przed TEST (regula z gory: max mediany |Δy| natywnej przy c=1 wsrod kandydatow), SELEKCJA_T3.json;
(4) pobranie transkodera TYLKO dla wybranych warstw.
Operator ingerencji bez zmian: z_c = z + c(z_dawcy - z) na WEJSCIU MLP (po normie), ost. token; reszta (skip residualny) nietknieta.
Dla Llama TC dostaje r_c = s * u_c / rms(u_c), u_c = z_c / gain, s = rms(r odbiorcy) — przeciwobraz z_c w skali residualu odbiorcy
(dla c=0 i c=1 dokladnie r odbiorcy/dawcy w skali s; dla innych c z_c lezy POZA obrazem RMSNorm i norm(r_c) != z_c —
TC nie widzi skladowej radialnej; rec. Fable H2, ujawnione w ANEKS §3/§8, werdykt raportowany tez bez Llama).
Tryby: --selftest (bez modelu) | --adapter-test MODEL L [N] (maly zbior; G4, f==natywne m0, Taylor) | --select | --run | --analyze
NIE uruchamiac --select/--run przed FROZEN_T3.json."""
import sys,os,json,time,argparse,math,copy,importlib.util,tempfile,hashlib
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parents[1]
_sp=importlib.util.spec_from_file_location('bwide_run',H/'run.py');BW=importlib.util.module_from_spec(_sp);_sp.loader.exec_module(BW)   # zamrozony B-WIDE
XB=BW.XB;MODELS=BW.MODELS
from extlib import Stream,Patcher,lowprio,save_json,layer_inputs,run_from_patch
CT=MODELS/'circuit_tracer'
# model -> (repo transkodera, tryb wejscia TC, kandydaci warstw ~ {0,5;0,65;0,8;0,9} glebokosci, rozmiar pliku modelu = tozsamosc)
FAM3={'Llama-3.2-1B':dict(repo='mntss/transcoder-Llama-3.2-1B',rev='c37a82c1ec4cea30d424850d159b17b720ce19e2',mode='resid',cands=(8,10,13,14),n_layers=16),
      'Qwen3-0.6B-Instruct':dict(repo='mwhanna/qwen3-0.6b-transcoders-lowl0',rev='f28e5268fa1f3f685e028a8ba64a553e862dc7c3',mode='in',cands=(14,18,22,25),n_layers=28,
                                 model_bytes=1503300328)}   # katalog lokalny 'Qwen3-0.6B-Instruct' = Qwen/Qwen3-0.6B (1503300328 B; ten model trenowal transkodery)
D3=H/'units_T3';SEL=H/'SELEKCJA_T3.json'

# ------------------------------------------------------------------ transkoder circuit-tracer
def load_ct(path):
    from safetensors import safe_open
    f=safe_open(str(path),'pt');g=lambda k:f.get_tensor(k).float()
    T=dict(We=g('W_enc').T.contiguous(),be=g('b_enc'),Wd=g('W_dec'),bd=g('b_dec'))   # We: [d_model,d_tc]
    if 'W_skip' in f.keys():T['Ws']=g('W_skip')
    return T
def ct_apply(T,x,skip='T'):
    """ReLU transkoder (circuit-tracer, act_fn relu); skip: 'T' -> x @ W_skip.T, 'N' -> x @ W_skip (orientacja wybierana regula min-FVU, jak konwencja EXT-B)."""
    import torch
    a=torch.relu(x@T['We']+T['be']);y=a@T['Wd']+T['bd']
    if 'Ws' in T:y=y+(x@T['Ws'].T if skip=='T' else x@T['Ws'])
    return y

# ------------------------------------------------------------------ adapter Site3
class Site3:
    """Warstwa L bez post-FFN norm. f(z)=mlp(z); Taylor = JVP mlp; TC: tryb 'in' (z, konwencja with_gain/no_gain jak EXT-B) albo
    'resid' (r przed norma; konwencja = orientacja W_skip). Interfejs = XB.Site (f, taylor, tc, choose_conv, conv, S, L)."""
    def __init__(s,S,L,tcpath,mode):
        import torch
        s.S=S;s.L=L;s.mode=mode;lay=S.base.layers[L];p=f'{S.pre}layers.{L}.'
        assert getattr(lay,'post_feedforward_layernorm',None) is None and getattr(lay,'pre_feedforward_layernorm',None) is None,'Site3 tylko bez post/pre-FFN norm'
        s.mlp=copy.deepcopy(lay.mlp).to_empty(device='cpu');s.mlp.load_state_dict({k:S.W.get(p+'mlp.'+k) for k in s.mlp.state_dict()})
        s.norm=copy.deepcopy(lay.post_attention_layernorm).to_empty(device='cpu');s.norm.load_state_dict({k:S.W.get(p+'post_attention_layernorm.'+k) for k in s.norm.state_dict()})
        for mod in list(s.mlp.modules())+list(s.norm.modules()):mod._forward_hooks.clear();mod._forward_pre_hooks.clear()
        s.gain=S.W.get(p+'post_attention_layernorm.weight').float()   # Llama/Qwen RMSNorm: weight bezposrednio (nie 1+w)
        s.gain_inv=torch.where(s.gain.abs()>1e-3,1/s.gain,torch.zeros_like(s.gain));s.n_dead=int((s.gain.abs()<=1e-3).sum())
        s.T=load_ct(tcpath) if tcpath else None;s.conv='with_gain' if mode=='in' else 'skipT';s.rows_s=None;s.cap=None
        s._hk=lay.post_attention_layernorm.register_forward_hook(s._capture)   # do skali residualu odbiorcy (tryb resid)
    def close(s):s._hk.remove();s.T=None   # rec. Fable H3: hak trzymal site (i TC) w pamieci
    def _capture(s,m,a,o):
        if s.cap is not None:s.cap.append((a[0][:,-1].detach().float().clone(),o[:,-1].detach().float().clone()))
    def f(s,z):
        import torch
        with torch.no_grad():return s.mlp(z)
    def taylor(s,z,d):
        import torch
        return torch.func.jvp(lambda u:s.mlp(u),(z,),(d,))[1].detach()
    def to_resid(s,z):
        """z (po normie) -> r w skali residualu odbiorcy: s_i * u/rms(u), u = z/gain"""
        if s.rows_s is None or len(s.rows_s)!=z.shape[0]:raise RuntimeError(f'Site3 resid: brak/zla skala wierszy ({None if s.rows_s is None else len(s.rows_s)} vs {z.shape[0]})')
        u=z*s.gain_inv;return s.rows_s[:,None]*u/u.pow(2).mean(-1,keepdim=True).sqrt()
    def tc_raw(s,x):return ct_apply(s.T,x,'T' if s.conv=='skipT' else 'N') if s.mode=='resid' else ct_apply(s.T,x if s.conv=='with_gain' else x*s.gain_inv)
    def tc(s,z):
        if s.T is None:return 0*z   # tylko adapter-test/selekcja bez pliku TC (predykcja TC nieuzywana)
        return s.tc_raw(s.to_resid(z)) if s.mode=='resid' else s.tc_raw(z)
    def fvu_text(s):
        """jak XB.Site.fvu_text (te same teksty GATE_TXT, wszystkie tokeny bez BOS): X = wejscie TC (r przed norma albo z po normie), Y = wyjscie MLP"""
        import torch
        lay=s.S.base.layers[s.L];X,Y=[],[]
        with torch.no_grad():
            h1=lay.post_attention_layernorm.register_forward_hook(lambda m,i,o:X.append((i[0] if s.mode=='resid' else o).detach().float()[0,1:]))
            h2=lay.mlp.register_forward_hook(lambda m,i,o:Y.append(o.detach().float()[0,1:]))
            try:
                for t in XB.GATE_TXT:s.S.forward([t])
            finally:h1.remove();h2.remove()
        return torch.cat(X),torch.cat(Y)
    def choose_conv(s,z):
        """regula zamrozona EXT-B przeniesiona: konwencja = mniejsze FVU na zwyklym tekscie (centrowane globalnie), prog 0,50 -> SystemExit (G1)."""
        import torch
        X,Y=s.fvu_text();r={}
        with torch.no_grad():
            for c in (('skipT','skipN') if s.mode=='resid' and 'Ws' in s.T else ('skipT',) if s.mode=='resid' else ('with_gain','no_gain')):
                s.conv=c;r[c]=float(((s.tc_raw(X)-Y)**2).sum()/((Y-Y.mean(0))**2).sum())
            s.conv=min(r,key=r.get);y=s.f(z);e=s.tc(z)-y
            rb=dict(centered=float((e**2).sum()/((y-y.mean(0))**2).sum()),uncentered=float((e**2).sum()/(y**2).sum()))
        if r[s.conv]>0.50:raise SystemExit(f'STOP: FVU transkodera (zwykly tekst) {r} > 0.50 - zla konwencja/plik')
        return dict(gate_text=r,n_text_tokens=int(len(X)),conv=s.conv,mode=s.mode,B_last_token_descr=rb)

_collect0=XB.collect
def collect3(P,site,R):
    """XB.collect (zamrozony) + skala residualu odbiorcy dla Site3: przechwycone (wejscie, wyjscie) normy warstwy L; wybierany wpis, ktorego
    wyjscie == z odbiorcy (dopasowanie, nie kolejnosc wywolan)."""
    import torch
    if not isinstance(site,Site3):return _collect0(P,site,R)
    site.cap=[]
    try:C=_collect0(P,site,R)
    finally:cap,site.cap=site.cap,None
    z=C['z'].float();hit=[i for i,o in cap if o.shape==z.shape and torch.allclose(o,z,atol=1e-5,rtol=1e-5)]
    if not hit:raise RuntimeError('collect3: nie znaleziono wejscia normy odbiorcy')
    site.rows_s=hit[0].pow(2).mean(-1).sqrt();return C
_eq0=BW.equiv_check
def equiv3(P,site,C,R):
    """rec. Fable H1: zamrozony equiv_check liczy predictions na 32 pierwszych wierszach -> skala residualu tez przycieta"""
    if not isinstance(site,Site3) or site.rows_s is None:return _eq0(P,site,C,R)
    full=site.rows_s;site.rows_s=full[:min(32,len(R))]
    try:return _eq0(P,site,C,R)
    finally:site.rows_s=full
BW.equiv_check=equiv3
XB.collect=collect3   # run_cell (zamrozony) wola XB.collect -> podmiana jak set_readout

# ------------------------------------------------------------------ selekcja warstwy (FIT, przed TEST)
def select_rule(stats,g2=BW.G2_ACC,g3=BW.G3_MED):
    """stats: {L: dict(med=mediana |Δy| c=1 FIT, acc=trafnosc natywna FIT)}. Regula z gory: L* = argmax med (remis -> mniejsze L);
    komorka planowana z L*; jesli acc(L*) < G2 albo med(L*) < G3 -> NIETESTOWALNA ('selekcja FIT'), bez TEST."""
    L=max(sorted(stats),key=lambda l:stats[l]['med']);st=stats[L]
    why=None if st['acc']>=g2 and st['med']>=g3 else ('G2-FIT (selekcja)' if st['acc']<g2 else f"G3-FIT (selekcja): mediana {st['med']:.3f} < {g3}")
    return dict(L=int(L),testable=why is None,why=why)

def select_model(m,PR):
    import torch
    cfg=FAM3[m];S=Stream(m);P=Patcher(S);sites={L:Site3(S,L,None,cfg['mode']) for L in cfg['cands']};out={}
    single=lambda t:S.tid(t)[1]==1
    for rd in BW.READOUTS:
        Rf=BW.task_records(rd,'FIT',single);bad=[t for r in Rf for t in(r['pos'],r['neg']) if not single(t)]
        if bad:out[rd]=dict(stats={},choice=dict(L=None,testable=False,why=f'tokeny wielotokenowe: {sorted(set(bad))[:5]}'));continue
        BW.set_readout(Rf);t0=time.time()
        _,cache,ampid=layer_inputs(S,[r['text'] for r in Rf],list(cfg['cands']));_,dc,dam=layer_inputs(S,[r['donor'] for r in Rf],list(cfg['cands']))
        exp=np.array([r['exp'] for r in Rf]);st={}
        for L in cfg['cands']:
            h0,_,mr=run_from_patch(P,L,cache[L],ampid,[{}],mrec=[L]);_,_,md=run_from_patch(P,L,dc[L],dam,[{}],mrec=[L])
            z=mr[L][1,0];d=md[L][1,0]-z;base=XB.readout(S,h0[0]);C=dict(cache=cache[L],ampid=ampid,base=base)
            nat=(sites[L].f(z+d)-sites[L].f(z)).numpy();y=XB.ys(P,sites[L],C,[nat])[0]
            st[L]=dict(med=float(np.median(np.abs(y))),acc=float(np.mean(np.sign(base)==exp)))
        out[rd]=dict(stats={str(k):v for k,v in st.items()},choice=select_rule(st),sec=round(time.time()-t0,1));PR(f'{m} {rd}: {out[rd]}')
    for x in sites.values():x.close()
    del S,P,sites;import gc;gc.collect();return out

def download(m,L):
    from huggingface_hub import hf_hub_download
    repo=FAM3[m]['repo'];d=CT/repo.replace('/','__');p=d/f'layer_{L}.safetensors'
    if not p.exists():hf_hub_download(repo,f'layer_{L}.safetensors',local_dir=str(d),revision=FAM3[m]['rev'])   # rec. Fable M3
    return p

def check_identity():
    for m,c in FAM3.items():
        if 'model_bytes' in c:
            n=(MODELS/m/'model.safetensors').stat().st_size
            if n!=c['model_bytes']:raise SystemExit(f'{m}: model.safetensors {n} B != {c["model_bytes"]} (nie ten model, na ktorym trenowano TC)')

# ------------------------------------------------------------------ biegi
def log_to(path):
    def lg(x):
        line=f"{time.strftime('%F %T')} {x}";print(line,flush=True)
        with open(path,'a',encoding='utf-8') as f:f.write(line+'\n')
    return lg
def need_frozen():
    if not (H/'FROZEN_T3.json').exists():raise SystemExit('brak FROZEN_T3.json')

def do_select():
    need_frozen();check_identity();lowprio();lg=log_to(H/'log_T3.txt')
    sel=json.load(open(SEL,encoding='utf-8')) if SEL.exists() else {}
    for m in FAM3:
        if m in sel:continue
        lg(f'SELEKCJA start {m}');sel[m]=select_model(m,lg)
        tmp=SEL.with_suffix('.tmp');json.dump(sel,open(tmp,'w',encoding='utf-8'),indent=1);os.replace(tmp,SEL)   # atomowo, przed TEST
    for m,v in sel.items():
        for L in sorted({c['choice']['L'] for c in v.values() if c['choice']['testable']}):lg(f'pobieranie {m} L{L}');download(m,L)
    write_untestable(sel);lg('SELEKCJA gotowa '+json.dumps({m:{rd:c['choice'] for rd,c in v.items()} for m,v in sel.items()},ensure_ascii=False))

def write_untestable(sel,step=lambda k:None):
    """komorki nietestowalne z selekcji -> jednostki z powodem (licza sie w N i jako NIETESTOWALNE); idempotentne. Pisane juz w --select,
    zeby szybkie jednostki nie zanizaly pilota czasu (pilot_gate liczy jednostki wzgledem stanu przy starcie)."""
    D3.mkdir(exist_ok=True)
    for m,cells in sel.items():
        for rd in BW.READOUTS:
            ch=cells[rd]['choice']
            if ch['testable']:continue
            L=ch['L'] if ch['L'] is not None else -1
            for c in BW.DOSES:
                k=BW.ukey(m,L,rd,c)
                if not BW.unit_ok(D3,k):BW.write_unit(D3,k,dict(key=k,model=m,L=L,readout=rd,dose=c,testable=False,why=ch['why']));step(k+' NIETESTOWALNA')

def do_run():
    need_frozen();check_identity();lowprio()
    if not SEL.exists():raise SystemExit('brak SELEKCJA_T3.json (najpierw --select)')
    sel=json.load(open(SEL,encoding='utf-8'));D3.mkdir(exist_ok=True);lg=log_to(H/'log_T3.txt')
    total=sum(1 for m in FAM3 for rd in BW.READOUTS)*len(BW.DOSES);done0=len([p for p in D3.glob('*.json') if BW.unit_ok(D3,p.stem)]);t0=time.time()
    class PR:
        done=done0
        def note(s,x):lg(x)
        def step(s,x):
            PR.done+=1;nd=PR.done-done0;eta=(time.time()-t0)/max(nd,1)*(total-PR.done);lg(f'{x}: {PR.done}/{total} ({100*PR.done/total:.0f}%), ETA {eta/60:.0f} min')
    pr=PR();write_untestable(sel,pr.step)
    for m in FAM3:
        cells=sel[m]
        todo=[(rd,cells[rd]['choice']['L']) for rd in BW.READOUTS if cells[rd]['choice']['testable']]
        todo=[(rd,L) for rd,L in todo if not all(BW.unit_ok(D3,BW.ukey(m,L,rd,c)) for c in BW.DOSES)]
        if not todo:continue
        S=Stream(m);P=Patcher(S)
        for L in sorted({L for _,L in todo}):
            site=Site3(S,L,download(m,L),FAM3[m]['mode'])
            for rd,LL in todo:
                if LL==L:BW.run_cell(P,site,rd,D3,pr)
            site.close();del site;import gc;gc.collect()
        del S,P;import gc;gc.collect()
    A=analyze_all(H/'result_T3.json',dirs=[D3],N=total//len(BW.DOSES));print(json.dumps(A['verdict'],ensure_ascii=False))

def analyze_all(out,dirs=None,N=None):
    """Werdykt laczny T1+T2+T3 regula z PREREG §5 BEZ ZMIAN (funkcja verdict zamrozona); rodzina = prefiks modelu (gemma-3, gemma-2, Llama..., Qwen...)."""
    dirs=dirs or [d for d in (H/'units_T1',H/'units_T2',D3) if d.exists()]
    N=N or (sum(len(v) for v in BW.SITES.values())+len(FAM3))*len(BW.READOUTS)
    return BW.analyze(dirs,out,N_planned=N)

# ------------------------------------------------------------------ testy
def adapter_test(m,L,n=8,rd='sva',tcpath=None):
    """maly zbior (n rekordow FIT): (a) f(z) == natywne wyjscie MLP m0 (Patcher), (b) G4: wstawienie natywnego Δ == pelny forward z z+d (<=2e-3),
    (c) Taylor przy c=1e-3 ~ natywne, (d) tryb resid: norm(to_resid(z)) == z, (e) opcjonalnie G1 z plikiem TC; czasy collect na n rekordach."""
    import torch;torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','2')));lowprio()
    t=time.time();S=Stream(m);P=Patcher(S);site=Site3(S,L,tcpath,FAM3[m]['mode']);single=lambda x:S.tid(x)[1]==1
    R=BW.task_records(rd,'FIT',single)[:n];BW.set_readout(R);t1=time.time();C=XB.collect(P,site,R);tc_=time.time()-t1
    out=dict(model=m,L=L,n=n,readout=rd,collect_s=round(tc_,2),load_s=round(t1-t,2))
    out['f_vs_m0']=float((site.f(C['z'])-C['m0']).abs().max()/C['m0'].abs().max())
    out['G4_equiv']=BW.equiv_check(P,site,C,R)
    eps=1e-3;nat=site.f(C['z']+eps*C['d'])-site.f(C['z']);tay=site.taylor(C['z'],eps*C['d'])
    out['taylor_rel_small']=float((nat-tay).norm()/nat.norm())
    if site.mode=='resid':
        r=site.to_resid(C['z']);out['norm_roundtrip']=float((site.norm(r)-C['z']).abs().max()/C['z'].abs().max())
    if tcpath:out['G1']=site.choose_conv(C['z'])
    out['ok']=bool(out['f_vs_m0']<1e-4 and out['G4_equiv']<=2e-3 and out['taylor_rel_small']<1e-2 and out.get('norm_roundtrip',0)<1e-3)
    return out

def selftest():
    import torch
    st={8:dict(med=0.3,acc=0.9),10:dict(med=0.9,acc=0.95),13:dict(med=0.9,acc=0.7)}
    assert select_rule(st)==dict(L=10,testable=True,why=None)                    # remis -> mniejsze L
    assert select_rule({8:dict(med=0.3,acc=0.9)})['why'].startswith('G3-FIT')
    assert select_rule({8:dict(med=0.9,acc=0.5)})['why']=='G2-FIT (selekcja)'
    g=torch.Generator().manual_seed(0);T=dict(We=torch.randn(4,6,generator=g),be=torch.randn(6,generator=g),Wd=torch.randn(6,4,generator=g),bd=torch.randn(4,generator=g),Ws=torch.randn(4,4,generator=g))
    x=torch.randn(3,4,generator=g);y=ct_apply(T,x,'T');assert torch.allclose(y,torch.relu(x@T['We']+T['be'])@T['Wd']+T['bd']+x@T['Ws'].T)
    # to_resid: dla wiersza odbiorcy r: z = w*r/rms(r) -> to_resid(z) == r
    class Fake(Site3):
        def __init__(s):s.gain=torch.tensor([0.5,2.,1.,3.]);s.gain_inv=1/s.gain;s.mode='resid'
    f=Fake();r=torch.randn(5,4,generator=g)*7;f.rows_s=r.pow(2).mean(-1).sqrt();z=f.gain*r/f.rows_s[:,None]
    assert torch.allclose(f.to_resid(z),r,atol=1e-5)
    try:f.to_resid(z[:3]);raise AssertionError('brak kontroli dlugosci')
    except RuntimeError:pass
    assert BW.fam('Llama-3.2-1B')=='Llama-3.2-1B' and BW.fam('Qwen3-0.6B-Instruct')=='Qwen3-0.6B-Instruct'   # nowe rodziny licza sie osobno
    mk=lambda m,rd:dict(model=m,L=0,readout=rd,testable=True,R=True,R_cls='TAK')
    v=BW.verdict([mk('gemma-3-x','capital')]*4+[mk('Llama-3.2-1B','sva')]*4+[mk('Qwen3-0.6B-Instruct','ioi')]*4);assert v['werdykt']=='WSPARTE',v
    print('SELFTEST T3 PASS')

def main():
    a=argparse.ArgumentParser();a.add_argument('--selftest',action='store_true');a.add_argument('--adapter-test',nargs='+');a.add_argument('--tc')
    a.add_argument('--select',action='store_true');a.add_argument('--run',action='store_true');a.add_argument('--analyze',action='store_true');A=a.parse_args()
    if A.selftest:return selftest()
    if A.adapter_test:
        m,L=A.adapter_test[0],int(A.adapter_test[1]);n=int(A.adapter_test[2]) if len(A.adapter_test)>2 else 8
        r=adapter_test(m,L,n,tcpath=A.tc);print(json.dumps(r,ensure_ascii=False,default=str))
        p=H/'adapter_test_T3.json';d=json.load(open(p,encoding='utf-8')) if p.exists() else {};d[f'{m}|L{L}|n{n}'+('|tc' if A.tc else '')]=r;save_json(p,d)
        if not r['ok']:raise SystemExit(1)
        return
    if A.select:return do_select()
    if A.run:return do_run()
    if A.analyze:
        r=analyze_all(H/'result_T123.json');nl=[c for c in r['cells'] if not c['model'].startswith('Llama')]   # rec. Fable H2: tez bez Llama
        r['verdict_bez_llama']={k:BW.verdict(nl,(sum(len(v) for v in BW.SITES.values())+1)*len(BW.READOUTS),k) for k in('R','P','U')}
        save_json(H/'result_T123.json',r);print(json.dumps({k:r[k] for k in('verdict','verdict_bez_llama')},ensure_ascii=False,indent=1))
if __name__=='__main__':main()
