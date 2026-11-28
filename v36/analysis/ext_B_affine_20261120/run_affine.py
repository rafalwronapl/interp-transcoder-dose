"""EXT-B-AFF (PREREG.md w tym katalogu). Komparator z NOWOSC_FABLE_A_B_EVAL.md pkt 8: transkoder Gemma Scope 2 z AFINICZNYM skipem
(gemma-3-270m L15, 16k) na kohorcie B0 (te same bloki TEST/FIT co analysis/ext_B_20261119/run.py; zamrozony run.py NIE jest zmieniany, tylko
importowany). T_aff(x) = JumpReLU-dekoder(x) + x@W_skip (+ b_dec juz w dekoderze). Orientacja W_skip (W albo W^T; SAELens #760/#761) i konwencja
wejscia (with_gain/no_gain) = min FVU na zwyklym tekscie (GATE_TXT z run.py); bramka FVU <= 0.50.
Predyktory na tych samych rekordach: native, taylor, tc (bez skipu, plik B0), tc_aff (glowny: medium_affine, l0=60 jak B0), tc_aff_small
(small_affine, l0=20, wariant z #760, opisowo), ridge, zero. Bez nulli HB3 (lekki krok).
Tryby: --selftest | --pilot | --run    (zapis po kazdej dawce; postep % w log.txt)"""
import sys,json,time,argparse
from pathlib import Path
import numpy as np,torch
H=Path(__file__).parent;B=H.parent/'ext_B_20261119';sys.path.insert(0,str(B))
import run as RB                     # zamrozony EXT-B (tylko import)
from extlib import *                 # noqa
DL=Path('D:/models_dl/gs2_270m_l15_16k_small_affine/transcoder')
AFF={'tc_aff':DL/'layer_15_width_16k_l0_medium_affine/params.safetensors','tc_aff_small':DL/'layer_15_width_16k_l0_small_affine/params.safetensors'}
MODEL='gemma-3-270m';GATE=0.50;DOSES=RB.DOSES

def load_aff(path):
    from safetensors import safe_open;h=safe_open(str(path),'pt');g=lambda k:h.get_tensor(k).float()
    return dict(We=g('w_enc'),be=g('b_enc'),th=g('threshold'),Wd=g('w_dec'),bd=g('b_dec'),Ws=g('affine_skip_connection'))
def aff_apply(T,x,orient):
    return RB.tc_apply(T,x)+x@(T['Ws'] if orient=='W' else T['Ws'].T)

class AffTC:
    def __init__(s,site,path):s.site=site;s.T=load_aff(path);s.conv=None;s.orient=None
    def __call__(s,z):return aff_apply(s.T,z if s.conv=='with_gain' else z*s.site.gain_inv,s.orient)
    @torch.no_grad()
    def choose(s,X,Y):
        r={}
        for c in('with_gain','no_gain'):
            for o in('W','WT'):
                s.conv,s.orient=c,o;r[f'{c}|{o}']=float(((s(X)-Y)**2).sum()/((Y-Y.mean(0))**2).sum())
        k=min(r,key=r.get);s.conv,s.orient=k.split('|');return dict(gate_text=r,choice=k,pass_=bool(r[k]<=GATE))

def setup():
    lowprio();S=Stream(MODEL);P=Patcher(S);site=RB.Site(S,RB.CFG[MODEL]['L'],RB.CFG[MODEL]['tc']);X,Y=site.fvu_text()
    site.conv='with_gain'   # B0: konwencja z result_gemma-3-270m.json (FIT.conv), potwierdzona fvu_check/fvu_270m_text.json
    A={k:AffTC(site,p) for k,p in AFF.items()};G={k:a.choose(X,Y) for k,a in A.items()}
    G['tc_noskip']=float(((site.tc(X)-Y)**2).sum()/((Y-Y.mean(0))**2).sum())
    if not G['tc_aff']['pass_']:raise SystemExit(f'STOP: FVU tc_aff {G["tc_aff"]} > {GATE}')
    return S,P,site,A,G

def preds(site,A,C,c):
    pr=RB.predictions(site,C,c);z,d=C['z'],C['d']
    for k,a in A.items():pr[k]=(a(z+c*d)-a(z)).numpy()
    return pr

def run(pilot=False):
    if not pilot:
        if not (H/'FROZEN.json').exists():raise SystemExit('brak FROZEN.json')
        if not (H/'pilot.json').exists():run(pilot=True)   # pilot czasu = pierwszy krok
        pj=json.load(open(H/'pilot.json'))
        if pj['eta_h']>1.0:raise SystemExit(f'STOP: bramka pilota ETA {pj["eta_h"]:.2f} h > 1 h')
    path=H/('pilot.json' if pilot else 'result.json');out=json.load(open(path,encoding='utf-8')) if path.exists() and not pilot else dict(model=MODEL,started=time.strftime('%F %T'))
    t0=time.time();S,P,site,A,G=setup();out['gate']=G;t1=time.time()
    Fz=np.load(B/f'fit_{MODEL}.npz')   # ridge B0 (zamrozony FIT, te same bloki FIT) - identyczny komparator jak w EXT-B
    R=RB.records(RB.name_blocks()[1]);R=R[:32] if pilot else R;C=RB.collect(P,site,R);T=out.setdefault('TEST',{});T['_blocks']=[r['block'] for r in R]
    tpl=np.array([r['tpl'] for r in R]);PR=Progress(H/'log.txt',len(DOSES));PR.done=sum(1 for k in T if not k.startswith('_'))
    for c in (DOSES[:1] if pilot else DOSES):
        if str(c) in T:continue
        pr=preds(site,A,C,c);rid=np.zeros_like(pr['native'])
        for t in RB.FRAMES_B:
            i=tpl==t;k=f'{t}|{c}';rid[i]=ridge_pred((Fz[f'ridge_{k}_W'],Fz[f'ridge_{k}_mx'],Fz[f'ridge_{k}_my']),pr['x'][i]/float(Fz[f'rms_{k}']))
        names=['native','taylor','tc','tc_aff','tc_aff_small','ridge','zero'];D=[pr['native'],pr['taylor'],pr['tc'],pr['tc_aff'],pr['tc_aff_small'],rid,np.zeros_like(rid)]
        Y=dict(zip(names,RB.ys(P,site,C,D)))
        T[str(c)]=dict(y={k:v.tolist() for k,v in Y.items()},vec_mse={k:float(((d-pr['native'])**2).sum(1).mean()) for k,d in zip(names,D)})
        save_json(path,out);PR.step(f'{MODEL} aff dawka {c}')
    if pilot:
        el=time.time()-t1;out['pilot_s']=dict(setup=t1-t0,work_32rec_1dose=el);out['eta_h']=((t1-t0)+el*len(DOSES)*(len(RB.records(RB.name_blocks()[1]))/32))/3600;save_json(path,out);print(out['gate'],out['eta_h']);return
    analyze(out,path)

def analyze(out,path):
    T=out['TEST'];bl=T['_blocks'];yn=lambda c,k:np.array(T[str(c)]['y'][k]);rr=lambda c,k,i=slice(None):rel_rms(yn(c,k)[i],yn(c,'native')[i])
    d=lambda c,a,b:block_ci(lambda i:rr(c,a,i)-rr(c,b,i),bl,B=4999)
    A={'rel_rms':{str(c):{k:rr(c,k) for k in('taylor','tc','tc_aff','tc_aff_small','ridge','zero')} for c in DOSES}}
    A['HA1_small_vs_zero']=d(0.05,'tc_aff','zero');A['HA1']=bool(A['HA1_small_vs_zero']['hi']<0)          # odwrocenie znika: TC_aff < zero przy .05
    A['HA2_taylor_vs_aff']=d(0.05,'taylor','tc_aff');A['HA2']=bool(A['HA2_taylor_vs_aff']['hi']<0)         # HB1 (mala dawka) dla TC_aff
    A['HA3_large_vs_taylor']=d(1.0,'tc_aff','taylor');A['HA3_vs_zero']=d(1.0,'tc_aff','zero');A['HA3_vs_ridge']=d(1.0,'tc_aff','ridge')
    A['HB1_aff']=bool(A['HA2'] and A['HA3_large_vs_taylor']['hi']<0);A['HB2_aff']=bool(A['HA3_vs_zero']['hi']<0 and A['HA3_vs_ridge']['hi']<0)
    A['aff_vs_noskip']={str(c):d(c,'tc_aff','tc') for c in(0.05,1.0)}
    A['WERDYKT']=('ZAWEZIC TEZE B: odwrocenie przy .05 (TC gorszy od zera) dotyczy tylko wariantow bez skipu' if A['HA1'] else
                  ('TEZA B ROZSZERZONA: TC_aff przy .05 nie lepszy od zera; HB1=%s HB2=%s jak bez skipu'%(A['HB1_aff'],A['HB2_aff'])))
    out['analysis']=A;save_json(path,out);print(json.dumps(A,indent=1));(H/'EXT_B_AFF_DONE').write_text(A['WERDYKT'],encoding='utf-8');return A

def selftest():
    ok={};T=dict(We=torch.eye(3),be=torch.zeros(3),th=torch.full((3,),0.5),Wd=torch.eye(3),bd=torch.zeros(3),Ws=torch.tensor([[0.,1,0],[0,0,0],[0,0,0]]))
    x=torch.tensor([[0.4,0.6,-1.]]);ok['skip_W']=torch.allclose(aff_apply(T,x,'W'),torch.tensor([[0.,1.0,0.]]));ok['skip_WT']=torch.allclose(aff_apply(T,x,'WT'),torch.tensor([[0.6,0.6,0.]]))
    class _St:gain_inv=torch.ones(3)
    a=AffTC.__new__(AffTC);a.site=_St();a.T=dict(T,th=torch.full((3,),1e9));X=torch.randn(50,3);Y=X@T['Ws'];g=a.choose(X,Y);ok['choose']=g['choice'].endswith('|W') and g['pass_']
    rng=np.random.default_rng(0);Tt={'_blocks':[f'b{i//4}' for i in range(64)]}
    for c in DOSES:
        y=rng.standard_normal(64);s=lambda q:(y+q*rng.standard_normal(64)).tolist()
        Tt[str(c)]=dict(y=dict(native=y.tolist(),taylor=s(0.01 if c<0.5 else 1),tc=s(1.5 if c<0.5 else .05),tc_aff=s(0.3 if c<0.5 else .05),tc_aff_small=s(.3),ridge=s(.5),zero=np.zeros(64).tolist()))
    tmp=H/'_st.json';A=analyze(dict(TEST=Tt),tmp);tmp.unlink();(H/'EXT_B_AFF_DONE').unlink()
    ok['decide']=A['HA1'] and A['HA2'] and A['HB2_aff'] and A['WERDYKT'].startswith('ZAWEZIC')
    print(json.dumps(ok));assert all(ok.values())
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--selftest',action='store_true');a.add_argument('--pilot',action='store_true');a.add_argument('--run',action='store_true');x=a.parse_args()
    if x.selftest:selftest()
    elif x.pilot:run(pilot=True)
    elif x.run:
        try:run()
        except SystemExit as e:
            if str(e).startswith('STOP'):(H/'EXT_B_AFF_FAIL').write_text(str(e),encoding='utf-8')
            raise
