"""B-NATCMP17 (PREREG.md w tym katalogu; decyzja C 26.11): rozszerzenie B-NATCMP (IG4/IG8/HVP2 vs TC + koszt) na WSZYSTKIE
17 testowalnych komorek B-WIDE2 (analysis/B_wide2_20261125/result_cells.json, testable=True), nie dobor.
Logika = ZAMROZONY analysis/B_native_cmp_20261125/cmp.py (tag freeze/B_natcmp/20261125) BEZ ZMIAN; tu tylko konfiguracja:
 (1) CELLS = 17 testowalnych komorek B-WIDE2 (kolejnosc: najwolniejszy model najpierw, jak cmp.py);
 (2) strony i operator = ZAMROZONY bwide2.py (tag freeze/B_wide2/20261125): make_site (Gemma: XB.Site z tc_path; Qwen: Site3 'in';
     Llama: Site3R = ingerencja przed norma, operator dokladny B-WIDE2), collectR/equivR (podmiana jak w bwide2.py);
 (3) fn_of dla Site3R = mlp∘norm (wspolrzedna komorki to residual r przed norma; f(r)=mlp(norm(r)) jak Site3R.f/taylor) — jedyne
     dopasowanie wymuszone operatorem B-WIDE2; dla Gemma/Qwen fn_of z cmp.py bez zmian;
 (4) katalog wynikow H = ten katalog (units/, log.txt, result.json, PROGNOZY.json, FROZEN.json).
Tryby: --selftest | --run | --analyze (przekazywane do cmp.main)."""
import sys,json,importlib.util
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parents[1]
def _load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
CMP=_load('bnatcmp_frozen',ROOT/'analysis/B_native_cmp_20261125/cmp.py')        # najpierw cmp (ustawia sys.path, laduje T3)
W2=_load('bwide2_frozen',ROOT/'analysis/B_wide2_20261125/bwide2.py')           # potem bwide2 (podmienia XB.collect/BW.equiv_check)
SRC=ROOT/'analysis/B_wide2_20261125/result_cells.json'
ORDER_M=['gemma-2-2b','Llama-3.2-1B','gemma-3-1b-pt','Qwen3-0.6B-Instruct','gemma-3-270m']   # najwolniejsze najpierw (pilot zachowawczy)
def cells17():
    T=[c for c in json.load(open(SRC,encoding='utf-8'))['cells'] if c['testable']]
    out=[(c['model'],int(c['L']),c['readout']) for c in T];assert len(out)==17 and len(set(out))==17,out
    return sorted(out,key=lambda x:(ORDER_M.index(x[0]),x[1],x[2]))
_fn_of0=CMP.fn_of;_CELLS0=list(CMP.CELLS)
def fn_of(site):
    if isinstance(site,W2.Site3R):return lambda u:site.mlp(site.norm(u))
    return _fn_of0(site)
def configure():
    CMP.T3=W2.T3;CMP.BW=W2.BW;CMP.XB=W2.XB          # jedna instancja zamrozonych modulow (te z podmianami bwide2)
    CMP.CELLS=cells17();CMP.make_site=W2.make_site;CMP.fn_of=fn_of;CMP.H=H
    assert CMP.XB.collect is W2.collectR and CMP.BW.equiv_check is W2.equivR
    for m,L,rd in CMP.CELLS:assert m in W2.FAM and L in W2.FAM[m]['cands'],(m,L)
configure()

def selftest():
    import torch
    new=CMP.CELLS;CMP.CELLS=_CELLS0
    try:CMP.selftest()                               # zamrozony selftest cmp.py na jego WLASNYCH 6 komorkach (ostatnia asercja sprawdza GEMMA_TC starych warstw)
    finally:CMP.CELLS=new
    W2.selftest()                                    # zamrozony selftest bwide2.py (Site3R, _match, podmiany)
    assert len(CMP.CELLS)==17 and CMP.CELLS[0][0]=='gemma-2-2b' and ('Qwen3-0.6B-Instruct',24,'sva') not in CMP.CELLS
    # fn_of dla Site3R: IG(k->duze) na fn == f(r+v)-f(r) Site3R (spojnosc z natywna zmiana i Taylorem operatora B-WIDE2)
    g=torch.Generator().manual_seed(3);h=6
    class Norm(torch.nn.Module):
        def __init__(s):super().__init__();s.w=torch.rand(h,generator=g)+0.5
        def forward(s,x):return s.w*x/x.pow(2).mean(-1,keepdim=True).add(1e-6).sqrt()
    W1=torch.randn(h,12,generator=g);Wo=torch.randn(12,h,generator=g)
    class Fake(W2.Site3R):
        def __init__(s):s.norm=Norm();s.mlp=lambda x:torch.nn.functional.silu(x@W1)@Wo;s.T=None
    f=Fake();r=torch.randn(4,h,generator=g)*5;v=torch.randn(4,h,generator=g)*4;nat=f.f(r+v)-f.f(r);fn=fn_of(f)
    e=[float((CMP.ig(fn,r,v,k)-nat).norm()/nat.norm()) for k in(4,8,256)];assert e[2]<1e-3 and e[1]<e[0],e
    assert torch.allclose(torch.func.jvp(fn,(r,),(v,))[1],f.taylor(r,v),atol=1e-5)   # IG1-granica / HVP2 na tej samej fn co Taylor
    class G:   # Gemma/Qwen: fn_of z cmp.py bez zmian
        mlp=staticmethod(lambda u:u*3)
    assert torch.allclose(fn_of(G())(r),r*3)
    # analiza na syntetycznych jednostkach z N=17 (zamrozone analyze): 17/17 -> Wilson dolna 81,6% -> WSPARTE
    import numpy as np,tempfile
    rng=np.random.default_rng(2)
    with tempfile.TemporaryDirectory() as td:
        D=Path(td)
        for (m,L,rd) in CMP.CELLS:
            for c in CMP.DOSES:
                nat_=rng.standard_normal(32)*2;s=lambda a:(nat_+a*rng.standard_normal(32)).tolist()
                y=dict(native=nat_.tolist(),taylor=s(1.0),ig4=s(0.02),ig8=s(0.01),hvp2=s(0.9),tc=s(0.5),ridge=s(0.7),zero=[0.0]*32)
                CMP.write_atomic(D/f'{CMP.ukey(m,L,rd,c)}.json',dict(model=m,L=L,readout=rd,dose=c,native_acc=0.95,y=y,blocks=[str(i//4) for i in range(32)],sec=dict(native=.1,taylor=.2,ig4=.8,ig8=1.6,hvp2=.5,tc=.05)))
        A=CMP.analyze(D,out=False,B=199);g1=A['glowne'][0]
        assert g1['k']==17 and g1['n']==17 and g1['N']==17 and g1['klasa'].startswith('WSPARTE') and abs(g1['wilson95'][0]-81.57)<0.1,g1
    assert CMP.klasa(13,17).startswith('WSPARTE') and CMP.klasa(12,17)=='NIEROZSTRZYGNIĘTE'   # prog klasy przy n=17: WSPARTE od 13/17
    assert CMP.klasa(4,17)=='OBALONE' and CMP.klasa(5,17)=='NIEROZSTRZYGNIĘTE'               # OBALONE przy k<=4
    print('SELFTEST NATCMP17 PASS',dict(cells=len(CMP.CELLS),ig_site3r_err=[round(x,5) for x in e]))

if __name__=='__main__':
    if '--selftest' in sys.argv:selftest()
    else:CMP.main()
