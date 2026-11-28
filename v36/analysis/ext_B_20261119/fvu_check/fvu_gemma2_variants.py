"""Diagnoza bramki FVU gemma-2-2b L22 (EXT_B_gemma2_FAIL). Nie zmienia run.py/FROZEN. Wymaga >=7 GiB wolnego RAM, jeden ciezki naraz.
Liczy FVU transkodera Gemma Scope w wariantach: wejscie with_gain/no_gain; metryka: centrowana globalnie (jak bramka), centrowana per szablon,
niecentrowana; (a) ostatni token rekordow FIT B, (b) wszystkie tokeny (bez BOS) zwyklego tekstu - rozklad treningowy Gemma Scope.
Wynik: fvu_check/fvu_gemma2_variants.json"""
import sys,json,torch,numpy as np
sys.path.insert(0,'C:/Users/rafal/interpretability-lab/analysis/ext_B_20261119')
from run import *
lowprio();S=Stream('gemma-2-2b');P=Patcher(S);site=Site(S,22,CFG['gemma-2-2b']['tc'])
def fvus(x,y,groups=None):
    r={}
    for c in('with_gain','no_gain'):
        site.conv=c;e=((site.tc(x)-y)**2).sum()
        cen=sum(((y[g]-y[g].mean(0))**2).sum() for g in groups) if groups else None
        r[c]=dict(centered_global=float(e/((y-y.mean(0))**2).sum()),uncentered=float(e/(y**2).sum()),
                  **({'centered_per_template':float(e/cen)} if groups else {}))
    return r
R=records(name_blocks()[0])[:64];C=collect(P,site,R);z=C['z'].float();y=site.f(z)
grp=[[i for i,r in enumerate(R) if r['tpl']==t] for t in FRAMES_B]
out=dict(n_B=len(R),B_last_token=fvus(z,y,grp),y_norm_mean=float(y.norm(dim=1).mean()),y_between_sample_std_over_norm=float(((y-y.mean(0))**2).sum(1).mean().sqrt()/y.norm(dim=1).mean()))
# (b) zwykly tekst, wszystkie pozycje: haki na pre/post-FFN norm warstwy 22 modelu HF
lay=S.base.layers[22];X,Y=[],[]
h1=lay.pre_feedforward_layernorm.register_forward_hook(lambda m,i,o:X.append(o.detach().float()[0,1:]))
h2=lay.post_feedforward_layernorm.register_forward_hook(lambda m,i,o:Y.append(o.detach().float()[0,1:]))
TXT=["The history of the city goes back to the Roman period, when a small fort was built on the river bank to guard the crossing.",
     "In mathematics, a prime number is a natural number greater than one that has no positive divisors other than one and itself.",
     "She opened the door slowly and looked around the empty room, wondering where everyone had gone after the party ended.",
     "def add(a, b):\n    return a + b\n\nprint(add(2, 3))  # prints 5"]
with torch.no_grad():
    for t in TXT:S.forward([t])
h1.remove();h2.remove();X=torch.cat(X);Y=torch.cat(Y)
out['generic_all_tokens']=dict(n_tokens=int(len(X)),**fvus(X,Y))
json.dump(out,open(H/'fvu_check/fvu_gemma2_variants.json','w'),indent=1);print(out)
