"""FVU transkodera gemma-3-270m L15 (B0) na zwyklym tekscie (te same GATE_TXT co gemma-2), wszystkie tokeny bez BOS, obie konwencje."""
import sys,json,torch
sys.path.insert(0,'C:/Users/rafal/interpretability-lab/analysis/ext_B_20261119')
from run import *
lowprio();torch.set_num_threads(2)
S=Stream('gemma-3-270m');site=Site(S,15,CFG['gemma-3-270m']['tc'])
with torch.no_grad():
    X,Y=site.fvu_text();r={}
    for c in('with_gain','no_gain'):
        site.conv=c;e=((site.tc(X)-Y)**2).sum()
        r[c]=dict(centered_global=float(e/((Y-Y.mean(0))**2).sum()),uncentered=float(e/(Y**2).sum()))
out=dict(model='gemma-3-270m',L=15,n_tokens=int(len(X)),n_dead_gain=site.n_dead,fvu=r,gate=0.65)
json.dump(out,open(H/'fvu_check/fvu_270m_text.json','w'),indent=1);print(out)
