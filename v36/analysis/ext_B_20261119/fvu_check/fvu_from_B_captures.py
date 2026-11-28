"""FVU transkodera ab_gs2_270m_l15 na zapisanych capture'ach artykulu B (x=wyjscie pre-FFN norm z gain, y=wyjscie post-FFN norm); bez modelu."""
import json,glob,numpy as np,torch
from safetensors import safe_open
R='C:/Users/rafal/interpretability-lab/';run=R+'analysis/AB_confirmatory_execution_20261101/B_fit_primary_v1/run/'
X,Y=[],[]
for p in glob.glob(run+'completed/capture_*.json'):
    o=json.load(open(p));c=json.load(open(run+'cache/'+o['payload']['request']+'.json'))['payload']['result']
    X.append(np.asarray(c['x']).reshape(-1)[-640:]);Y.append(np.asarray(c['y']).reshape(-1)[-640:])
X=torch.tensor(np.array(X),dtype=torch.float32);Y=torch.tensor(np.array(Y),dtype=torch.float32)
h=safe_open(R+'models/ab_gs2_270m_l15/params.safetensors','pt');g=lambda k:h.get_tensor(k).float()
pre=X@g('w_enc')+g('b_enc');a=torch.where(pre>g('threshold'),pre.clamp_min(0),0*pre);T=a@g('w_dec')+g('b_dec')
fvu=float(((T-Y)**2).sum()/((Y-Y.mean(0))**2).sum());fvu0=float(((T-Y)**2).sum()/(Y**2).sum())
r=dict(n=len(X),fvu_centered=fvu,fvu_uncentered=fvu0,l0=float((a>0).float().sum(1).mean()),keys=list(h.keys()))
print(r);json.dump(r,open(R+'analysis/ext_B_20261119/fvu_check/fvu_B_captures.json','w'),indent=1)
