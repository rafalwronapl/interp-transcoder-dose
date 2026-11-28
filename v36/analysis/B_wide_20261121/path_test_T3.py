import sys,json;sys.path.insert(0,r'C:/Users/rafal/interpretability-lab/analysis/B_wide_20261121')
import tier3 as T,tempfile
from pathlib import Path
BW=T.BW;tr=BW.task_records
# sciezka run_cell na FIT: 'TEST' = drugie 48 rekordow FIT (bez dotykania TEST)
BW.task_records=lambda rd,split,single=lambda t:True:tr(rd,'FIT',single)[:48] if split=='FIT' else tr(rd,'FIT',single)[48:96]
class PR:
    def note(s,x):print(x,flush=True)
    def step(s,x):print(x,flush=True)
for m,L,tc in [('Llama-3.2-1B',13,'mntss__transcoder-Llama-3.2-1B'),('Qwen3-0.6B-Instruct',22,'mwhanna__qwen3-0.6b-transcoders-lowl0')]:
    S=T.Stream(m);P=T.Patcher(S);site=T.Site3(S,L,T.CT/tc/f'layer_{L}.safetensors',T.FAM3[m]['mode'])
    D=Path(tempfile.mkdtemp());BW.run_cell(P,site,'capital',D,PR(),limit=48,doses=(0.05,1.0))
    print(m,'units',[json.load(open(p))['testable'] for p in D.glob('*.json')]);site.close()
