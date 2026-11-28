"""Licznik wykonalnosci B-WIDE (PREREG.md). Czysta arytmetyka - bez modeli, bez forwardow, bez sieci.
Czasy: ZMIERZONE piloty ext_B_20261119 (pilot_gemma-3-270m.json, pilot_gemma-2-2b.json); gemma-3-1b = interpolacja (brak pilota
z tym kodem) -> pilot obowiazkowy. Wzor ETA jak ext_B run.py pilot(): collect + predict + readout*warianty."""
import json,math,itertools
from pathlib import Path
H=Path(__file__).parent;EXT=H.parent/'ext_B_20261119'
def P(m):return json.load(open(EXT/f'pilot_{m}.json'))
p270,p2b=P('gemma-3-270m'),P('gemma-2-2b')
# s na 32 rekordy: collect, predict(1 dawka), readout/wariant
T={'gemma-3-270m':(p270['collect_s'],p270['predict_s'],p270['readout_s_per_variant_32']),
   'gemma-2-2b':(p2b['collect_s'],p2b['predict_s'],p2b['readout_s_per_variant_32'])}
# interpolacja log-liniowa po liczbie parametrow (0.27B -> 2.6B); 1B ~ 0.55 drogi w skali log
w=math.log(1.0/0.27)/math.log(2.6/0.27);T['gemma-3-1b']=tuple(a**(1-w)*b**w for a,b in zip(T['gemma-3-270m'],T['gemma-2-2b']))
DOSES=6;PRED=5;NULL_DOSES=2;K_PERM=32;NREC=256;NFIT=128   # rekordy TEST/FIT na komorke
# komorki: (model, warstwa, transkoder-plik na dysku?)  odczyty: pronoun, sva, capital, ioi, cmp_num
SITES_NOV=[('gemma-3-270m',15),('gemma-3-1b',13),('gemma-3-1b',22),('gemma-2-2b',13),('gemma-2-2b',22)]
SITES_LATER=[('gemma-3-270m',L) for L in (3,6,9,12)]+[('gemma-3-1b',L) for L in (4,8,18)]+[('gemma-2-2b',L) for L in (5,9,18)]
READ_NOV=['pronoun','sva','capital','ioi'];READ_LATER=READ_NOV+['cmp_num']
def cell_s(m,null=True):
    c,p,r=T[m];b=(NREC+NFIT)/32;bt=NREC/32
    s=b*c+DOSES*b*p+bt*r*PRED*DOSES+(NFIT/32)*r*PRED*DOSES   # + odczyty FIT (wybor metody na FIT, uwaga Astry c)
    if null:s+=bt*r*K_PERM*NULL_DOSES   # tylko perm (null rozstrzygajacy); iso/cov/n4 opisowo na podzbiorze
    return s
def total(sites,reads,null=True):
    rows=[(m,L,rd,cell_s(m,null)) for (m,L),rd in itertools.product(sites,reads)]
    return rows,sum(r[3] for r in rows)/3600
out={}
for nm,(S,R) in {'LISTOPAD (v21)':(SITES_NOV,READ_NOV),'POZNIEJ (warstwy)':(SITES_LATER,READ_LATER)}.items():
    rows,h=total(S,R);h0=total(S,R,False)[1]
    per={m:round(sum(r[3] for r in rows if r[0]==m)/3600,2) for m in T}
    out[nm]=dict(cells=len(rows),dose_points=len(rows)*DOSES,eta_h=round(h,2),eta_h_bez_nulli=round(h0,2),eta_x1_5=round(h*1.5,2),per_model_h=per)
out['s_per_32']={m:[round(x,3) for x in v] for m,v in T.items()};out['uwaga']='gemma-3-1b interpolowane; pilot pilot_gate.py obowiazkowy'
json.dump(out,open(H/'feasibility.json','w'),indent=1);print(json.dumps(out,indent=1))
