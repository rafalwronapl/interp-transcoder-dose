"""Development pilot comparing a chord with the native pre-RMSNorm path."""
import argparse
import copy
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAYER = 15
DOSES = (0.0, .05, .5, 1.0)
OUT = ROOT/"runs/GEMMA270M_PATH_DEV_V2"
NAMES = (("Alwen","Beric"),("Nerina","Osric"),("Maelis","Talven"),("Ilyra","Rhydian"))


def inputs():
    rows=[]
    for female,male in NAMES:
        for template in ("{name} was late to the rehearsal, so","When {name} sorted the old maps,"):
            for receiver,donor in ((female,male),(male,female)):
                rows.append((template.format(name=receiver),template.format(name=donor)))
    return rows


def check_inputs(tokenizer,texts):
    labels=tuple(tokenizer.encode(s,add_special_tokens=False) for s in (" she"," he"))
    if any(len(x)!=1 for x in labels) or labels[0]==labels[1]:
        raise ValueError("Readout must use two singleton tokens")
    for text in texts:
        ids=tokenizer.encode(text)
        if any(tokenizer.encode(text+s)!=ids+label
               for s,label in zip((" she"," he"),labels,strict=True)):
            raise ValueError(f"Pilot readout alignment failed on {text!r}")
    return [label[0] for label in labels]


def observe(model, texts, labels, residual=None, normalized=None, output_delta=None):
    layer=model.base.layers[LAYER]
    pre=layer.pre_feedforward_layernorm
    post=layer.post_feedforward_layernorm
    captured={}

    def before(_,args):
        value=args[0]
        if residual is not None:
            value=value.clone()
            value[:,-1]=residual
        captured["r"]=value[:,-1].detach().clone()
        return value,*args[1:]

    def patch(key, replacement, add=False):
        def apply(_,args,value):
            if replacement is not None:
                value=value.clone()
                value[:,-1]=value[:,-1]+replacement if add else replacement
            captured[key]=value[:,-1].detach().clone()
            return value
        return apply

    handles=[pre.register_forward_pre_hook(before),
             pre.register_forward_hook(patch("z",normalized)),
             post.register_forward_hook(patch("y",output_delta,add=True))]
    try:
        h=model.forward(texts,bs=len(texts))
        logits=model.logits(h,labels)
        captured["margin"]=logits[:,0]-logits[:,1]
    finally:
        for handle in handles:
            handle.remove()
    return captured


def wait_for_slot():
    import psutil

    sys.path.insert(0,str(ROOT/"tools"))
    import queue_chain

    print("270M path pilot waiting for 4 GiB and the laptop slot",flush=True)
    while (psutil.virtual_memory().available < 4*2**30 or (ROOT/"operations/research_worker.lock").exists()
           or any(pid!=os.getpid() for pid,_ in queue_chain.heavy())):
        time.sleep(5)
    return psutil


def pilot():
    if (OUT/"result.json").exists():
        print(OUT/"result.json",flush=True)
        return
    psutil=wait_for_slot()
    sys.path.insert(0,str(ROOT))
    sys.path.insert(0,str(ROOT/"analysis/ext_B_20261119"))
    import torch
    from extlib import Stream, lowprio
    from run import Site
    from research_checks.persistence import immutable

    lowprio(2)
    torch.set_num_interop_threads(1)
    started=time.perf_counter()
    model=Stream("gemma-3-270m")
    model.M.eval()
    site=Site(model,LAYER,ROOT/"models/ab_gs2_270m_l15/params.safetensors")
    if site.conv!="with_gain":
        raise ValueError("Prior 270M gain convention changed")
    layer=model.base.layers[LAYER]
    norm=copy.deepcopy(layer.pre_feedforward_layernorm).to_empty(device="cpu")
    norm.load_state_dict({"weight":model.W.get(f"{model.pre}layers.{LAYER}.pre_feedforward_layernorm.weight")})
    pairs=inputs()
    receivers,donors=map(list,zip(*pairs,strict=True))
    labels=check_inputs(model.tok,receivers+donors)
    base=observe(model,receivers,labels)
    target=observe(model,donors,labels)
    dr=target["r"]-base["r"]
    dz=target["z"]-base["z"]
    with torch.no_grad():
        torch.testing.assert_close(norm(base["r"]),base["z"],rtol=0,atol=1e-6)
        tangent=torch.func.jvp(norm,(base["r"],),(dr,))[1]
        step=.001
        finite=(norm(base["r"]+step*dr)-norm(base["r"]-step*dr))/(2*step)
        tangent_error=float((tangent-finite).norm()/max(float(tangent.norm()),1e-8))
        if not math.isfinite(tangent_error) or tangent_error>.01:
            raise ValueError(f"RMSNorm directional derivative mismatch {tangent_error}")
        results=[]
        peak=psutil.Process().memory_info().rss
        for index,dose in enumerate(DOSES):
            if psutil.virtual_memory().available<2*2**30:
                raise MemoryError("Laptop RAM reserve")
            if dose in (0,1):
                reference=base if dose==0 else target
                z_goal,r_goal=reference["z"], reference["r"]
            else:
                reference=None
                z_goal,r_goal=base["z"]+dose*dz,base["r"]+dose*dr
            chord=observe(model,receivers,labels,normalized=z_goal)
            curve=observe(model,receivers,labels,residual=r_goal)
            torch.testing.assert_close(curve["z"],norm(r_goal),rtol=0,atol=1e-6)
            endpoint=float((chord["margin"]-curve["margin"]).abs().max())
            if reference is not None:
                for arm in (chord,curve):
                    torch.testing.assert_close(arm["z"],reference["z"],rtol=1e-5,atol=1e-6)
                    torch.testing.assert_close(arm["y"],reference["y"],rtol=1e-5,atol=1e-6)
                torch.testing.assert_close(site.tc(chord["z"])-site.tc(base["z"]),
                                           site.tc(curve["z"])-site.tc(base["z"]),rtol=1e-5,atol=1e-5)
                if not math.isfinite(endpoint) or endpoint>1e-5:
                    raise ValueError(f"Path endpoints disagree at {dose}: {endpoint}")
            if dose==0 and not all((arm["margin"]-base["margin"]).abs().max()<=1e-5 for arm in (chord,curve)):
                raise ValueError("No-op changed the readout")
            metrics={}
            for name,arm,t in (("chord",chord,dz),("prenorm",curve,tangent)):
                measured=arm["margin"]-base["margin"]
                predictions={"taylor":site.taylor(base["z"],dose*t),
                             "tc":site.tc(arm["z"])-site.tc(base["z"])}
                errors={}
                for method,delta in predictions.items():
                    guess=observe(model,receivers,labels,output_delta=delta)["margin"]-base["margin"]
                    errors[method]=float((guess-measured).square().mean().sqrt())
                metrics[name]=dict(native_rms=float(measured.square().mean().sqrt()),rms=errors,
                    mean_norm_gain_removed=float((arm["z"]*site.gain_inv).norm(dim=1).mean()))
                if not all(map(math.isfinite,(metrics[name]["native_rms"],
                        metrics[name]["mean_norm_gain_removed"],*errors.values()))):
                    raise ValueError(f"Nonfinite readout in {name} at {dose}")
            peak=max(peak,psutil.Process().memory_info().rss)
            row=dict(dose=dose,endpoint_diff=endpoint,metrics=metrics)
            immutable(OUT/"units"/f"dose_{index}.json",row)
            results.append(row)
            print(f"270M path DEV {index+1}/{len(DOSES)} ({100*(index+1)/len(DOSES):.0f}%)",flush=True)
        if max(r["metrics"]["chord"]["native_rms"] for r in results) <= 1e-5:
            raise ValueError("No detectable pilot intervention signal")
        immutable(OUT/"result.json",dict(status="PASS",rows=len(pairs),blocks=len(NAMES),tangent_relative_error=tangent_error,
                  outcome=results,seconds=time.perf_counter()-started,rss_gib=peak/2**30))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("pilot",))
    parser.parse_args()
    pilot()
