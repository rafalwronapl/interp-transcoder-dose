"""Evaluate two intervention paths on the historical primary B corpus."""
import copy
import sys
import time

import numpy as np
from research_checks.gate import digest, read, sha
from research_checks.persistence import immutable

from . import path_control_270m as pilot

ROOT = pilot.ROOT
OUT = ROOT/"runs/GEMMA270M_PATH_MAIN"
ADMISSION = "runs/GEMMA270M_PATH_MAIN/admission"
CORPUS = ROOT/"analysis/AB_confirmatory_execution_20261101/corpus/corpus_v1.json"
DOSES = (.05, .5, 1.0)
SIZE = 16


def roster():
    docs = read(CORPUS)["documents"]
    primary = [row for row in docs if row["study"]=="B" and row["split"]=="TEST"
               and row["frame"] in ("so","when")]
    by_id = {row["id"]:row for row in primary}
    groups = {row["block"] for row in primary}
    ordered = sorted(primary,key=lambda row:(row["block"],row["frame"],row["side"]))
    if len(primary)!=1024 or len(by_id)!=1024 or len(groups)!=256:
        raise ValueError("Original primary B corpus mismatch")
    counts = {block:sum(row["block"]==block for row in primary) for block in groups}
    result = []
    for r in ordered:
        donor = by_id[r["donor"]]
        if counts[r["block"]]!=4 or (donor["frame"],donor["block"],donor["side"],donor["donor"])!=(
                r["frame"],r["block"],1-r["side"],r["id"]):
            raise ValueError("Original donor matching changed")
        result.append(dict(id=r["id"],block=r["block"],frame=r["frame"],text=r["text"],donor=donor["text"]))
    return result


def schedule(groups):
    operations=[]
    for b in range(groups):
        operations.extend(f"block{b:02}_{name}" for name in ("clean","donor"))
        operations.extend(f"block{b:02}_c{dose}_{arm}_{method}" for dose in DOSES
                          for arm in ("chord","prenorm") for method in ("native","taylor","tc"))
    return {"operations":[dict(id=job,kind="forward") for job in operations]}


def launch_identity():
    args = sys.orig_argv
    if "-m" not in args or args[args.index("-m")+1]!="research_checks._worker":
        raise RuntimeError("Use the reviewed launcher")
    s = read(ROOT/args[args.index("--snapshot")+1])
    lock = read(ROOT/"operations/research_worker.lock")
    if s["payload"]["contract"]!=f"{ADMISSION}/contract.json" or s["snapshot_sha256"]!=lock["snapshot_sha256"]:
        raise ValueError("Unexpected research worker identity")
    return lock["token"], lock["snapshot_sha256"], sha(ROOT/args[args.index("--review")+1])


def batch(model, site, norm, rows):
    import torch

    receiver = [r["text"] for r in rows]
    donor = [r["donor"] for r in rows]
    labels = pilot.check_inputs(model.tok,receiver+donor)
    base = pilot.observe(model,receiver,labels)
    target = pilot.observe(model,donor,labels)
    dr = target["r"]-base["r"]
    dz = target["z"]-base["z"]

    def unscaled(r):
        return r*torch.rsqrt(r.square().mean(dim=-1,keepdim=True)+norm.eps)

    with torch.no_grad():
        torch.testing.assert_close(norm(base["r"]),base["z"],rtol=0,atol=1e-6)
        u0, u1 = unscaled(base["r"]), unscaled(target["r"])
        tangent = torch.func.jvp(norm,(base["r"],),(dr,))[1]
        if not torch.isfinite(tangent).all():
            raise ValueError("Nonfinite RMSNorm tangent")
        output=[]
        for dose in DOSES:
            z_goal = target["z"] if dose==1 else base["z"]+dose*dz
            r_goal = target["r"] if dose==1 else base["r"]+dose*dr
            for arm,slope in (("chord",dz),("prenorm",tangent)):
                if arm=="chord":
                    native = pilot.observe(model,receiver,labels,normalized=z_goal)
                    u = u0+dose*(u1-u0) if dose!=1 else u1
                else:
                    native = pilot.observe(model,receiver,labels,residual=r_goal)
                    torch.testing.assert_close(native["z"],norm(r_goal),rtol=0,atol=1e-6)
                    u = unscaled(r_goal)
                preds={"taylor":site.taylor(base["z"],dose*slope),
                       "tc":site.tc(native["z"])-site.tc(base["z"])}
                outcomes={"native":native["margin"]-base["margin"]}
                for name,delta in preds.items():
                    outcomes[name]=pilot.observe(model,receiver,labels,output_delta=delta)["margin"]-base["margin"]
                if not all(torch.isfinite(tensor).all() for tensor in (*outcomes.values(),u)):
                    raise ValueError("Nonfinite path results")
                records=dict(dose=dose,arm=arm,values={k:v.tolist() for k,v in outcomes.items()},
                             gain_free_norm=u.norm(dim=-1).tolist(),
                             step=(native["z"]-base["z"]).norm(dim=-1).tolist())
                output.append(records)
        endpoints=[o["values"] for o in output if o["dose"]==1]
        for key in ("native","tc"):
            if not np.allclose(endpoints[0][key],endpoints[1][key],rtol=0,atol=1e-5):
                raise ValueError("The finite paths must agree at full patch")
    return output


def summarize(units):
    rng=np.random.default_rng(20261129)
    sampled=rng.integers(256,size=(4999,256))
    result={}
    for dose in DOSES:
        arms={}
        draws={}
        for arm in ("chord","prenorm"):
            items=[next(o for o in unit["outcome"] if o["dose"]==dose and o["arm"]==arm) for unit in units]
            data={k:np.array([x for row in items for x in row["values"][k]]) for k in ("native","taylor","tc")}
            errors=np.array([data["native"]**2,(data["taylor"]-data["native"])**2,(data["tc"]-data["native"])**2])
            sums=errors.reshape(3,256,4).mean(axis=-1)
            measured=np.sqrt(sums.mean(axis=-1))
            if measured[0]<=0:
                raise ValueError("Zero native signal")
            boot=np.sqrt(sums[:,sampled].mean(axis=-1))
            advantage=(boot[1]-boot[2])/boot[0]
            arms[arm]=dict(native_rms=float(measured[0]),absolute_rms_taylor=float(measured[1]),
                absolute_rms_tc=float(measured[2]),relative_advantage_tc=float((measured[1]-measured[2])/measured[0]),
                paired_ci95=np.quantile(advantage,[.025,.975]).tolist(),
                mean_gain_free_norm=float(np.mean([x for row in items for x in row["gain_free_norm"]])),
                mean_step=float(np.mean([x for row in items for x in row["step"]])))
            draws[arm]=advantage
        result[str(dose)]=dict(arms=arms,prenorm_minus_chord_ci95=np.quantile(draws["prenorm"]-draws["chord"],[.025,.975]).tolist())
    return result


def main():
    if sys.argv[1:]!=["main"]:
        raise RuntimeError("Expected main stage")
    token, identity, review = launch_identity()
    rows=roster()
    groups=[rows[k:k+SIZE] for k in range(0,len(rows),SIZE)]
    if read(ROOT/ADMISSION/"schedule.json")!=schedule(len(groups)):
        raise ValueError("Wrong main path schedule")
    sys.path.insert(0,str(ROOT/"analysis/ext_B_20261119"))
    import psutil
    import torch
    from extlib import Stream, lowprio
    from run import Site

    if psutil.virtual_memory().available<4*2**30:
        raise MemoryError("Insufficient available RAM at startup")
    lowprio(2)
    torch.set_num_interop_threads(1)
    start=time.perf_counter()
    model=Stream("gemma-3-270m")
    model.M.eval()
    site=Site(model,pilot.LAYER,ROOT/"models/ab_gs2_270m_l15/params.safetensors")
    layer=model.base.layers[pilot.LAYER]
    norm=copy.deepcopy(layer.pre_feedforward_layernorm).to_empty(device="cpu")
    norm.load_state_dict({"weight":model.W.get(f"{model.pre}layers.{pilot.LAYER}.pre_feedforward_layernorm.weight")})
    units, hashes, fresh=[],{},0
    for i,group in enumerate(groups,1):
        if psutil.virtual_memory().available<2*2**30 or time.perf_counter()-start>90*60:
            raise RuntimeError("Local RAM or wall-time limit at part boundary")
        name=f"unit_{i:02}"
        path=OUT/"units"/f"{name}.json"
        ids=[r["id"] for r in group]
        if path.exists():
            rec=read(path)
            payload=rec["payload"]
            if rec["payload_sha256"]!=digest(payload) or payload["snapshot"]!=identity or payload["ids"]!=ids:
                raise ValueError("Stale or corrupt main path checkpoint")
        else:
            immutable(OUT/"attempts"/token/f"{name}.json",dict(snapshot=identity,ids=ids,forwards=20))
            payload=immutable(path,dict(snapshot=identity,ids=ids,outcome=batch(model,site,norm,group)))["payload"]
            fresh+=1
        units.append(payload)
        hashes[name]=sha(path)
        eta=(time.perf_counter()-start)/max(fresh,1)*(len(groups)-i)/60
        print(f"Gemma 270M path {i}/{len(groups)} ({100*i/len(groups):.1f}%) ETA {eta:.1f} min",flush=True)
    result=OUT/"result.json"
    immutable(result,dict(snapshot=identity,units=hashes,rows=len(rows),blocks=256,summary=summarize(units)))
    immutable(OUT/"completions"/f"{token}.json",dict(snapshot=identity,review=review,result_sha256=sha(result),
                 seconds=time.perf_counter()-start,fresh_forwards=20*fresh))


if __name__=="__main__":
    main()
