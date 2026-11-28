"""Build the measured 4B exact32 package from the original SVA reference."""
from research_checks.gate import create, sha

from . import gpu_exact32_4b as worker


def main():
    root,source=worker.ROOT,worker.SOURCE
    rows,_=worker.inputs()
    report=worker.read(source/"exact32_4b_previous_test.json")
    if report["status"]!="TEST_DONE" or report["cells"]["sva"]["layer"]!=worker.LAYER:
        raise ValueError("Previous SVA reference does not match the arm")
    metadata=worker.read(root/"hf_metadata.json")["4"]
    files={p.relative_to(root).as_posix():sha(p) for p in (root/"model").iterdir() if p.is_file()}
    for name,record in metadata["base_shards"].items():
        if files[f"model/{name}"]!=record["sha256"]:
            raise ValueError("Gemma model changed")
    target=root/worker.ADMISSION
    create(target/"assets.json",dict(files=files))
    create(target/"schedule.json",worker.schedule())
    create(target/"evidence.json",dict(rows=len(rows),forwards=128,dose=worker.DOSE,replay_atol=1e-5,resumable=True))
    checks=[("data","rows",256,"Original 4B SVA IDs, 32 lexical blocks"),
            ("hooks","replay_atol",1e-5,"Replay every historical native target before saving a unit"),
            ("pilot","dose",.05,"Same low-dose operator as the independently reviewed 4B BF16 pilot"),
            ("accounting","forwards",128,"32 parts, four forwards each"),
            ("restart","resumable",True,"Snapshot-bound immutable per-part outputs")]
    names=("gpu_exact32_4b.py","admit_exact32_4b.py","gpu_campaign.py","gpu_campaign_test.py",
           "gpu_data_test.json","exact32_4b_reference.json","exact32_4b_previous_test.json",
           "KONTROLE_PO_RECENZJI_B_20261128.md")
    tracked=[(source/name).relative_to(root).as_posix() for name in names]
    create(target/"contract.json",dict(schema_version=1,id="B_GEMMA4_EXACT32",kind="experiment",
       primary_agent="/root",purpose="Measure original 4B SVA margins with an exact local FP32 change at dose .05",
       tracked_files=[*tracked,"hf_metadata.json","research_checks/persistence.py"],tracked_trees=[],
       input_manifests=[f"{worker.ADMISSION}/assets.json"],circuits=[],
       structural_scope="Original 4B L22 hooks, same last-token readout and native BF16 downstream.",
       gates=[dict(id=kind,category=kind,evidence=f"{worker.ADMISSION}/evidence.json",pointer="/"+key,
                   op="eq",expected=value,reason=reason) for kind,key,value,reason in checks],
       entrypoint=dict(module="analysis.B_large_gemma_plan.gpu_exact32_4b",args=["test"]),
       schedule=f"{worker.ADMISSION}/schedule.json",budget=dict(forward=128,backward=0)))

if __name__=="__main__":
    main()
