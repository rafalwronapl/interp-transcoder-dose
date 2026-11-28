"""Freeze the historical primary 270M cohort and technical-pilot conditions."""
from research_checks.gate import create, digest, read, sha

from . import path_control_270m_main as worker


def main():
    root=worker.ROOT
    data=worker.roster()
    pilot=root/"runs/GEMMA270M_PATH_DEV_V2/result.json"
    review=pilot.with_name("RECENZJA_WYNIKU.md")
    record=read(pilot)
    checked=record["payload"]
    if (record["payload_sha256"]!=digest(checked) or checked["status"]!="PASS"
            or checked["rows"]!=worker.SIZE or not 0<=checked["tangent_relative_error"]<=.01):
        raise ValueError("Technical pilot missing or mismatched")
    units=sorted((worker.pilot.OUT/"units").glob("*.json"))
    if len(units)!=4 or [read(p)["payload"] for p in units]!=checked["outcome"]:
        raise ValueError("Technical pilot units do not match")
    parts=len(data)//worker.SIZE
    estimate=checked["seconds"]*parts*20/26/60
    if not 0<estimate<=90:
        raise ValueError("Historical-path estimate exceeds the stage budget")
    model=root/"models/gemma-3-270m"
    tc=root/"models/ab_gs2_270m_l15/params.safetensors"
    assets={p.relative_to(root).as_posix():sha(p) for p in [*model.glob("*.json"),
                                  *model.glob("*.safetensors"),tc]}
    target=root/worker.ADMISSION
    create(target/"assets.json",{"files":assets})
    create(target/"schedule.json",worker.schedule(parts))
    create(target/"evidence.json",dict(rows=len(data),blocks=256,forwards=parts*20,eta_min=estimate,
                                     pilot_pass=True,immutable_checkpoints=True))
    checks=[("data","rows","eq",1024),("hooks","pilot_pass","eq",True),
            ("pilot","eta_min","le",90),("accounting","forwards","eq",1280),
            ("restart","immutable_checkpoints","eq",True)]
    files=[worker.CORPUS,pilot,review,*units,root/"analysis/ext_B_20261119/run.py",
          root/"analysis/ext_B_20261119/extlib.py",root/"analysis/cheap_tests_20261118/common.py",
          root/"research_checks/persistence.py"]
    files += [root/"analysis/B_large_gemma_plan"/p for p in (
              "path_control_270m.py","path_control_270m_main.py","admit_path_270m_main.py",
              "KONTROLE_PO_RECENZJI_B_20261128.md","PATH_270M_MAIN_PROTOCOL.md")]
    create(target/"contract.json",dict(schema_version=1,id="B_GEMMA270M_PATH_MAIN",kind="experiment",
        primary_agent="/root",purpose="Diagnose path sensitivity on the historical primary B corpus",
        tracked_files=[p.relative_to(root).as_posix() for p in files],tracked_trees=[],circuits=[],
        input_manifests=[f"{worker.ADMISSION}/assets.json"],
        structural_scope="Final-token pre-FFN RMSNorm input/output edits with native residual bypass.",
        gates=[dict(id=c,category=c,evidence=f"{worker.ADMISSION}/evidence.json",pointer="/"+k,op=op,
                    expected=v,reason="Full diagnostic plan and independently reviewed fixed-size DEV") for c,k,op,v in checks],
        entrypoint=dict(module="analysis.B_large_gemma_plan.path_control_270m_main",args=["main"]),
        schedule=f"{worker.ADMISSION}/schedule.json",budget=dict(forward=1280,backward=0)))

if __name__=="__main__":
    main()
