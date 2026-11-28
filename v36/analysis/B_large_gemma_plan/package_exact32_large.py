"""Prepare separate portable exact32 packages from the completed Gemma TESTs."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parents[1]
SPECS = {
    "12": ("sva", 31, 32, "GEMMA12B_RUNPOD_TEST_20261128"),
    "27": ("capital", 40, 64, "GEMMA27B_RUNPOD_20261128"),
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Versioned 4B template changed: {old}")
    return text.replace(old, new, 1)


def build(size, dst):
    task, layer, blocks, previous = SPECS[size]
    historical = ROOT / "runs" / previous / "campaign"
    original = SOURCE / "gpu_data_test.json"
    roster = read(original)[task]
    records, historical_parts = {}, 0
    for path in sorted((historical / f"test_{task}_{layer}").glob("*.json")):
        part = read(path)
        if "rows" not in part:
            continue
        identity = part["identity"]
        if (identity["test"], identity["task"], identity["layer"], identity["batch_size"]) != (
                sha(original), task, layer, 8) or len(part["rows"]) != 8:
            raise ValueError(f"Historical part identity mismatch: {path}")
        historical_parts += 1
        for row in part["rows"]:
            key = row["record_id"]
            if key in records:
                raise ValueError(f"Duplicate historical record: {key}")
            records[key] = {"block_id": row["block_id"], **{
                name: row["doses"]["0.05"][name] for name in ("native", "ig4", "ig8", "taylor", "tc")}}
    if historical_parts != 32 or len(records) != 256 or set(records) != {r["record_id"] for r in roster}:
        raise ValueError("Historical roster incomplete")
    if any(sum(r["block_id"] == block for r in roster) != 256 // blocks
           for block in {r["block_id"] for r in roster}):
        raise ValueError("Historical blocks have unexpected size")
    dst.mkdir(parents=True)
    src = dst / "analysis/B_large_gemma_plan"
    src.mkdir(parents=True)
    for name in ("gpu_campaign.py", "gpu_campaign_test.py", "gpu_data_test.json", "KONTROLE_PO_RECENZJI_B_20261128.md"):
        shutil.copyfile(SOURCE / name, src / name)
    shutil.copyfile(historical / "test.json", src / "exact32_previous_test.json")
    shutil.copyfile(SOURCE / "hf_metadata.json", dst / "hf_metadata.json")
    (src / "exact32_reference.json").write_text(json.dumps(records, allow_nan=False), encoding="utf8")
    worker = (SOURCE / "gpu_exact32_4b.py").read_text(encoding="utf8")
    builder = (SOURCE / "admit_exact32_4b.py").read_text(encoding="utf8")
    for old, new in (
        ('OUTPUT = "runs/GEMMA4_EXACT32"', f'OUTPUT = "runs/GEMMA{size}_EXACT32"'),
        ("LAYER = 22", f"LAYER = {layer}"),
        ('["sva"]', f'["{task}"]'),
        ('!= 32):', f'!= {blocks}):'),
        ('exact32_4b_reference.json', 'exact32_reference.json'),
    ):
        worker = replace_once(worker, old, new)
    worker = worker.replace("4B", f"{size}B").replace("SVA", task)
    model = (src / "gpu_campaign.py").read_text(encoding="utf8")
    model = replace_once(model, 'read(root / "hf_metadata.json")["4"]', f'read(root / "hf_metadata.json")["{size}"]')
    (src / "gpu_campaign.py").write_text(model, encoding="utf8")
    builder = (builder.replace("gpu_exact32_4b","gpu_exact32_large")
               .replace("admit_exact32_4b","admit_exact32_large")
               .replace("exact32_4b_", "exact32_").replace('["sva"]', f'["{task}"]')
               .replace('["4"]', f'["{size}"]').replace("4B",f"{size}B").replace("SVA",task)
               .replace("32 lexical blocks",f"{blocks} lexical blocks").replace("L22",f"L{layer}"))
    builder = replace_once(builder, "B_GEMMA4_EXACT32", f"B_GEMMA{size}_EXACT32")
    (src / "gpu_exact32_large.py").write_text(worker, encoding="utf8")
    (src / "admit_exact32_large.py").write_text(builder, encoding="utf8")
    shutil.copytree(ROOT / "research_checks", dst / "research_checks",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (dst / "plans").mkdir()
    for name in ("AGENTS.md", "plans/RESEARCH_REVIEW_POLICY.md"):
        shutil.copyfile(ROOT / name, dst / name)
    shutil.copyfile(SOURCE / "stage_exact32_large.py", dst / "stage.py")
    (dst / "size.txt").write_text(size, encoding="ascii")
    shutil.copyfile(SOURCE / "RUNPOD_EXACT32_LARGE.md", dst / "README.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    target = parser.parse_args().destination
    for size in SPECS:
        build(size, target / f"gemma{size}_exact32")
