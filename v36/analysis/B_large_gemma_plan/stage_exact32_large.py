"""Stage pinned weights and freeze the actual RunPod environment."""
import json
import os
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    if Path.cwd() != root:
        raise ValueError("Run from the package root")
    size = (root / "size.txt").read_text().strip()
    snapshot = root / "admission_exact32/snapshot.json"
    if snapshot.exists():
        print(snapshot)
        return
    versions = {"torch": "2.4.1+cu124", "transformers": "4.53.3",
                "accelerate": "1.9.0", "safetensors": "0.5.3"}
    for package, expected in versions.items():
        if version(package) != expected:
            raise RuntimeError(f"{package}: expected {expected}, found {version(package)}")
    import torch
    from huggingface_hub import snapshot_download

    meta = json.loads((root / "hf_metadata.json").read_text(encoding="utf8"))[size]
    shards = meta["base_shards"]
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    free, _ = torch.cuda.mem_get_info(0)
    if free < sum(x["size"] for x in shards.values()) + 5*2**30:
        raise RuntimeError("Insufficient free VRAM")
    missing = sum(x["size"] for name, x in shards.items() if not (root / "model" / name).is_file())
    if shutil.disk_usage(root).free < missing + 2*2**30:
        raise RuntimeError("Insufficient free disk space")
    snapshot_download(meta["base"], revision=meta["base_revision"], local_dir=root / "model",
                      allow_patterns=[*shards, "*.json", "tokenizer.model"], max_workers=2)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    subprocess.run([sys.executable, "-m", "analysis.B_large_gemma_plan.admit_exact32_large"], env=env, check=True)
    subprocess.run([sys.executable, "-m", "research_checks", "snapshot", "admission_exact32/contract.json",
                    "--phase", "pre_run", "--out", snapshot.relative_to(root).as_posix()], env=env, check=True)


if __name__ == "__main__":
    main()
