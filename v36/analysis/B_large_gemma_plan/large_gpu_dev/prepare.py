"""Prepare pinned assets on the target host for one SVA DEV cell."""
import argparse
import json
from pathlib import Path
import shutil

PLAN = Path(__file__).resolve().parent.parent
# Minimum free device bytes cover the BF16 checkpoint plus the float TC and
# temporary buffers. Full-stage peaks must be measured separately.
SPEC = {"12": (24, 40, 48), "27": (31, 80, 80)}


def spec(size):
    layer, _, _ = SPEC[size]
    model = json.loads((PLAN / "hf_metadata.json").read_text())[size]
    atlas, = [row for row in json.loads((PLAN / "atlas_12b_27b_metadata.json").read_text())
              if row["size"] == size and row["layer"] == layer]
    if atlas["config"]["model_name"] != model["base"]:
        raise ValueError("Model mismatch")
    return model, atlas


def verify_host(size, root, staging=True):
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA required")
    _, disk_gb, gpu_gb = SPEC[size]
    free, total = torch.cuda.mem_get_info(0)
    model, atlas = spec(size)
    # At load the model, incoming TC and FP32 TC copy coexist.
    required = sum(e["size"] for e in model["base_shards"].values()) + 3 * atlas["params_bytes"]
    if total < gpu_gb * 10**9 or free < required:
        raise RuntimeError(f"Insufficient GPU capacity: free={free}, total={total}, class={gpu_gb} GB")
    if staging and shutil.disk_usage(root).free < disk_gb * 10**9:
        raise RuntimeError(f"Staging requires {disk_gb} GB free on {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("size", choices=SPEC)
    args = parser.parse_args()
    model, atlas = spec(args.size)
    args.root.mkdir(exist_ok=True, parents=True)
    verify_host(args.size, args.root)
    from huggingface_hub import snapshot_download
    snapshot_download(model["base"], revision=model["base_revision"], local_dir=args.root / "model",
                      allow_patterns=[*model["base_shards"], "*.json", "tokenizer.model"])
    params = Path(atlas["params_path"])
    snapshot_download(model["scope"], revision=model["scope_revision"], local_dir=args.root / "atlas",
                      allow_patterns=[params.as_posix(), params.with_name("config.json").as_posix()])


if __name__ == "__main__":
    main()
