"""Stage the pinned Gemma 27B base and all three planned Scope 2 layers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from tempfile import TemporaryFile

from prepare import PLAN, spec, verify_host


def stage(root):
    from huggingface_hub import snapshot_download

    root.mkdir(parents=True, exist_ok=True)
    verify_host("27", root, staging=False)
    with TemporaryFile(dir=root) as probe:
        probe.write(b"Gemma 27B storage probe")
        probe.flush()
    model, _ = spec("27")
    atlas = [entry for entry in json.loads((PLAN / "atlas_12b_27b_metadata.json").read_text())
             if entry["size"] == "27"]
    if {entry["layer"] for entry in atlas} != {31, 40, 53}:
        raise ValueError("Missing a planned Gemma 27B transcoder")
    pieces = [(root / "model" / name, item["size"]) for name, item in model["base_shards"].items()]
    pieces.extend((root / "atlas" / entry["params_path"], entry["params_bytes"]) for entry in atlas)
    existing = sum(size for path, size in pieces if path.is_file() and path.stat().st_size == size)
    if shutil.disk_usage(root).free + existing < 80 * 10**9:
        raise RuntimeError("Gemma 27B assets and staging require 80 GB total on this volume")
    tc_files = [path for entry in atlas for path in (
        entry["params_path"], Path(entry["params_path"]).with_name("config.json").as_posix(),
    )]
    with ThreadPoolExecutor(max_workers=2) as downloads:
        base = downloads.submit(snapshot_download, model["base"], revision=model["base_revision"],
                                local_dir=root / "model", max_workers=5,
                                allow_patterns=[*model["base_shards"], "*.json", "tokenizer.model"])
        scope = downloads.submit(snapshot_download, model["scope"], revision=model["scope_revision"],
                                 local_dir=root / "atlas", max_workers=3, allow_patterns=tc_files)
        base.result()
        scope.result()
    for path, size in pieces:
        if path.stat().st_size != size:
            raise ValueError(f"Unexpected asset size: {path}")
    print(f"Pinned base and three TC layers present in {root}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    stage(parser.parse_args().root)
