"""Validate pinned Scope 2 metadata and show host staging capacity without network or model I/O."""

import argparse
import json
import re
import shutil
from pathlib import Path


METADATA = Path(__file__).with_name("hf_metadata.json")
LAYERS = (17, 22, 29)
STAGING_FLOOR_BYTES = 20_000_000_000


def validate(metadata):
    expected = {
        "4": (34, [9, 17, 22, 29]),
        "12": (48, [12, 24, 31, 41]),
        "27": (62, [16, 31, 40, 53]),
    }
    for size, (count, anchors) in expected.items():
        entry = metadata[size]
        assert entry["scope"] == f"google/gemma-scope-2-{size}b-pt"
        assert entry["base"] == f"google/gemma-3-{size}b-pt"
        assert entry["scope_gated"] is False and entry["scope_license"] == "cc-by-4.0"
        assert entry["base_gated"] == "manual" and entry["base_license"] == "gemma"
        assert all(re.fullmatch(r"[0-9a-f]{40}", entry[key]) for key in ("scope_revision", "base_revision"))
        assert set(entry["variants"]) == {"transcoder", "transcoder_all"}
        for family, layers, widths, tiers in (
            ("transcoder", anchors, (16, 65, 262), ["big", "medium", "small"]),
            ("transcoder_all", list(range(count)), (16, 262), ["big", "small"]),
        ):
            variants = entry["variants"][family]
            assert set(variants) == {f"{width}k_{style}" for width in widths for style in ("plain", "skip")}
            for item in variants.values():
                assert item["layers"] == layers
                assert set(item["l0_by_layer"]) == {str(layer) for layer in layers}
                assert all(value == tiers for value in item["l0_by_layer"].values())
    selected = metadata["4"]
    staging_bytes = sum(item["size"] for item in selected["base_shards"].values())
    for layer in LAYERS:
        path = f"transcoder/layer_{layer}_width_16k_l0_medium"
        config = selected["configs"][path]
        assert config["model_name"] == selected["base"]
        assert config["architecture"] == "jump_relu" and config["affine_connection"] is False
        assert (config["width"], config["l0"]) == (16384, 60)
        for direction, norm in (("in", "pre"), ("out", "post")):
            assert config[f"hf_hook_point_{direction}"] == f"model.layers.{layer}.{norm}_feedforward_layernorm.output"
        blob = selected["selected_atlas_lfs"][path]
        assert re.fullmatch(r"[0-9a-f]{64}", blob["sha256"])
        assert blob["size"] == selected["variants"]["transcoder"]["16k_plain"]["sizes"][0]
        staging_bytes += blob["size"]
    return staging_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging", type=Path, default=METADATA.parent)
    args = parser.parse_args()
    projected = validate(json.loads(METADATA.read_text(encoding="utf-8")))
    free = shutil.disk_usage(args.staging).free
    print(json.dumps({
        "metadata": "PASS",
        "staging_free_bytes": free,
        "uncached_minimum_bytes": projected,
        "planned_staging_floor_bytes": STAGING_FLOOR_BYTES,
        "meets_planned_staging_floor": free >= STAGING_FLOOR_BYTES,
        "fits_if_uncached_without_overhead": free >= projected,
        "tested_model": False,
    }, indent=2))


if __name__ == "__main__":
    main()
