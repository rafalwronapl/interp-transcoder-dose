# Article B v36 replication materials

**Dose-Dependent Accuracy of Transcoders as Predictors of Intervention Effects**
Rafał Wrona · November 2026

[Read the paper](papers/B_v28_20261126/main.pdf). The source directory retains its laboratory name. The PDF is the v36 manuscript rebuilt with this repository URL in its availability statement.

## Recheck the results without running models

Use Python 3.11 or later and NumPy. From this directory:

```sh
python verification/check_v36_gemma.py
python -c "from pathlib import Path; import sys; sys.path.insert(0, 'papers/B_v28_20261126'); from verify_natcmp17 import recompute; print(recompute(Path('.'))[0])"
```

The first check covers the larger-Gemma test, the exact32 precision controls and the 270M path control. The second reconstructs the 17-cell native-method replication from unit records. The earlier `verify_v28_numbers.py` script and its archived output document the v27–v28 manuscript comparison. New v36 text is outside that historical comparison. [Independent v36 review](verification/INDEPENDENT_REVIEW_v36.md)

| Paper evidence | Files within this package |
| --- | --- |
| First matrix, independent reread, and leave-one-model-out analysis | [First matrix](analysis/B_wide_20261121/) · [LOMO](analysis/B_lomo_20261125/) |
| Signal-qualified replication and native references | [Replication](analysis/B_wide2_20261125/) · [Six-cell native comparison](analysis/B_native_cmp_20261125/) · [17-cell native comparison](analysis/B_natcmp17_20261126/) |
| 4B, 12B and 27B results | [Protocols and runners](analysis/B_large_gemma_plan/) · [4B](runs/GEMMA4B_RUNPOD_DEV_20261128/campaign/) · [12B](runs/GEMMA12B_RUNPOD_TEST_20261128/) · [27B](runs/GEMMA27B_RUNPOD_20261128/) |
| Precision and path controls | [4B exact32](runs/GEMMA4_EXACT32_RUNPOD/) · [12B exact32](runs/GEMMA12_EXACT32_LIVE_20261128/) · [27B exact32](runs/GEMMA27_EXACT32_LIVE_20261128/) · [270M path](runs/GEMMA270M_PATH_MAIN/) |
| Focused Gemma follow-ups and additional checks | [270M and Gemma-2](analysis/ext_B_20261119/) · [Nulls](analysis/b_null_k512_20261120/) · [Affine baseline](analysis/ext_B_affine_20261120/) · [Direction](analysis/lead_jac_decdir_20261126/) · [Prospective rule](analysis/u_rule_prospective_20261120/) |
| Earlier single-cell experiments | [Historical experiment packages](../experiments/) · [Descriptive reanalysis](analysis/AB_confirmatory_execution_20261101/B_descriptive_analysis_v9/) |

The `extracted/` subdirectories contain JSON from the corresponding frozen evidence archives. Relative lab paths are preserved where possible for provenance. [Files and checksums](SHA256SUMS)

## Build the paper

With LaTeX, BibTeX and pdftotext installed, run `python papers/B_v28_20261126/build.py`. The main manuscript includes its appendices and figures.

## Model reruns

Model reruns need the pinned checkpoints and transcoder artifacts named by each protocol, plus its Python/PyTorch/Transformers environment and hardware. Some worker contracts record the original host layout. Use the published unit records for verification without reproducing the host. This package omits model weights, operational logs, intermediate activation caches and large fitted matrices. The small-Gemma follow-up recreates its ridge/covariance matrices in the FIT phase of `analysis/ext_B_20261119/run.py`.

The repository's [license terms](../README.md#license) apply.
