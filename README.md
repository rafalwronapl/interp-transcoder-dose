# What a Full Patch Can Tell Us About a Sparse Transcoder — evidence package

Code, protocols and deposited results for

> **What a Full Patch Can Tell Us About a Sparse Transcoder: native readout responses from local slopes to donor replacement**
> Rafał Wrona (2026)

The paper asks how well a sparse transcoder predicts the downstream readout effect of an edit to an MLP input, from very small edits up to full replacement by a donor prompt, compared with predictions computed from the model itself.

This repository holds unit-level predictions, analysis outputs, experiment code and protocols. It contains no model or dictionary weights and no raw activation caches.

## Results, as stated in the paper

- In Gemma-3-270M a public transcoder predicted the change in a pronoun logit margin after full donor replacement with relative RMS error 0.101.
- Across 29 signal-qualified model–layer–readout cells from five FP32 checkpoints, the native first-order (Taylor) prediction had lower error than the transcoder in every cell at 5% of the donor displacement.
- At the donor endpoint the transcoder beat Taylor in 25 cells, but Taylor is a weak comparator there (median error 0.942, close to predicting no change). Four native Jacobian evaluations along the edit path (IG4) beat the transcoder in all 23 cells where they were measured, and a ridge map fitted on FIT records did so in 13 of 29.
- Against native MLP neurons with a matched number of active units, the result depends on centering. With a general-text center the transcoder won in all four cells selected as endpoint successes, two by small margins. With a center from unlabelled task prompts, native neurons won in two of five cells and three differences were unresolved.

## Checking the numbers without any model

Python 3 with NumPy; matplotlib for the figures. Some paths under `experiments/` are long; on Windows clone with `git -c core.longpaths=true clone ...`. From the repository root:

```
python check_public.py                              # six-dose trajectory, Table 2, from 174 unit files
python verification_v54/compute_numbers.py          # grid, IG4, ridge, five-cell and affine numbers
python verification_v54/fvu_table.py                # Table 7
python verification_v54/make_fig1_dose_cells.py .   # Figure 1
python verification_v54/make_fig2_diagnostics.py .  # Figure 2
python verification_v54/plot_centers.py .           # Figure 3
cd v36 && python verification/check_v36_gemma.py    # Tables 6, 12 and the larger-Gemma tests
```

`compute_numbers.py` writes `verification_v54/numbers.json`; it should equal `verification_v54/numbers_reference.json`. For the 17-cell native comparison, `v36/verification/verify_natcmp17.py` provides `recompute(Path('.'))`, run inside `v36`. These checks read deposited outputs. They do not reproduce model activations or draw fresh bootstrap samples.

## Where each table and figure comes from

Table numbers follow manuscript v54. All `analysis/` paths are under `v36/`. "Checked" means a script in this repository regenerates the numbers; "partly checked" means a script extracts some of them from the stored aggregates; "located" means the file holds them but no script here recomputes the table.

| Paper element | Result files | Script | Status |
|---|---|---|---|
| Table 1, task templates | examples given in the paper; prompt generation lives in the worker code | — | not mapped |
| Table 2, six-dose trajectory | `analysis/B_wide_20261121/units_T*`, `analysis/B_wide2_20261125/units_close`, `.../units` | `check_public.py` | checked |
| Figure 1, dose curves | `analysis/B_wide_20261121/result_T123.json`, `analysis/B_wide2_20261125/result_close_cells.json`, `result.json` | `verification_v54/make_fig1_dose_cells.py` | checked |
| Table 3, restricted mask changes | `experiments/analysis__AB_five_experiments_20261103__B_mechanism/run_v3/SUMMARY.json`, `REPORT_v3.md` | worker and protocol in the same directory (needs models) | located |
| Table 4, local readout and geometry | `analysis/B_sec4_multi_20261129/results_sec4_multi.json`, `results_b_review_controls.json`, `results_b_gentext_and_vecangle.json` | `verification_v54/compute_numbers.py` (`five_cells`) | partly checked |
| Figure 2, diagnostics | `analysis/B_sec4_multi_20261129/results_sec4_multi.json` | `verification_v54/make_fig2_diagnostics.py` | checked |
| Figure 3, calibration and centers | `analysis/B_sec4_multi_20261129/*.json` | `verification_v54/plot_centers.py` | checked |
| Table 5, matched-count native comparison | `analysis/B_sec4_multi_20261129/*.json` | `verification_v54/compute_numbers.py` (`five_cells`) | partly checked |
| Table 6, BF16 and FP32 numerical reference | `v36/runs/GEMMA4_EXACT32_RUNPOD/`, `GEMMA12_EXACT32_LIVE_20261128/`, `GEMMA27_EXACT32_LIVE_20261128/` | `v36/verification/check_v36_gemma.py` | checked |
| Table 7, transcoder FVU | `analysis/B_wide_20261121/units_T*/fit/`, `analysis/B_wide2_20261125/units_close/fit/`, `.../units/fit/`, `analysis/ext_B_affine_20261120/result.json` | `verification_v54/fvu_table.py` | checked |
| Table 8, primary grid | `analysis/B_wide_20261121/result_T123.json`, `analysis/B_wide2_20261125/result_close_cells.json` | `verification_v54/compute_numbers.py` (`primary_exact_llama`) | checked |
| Table 9, replication | `analysis/B_wide2_20261125/result_cells.json` | `verification_v54/compute_numbers.py` (`replication`) | checked |
| Table 10, IG4 in six primary cells | `analysis/B_native_cmp_20261125/result.json` (17 replication cells: `analysis/B_natcmp17_20261126/`) | `verification_v54/compute_numbers.py` (`ig4_*`), `v36/verification/verify_natcmp17.py` | checked |
| Table 11, Gemma-3-270M dedicated sample | `experiments/analysis__AB_confirmatory_execution_20261101/B_descriptive_analysis_v9/result.json` | analysis script in the same directory | located |
| Table 12, normalization and edit path | `experiments/analysis__B_norm_control_20261103/FINAL_ANALYSIS.json`; `v36/runs/GEMMA270M_PATH_MAIN/` | `v36/verification/check_v36_gemma.py` (path control) | checked |
| Table 13, ridge with cross-validated penalty | `analysis/B_sec4_multi_20261129/results_b_review_controls.json` | values stored in the JSON | located |
| Table 14, doubled native budget | `analysis/B_sec4_multi_20261129/*.json` | `verification_v54/compute_numbers.py` (`five_cells`) | partly checked |
| Tables 15–16, larger Gemma 3 checkpoints | `v36/analysis/B_large_gemma_plan/`, `v36/runs/GEMMA4B_RUNPOD_DEV_20261128/`, `GEMMA12B_RUNPOD_TEST_20261128/`, `GEMMA27B_RUNPOD_20261128/` | `v36/verification/check_v36_gemma.py` | checked |

## Layout

- `check_public.py`, `verification_v54/` — offline checks for manuscript v54.
- `v36/` — the analysis tree used by the current paper, in the directory layout of the research workspace. `v36/analysis/B_sec4_multi_20261129/` holds all five-cell scripts and results, so the runners there resolve their relative imports without copying files.
- `experiments/` — earlier single-cell experiment stages with their protocols, reports and reviews. Some result rows are merged into `rows.jsonl.gz`, and files over 5 MB are stored as `.gz`.
- `lab_code/` — shared modules imported by the experiment workers.
- `paper/` — evidence, protocols and review receipts of an earlier version (v16, November 2026). Its manuscript files are no longer in the current tree.

## What needs models

Rerunning any experiment needs the public checkpoints (Gemma-3-270M, Gemma-3-1B, Gemma-2-2B, Qwen3-0.6B, Llama-3.2-1B and, for Tables 15–16, Gemma 3 4B, 12B and 27B), the public transcoders named in the paper, and a PyTorch and Transformers environment. Worker scripts carry the model-cache paths of the original runs and must be pointed at a local cache. Saved control JSONs make the resumable runners skip completed cells, so use a separate output directory for a fresh run.

## Not included

Model and dictionary weights, raw activation caches, per-call ledgers and some large intermediate fits. Two frozen forecast files of the earlier stages exceed GitHub limits even compressed; their SHA-256 hashes are in the stage manifests. Per-layer FVU of the 4B, 12B and 27B checkpoints was computed during those runs but not stored, so Table 7 covers only the five small models.

## Limits of the evidence

- The general-text center is the mean final-token state of 64 hand-written sentences that all end in a period. The task prompts stop in mid-sentence, so this center describes the state at a sentence-final period more than text in general.
- The native-neuron comparison is asymmetric: the task-FIT native baseline receives a center from the task distribution, while the transcoder gets no task-specific adjustment, and the Llama transcoders carry a dense skip map that the matched count does not include.
- IG4 queries the native model along the edit path, so it is a reference that uses more of the model than the transcoder does, not a cheaper substitute.
- The 30 paired intervals of the matched-count comparison carry no multiplicity correction.
- The mask-restriction analysis (Table 3) is post hoc on TEST blocks whose outcomes had been seen.

## Changes from earlier releases

Earlier READMEs in this repository described the package under the titles "A Dose-Dependent Crossover in Transcoder Fidelity" and "Dose-Dependent Accuracy of Transcoders as Predictors of Intervention Effects". The v36 README is kept and still describes that release. The five-cell evidence, previously split between `analysis/` and a root-level directory, now sits in one place under `v36/analysis/`.

## Use of AI tools

AI assistants contributed to software, analysis and verification. Rafał Wrona is the author and is responsible for the scientific claims.

## License

MIT — see `LICENSE`. The license covers the code and data in this repository, not the manuscript.
